//! Cross-block reuse of uniform heap descriptors, wave broadcasts, and raw SRV loads.

use std::collections::{HashMap, VecDeque};

use super::super::shader::{
    ROOT_CBV_SPACE, SLOT_CODE_TABLE, SLOT_CODE_TABLE_PS, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES,
};
use super::opt::{Effect, map_operands};
use super::uniformity::{Control, uniform};
use super::{Bin, Cast, Const, Module, Op, Ty, V};

/// A pure value expression tree over available SSA leaves, used to match
/// structurally identical descriptor indices and immutable root-table offsets
/// across disjoint control-flow paths.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Index {
    Value(V),
    Binary(Bin, Box<[Index; 2]>),
    Minimum(u32, V, Box<[Index; 2]>),
    Bitcast(Ty, Box<Index>),
    Extract(u32, Box<Index>),
    Cmp(u8, Box<[Index; 2]>),
    Select(Box<[Index; 3]>),
}

impl Index {
    fn parse(m: &Module, v: V, depth: u32) -> Self {
        if depth != 0
            && let V::Inst(i) = v
        {
            let ty = m.type_of(v);
            match &m.insts[i as usize].op {
                Op::Bin(op @ (Bin::Add | Bin::And | Bin::Or | Bin::Shl | Bin::LShr), a, b)
                    if m.int_bits(ty) == Some(32) =>
                {
                    return Self::Binary(
                        *op,
                        Box::new([*a, *b].map(|v| Self::parse(m, v, depth - 1))),
                    );
                }
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.binary.i32" => {
                    if let [code, a, b] = args[..]
                        && m.int_k(code) == Some((32, 40))
                    {
                        return Self::Minimum(
                            *f,
                            code,
                            Box::new([a, b].map(|v| Self::parse(m, v, depth - 1))),
                        );
                    }
                }
                Op::Cast(Cast::Bitcast, x)
                    if m.int_bits(ty) == Some(32) || m.int_bits(m.type_of(*x)) == Some(32) =>
                {
                    return Self::Bitcast(ty, Box::new(Self::parse(m, *x, depth - 1)));
                }
                Op::Extract(agg, lane) => {
                    return Self::Extract(*lane, Box::new(Self::parse(m, *agg, depth - 1)));
                }
                Op::Cmp(pred, a, b) if m.int_bits(m.type_of(*a)) == Some(32) => {
                    return Self::Cmp(
                        *pred,
                        Box::new([*a, *b].map(|v| Self::parse(m, v, depth - 1))),
                    );
                }
                Op::Select(c, t, f) if m.int_bits(ty) == Some(32) => {
                    return Self::Select(Box::new(
                        [*c, *t, *f].map(|v| Self::parse(m, v, depth - 1)),
                    ));
                }
                _ => {}
            }
        }
        Self::Value(v)
    }

    fn available(&self, dominates: &impl Fn(V) -> bool) -> bool {
        match self {
            Self::Value(v) => dominates(*v),
            Self::Bitcast(_, inner) | Self::Extract(_, inner) => inner.available(dominates),
            Self::Binary(_, args) | Self::Minimum(_, _, args) | Self::Cmp(_, args) => {
                args.iter().all(|arg| arg.available(dominates))
            }
            Self::Select(args) => args.iter().all(|arg| arg.available(dominates)),
        }
    }

    fn emit(&self, m: &mut Module, b: usize) -> V {
        let mut memo = HashMap::new();
        self.emit_memo(m, b, &mut memo)
    }

    fn emit_memo<'a>(&'a self, m: &mut Module, b: usize, memo: &mut HashMap<&'a Index, V>) -> V {
        if let Some(&v) = memo.get(self) {
            return v;
        }
        let v = match self {
            Self::Value(v) => *v,
            Self::Binary(op, args) => {
                let [a, c] = args.each_ref().map(|arg| arg.emit_memo(m, b, memo));
                m.bin(b, *op, a, c)
            }
            Self::Minimum(f, code, args) => {
                let [a, c] = args.each_ref().map(|arg| arg.emit_memo(m, b, memo));
                m.call(b, V::Func(*f), vec![*code, a, c])
            }
            Self::Bitcast(ty, inner) => {
                let x = inner.emit_memo(m, b, memo);
                m.cast(b, Cast::Bitcast, x, *ty)
            }
            Self::Extract(lane, inner) => {
                let agg = inner.emit_memo(m, b, memo);
                m.extract(b, agg, *lane)
            }
            Self::Cmp(pred, args) => {
                let [a, c] = args.each_ref().map(|arg| arg.emit_memo(m, b, memo));
                m.cmp(b, *pred, a, c)
            }
            Self::Select(args) => {
                let [c, t, f] = args.each_ref().map(|arg| arg.emit_memo(m, b, memo));
                m.select(b, c, t, f)
            }
        };
        memo.insert(self, v);
        v
    }
}

fn substitute(m: &mut Module, replacements: &HashMap<V, V>) {
    if replacements.is_empty() {
        return;
    }
    for blk in &mut m.blocks {
        if let Some(super::Term::CondBr(c, t, f)) = blk.term
            && let Some(&v) = replacements.get(&c)
        {
            blk.term = Some(super::Term::CondBr(v, t, f));
        }
        for &i in blk.body.iter().chain(&blk.phis) {
            map_operands(&mut m.insts[i as usize].op, |v| {
                replacements.get(&v).copied().unwrap_or(v)
            });
        }
    }
}

#[derive(PartialEq, Eq, Hash)]
struct Descriptor {
    annotate: u32,
    create: u32,
    code: V,
    annotation_code: V,
    sampler: V,
    nonuniform: V,
    properties: V,
    index: Index,
}

/// Maximum number of uniform LCA-hoisted host root-table loads inserted into
/// any single dominator block per handle, capping uniform-register (`UR`)
/// live-range growth on giant dispatch hubs.
const MAX_LCA_HOISTS_PER_BLOCK: usize = 12;

/// Minimum number of non-dominating occurrences before speculative LCA hoisting
/// fires (matches `descriptors()`'s shared-index threshold so low-value `2x`
/// branches never widen VGPR/UR live ranges across big switches).
const MIN_LCA_OCCURRENCES: usize = 3;

fn index_has_root_table_load(m: &Module, index: &Index) -> bool {
    match index {
        Index::Value(V::Inst(id)) => {
            let Op::Call(f, args) = &m.insts[*id as usize].op else {
                return false;
            };
            m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32"
                && args
                    .get(1)
                    .is_some_and(|&h| is_immutable_host_table_handle(m, h))
        }
        Index::Value(_) => false,
        Index::Bitcast(_, inner) | Index::Extract(_, inner) => {
            index_has_root_table_load(m, inner)
        }
        Index::Binary(_, args) | Index::Minimum(_, _, args) | Index::Cmp(_, args) => {
            args.iter().any(|a| index_has_root_table_load(m, a))
        }
        Index::Select(args) => args.iter().any(|a| index_has_root_table_load(m, a)),
    }
}

fn is_clamped_root_table_index(m: &Module, index: &Index) -> bool {
    let Index::Minimum(_, _, args) = index else {
        return false;
    };
    let clamped = args.iter().any(|arg| {
        matches!(
            arg,
            Index::Value(v) if m.int_k(*v).is_some_and(|(bits, k)| bits == 32 && k <= 999_999)
        )
    });
    clamped && index_has_root_table_load(m, index)
}

fn is_const_sampler_descriptor(m: &Module, key: &Descriptor) -> bool {
    m.int_k(key.sampler) == Some((1, 1))
        && matches!(key.index, Index::Value(v) if m.int_k(v).is_some())
}

/// Reuse structurally identical handle pairs on disjoint paths. At the new
/// point every path must encounter the same pair, so an untaken path never
/// starts accessing a descriptor it did not name (except clamped immutable
/// host root-table chains and static constant samplers, which are always
/// valid for the draw/dispatch and may hoist to a budgeted LCA dominator).
/// The index must also be uniform before the split and all its leaves
/// available there.
pub(super) fn descriptors(m: &mut Module) -> bool {
    if m.blocks.is_empty() {
        return false;
    }
    let control = Control::new(m);
    let tree = &control.tree;
    let mut groups = HashMap::<Descriptor, Vec<(usize, u32)>>::new();
    let mut invariant = control.uniform_phis(m);
    let mut blocked = vec![false; m.blocks.len()];
    for &b in &tree.order {
        for &i in &m.blocks[b].body {
            // Stores don't change bound descriptors. A discard can
            // change whether the indexing instruction ever executes.
            blocked[b] |= matches!(
                &m.insts[i as usize].op,
                Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.discard"
            );
            if blocked[b] {
                continue;
            }
            let Op::Call(annotate, args) = &m.insts[i as usize].op else {
                continue;
            };
            if m.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
                continue;
            }
            let [annotation_code, V::Inst(h), properties] = args[..] else {
                continue;
            };
            if control.owner[h as usize] != b {
                continue;
            }
            let Op::Call(create, args) = &m.insts[h as usize].op else {
                continue;
            };
            let [code, index, sampler, nonuniform] = args[..] else {
                continue;
            };
            if m.funcs[*create as usize].name != "dx.op.createHandleFromHeap"
                || m.int_k(nonuniform) != Some((1, 0))
                || !uniform(m, index, &mut invariant, 48)
            {
                continue;
            }
            let key = Descriptor {
                annotate: *annotate,
                create: *create,
                code,
                annotation_code,
                sampler,
                nonuniform,
                properties,
                index: Index::parse(m, index, 10),
            };
            groups.entry(key).or_default().push((b, i));
        }
    }

    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|(_, occurrences)| occurrences[0].1);
    if groups.is_empty() {
        return false;
    }
    let dominates = |a, b| control.dominates(a, b);
    let mut replacements = HashMap::new();
    let mut shared_index = false;
    let mut preheaders = vec![Vec::new(); m.blocks.len()];
    for lp in &control.loops {
        if !matches!(m.blocks[lp.entry].term, Some(super::Term::Br(b)) if b == lp.header) {
            continue;
        }
        let mut b = lp.header;
        while lp.body.contains(&b) {
            preheaders[b].push(lp.entry);
            if blocked[b] {
                break;
            }
            // A conditional body may run zero times. Stay in the prefix
            // every iteration enters before any branch or side effect.
            let Some(super::Term::Br(next)) = m.blocks[b].term else {
                break;
            };
            if next == b || next == lp.header || !control.dominates(b, next) {
                break;
            }
            b = next;
        }
    }
    struct PendingDescriptor {
        key: Descriptor,
        group: Vec<(usize, u32)>,
        in_group: Vec<bool>,
        lca_eligible: bool,
        const_sampler: bool,
    }
    let mut pending = Vec::new();
    for (key, group) in groups {
        let available = |b| {
            key.index.available(&|v| control.available(v, b))
                && [
                    key.code,
                    key.annotation_code,
                    key.sampler,
                    key.nonuniform,
                    key.properties,
                ]
                .into_iter()
                .all(|v| control.available(v, b))
        };
        let emit_pair = |m: &mut Module, b| {
            let index = key.index.emit(m, b);
            let handle = m.call(
                b,
                V::Func(key.create),
                vec![key.code, index, key.sampler, key.nonuniform],
            );
            m.call(
                b,
                V::Func(key.annotate),
                vec![key.annotation_code, handle, key.properties],
            )
        };
        let mut hoisted = HashMap::new();
        for &(block, instruction) in &group {
            if let Some(preheader) = preheaders[block].iter().copied().find(|&b| available(b)) {
                let value = *hoisted
                    .entry(preheader)
                    .or_insert_with(|| emit_pair(m, preheader));
                replacements.insert(V::Inst(instruction), value);
            }
        }
        if group.len() < 2 {
            continue;
        }
        let mut anticipated = vec![false; m.blocks.len()];
        let mut queue = VecDeque::new();
        let mut in_group = vec![false; m.blocks.len()];
        for &(b, _) in &group {
            anticipated[b] = true;
            in_group[b] = true;
            queue.push_back(b);
        }
        // Least fixed point. A loop with an exit or cycle avoiding the
        // descriptor does not become anticipated from that cycle alone.
        while let Some(b) = queue.pop_front() {
            for &p in &tree.preds[b] {
                if !anticipated[p]
                    && !blocked[p]
                    && super::successors(m.blocks[p].term)
                        .iter()
                        .all(|&s| anticipated[s])
                {
                    anticipated[p] = true;
                    queue.push_back(p);
                }
            }
        }
        for &b in &tree.order {
            if !anticipated[b] || in_group[b] || !available(b) {
                continue;
            }
            let covered: Vec<_> = group
                .iter()
                .filter(|&&(s, i)| dominates(b, s) && !replacements.contains_key(&V::Inst(i)))
                .collect();
            if covered.len() < 2 {
                continue;
            }
            let annotated = emit_pair(m, b);
            for &&(_, i) in &covered {
                replacements.insert(V::Inst(i), annotated);
            }
        }
        let const_sampler = is_const_sampler_descriptor(m, &key);
        let lca_eligible = const_sampler || is_clamped_root_table_index(m, &key.index);
        pending.push(PendingDescriptor {
            key,
            group,
            in_group,
            lca_eligible,
            const_sampler,
        });
    }

    // Budgeted LCA dominator hoisting for repeated clamped host-table
    // descriptors and static constant samplers across non-dominating paths.
    // Skipped on high-live-in paired shaders (`skip_paired_mleg_deep`) to
    // avoid spilling across Blackwell's 255-VGPR boundary.
    if !m.skip_paired_mleg_deep() {
        let mut lca_order: Vec<(usize, usize, u32)> = Vec::new();
        for (idx, item) in pending.iter().enumerate() {
            if !item.lca_eligible {
                continue;
            }
            let rem_count = item
                .group
                .iter()
                .filter(|&&(_, i)| !replacements.contains_key(&V::Inst(i)))
                .count();
            if rem_count >= MIN_LCA_OCCURRENCES {
                lca_order.push((idx, rem_count, item.group[0].1));
            }
        }
        lca_order.sort_by_key(|&(_, count, first)| (std::cmp::Reverse(count), first));
        let mut lca_budget = vec![0usize; m.blocks.len()];
        for (idx, _, _) in lca_order {
            let item = &pending[idx];
            let key = &item.key;
            let remaining: Vec<_> = item
                .group
                .iter()
                .copied()
                .filter(|&(_, i)| !replacements.contains_key(&V::Inst(i)))
                .collect();
            if remaining.len() < MIN_LCA_OCCURRENCES {
                continue;
            }
            let available = |b| {
                key.index.available(&|v| control.available(v, b))
                    && [
                        key.code,
                        key.annotation_code,
                        key.sampler,
                        key.nonuniform,
                        key.properties,
                    ]
                    .into_iter()
                    .all(|v| control.available(v, b))
            };
            let Some(&lca) = tree.order.iter().rev().find(|&&b| {
                !item.in_group[b]
                    && !blocked[b]
                    && available(b)
                    && remaining.iter().all(|&(s, _)| dominates(b, s))
            }) else {
                continue;
            };
            if !item.const_sampler && lca_budget[lca] >= MAX_LCA_HOISTS_PER_BLOCK {
                continue;
            }
            let index = key.index.emit(m, lca);
            let handle = m.call(
                lca,
                V::Func(key.create),
                vec![key.code, index, key.sampler, key.nonuniform],
            );
            let annotated = m.call(
                lca,
                V::Func(key.annotate),
                vec![key.annotation_code, handle, key.properties],
            );
            for (_, i) in remaining {
                replacements.insert(V::Inst(i), annotated);
            }
            if !item.const_sampler {
                lca_budget[lca] += 1;
            }
        }
    }

    // Remaining non-root-table (or over-budget) paths may skip the descriptor
    // itself. Share only the bounded index math of frequently repeated pairs;
    // the actual heap access stays in its original block.
    for item in pending {
        let key = &item.key;
        if matches!(key.index, Index::Value(_)) {
            continue;
        }
        let remaining: Vec<_> = item
            .group
            .iter()
            .copied()
            .filter(|&(_, i)| !replacements.contains_key(&V::Inst(i)))
            .collect();
        if remaining.len() < 3 {
            continue;
        }
        let available = |b| {
            key.index.available(&|v| control.available(v, b))
                && [
                    key.code,
                    key.annotation_code,
                    key.sampler,
                    key.nonuniform,
                    key.properties,
                ]
                .into_iter()
                .all(|v| control.available(v, b))
        };
        let Some(&common) = tree.order.iter().rev().find(|&&b| {
            !item.in_group[b]
                && available(b)
                && remaining.iter().all(|&(s, _)| dominates(b, s))
        }) else {
            continue;
        };
        let index = key.index.emit(m, common);
        for (_, i) in remaining {
            let Op::Call(_, args) = &m.insts[i as usize].op else {
                unreachable!()
            };
            let V::Inst(h) = args[1] else { unreachable!() };
            let Op::Call(_, args) = &mut m.insts[h as usize].op else {
                unreachable!()
            };
            args[1] = index;
        }
        shared_index = true;
    }
    substitute(m, &replacements);
    shared_index || !replacements.is_empty()
}

pub(super) fn is_immutable_host_table_handle(m: &Module, handle: V) -> bool {
    let V::Inst(ann_id) = handle else {
        return false;
    };
    let Op::Call(ann_fn, ann_args) = &m.insts[ann_id as usize].op else {
        return false;
    };
    if m.funcs[*ann_fn as usize].name != "dx.op.annotateHandle" {
        return false;
    }
    let [_, V::Inst(bind_id), _] = ann_args[..] else {
        return false;
    };
    let Op::Call(bind_fn, bind_args) = &m.insts[bind_id as usize].op else {
        return false;
    };
    if m.funcs[*bind_fn as usize].name != "dx.op.createHandleFromBinding" {
        return false;
    }
    let [_, V::Const(res_bind), idx, nonuniform] = bind_args[..] else {
        return false;
    };
    if m.int_k(nonuniform) != Some((1, 0)) {
        return false;
    }
    let Const::Aggregate(fields) = &m.consts[res_bind as usize].1 else {
        return false;
    };
    let field = |n: usize| match m.consts[*fields.get(n)? as usize].1 {
        Const::Int(x) => Some(x as u64 & 0xffff_ffff),
        _ => None,
    };
    let (Some(first), Some(last), Some(space), Some(class)) =
        (field(0), field(1), field(2), field(3))
    else {
        return false;
    };
    if first != last
        || m.int_k(idx) != Some((32, first))
        || space != u64::from(ROOT_CBV_SPACE)
        || class != 0
    {
        return false;
    }
    [
        SLOT_TABLES,
        SLOT_SHIFTS,
        SLOT_STRIDES,
        SLOT_CODE_TABLE,
        SLOT_CODE_TABLE_PS,
    ]
    .map(u64::from)
    .contains(&first)
}

#[derive(PartialEq, Eq, Hash)]
struct RootTableLoad {
    load_fn: u32,
    opcode: V,
    handle: V,
    element: V,
    mask: V,
    alignment: V,
    offset: Index,
}

/// Hoist scalar reads from immutable host root tables (`SLOT_TABLES` t252,
/// `SLOT_SHIFTS` t253, `SLOT_STRIDES` t254, `SLOT_CODE_TABLE*`):
/// 1. Strictly anticipated and unconditional loop-prefix reads hoist with zero
///    speculation.
/// 2. Repeated (`>= 2`) non-dominating group-uniform reads hoist to their
///    deepest common dominator (LCA), capped per block to guard `UR` pressure,
///    unlocking cascading `t252 -> t253 -> createHandleFromHeap` deduplication
///    and adjacent `+4 B` `t252` `raw_loads()` vectorization.
pub(super) fn root_table_loads(m: &mut Module) -> bool {
    if m.blocks.is_empty() {
        return false;
    }
    let control = Control::new(m);
    let tree = &control.tree;
    let mut invariant = control.uniform_phis(m);
    let mut groups = HashMap::<RootTableLoad, (bool, Vec<(usize, u32)>)>::new();
    let mut blocked = vec![false; m.blocks.len()];
    let mut handle_load_count = HashMap::<(usize, V), usize>::new();
    for &b in &tree.order {
        for &i in &m.blocks[b].body {
            blocked[b] |= matches!(
                &m.insts[i as usize].op,
                Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.discard"
            );
            if blocked[b] {
                continue;
            }
            let Op::Call(load_fn, args) = &m.insts[i as usize].op else {
                continue;
            };
            if m.funcs[*load_fn as usize].name != "dx.op.rawBufferLoad.f32" {
                continue;
            }
            let [opcode, handle, offset, element, mask, alignment] = args[..] else {
                continue;
            };
            if m.int_k(opcode) != Some((32, 139))
                || !matches!(element, V::Const(c) if matches!(m.consts[c as usize].1, Const::Undef))
                || !is_immutable_host_table_handle(m, handle)
            {
                continue;
            }
            *handle_load_count.entry((b, handle)).or_insert(0) += 1;
            if m.int_k(mask) != Some((8, 1)) || m.int_k(alignment) != Some((32, 4)) {
                continue;
            }
            let is_uniform = uniform(m, offset, &mut invariant, 48);
            let key = RootTableLoad {
                load_fn: *load_fn,
                opcode,
                handle,
                element,
                mask,
                alignment,
                offset: Index::parse(m, offset, 10),
            };
            let entry = groups.entry(key).or_insert_with(|| (true, Vec::new()));
            entry.0 &= is_uniform;
            entry.1.push((b, i));
        }
    }

    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|(_, (_, occurrences))| occurrences[0].1);
    if groups.is_empty() {
        return false;
    }

    let dominates = |a, b| control.dominates(a, b);
    let mut preheaders = vec![Vec::new(); m.blocks.len()];
    for lp in &control.loops {
        if !matches!(m.blocks[lp.entry].term, Some(super::Term::Br(b)) if b == lp.header) {
            continue;
        }
        let mut b = lp.header;
        while lp.body.contains(&b) {
            preheaders[b].push(lp.entry);
            if blocked[b] {
                break;
            }
            let Some(super::Term::Br(next)) = m.blocks[b].term else {
                break;
            };
            if next == b || next == lp.header || !control.dominates(b, next) {
                break;
            }
            b = next;
        }
    }

    struct LcaRootLoad {
        key: RootTableLoad,
        remaining: Vec<(usize, u32)>,
        in_group: Vec<bool>,
    }
    let mut lca_candidates = Vec::new();
    let mut replacements = HashMap::new();
    for (key, (is_uniform, group)) in groups {
        let available = |b| {
            key.offset.available(&|v| control.available(v, b))
                && [key.opcode, key.handle, key.element, key.mask, key.alignment]
                    .into_iter()
                    .all(|v| control.available(v, b))
        };
        let emit_load = |m: &mut Module, b| {
            let off = key.offset.emit(m, b);
            m.call(
                b,
                V::Func(key.load_fn),
                vec![key.opcode, key.handle, off, key.element, key.mask, key.alignment],
            )
        };
        let mut hoisted = HashMap::new();
        for &(block, instruction) in &group {
            if let Some(preheader) = preheaders[block].iter().copied().find(|&b| available(b)) {
                let value = *hoisted
                    .entry(preheader)
                    .or_insert_with(|| emit_load(m, preheader));
                replacements.insert(V::Inst(instruction), value);
            }
        }
        if group.len() < 2 {
            continue;
        }
        let mut anticipated = vec![false; m.blocks.len()];
        let mut queue = VecDeque::new();
        let mut in_group = vec![false; m.blocks.len()];
        for &(b, _) in &group {
            anticipated[b] = true;
            in_group[b] = true;
            queue.push_back(b);
        }
        while let Some(b) = queue.pop_front() {
            for &p in &tree.preds[b] {
                if !anticipated[p]
                    && !blocked[p]
                    && super::successors(m.blocks[p].term)
                        .iter()
                        .all(|&s| anticipated[s])
                {
                    anticipated[p] = true;
                    queue.push_back(p);
                }
            }
        }
        for &b in &tree.order {
            if !anticipated[b] || in_group[b] || !available(b) {
                continue;
            }
            let covered: Vec<_> = group
                .iter()
                .filter(|&&(s, i)| dominates(b, s) && !replacements.contains_key(&V::Inst(i)))
                .collect();
            if covered.len() < 2 {
                continue;
            }
            let load = emit_load(m, b);
            *handle_load_count.entry((b, key.handle)).or_insert(0) += 1;
            for &&(_, i) in &covered {
                replacements.insert(V::Inst(i), load);
            }
        }
        if is_uniform {
            let remaining: Vec<_> = group
                .into_iter()
                .filter(|&(_, i)| !replacements.contains_key(&V::Inst(i)))
                .collect();
            if remaining.len() >= MIN_LCA_OCCURRENCES {
                lca_candidates.push(LcaRootLoad {
                    key,
                    remaining,
                    in_group,
                });
            }
        }
    }

    // Budgeted LCA dominator hoisting for repeated uniform host root-table
    // reads across non-dominating sibling paths, prioritized by occurrence count.
    // Skipped on high-live-in paired shaders (`skip_paired_mleg_deep`) to protect
    // Blackwell's 255-VGPR ceiling.
    if !m.skip_paired_mleg_deep() {
        lca_candidates.sort_by_key(|c| (std::cmp::Reverse(c.remaining.len()), c.remaining[0].1));
        for cand in lca_candidates {
            let key = &cand.key;
            let available = |b| {
                key.offset.available(&|v| control.available(v, b))
                    && [key.opcode, key.handle, key.element, key.mask, key.alignment]
                        .into_iter()
                        .all(|v| control.available(v, b))
            };
            let Some(&lca) = tree.order.iter().rev().find(|&&b| {
                !cand.in_group[b]
                    && !blocked[b]
                    && available(b)
                    && cand.remaining.iter().all(|&(s, _)| dominates(b, s))
            }) else {
                continue;
            };
            let count = handle_load_count.entry((lca, key.handle)).or_insert(0);
            if *count >= MAX_LCA_HOISTS_PER_BLOCK {
                continue;
            }
            let off = key.offset.emit(m, lca);
            let load = m.call(
                lca,
                V::Func(key.load_fn),
                vec![key.opcode, key.handle, off, key.element, key.mask, key.alignment],
            );
            for (_, i) in cand.remaining {
                replacements.insert(V::Inst(i), load);
            }
            *count += 1;
        }
    }

    substitute(m, &replacements);
    !replacements.is_empty()
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum RawBase {
    Const,
    Value(V),
    /// `UMin(UMin(base + chunk + r, 0x7fff_ffc0) + shift, 0x7fff_ffc0)` (or
    /// `UMin(base + chunk + r, 0x7fff_ffc0)` when `shift == None`), where
    /// `base` (and optional `base2` for `add(a, b)` sums) are proven 16B-aligned
    /// (`even_low_bits >= 4`), `chunk = delta & !15`, and `r = delta & 15 < 16`.
    /// Since `16 | base`, `16 | base2`, `16 | chunk`, and `16 | 0x7fff_ffc0`,
    /// all lanes in `[chunk, chunk + 16)` stay within one zero-wrap 16B chunk
    /// and never straddle `0x7fff_ffc0`.
    ClampedAligned {
        base: V,
        base2: Option<V>,
        chunk: u32,
        shift: Option<V>,
    },
}

fn umin_most_arg(m: &Module, v: V) -> Option<V> {
    const MOST: u64 = 0x7fff_ffc0;
    let V::Inst(i) = v else { return None };
    let Op::Call(f, args) = &m.insts[i as usize].op else {
        return None;
    };
    if m.funcs[*f as usize].name != "dx.op.binary.i32"
        || args.len() != 3
        || m.int_k(args[0]) != Some((32, 40))
    {
        return None;
    }
    if m.int_k(args[2]) == Some((32, MOST)) {
        Some(args[1])
    } else if m.int_k(args[1]) == Some((32, MOST)) {
        Some(args[2])
    } else {
        None
    }
}

fn peel_aligned_const(m: &Module, mut v: V) -> Option<(V, u32)> {
    let mut delta = 0u32;
    for _ in 0..8 {
        if let Some((inner, k)) = add_const_parts(m, v) {
            delta = delta.wrapping_add(k as u32);
            v = inner;
            continue;
        }
        if let V::Inst(i) = v
            && let Op::Bin(Bin::Or, a, b) = m.insts[i as usize].op
        {
            let pair = if let Some((32, k)) = m.int_k(b) {
                Some((a, k))
            } else if let Some((32, k)) = m.int_k(a) {
                Some((b, k))
            } else {
                None
            };
            if let Some((inner, k)) = pair
                && k < 16
                && m.even_low_bits(inner, 8) >= 4
            {
                delta = delta.wrapping_add(k as u32);
                v = inner;
                continue;
            }
        }
        break;
    }
    (m.even_low_bits(v, 8) >= 4).then_some((v, delta))
}

fn v_ord_key(v: V) -> (u8, u32) {
    match v {
        V::Const(i) => (0, i),
        V::Inst(i) => (1, i),
        V::Func(i) => (2, i),
        V::Global(i) => (3, i),
    }
}

fn canon_aligned_pair(a: V, b: V) -> (V, Option<V>) {
    if v_ord_key(a) <= v_ord_key(b) {
        (a, Some(b))
    } else {
        (b, Some(a))
    }
}

/// Extends `peel_aligned_const` to also recognize sums `add(a, b)` where both
/// addends reduce to 16B-aligned bases plus constant byte offsets (for example
/// `add(at_16B, add(row_16B, 4))` and `add(at_16B, row_16B)` share the same
/// canonical key `(min(at_16B, row_16B), Some(max(at_16B, row_16B)))`).
fn peel_aligned_sum(m: &Module, v: V) -> Option<(V, Option<V>, u32)> {
    if let Some((base, delta)) = peel_aligned_const(m, v) {
        if let V::Inst(i) = base
            && let Op::Bin(Bin::Add, x, y) = m.insts[i as usize].op
            && m.even_low_bits(x, 8) >= 4
            && m.even_low_bits(y, 8) >= 4
        {
            let (b1, b2) = canon_aligned_pair(x, y);
            return Some((b1, b2, delta));
        }
        return Some((base, None, delta));
    }
    let V::Inst(i) = v else { return None };
    let Op::Bin(Bin::Add, a, b) = m.insts[i as usize].op else {
        return None;
    };
    let (a_base, a_delta) = peel_aligned_const(m, a)?;
    let (b_base, b_delta) = peel_aligned_const(m, b)?;
    let (b1, b2) = canon_aligned_pair(a_base, b_base);
    Some((b1, b2, a_delta.wrapping_add(b_delta)))
}

struct RawLoadCand {
    inst: u32,
    pos: usize,
    delta: u64,
    width: u64,
    offset: V,
}

fn add_const_parts(m: &Module, v: V) -> Option<(V, u64)> {
    let V::Inst(i) = v else { return None };
    let Op::Bin(Bin::Add, a, b) = m.insts[i as usize].op else {
        return None;
    };
    if let Some((32, k)) = m.int_k(b) {
        Some((a, k))
    } else if let Some((32, k)) = m.int_k(a) {
        Some((b, k))
    } else {
        None
    }
}

fn is_biased_raw_base(m: &Module, v: V) -> bool {
    let V::Inst(i) = v else { return false };
    let Op::Bin(Bin::Add, a, b) = m.insts[i as usize].op else {
        return false;
    };
    let ok = |aligned: V, bias: V| {
        m.even_low_bits(aligned, 8) >= 4
            && m.u32_max_bound(bias, 8).is_some_and(|max_b| max_b <= 12)
    };
    ok(a, b) || ok(b, a)
}

fn bounded_raw_headroom(m: &Module, v: V) -> u64 {
    m.u32_max_bound(v, 8)
        .map_or(0, |hi| 0x7fff_ffc0u64.saturating_sub(u64::from(hi)))
}

fn decompose_raw_offset(m: &Module, mut offset: V) -> Option<(RawBase, u64)> {
    for _ in 0..8 {
        if let Some((inner, 0)) = add_const_parts(m, offset) {
            offset = inner;
        } else {
            break;
        }
    }
    if let Some((32, k)) = m.int_k(offset) {
        return Some((RawBase::Const, k));
    }
    if super::super::v94_load_opt() {
        // Peel constant offsets down to a statically bounded base
        // (`u32_max_bound <= 0x7fff_ffc0 - 8`, e.g. `UMin(x, CONSTANTS_REACH)`)
        // before testing `even_low_bits(offset) >= 4` so adjacent offsets like
        // `cap + 220` and `cap + 224` keep the same `RawBase::Value(cap)` key.
        let mut cur = offset;
        let mut delta = 0u64;
        for _ in 0..8 {
            let Some((inner, k)) = add_const_parts(m, cur) else {
                break;
            };
            let Some(next_delta) = delta.checked_add(k) else {
                break;
            };
            delta = next_delta;
            cur = inner;
        }
        if add_const_parts(m, cur).is_none() && bounded_raw_headroom(m, cur) >= 8 {
            return Some((RawBase::Value(cur), delta));
        }
        // Unwrap `UMin(UMin(aligned_base + delta, 0x7fff_ffc0) + shift, 0x7fff_ffc0)`
        // and `UMin(aligned_base + delta, 0x7fff_ffc0)` when `aligned_base` has
        // `even_low_bits >= 4` (16B-aligned) and `shift <= 0x7fff_0000`.
        if let Some(clamped_inner) = umin_most_arg(m, offset) {
            if let V::Inst(ai) = clamped_inner
                && let Op::Bin(Bin::Add, a, b) = m.insts[ai as usize].op
            {
                let shifted = if let Some(y) = umin_most_arg(m, a)
                    && m.u32_max_bound(b, 4).is_some_and(|hi| hi <= 0x7fff_0000)
                {
                    Some((y, b))
                } else if let Some(y) = umin_most_arg(m, b)
                    && m.u32_max_bound(a, 4).is_some_and(|hi| hi <= 0x7fff_0000)
                {
                    Some((y, a))
                } else {
                    None
                };
                if let Some((y, shift)) = shifted
                    && let Some((base, base2, delta)) = peel_aligned_sum(m, y)
                {
                    return Some((
                        RawBase::ClampedAligned {
                            base,
                            base2,
                            chunk: delta & !15,
                            shift: Some(shift),
                        },
                        u64::from(delta & 15),
                    ));
                }
            }
            if let Some((base, base2, delta)) = peel_aligned_sum(m, clamped_inner) {
                return Some((
                    RawBase::ClampedAligned {
                        base,
                        base2,
                        chunk: delta & !15,
                        shift: None,
                    },
                    u64::from(delta & 15),
                ));
            }
        }
    }
    if m.even_low_bits(offset, 8) >= 4 {
        return Some((RawBase::Value(offset), 0));
    }
    let mut cur = offset;
    let mut delta = 0u64;
    for _ in 0..8 {
        let Some((inner, k)) = add_const_parts(m, cur) else {
            break;
        };
        delta = delta.checked_add(k)?;
        if m.even_low_bits(inner, 8) >= 4 {
            return Some((RawBase::Value(inner), delta));
        }
        if is_biased_raw_base(m, inner) && add_const_parts(m, inner).is_none() {
            return Some((RawBase::Value(inner), delta));
        }
        cur = inner;
    }
    if is_biased_raw_base(m, offset) {
        return Some((RawBase::Value(offset), 0));
    }
    None
}

fn flush_raw_loads(
    m: &mut Module,
    body: &[u32],
    group_order: &mut Vec<(u32, V, RawBase)>,
    groups: &mut HashMap<(u32, V, RawBase), Vec<RawLoadCand>>,
    moved: &mut HashMap<u32, (u32, u32)>,
    inserts: &mut Vec<(usize, u32)>,
) {
    for key in group_order.drain(..) {
        let Some(mut cands) = groups.remove(&key) else {
            continue;
        };
        if cands.len() < 2 {
            continue;
        }
        let max_end = match key.2 {
            RawBase::Const => 1u64 << 32,
            RawBase::Value(v) => {
                let align_cap = raw_align_bound(m, v).min(16);
                if super::super::v94_load_opt() {
                    align_cap.max(bounded_raw_headroom(m, v))
                } else {
                    align_cap
                }
            }
            RawBase::ClampedAligned { .. } => 16,
        };
        cands.retain(|c| c.delta + c.width <= max_end);
        if cands.len() < 2 {
            continue;
        }
        cands.sort_by_key(|c| (c.delta, c.pos));
        let mut run_start_idx = 0usize;
        while run_start_idx < cands.len() {
            let run_start = cands[run_start_idx].delta;
            let mut run_end = run_start + cands[run_start_idx].width;
            let mut run_end_idx = run_start_idx + 1;
            while run_end_idx < cands.len() {
                let next = &cands[run_end_idx];
                let next_end = next.delta + next.width;
                let merged_end = run_end.max(next_end);
                if next.delta <= run_end + 4 && merged_end - run_start <= 16 && merged_end <= max_end {
                    run_end = merged_end;
                    run_end_idx += 1;
                } else {
                    break;
                }
            }
            let run = &cands[run_start_idx..run_end_idx];
            if run.len() >= 2 {
                let mut target = &run[0];
                for c in &run[1..] {
                    if c.pos < target.pos {
                        target = c;
                    }
                }
                let width_dwords = ((run_end - run_start) / 4) as u8;
                let new_offset = match key.2 {
                    RawBase::Const => m.i32(run_start as u32),
                    RawBase::Value(base_v) if run_start == 0 => base_v,
                    RawBase::Value(base_v) => {
                        let reusable = match run[0].offset {
                            V::Inst(oi) => !body[target.pos..].contains(&oi),
                            _ => true,
                        };
                        if reusable {
                            run[0].offset
                        } else {
                            let k = m.i32(run_start as u32);
                            let ty = m.type_of(base_v);
                            let new_id = m.insts.len() as u32;
                            m.insts.push(super::Inst {
                                ty,
                                op: Op::Bin(Bin::Add, base_v, k),
                            });
                            inserts.push((target.pos, new_id));
                            V::Inst(new_id)
                        }
                    }
                    RawBase::ClampedAligned { .. } => {
                        let reusable = match run[0].offset {
                            V::Inst(oi) => !body[target.pos..].contains(&oi),
                            _ => true,
                        };
                        if reusable {
                            run[0].offset
                        } else {
                            run_start_idx = run_end_idx;
                            continue;
                        }
                    }
                };
                let new_mask = m.i8((1u8 << width_dwords) - 1);
                let Op::Call(_, target_args) = &mut m.insts[target.inst as usize].op else {
                    unreachable!()
                };
                target_args[2] = new_offset;
                target_args[4] = new_mask;
                for c in run {
                    let shift = ((c.delta - run_start) / 4) as u32;
                    if c.inst != target.inst || shift != 0 {
                        moved.insert(c.inst, (target.inst, shift));
                    }
                }
            }
            run_start_idx = run_end_idx;
        }
    }
}

fn raw_align_bound(m: &Module, v: V) -> u64 {
    let align = m.even_low_bits(v, 8);
    if align >= 4 {
        return 1u64 << align.min(31);
    }
    if let V::Inst(i) = v
        && let Op::Bin(Bin::Add, a, b) = m.insts[i as usize].op
    {
        let headroom = |aligned: V, bias: V| {
            let al = m.even_low_bits(aligned, 8);
            if al >= 4
                && let Some(max_b) = m.u32_max_bound(bias, 8)
                && max_b <= 12
            {
                (1u64 << al.min(31)).saturating_sub(u64::from(max_b))
            } else {
                0
            }
        };
        return headroom(a, b).max(headroom(b, a));
    }
    0
}

fn raw_base_bound(m: &Module, base: RawBase) -> u64 {
    match base {
        RawBase::Const => 1u64 << 32,
        RawBase::Value(v) => {
            let align_cap = raw_align_bound(m, v);
            if super::super::v94_load_opt() {
                align_cap.max(bounded_raw_headroom(m, v))
            } else {
                align_cap
            }
        }
        // `narrow_raw_loads` must not add a constant past `0x7fff_ffc0` on a clamped offset.
        RawBase::ClampedAligned { .. } => 0,
    }
}

fn raw_load_components(m: &Module) -> Vec<Option<u32>> {
    let mut components = vec![Some(0u32); m.insts.len()];
    for block in &m.blocks {
        for &i in block.phis.iter().chain(&block.body) {
            match &m.insts[i as usize].op {
                Op::Extract(V::Inst(load), component) if *component < 4 => {
                    if let Some(mask) = &mut components[*load as usize] {
                        *mask |= 1 << component;
                    }
                }
                op => super::for_each_operand(op, |v| {
                    if let V::Inst(i) = v {
                        components[i as usize] = None;
                    }
                }),
            }
        }
    }
    components
}

fn splice_inserts(body: Vec<u32>, mut inserts: Vec<(usize, u32)>) -> Vec<u32> {
    if inserts.is_empty() {
        return body;
    }
    inserts.sort_by_key(|&(pos, id)| (pos, id));
    let mut new_body = Vec::with_capacity(body.len() + inserts.len());
    let mut next_ins = 0;
    for (pos, &inst_id) in body.iter().enumerate() {
        while next_ins < inserts.len() && inserts[next_ins].0 == pos {
            new_body.push(inserts[next_ins].1);
            next_ins += 1;
        }
        new_body.push(inst_id);
    }
    new_body
}

/// Narrow `dx.op.rawBufferLoad.f32` masks to cover only extracted lanes:
/// trailing dead lanes shrink unconditionally for all SRV/UAV raw and structured
/// views; leading dead lanes advance the byte/element offset and remap extracts
/// only when non-wrapping is proven.
fn narrow_raw_loads(m: &mut Module) {
    let components = raw_load_components(m);
    let mut shift_extract = HashMap::<u32, u32>::new();
    for b in 0..m.blocks.len() {
        let mut inserts = Vec::new();
        let body = std::mem::take(&mut m.blocks[b].body);
        for (pos, &i) in body.iter().enumerate() {
            let Op::Call(f, args) = &m.insts[i as usize].op else {
                continue;
            };
            if m.funcs[*f as usize].name != "dx.op.rawBufferLoad.f32" {
                continue;
            }
            let [_, _, offset, element, mask, alignment] = args[..] else {
                continue;
            };
            let Some((8, old_mask)) = m.int_k(mask) else {
                continue;
            };
            if !matches!(old_mask, 1 | 3 | 7 | 15) {
                continue;
            }
            let Some(used) = components[i as usize] else {
                continue;
            };
            if used == 0 || (u64::from(used) & !old_mask) != 0 {
                continue;
            }
            let lo = used.trailing_zeros();
            let hi = 31 - used.leading_zeros();
            if lo > 0 {
                let shift_bytes = lo * 4;
                let new_count = hi - lo + 1;
                let new_mask = (1u8 << new_count) - 1;
                let is_raw = matches!(
                    element,
                    V::Const(c) if matches!(m.consts[c as usize].1, Const::Undef)
                );
                if is_raw {
                    if m.int_k(alignment) == Some((32, 4))
                        && let Some((base, delta)) = decompose_raw_offset(m, offset)
                    {
                        let new_width = u64::from(new_count) * 4;
                        let bound = raw_base_bound(m, base);
                        if delta.saturating_add(u64::from(shift_bytes) + new_width) <= bound {
                            let new_offset = match base {
                                RawBase::Const => m.i32((delta + u64::from(shift_bytes)) as u32),
                                RawBase::Value(_) => {
                                    let ty = m.type_of(offset);
                                    let op = if let Some((inner, k)) = add_const_parts(m, offset)
                                        && let Ok(k32) = u32::try_from(k)
                                        && let Some(sum) = k32.checked_add(shift_bytes)
                                    {
                                        let k_val = m.i32(sum);
                                        Op::Bin(Bin::Add, inner, k_val)
                                    } else {
                                        let k_val = m.i32(shift_bytes);
                                        Op::Bin(Bin::Add, offset, k_val)
                                    };
                                    let new_id = m.insts.len() as u32;
                                    m.insts.push(super::Inst { ty, op });
                                    inserts.push((pos, new_id));
                                    V::Inst(new_id)
                                }
                                RawBase::ClampedAligned { .. } => continue,
                            };
                            let new_mask_v = m.i8(new_mask);
                            let Op::Call(_, args) = &mut m.insts[i as usize].op else {
                                unreachable!()
                            };
                            args[2] = new_offset;
                            args[4] = new_mask_v;
                            shift_extract.insert(i, lo);
                            continue;
                        }
                    }
                } else if let Some((32, e)) = m.int_k(element)
                    && let Ok(e32) = u32::try_from(e)
                    && let Some(new_e) = e32.checked_add(shift_bytes)
                {
                    let new_align = m.int_k(alignment).and_then(|(bits, al)| {
                        (bits == 32 && al > 4 && !u64::from(shift_bytes).is_multiple_of(al)).then_some(4u32)
                    });
                    let new_elem_v = m.i32(new_e);
                    let new_mask_v = m.i8(new_mask);
                    let new_align_v = new_align.map(|a| m.i32(a));
                    let Op::Call(_, args) = &mut m.insts[i as usize].op else {
                        unreachable!()
                    };
                    args[3] = new_elem_v;
                    args[4] = new_mask_v;
                    if let Some(a) = new_align_v {
                        args[5] = a;
                    }
                    shift_extract.insert(i, lo);
                    continue;
                }
            }
            let trailing_mask = (1u8 << (hi + 1)) - 1;
            if u64::from(trailing_mask) < old_mask {
                let new_mask_v = m.i8(trailing_mask);
                let Op::Call(_, args) = &mut m.insts[i as usize].op else {
                    unreachable!()
                };
                args[4] = new_mask_v;
            }
        }
        m.blocks[b].body = splice_inserts(body, inserts);
    }
    if !shift_extract.is_empty() {
        for blk in &m.blocks {
            for &i in &blk.body {
                if let Op::Extract(V::Inst(load), component) = &mut m.insts[i as usize].op
                    && let Some(&shift) = shift_extract.get(load)
                {
                    *component -= shift;
                }
            }
        }
    }
}

/// Join adjacent (or single-dword-gapped, `<= 16 B` total span) constant-offset
/// or aligned/bounded-base raw SRV reads of the same view within one block and
/// between writes/barriers, sorting runs into `mask = 3/7/15` loads. A raw view
/// bounds each dword individually and non-wrapping (`merged_end <= max_end`)
/// ensures any spanned gap dword lies strictly between two live loads.
/// Residency/status and structured reads have different rules.
pub(super) fn raw_loads(m: &mut Module) {
    narrow_raw_loads(m);
    let effects = m.effects();
    let components = raw_load_components(m);
    let mut moved = HashMap::new();
    for b in 0..m.blocks.len() {
        let mut group_order = Vec::new();
        let mut groups = HashMap::<(u32, V, RawBase), Vec<RawLoadCand>>::new();
        let mut inserts = Vec::new();
        let body = std::mem::take(&mut m.blocks[b].body);
        for (pos, &i) in body.iter().enumerate() {
            if m.class(&effects, i) == Effect::Writes {
                flush_raw_loads(m, &body, &mut group_order, &mut groups, &mut moved, &mut inserts);
                continue;
            }
            let Op::Call(f, args) = &m.insts[i as usize].op else {
                continue;
            };
            if m.funcs[*f as usize].name != "dx.op.rawBufferLoad.f32" {
                continue;
            }
            let [_, handle, offset, V::Const(element), mask, alignment] = args[..] else {
                continue;
            };
            let (Some((8, mask)), Some((32, 4))) = (m.int_k(mask), m.int_k(alignment)) else {
                continue;
            };
            if !is_srv(m, handle)
                || !matches!(m.consts[element as usize].1, Const::Undef)
                || !matches!(mask, 1 | 3 | 7 | 15)
                || !components[i as usize]
                    .is_some_and(|used| used != 0 && u64::from(used) & !mask == 0)
            {
                continue;
            }
            let Some((base, delta)) = decompose_raw_offset(m, offset) else {
                continue;
            };
            if !delta.is_multiple_of(4) {
                continue;
            }
            let width = u64::from(mask.count_ones()) * 4;
            let key = (*f, handle, base);
            let list = groups.entry(key).or_insert_with(|| {
                group_order.push(key);
                Vec::new()
            });
            list.push(RawLoadCand { inst: i, pos, delta, width, offset });
        }
        flush_raw_loads(m, &body, &mut group_order, &mut groups, &mut moved, &mut inserts);
        m.blocks[b].body = splice_inserts(body, inserts);
    }
    for blk in &m.blocks {
        for &i in &blk.body {
            if let Op::Extract(V::Inst(load), component) = &mut m.insts[i as usize].op
                && let Some(&(base, shift)) = moved.get(load)
            {
                *load = base;
                *component += shift;
            }
        }
    }
}

/// Delete a broadcast when every active lane already has the same value.
/// A prior broadcast proves this within the same active-lane scope.
/// A read of the same SRV dwords in those lanes also gives the same value.
/// Constants and group-uniform values derived from CBVs can cross blocks.
pub(super) fn first_lanes(m: &mut Module) -> bool {
    if m.blocks.is_empty() {
        return false;
    }
    let effects = m.effects();
    let control = Control::new(m);
    let mut invariant = control.uniform_phis(m);
    let mut wave_uniform = vec![false; m.insts.len()];
    let mut last_scope = vec![None; m.blocks.len()];
    let mut next_scope = 0;
    let mut fresh_scope = || {
        next_scope += 1;
        next_scope
    };
    let mut broadcasts = HashMap::<_, u32>::new();
    let mut replacements = HashMap::new();
    for &b in &control.tree.order {
        let mut scope = match control.tree.preds[b].as_slice() {
            &[p] if control.same_iteration(p, b)
                && match m.blocks[p].term {
                    Some(super::Term::Br(_)) => true,
                    Some(super::Term::CondBr(c, t, f)) => {
                        t == f || uniform(m, c, &mut invariant, 48)
                    }
                    _ => false,
                } =>
            {
                last_scope[p].unwrap_or_else(&mut fresh_scope)
            }
            _ => fresh_scope(),
        };
        for &i in &m.blocks[b].body {
            let k = i as usize;
            if m.class(&effects, i) == Effect::Writes {
                scope = fresh_scope();
            }
            let mut same = |v| {
                matches!(
                    v,
                    V::Inst(j)
                        if wave_uniform[j as usize]
                            && control.same_iteration(control.owner[j as usize], b)
                ) || uniform(m, v, &mut invariant, 48)
            };
            let alike = match &m.insts[k].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => same(*a) && same(*b),
                Op::Cast(_, v) | Op::Extract(v, _) => same(*v),
                Op::Select(c, a, b) => same(*c) && same(*a) && same(*b),
                Op::Call(f, args) => {
                    let name = m.funcs[*f as usize].name.as_str();
                    match (name, args.as_slice()) {
                        (name, [opcode, v])
                            if name.starts_with("dx.op.waveReadLaneFirst.")
                                && m.int_k(*opcode) == Some((32, 118)) =>
                        {
                            if same(*v) {
                                let v = replacements.get(v).copied().unwrap_or(*v);
                                replacements.insert(V::Inst(i), v);
                            } else if let Some(&prior) = broadcasts.get(&(scope, *v))
                                && control.dominates(control.owner[prior as usize], b)
                            {
                                replacements.insert(V::Inst(i), V::Inst(prior));
                            } else {
                                broadcasts.insert((scope, *v), i);
                            }
                            true
                        }
                        (
                            "dx.op.bufferLoad.f32" | "dx.op.rawBufferLoad.f32",
                            [_, handle, address, rest @ ..],
                        ) => {
                            is_srv(m, *handle)
                                && same(*handle)
                                && same(*address)
                                && rest.iter().all(|&v| matches!(v, V::Const(_)) || same(v))
                        }
                        _ if name == "dx.op.binaryWithTwoOuts.i32"
                            || name.starts_with("dx.op.getDimensions.")
                            || matches!(name, "dx.op.createHandleFromHeap" | "dx.op.annotateHandle")
                            || name.starts_with("dx.op.binary.")
                            || name.starts_with("dx.op.unary.")
                            || name.starts_with("dx.op.tertiary.") =>
                        {
                            args.iter().copied().all(same)
                        }
                        _ => false,
                    }
                }
                _ => false,
            };
            wave_uniform[k] = alike;
        }
        last_scope[b] = Some(scope);
    }
    substitute(m, &replacements);
    !replacements.is_empty()
}

fn is_srv(m: &Module, handle: V) -> bool {
    let V::Inst(id) = handle else { return false };
    let Op::Call(f, args) = &m.insts[id as usize].op else {
        return false;
    };
    if m.funcs[*f as usize].name != "dx.op.annotateHandle" {
        return false;
    }
    let [_, _, V::Const(props)] = args[..] else {
        return false;
    };
    let Const::Aggregate(parts) = &m.consts[props as usize].1 else {
        return false;
    };
    parts
        .first()
        .is_some_and(|&kind| matches!(m.int_k(V::Const(kind)), Some((32, 10..=12))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Term};

    fn function(m: &mut Module, name: &str, args: Vec<super::super::Ty>, opaque: bool) -> V {
        let t = m.int(32);
        let signature = m.func_ty(t, args);
        m.ptr(signature);
        m.function(
            name,
            signature,
            if opaque { None } else { Some(Attr::ReadNone) },
            false,
        )
    }

    #[test]
    fn descriptor_pair_moves_only_to_a_point_that_must_use_it() {
        for skip in [false, true] {
            let mut m = Module::default();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let group = function(&mut m, "dx.op.groupId.i32", vec![i32t; 2], false);
            let create = function(
                &mut m,
                "dx.op.createHandleFromHeap",
                vec![i32t, i32t, i1t, i1t],
                false,
            );
            let annotate = function(&mut m, "dx.op.annotateHandle", vec![i32t; 3], false);
            let sink = function(&mut m, "sink", vec![i32t], true);
            let entry = m.new_block();
            let left = m.new_block();
            let right = m.new_block();
            let right_use = m.new_block();
            let end = m.new_block();
            let k = m.i32(0);
            let offset = m.i32(32);
            let yes = m.bool(false);
            let condition = m.undef(i1t);
            let base = m.call(entry, group, vec![k, k]);
            m.terminate(entry, Term::CondBr(condition, left, right));
            for b in [left, right_use] {
                let index = m.bin(b, Bin::Add, base, offset);
                let h = m.call(b, create, vec![k, index, yes, yes]);
                let h = m.call(b, annotate, vec![k, h, k]);
                m.call(b, sink, vec![h]);
                m.terminate(b, Term::Br(end));
            }
            let next = if skip {
                Term::CondBr(condition, right_use, end)
            } else {
                Term::Br(right_use)
            };
            m.terminate(right, next);
            m.terminate(end, Term::Ret);
            assert_eq!(descriptors(&mut m), !skip);
            assert_eq!(m.blocks[entry].body.len(), if skip { 1 } else { 4 });
        }
    }

    #[test]
    fn loop_handle_moves_to_entry_only_if_the_first_iteration_uses_it() {
        for may_skip in [false, true] {
            let mut m = Module::default();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let create = function(
                &mut m,
                "dx.op.createHandleFromHeap",
                vec![i32t, i32t, i1t, i1t],
                false,
            );
            let annotate = function(&mut m, "dx.op.annotateHandle", vec![i32t; 3], false);
            let sink = function(&mut m, "sink", vec![i32t], true);
            let entry = m.new_block();
            let head = m.new_block();
            let body = m.new_block();
            let exit = m.new_block();
            let code = m.i32(0);
            let slot = m.i32(15);
            let flag = m.bool(false);
            let condition = m.undef(i1t);
            m.terminate(entry, Term::Br(head));
            m.terminate(
                head,
                if may_skip {
                    Term::CondBr(condition, body, exit)
                } else {
                    Term::Br(body)
                },
            );
            let handle = m.call(body, create, vec![code, slot, flag, flag]);
            let annotated = m.call(body, annotate, vec![code, handle, code]);
            m.call(body, sink, vec![annotated]);
            m.terminate(body, Term::CondBr(condition, head, exit));
            m.terminate(exit, Term::Ret);
            assert_eq!(descriptors(&mut m), !may_skip);
            assert_eq!(m.blocks[entry].body.len(), if may_skip { 0 } else { 2 });
        }
    }

    #[test]
    fn raw_components_coalesce_up_to_but_not_across_a_write() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let ret = m.named_struct("test.load", vec![f32t; 4]);
        let sig = m.func_ty(ret, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(sig);
        let raw = m.function("dx.op.rawBufferLoad.f32", sig, Some(Attr::ReadOnly), false);
        let fence = function(&mut m, "fence", vec![], true);
        let sink = function(&mut m, "sink", vec![f32t; 3], true);
        let b = m.new_block();
        let k = m.i32(0);
        let u = m.undef(i32t);
        let mask = m.i8(1);
        let align = m.i32(4);
        let second = m.i32(4);
        let third = m.i32(8);
        let property_type = m.named_struct("test.properties", vec![i32t; 2]);
        let kind = m.i32(11);
        let props = m.aggregate(property_type, &[kind, k]);
        let annotate = function(
            &mut m,
            "dx.op.annotateHandle",
            vec![i32t, i32t, property_type],
            false,
        );
        let opcode = m.i32(216);
        let handle = m.call(b, annotate, vec![opcode, k, props]);
        let a = m.call(b, raw, vec![k, handle, k, u, mask, align]);
        let x = m.extract(b, a, 0);
        let c = m.call(b, raw, vec![k, handle, second, u, mask, align]);
        let y = m.extract(b, c, 0);
        m.call(b, fence, vec![]);
        let d = m.call(b, raw, vec![k, handle, third, u, mask, align]);
        let z = m.extract(b, d, 0);
        m.call(b, sink, vec![x, y, z]);
        m.terminate(b, Term::Ret);
        raw_loads(&mut m);
        let V::Inst(y) = y else { panic!() };
        let V::Inst(z) = z else { panic!() };
        assert!(matches!(m.insts[y as usize].op, Op::Extract(base, 1) if base == a));
        assert!(matches!(m.insts[z as usize].op, Op::Extract(base, 0) if base == d));
    }

    #[test]
    fn raw_loads_sort_and_coalesce_aligned_and_biased_dynamic_offsets() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let ret = m.named_struct("test.load", vec![f32t; 4]);
        let sig = m.func_ty(ret, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(sig);
        let raw = m.function("dx.op.rawBufferLoad.f32", sig, Some(Attr::ReadOnly), false);
        let input = function(&mut m, "input", vec![], false);
        let fence = function(&mut m, "fence", vec![], true);
        let sink = function(&mut m, "sink", vec![f32t; 4], true);
        let b = m.new_block();
        let (k0, k4, k8, k12, k28, k216) = (
            m.i32(0), m.i32(4), m.i32(8), m.i32(12), m.i32(28), m.i32(216),
        );
        let u = m.undef(i32t);
        let mask1 = m.i8(1);
        let align = m.i32(4);
        let property_type = m.named_struct("test.properties", vec![i32t; 2]);
        let kind = m.i32(11);
        let props = m.aggregate(property_type, &[kind, k0]);
        let annotate = function(
            &mut m,
            "dx.op.annotateHandle",
            vec![i32t, i32t, property_type],
            false,
        );
        let handle = m.call(b, annotate, vec![k216, k0, props]);

        // 1. Out-of-order 16-byte aligned base loads (delta 8, 0, 12, 4 via Add(4, aligned) defined late).
        let idx = m.call(b, input, vec![]);
        let aligned = m.bin(b, Bin::Shl, idx, k4);
        let off8 = m.bin(b, Bin::Add, aligned, k8);
        let l8 = m.call(b, raw, vec![k0, handle, off8, u, mask1, align]);
        let e8 = m.extract(b, l8, 0);
        let l0 = m.call(b, raw, vec![k0, handle, aligned, u, mask1, align]);
        let e0 = m.extract(b, l0, 0);
        let off12 = m.bin(b, Bin::Add, aligned, k12);
        let l12 = m.call(b, raw, vec![k0, handle, off12, u, mask1, align]);
        let e12 = m.extract(b, l12, 0);
        let off4 = m.bin(b, Bin::Add, k4, aligned);
        let l4 = m.call(b, raw, vec![k0, handle, off4, u, mask1, align]);
        let e4 = m.extract(b, l4, 0);
        m.call(b, sink, vec![e0, e4, e8, e12]);

        // 2. Biased base = Add(aligned32, bias) with dynamic bias <= 12 (headroom = 32 - 12 = 20 >= 16):
        //    delta 4 + delta 0 + delta 8 coalesce, while 16-byte aligned + bias <= 12 (headroom = 4)
        //    must NOT coalesce (+4/+8 may wrap 32-bit).
        let k5 = m.i32(5);
        let aligned32 = m.bin(b, Bin::Shl, idx, k5);
        let raw_bias = m.call(b, input, vec![]);
        let bias = m.bin(b, Bin::And, raw_bias, k12);
        let biased = m.bin(b, Bin::Add, aligned32, bias);
        let b_off8 = m.bin(b, Bin::Add, biased, k8);
        let bl8 = m.call(b, raw, vec![k0, handle, b_off8, u, mask1, align]);
        let be8 = m.extract(b, bl8, 0);
        let bl0 = m.call(b, raw, vec![k0, handle, biased, u, mask1, align]);
        let be0 = m.extract(b, bl0, 0);
        let b_off4 = m.bin(b, Bin::Add, k4, biased);
        let bl4 = m.call(b, raw, vec![k0, handle, b_off4, u, mask1, align]);
        let be4 = m.extract(b, bl4, 0);
        m.call(b, sink, vec![be0, be4, be8, be0]);

        let wrap_biased = m.bin(b, Bin::Add, aligned, bias);
        let wb_off4 = m.bin(b, Bin::Add, wrap_biased, k4);
        let wbl0 = m.call(b, raw, vec![k0, handle, wrap_biased, u, mask1, align]);
        let wbe0 = m.extract(b, wbl0, 0);
        let wbl4 = m.call(b, raw, vec![k0, handle, wb_off4, u, mask1, align]);
        let wbe4 = m.extract(b, wbl4, 0);
        m.call(b, sink, vec![wbe0, wbe4, wbe0, wbe4]);

        // 3. Unaligned base or bias > 12 must NOT coalesce.
        let unaligned_off = m.bin(b, Bin::Add, idx, k4);
        let ul0 = m.call(b, raw, vec![k0, handle, idx, u, mask1, align]);
        let ue0 = m.extract(b, ul0, 0);
        let ul4 = m.call(b, raw, vec![k0, handle, unaligned_off, u, mask1, align]);
        let ue4 = m.extract(b, ul4, 0);
        let wide_bias = m.bin(b, Bin::And, raw_bias, k28);
        let over_biased = m.bin(b, Bin::Add, aligned, wide_bias);
        let ob4 = m.bin(b, Bin::Add, over_biased, k4);
        let ol0 = m.call(b, raw, vec![k0, handle, over_biased, u, mask1, align]);
        let oe0 = m.extract(b, ol0, 0);
        let ol4 = m.call(b, raw, vec![k0, handle, ob4, u, mask1, align]);
        let oe4 = m.extract(b, ol4, 0);
        m.call(b, sink, vec![ue0, ue4, oe0, oe4]);

        // 4. Across a fence/write, late-defined delta 4 after delta 8 materializes Add(aligned, 4) before target.
        m.call(b, fence, vec![]);
        let f_off8 = m.bin(b, Bin::Add, aligned, k8);
        let fl8 = m.call(b, raw, vec![k0, handle, f_off8, u, mask1, align]);
        let fe8 = m.extract(b, fl8, 0);
        let f_off4 = m.bin(b, Bin::Add, aligned, k4);
        let fl4 = m.call(b, raw, vec![k0, handle, f_off4, u, mask1, align]);
        let fe4 = m.extract(b, fl4, 0);
        m.call(b, sink, vec![fe4, fe8, fe4, fe8]);
        m.terminate(b, Term::Ret);

        raw_loads(&mut m);

        let V::Inst(l8_i) = l8 else { panic!() };
        let V::Inst(bl8_i) = bl8 else { panic!() };
        let V::Inst(wbl4_i) = wbl4 else { panic!() };
        let V::Inst(ul4_i) = ul4 else { panic!() };
        let V::Inst(ol4_i) = ol4 else { panic!() };
        let V::Inst(fl8_i) = fl8 else { panic!() };
        assert!(matches!(
            &m.insts[l8_i as usize].op,
            Op::Call(_, args) if args[2] == aligned && m.int_k(args[4]) == Some((8, 15))
        ));
        assert!(matches!(
            &m.insts[bl8_i as usize].op,
            Op::Call(_, args) if args[2] == biased && m.int_k(args[4]) == Some((8, 7))
        ));
        assert!(matches!(
            &m.insts[fl8_i as usize].op,
            Op::Call(_, args) if m.int_k(args[4]) == Some((8, 3)) && args[2] != f_off4
        ));
        for (ext, expect_base, expect_comp) in [
            (e0, l8_i, 0),
            (e4, l8_i, 1),
            (e8, l8_i, 2),
            (e12, l8_i, 3),
            (be0, bl8_i, 0),
            (be4, bl8_i, 1),
            (be8, bl8_i, 2),
            (wbe4, wbl4_i, 0),
            (ue4, ul4_i, 0),
            (oe4, ol4_i, 0),
            (fe4, fl8_i, 0),
            (fe8, fl8_i, 1),
        ] {
            let V::Inst(ei) = ext else { panic!() };
            assert!(
                matches!(m.insts[ei as usize].op, Op::Extract(V::Inst(base), comp) if base == expect_base && comp == expect_comp),
                "unexpected extract for {ext:?}: {:?}",
                m.insts[ei as usize].op
            );
        }
        m.write();
    }

    #[test]
    fn a_broadcast_proves_uniformity_only_inside_its_lane_scope() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let input = function(&mut m, "input", vec![], false);
        let wave = function(&mut m, "dx.op.waveReadLaneFirst.i32", vec![i32t; 2], true);
        let sink = function(&mut m, "sink", vec![i32t; 2], true);
        let entry = m.new_block();
        let next = m.new_block();
        let k = m.i32(118);
        let input = m.call(entry, input, vec![]);
        let a = m.call(entry, wave, vec![k, input]);
        let nested = m.call(entry, wave, vec![k, a]);
        m.terminate(entry, Term::Br(next));
        let later = m.call(next, wave, vec![k, input]);
        let result = m.call(next, sink, vec![nested, later]);
        m.terminate(next, Term::Ret);
        assert!(first_lanes(&mut m));
        let V::Inst(result) = result else { panic!() };
        assert!(matches!(&m.insts[result as usize].op, Op::Call(_, args) if args == &[a, a]));
    }

    #[test]
    fn induction_is_uniform_until_a_varying_backedge() {
        for varying in [false, true] {
            let mut m = Module::default();
            let i32t = m.int(32);
            let wave = function(&mut m, "dx.op.waveReadLaneFirst.i32", vec![i32t; 2], true);
            let sink = function(&mut m, "sink", vec![i32t], true);
            let entry = m.new_block();
            let header = m.new_block();
            let exit = m.new_block();
            let zero = m.i32(0);
            let one = m.i32(1);
            let opcode = m.i32(118);
            let counter = m.phi(header, i32t);
            let broadcast = m.call(header, wave, vec![opcode, counter]);
            let observed = m.call(header, sink, vec![broadcast]);
            let next = m.bin(header, Bin::Add, counter, one);
            let i1t = m.int(1);
            let cond = if varying {
                m.undef(i1t)
            } else {
                m.cmp(header, 32, next, one)
            };
            m.set_phi(counter, vec![(zero, entry), (next, header)]);
            m.terminate(entry, Term::Br(header));
            m.terminate(header, Term::CondBr(cond, header, exit));
            m.terminate(exit, Term::Ret);
            assert_eq!(first_lanes(&mut m), !varying);
            let V::Inst(observed) = observed else { unreachable!() };
            assert!(matches!(
                &m.insts[observed as usize].op,
                Op::Call(_, args) if args == &[if varying { broadcast } else { counter }]
            ));
        }
    }

    #[test]
    fn a_broadcast_result_stays_uniform_in_a_subset_of_the_defining_lanes() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let input = function(&mut m, "input", vec![], false);
        let wave = function(&mut m, "dx.op.waveReadLaneFirst.i32", vec![i32t; 2], true);
        let sink = function(&mut m, "sink", vec![i32t; 2], true);
        let entry = m.new_block();
        let then = m.new_block();
        let exit = m.new_block();
        let code = m.i32(118);
        let v = m.call(entry, input, vec![]);
        let all = m.call(entry, wave, vec![code, v]);
        let condition = m.undef(i1t);
        m.terminate(entry, Term::CondBr(condition, then, exit));
        let subset = m.call(then, wave, vec![code, v]);
        let redundant = m.call(then, wave, vec![code, all]);
        let used = m.call(then, sink, vec![subset, redundant]);
        m.terminate(then, Term::Br(exit));
        m.terminate(exit, Term::Ret);
        assert!(first_lanes(&mut m));
        let V::Inst(used) = used else { unreachable!() };
        assert!(matches!(&m.insts[used as usize].op, Op::Call(_, args) if args == &[subset, all]));
    }

    #[test]
    fn raw_and_structured_loads_narrow_dead_lanes_and_refuse_wraps() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let ret = m.named_struct("test.load", vec![f32t, f32t, f32t, f32t, i32t]);
        let sig = m.func_ty(ret, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(sig);
        let raw = m.function("dx.op.rawBufferLoad.f32", sig, Some(Attr::ReadOnly), false);
        let input = function(&mut m, "input", vec![], false);
        let sink_f = function(&mut m, "sink_f", vec![f32t, f32t], true);
        let sink_i = function(&mut m, "sink_i", vec![f32t, i32t], true);
        let prop_ty = m.named_struct("test.properties", vec![i32t; 2]);
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, prop_ty]);
        m.ptr(ann_ty);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);

        let b = m.new_block();
        let (k0, k4, k8, k12, k16, k24, k216) = (
            m.i32(0), m.i32(4), m.i32(8), m.i32(12), m.i32(16), m.i32(24), m.i32(216),
        );
        let k_wrap = m.i32(u32::MAX - 7); // 0xFFFF_FFF8
        let (mask15, align, u) = (m.i8(15), m.i32(4), m.undef(i32t));

        let k_srv = m.i32(11);
        let k_uav = m.i32(11 | 0x1000);
        let k_struct = m.i32(12 | 0x1000);
        let p_srv = m.aggregate(prop_ty, &[k_srv, k0]);
        let p_uav = m.aggregate(prop_ty, &[k_uav, k0]);
        let p_struct = m.aggregate(prop_ty, &[k_struct, k16]);
        let h_srv = m.call(b, annotate, vec![k216, k0, p_srv]);
        let h_uav = m.call(b, annotate, vec![k216, k0, p_uav]);
        let h_struct = m.call(b, annotate, vec![k216, k0, p_struct]);

        let idx = m.call(b, input, vec![]);
        let aligned = m.bin(b, Bin::Shl, idx, k4);
        let raw_bias = m.call(b, input, vec![]);
        let bias12 = m.bin(b, Bin::And, raw_bias, k12);
        let biased = m.bin(b, Bin::Add, aligned, bias12);

        // 1. Trailing dead lanes (15 -> 3) unconditionally on raw UAV with unaligned offset.
        let l_trail = m.call(b, raw, vec![k0, h_uav, idx, u, mask15, align]);
        let t0 = m.extract(b, l_trail, 0);
        let t1 = m.extract(b, l_trail, 1);
        m.call(b, sink_f, vec![t0, t1]);

        // 2. Leading dead lanes (used = 0b1100 -> mask 3) on constant non-wrapping raw SRV.
        let l_const = m.call(b, raw, vec![k0, h_srv, k16, u, mask15, align]);
        let c2 = m.extract(b, l_const, 2);
        let c3 = m.extract(b, l_const, 3);
        m.call(b, sink_f, vec![c2, c3]);

        // 3. Leading dead lanes (used = 0b1100 -> mask 3) on 16-byte aligned dynamic raw UAV.
        let l_dyn = m.call(b, raw, vec![k0, h_uav, aligned, u, mask15, align]);
        let d2 = m.extract(b, l_dyn, 2);
        let d3 = m.extract(b, l_dyn, 3);
        m.call(b, sink_f, vec![d2, d3]);

        // 4. Leading dead lanes (used = 0b1100 -> mask 3) on structured view (elemOffset 16 -> 24).
        let l_st = m.call(b, raw, vec![k0, h_struct, idx, k16, mask15, align]);
        let s2 = m.extract(b, l_st, 2);
        let s3 = m.extract(b, l_st, 3);
        m.call(b, sink_f, vec![s2, s3]);

        // 5. Safety refusal on wrapping constant raw offset (0xFFFF_FFF8 + 8 wraps u32).
        let l_wrap = m.call(b, raw, vec![k0, h_srv, k_wrap, u, mask15, align]);
        let w2 = m.extract(b, l_wrap, 2);
        let w3 = m.extract(b, l_wrap, 3);
        m.call(b, sink_f, vec![w2, w3]);

        // 6. Wrapping leading refused, but trailing dead lane still narrows (15 -> 7).
        let l_wrap_trail = m.call(b, raw, vec![k0, h_srv, k_wrap, u, mask15, align]);
        let wt2 = m.extract(b, l_wrap_trail, 2);
        m.call(b, sink_f, vec![wt2, wt2]);

        // 7. Unaligned dynamic offset refuses leading advance (stays mask 15).
        let l_unaligned = m.call(b, raw, vec![k0, h_srv, idx, u, mask15, align]);
        let u2 = m.extract(b, l_unaligned, 2);
        let u3 = m.extract(b, l_unaligned, 3);
        m.call(b, sink_f, vec![u2, u3]);

        // 8. Biased base (aligned + bias <= 12) refuses leading advance (+4 may wrap) -> trailing (15 -> 3).
        let l_biased = m.call(b, raw, vec![k0, h_srv, biased, u, mask15, align]);
        let b1 = m.extract(b, l_biased, 1);
        m.call(b, sink_f, vec![b1, b1]);

        // 9. Status lane 4 present -> untouched (mask stays 15).
        let l_status = m.call(b, raw, vec![k0, h_srv, k8, u, mask15, align]);
        let st0 = m.extract(b, l_status, 0);
        let st4 = m.extract(b, l_status, 4);
        m.call(b, sink_i, vec![st0, st4]);

        m.terminate(b, Term::Ret);
        raw_loads(&mut m);

        fn args_of(m: &Module, v: V) -> &[V] {
            let V::Inst(id) = v else { panic!() };
            let Op::Call(_, args) = &m.insts[id as usize].op else { panic!() };
            args.as_slice()
        }
        fn ext_comp(m: &Module, v: V) -> (V, u32) {
            let V::Inst(id) = v else { panic!() };
            let Op::Extract(base, comp) = m.insts[id as usize].op else { panic!() };
            (base, comp)
        }

        assert_eq!(m.int_k(args_of(&m, l_trail)[4]), Some((8, 3)));
        assert_eq!(args_of(&m, l_const)[2], k24);
        assert_eq!(m.int_k(args_of(&m, l_const)[4]), Some((8, 3)));
        assert_eq!(ext_comp(&m, c2), (l_const, 0));
        assert_eq!(ext_comp(&m, c3), (l_const, 1));

        let V::Inst(dyn_off_id) = args_of(&m, l_dyn)[2] else { panic!() };
        assert!(matches!(m.insts[dyn_off_id as usize].op, Op::Bin(Bin::Add, base, k) if base == aligned && k == k8));
        assert_eq!(m.int_k(args_of(&m, l_dyn)[4]), Some((8, 3)));
        assert_eq!(ext_comp(&m, d2), (l_dyn, 0));
        assert_eq!(ext_comp(&m, d3), (l_dyn, 1));

        assert_eq!(args_of(&m, l_st)[3], k24);
        assert_eq!(m.int_k(args_of(&m, l_st)[4]), Some((8, 3)));
        assert_eq!(ext_comp(&m, s2), (l_st, 0));
        assert_eq!(ext_comp(&m, s3), (l_st, 1));

        assert_eq!(args_of(&m, l_wrap)[2], k_wrap);
        assert_eq!(m.int_k(args_of(&m, l_wrap)[4]), Some((8, 15)));
        assert_eq!(ext_comp(&m, w2), (l_wrap, 2));
        assert_eq!(ext_comp(&m, w3), (l_wrap, 3));

        assert_eq!(args_of(&m, l_wrap_trail)[2], k_wrap);
        assert_eq!(m.int_k(args_of(&m, l_wrap_trail)[4]), Some((8, 7)));
        assert_eq!(ext_comp(&m, wt2), (l_wrap_trail, 2));

        assert_eq!(args_of(&m, l_unaligned)[2], idx);
        assert_eq!(m.int_k(args_of(&m, l_unaligned)[4]), Some((8, 15)));
        assert_eq!(ext_comp(&m, u2), (l_unaligned, 2));

        assert_eq!(args_of(&m, l_biased)[2], biased);
        assert_eq!(m.int_k(args_of(&m, l_biased)[4]), Some((8, 3)));
        assert_eq!(ext_comp(&m, b1), (l_biased, 1));

        assert_eq!(m.int_k(args_of(&m, l_status)[4]), Some((8, 15)));
        m.write();
    }

    #[test]
    fn v94_load_opt_bounded_base_coalesce_zero_overread() {
        let run = |v94: bool| -> (Vec<u64>, Vec<u64>, Vec<u64>, Vec<u64>) {
            crate::emit::with_v94_load_opt(v94, || {
                let mut m = Module::default();
                let void = m.void();
                let i8t = m.int(8);
                let i32t = m.int(32);
                let f32t = m.float();
                let i1t = m.int(1);
                let i8p = m.ptr(i8t);
                let handle = m.named_struct("dx.types.Handle", vec![i8p]);
                let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
                let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);

                let ann_ty = m.func_ty(handle, vec![i32t, handle, props_ty]);
                m.ptr(ann_ty);
                let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
                let raw_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
                m.ptr(raw_ty);
                let raw = m.function("dx.op.rawBufferLoad.f32", raw_ty, Some(Attr::ReadOnly), false);
                let st_ty = m.func_ty(void, vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
                m.ptr(st_ty);
                let raw_st = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
                let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
                m.ptr(bin_ty);
                let bin_i32 = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
                let in_ty = m.func_ty(i32t, vec![i32t]);
                m.ptr(in_ty);
                let load_in = m.function("dx.op.loadInput.i32", in_ty, Some(Attr::ReadNone), false);
                let sink_ty = m.func_ty(void, vec![f32t]);
                m.ptr(sink_ty);
                let sink = m.function("dx.op.storeOutput.f32", sink_ty, Some(Attr::NoUnwind), false);
                let main_ty = m.func_ty(void, vec![]);
                m.ptr(main_ty);
                m.function("main", main_ty, None, true);

                let b = m.new_block();
                let (k0, k1, k4, k11, k40, k139, k140, k216) = (
                    m.i32(0), m.i32(1), m.i32(4), m.i32(11), m.i32(40), m.i32(139), m.i32(140), m.i32(216),
                );
                let k_reach = m.i32(0x7fff_0000);
                let mask1 = m.i8(1);
                let u = m.undef(i32t);
                let srv_props = m.aggregate(props_ty, &[k11, k0]);
                let raw_h = m.undef(handle);
                let h = m.call(b, ann, vec![k216, raw_h, srv_props]);
                let _ = i1t;

                let dyn_x = m.call(b, load_in, vec![k0]);
                let cap = m.call(b, bin_i32, vec![k40, dyn_x, k_reach]);
                let dyn_unbounded = m.call(b, load_in, vec![k1]);

                let mut acc = m.f32(0);
                let mut load_at = |m: &mut Module, base: V, off: u32| -> (V, V) {
                    let ko = m.i32(off);
                    let a = m.bin(b, Bin::Add, base, ko);
                    let r = m.call(b, raw, vec![k139, h, a, u, mask1, k4]);
                    let e = m.extract(b, r, 0);
                    acc = m.bin(b, Bin::Add, acc, e);
                    (r, e)
                };

                // Case A (positive): cap + 220, 224, 228 (crosses 16B boundary at 224) -> 1 vec3 (mask=7).
                let (a0, _) = load_at(&mut m, cap, 220);
                let (a1, _) = load_at(&mut m, cap, 224);
                let (a2, _) = load_at(&mut m, cap, 228);

                // Case B1 (v9.7 1-dword gap coalescing, out-of-order): cap + 308 then cap + 300
                // (1-dword gap at 304) -> 1 vec3 (mask=7) with extracts remapped to lanes 2 and 0.
                let (b1, b1_e) = load_at(&mut m, cap, 308);
                let (b0, b0_e) = load_at(&mut m, cap, 300);
                // Case B2 (negative 2-dword gap): cap + 340 and cap + 352 (2-dword gap) -> NEVER merge.
                let (b2, _) = load_at(&mut m, cap, 340);
                let (b3, _) = load_at(&mut m, cap, 352);

                // Case C (negative headroom overflow): cap + 0xffc0 and cap + 0xffc4 (> 0xffc0) -> NEVER merge.
                let (c0, _) = load_at(&mut m, cap, 0xffc0);
                let (c1, _) = load_at(&mut m, cap, 0xffc4);

                // Case D (negative unbounded base + intervening store):
                let (d0, _) = load_at(&mut m, dyn_unbounded, 12);
                let (d1, _) = load_at(&mut m, dyn_unbounded, 16);
                let (e0, _) = load_at(&mut m, cap, 400);
                m.call(b, raw_st, vec![k140, h, k0, u, k0, k0, k0, k0, mask1, k4]);
                let (e1, _) = load_at(&mut m, cap, 404);
                m.call(b, sink, vec![acc]);

                m.terminate(b, Term::Ret);
                raw_loads(&mut m);

                if v94 {
                    let V::Inst(b1_id) = b1 else { panic!() };
                    let ext_of = |v: V| -> (u32, u32) {
                        let V::Inst(id) = v else { panic!() };
                        let Op::Extract(V::Inst(src), comp) = m.insts[id as usize].op else { panic!() };
                        (src, comp)
                    };
                    assert_eq!(ext_of(b0_e), (b1_id, 0), "delta=300 must extract lane 0 of merged load");
                    assert_eq!(ext_of(b1_e), (b1_id, 2), "delta=308 must extract lane 2 of merged load");
                }

                let mask_of = |v: V| -> u64 {
                    let V::Inst(id) = v else { panic!() };
                    let Op::Call(_, args) = &m.insts[id as usize].op else { panic!() };
                    m.int_k(args[4]).unwrap().1
                };
                let _ = (a1, a2, b0);
                (
                    vec![mask_of(a0)],
                    vec![mask_of(b1), mask_of(b2), mask_of(b3)],
                    vec![mask_of(c0), mask_of(c1)],
                    vec![mask_of(d0), mask_of(d1), mask_of(e0), mask_of(e1)],
                )
            })
        };

        let (a_on, b_on, c_on, d_on) = run(true);
        let (a_off, _, _, _) = run(false);
        assert_eq!(a_on, vec![7], "bounded cap + [220,224,228] must coalesce into mask=7");
        assert_eq!(a_off, vec![1], "LARP_V94_LOAD_OPT=0 must keep mask=1");
        assert_eq!(b_on, vec![7, 1, 1], "1-dword gap [300,308] merges to mask=7 while 2-dword gap [340,352] stays [1,1]");
        assert_eq!(c_on, vec![1, 1], "offsets past 0xffc0 headroom MUST NOT merge");
        assert_eq!(d_on, vec![1, 1, 1, 1], "unbounded base and cross-store loads MUST NOT merge");
    }

    #[test]
    fn v98_clamped_aligned_raw_load_coalesce() {
        crate::emit::with_v94_load_opt(true, || {
            let mut m = Module::default();
            let (void, i8t, i32t, f32t) = (m.void(), m.int(8), m.int(32), m.float());
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);

            let ann_ty = m.func_ty(handle, vec![i32t, handle, props_ty]);
            m.ptr(ann_ty);
            let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let raw_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            m.ptr(raw_ty);
            let raw = m.function("dx.op.rawBufferLoad.f32", raw_ty, Some(Attr::ReadOnly), false);
            let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(bin_ty);
            let bin_i32 = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
            let in_ty = m.func_ty(i32t, vec![i32t]);
            m.ptr(in_ty);
            let load_in = m.function("dx.op.loadInput.i32", in_ty, Some(Attr::ReadNone), false);
            let sink_ty = m.func_ty(void, vec![f32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.f32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b = m.new_block();
            let (k0, k1, k4, k11, k40, k80, k100, k139, k216) = (
                m.i32(0), m.i32(1), m.i32(4), m.i32(11), m.i32(40), m.i32(80), m.i32(100), m.i32(139), m.i32(216),
            );
            let k_most = m.i32(0x7fff_ffc0);
            let k_reach = m.i32(0x7fff_0000);
            let mask1 = m.i8(1);
            let u = m.undef(i32t);
            let srv_props = m.aggregate(props_ty, &[k11, k0]);
            let raw_h = m.undef(handle);
            let h = m.call(b, ann, vec![k216, raw_h, srv_props]);

            let idx = m.call(b, load_in, vec![k0]);
            let raw_shift = m.call(b, load_in, vec![k1]);
            let shift = m.call(b, bin_i32, vec![k40, raw_shift, k_reach]);
            let aligned80 = m.bin(b, Bin::Mul, idx, k80); // 16B-aligned (`even_low_bits == 4`)
            let unaligned100 = m.bin(b, Bin::Mul, idx, k100); // only 4B-aligned (`even_low_bits == 2`)

            let mut acc = m.f32(0);
            let mut clamped_load = |m: &mut Module, base: V, off: u32, with_shift: bool| -> V {
                let ko = m.i32(off);
                let a = m.bin(b, Bin::Add, base, ko);
                let c1 = m.call(b, bin_i32, vec![k40, a, k_most]);
                let final_off = if with_shift {
                    let s = m.bin(b, Bin::Add, c1, shift);
                    m.call(b, bin_i32, vec![k40, s, k_most])
                } else {
                    c1
                };
                let r = m.call(b, raw, vec![k139, h, final_off, u, mask1, k4]);
                let e = m.extract(b, r, 0);
                acc = m.bin(b, Bin::Add, acc, e);
                r
            };

            // Positive 1 (shifted, same 16B chunk [16,32)): aligned80 + 16, 20 -> mask=3.
            let p1a = clamped_load(&mut m, aligned80, 16, true);
            let _p1b = clamped_load(&mut m, aligned80, 20, true);
            // Positive 2 (unshifted, 1-dword gap inside [32,48)): aligned80 + 32, 40 -> mask=7.
            let p2a = clamped_load(&mut m, aligned80, 32, false);
            let _p2b = clamped_load(&mut m, aligned80, 40, false);
            // Negative 1 (crosses 16B chunk boundary 12 -> 16): MUST NOT merge.
            let n1a = clamped_load(&mut m, aligned80, 12, true);
            let n1b = clamped_load(&mut m, aligned80, 64, true);
            // Negative 2 (only 4B-aligned mul * 100): MUST NOT merge (could wrap across 2^32).
            let n2a = clamped_load(&mut m, unaligned100, 24, true);
            let n2b = clamped_load(&mut m, unaligned100, 28, true);

            m.call(b, sink, vec![acc]);
            m.terminate(b, Term::Ret);
            raw_loads(&mut m);

            let mask_of = |v: V| -> u64 {
                let V::Inst(id) = v else { panic!() };
                let Op::Call(_, args) = &m.insts[id as usize].op else { panic!() };
                m.int_k(args[4]).unwrap().1
            };
            assert_eq!(mask_of(p1a), 3, "shifted 16B-aligned [16,20] must coalesce to mask=3");
            assert_eq!(mask_of(p2a), 7, "unshifted 16B-aligned [32,40] must coalesce to mask=7");
            assert_eq!((mask_of(n1a), mask_of(n1b)), (1, 1), "different 16B chunks must not merge");
            assert_eq!((mask_of(n2a), mask_of(n2b)), (1, 1), "4B-aligned mul*100 must not merge");
        });
    }

    #[test]
    fn v99_root_table_loads_hoist_cascades_to_shifts_and_descriptors() {
        use super::super::pred;

        let mut m = Module::default();
        let (void, i1t, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
        let i8p = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let res_bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);

        let bind_ty = m.func_ty(handle, vec![i32t, res_bind_ty, i32t, i1t]);
        m.ptr(bind_ty);
        let from_binding =
            m.function("dx.op.createHandleFromBinding", bind_ty, Some(Attr::ReadNone), false);
        let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        m.ptr(heap_ty);
        let from_heap =
            m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle, vec![i32t, handle, props_ty]);
        m.ptr(ann_ty);
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let raw_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        m.ptr(raw_ty);
        let raw = m.function("dx.op.rawBufferLoad.f32", raw_ty, Some(Attr::ReadOnly), false);
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(bin_ty);
        let bin_i32 = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let discard_ty = m.func_ty(void, vec![i32t, i1t]);
        m.ptr(discard_ty);
        let discard = m.function("dx.op.discard", discard_ty, Some(Attr::NoUnwind), false);
        let cb_ty = m.func_ty(res_ret, vec![i32t, handle, i32t]);
        m.ptr(cb_ty);
        let cb_load = m.function("dx.op.cbufferLoadLegacy.f32", cb_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.func_ty(void, vec![f32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.storeOutput.f32", sink_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let b_entry = m.new_block();
        let b_left = m.new_block();
        let b_right = m.new_block();
        let b_join = m.new_block();
        let b_loop_hdr = m.new_block();
        let b_after_loop = m.new_block();
        let b_disc_l = m.new_block();
        let b_disc_r = m.new_block();
        let b_exit = m.new_block();

        let (k0, k1, k2, k4, k5, k11, k32, k40, k59, k82, k139, k216, k217, k218) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(4),
            m.i32(5),
            m.i32(11),
            m.i32(32),
            m.i32(40),
            m.i32(59),
            m.i32(82),
            m.i32(139),
            m.i32(216),
            m.i32(217),
            m.i32(218),
        );
        let k_fallback = m.i32(999_001);
        let k_cap = m.i32(999_999);
        let k_space_host = m.i32(u32::from(ROOT_CBV_SPACE));
        let k_tables = m.i32(u32::from(SLOT_TABLES));
        let k_shifts = m.i32(u32::from(SLOT_SHIFTS));
        let k_class_srv = m.i8(0);
        let k_false = m.bool(false);
        let mask1 = m.i8(1);
        let u = m.undef(i32t);
        let srv_props = m.aggregate(props_ty, &[k11, k0]);

        let make_srv = |m: &mut Module, slot_k: V, space_k: V| {
            let bind = m.aggregate(res_bind_ty, &[slot_k, slot_k, space_k, k_class_srv]);
            let h = m.call(b_entry, from_binding, vec![k217, bind, slot_k, k_false]);
            m.call(b_entry, ann, vec![k216, h, srv_props])
        };
        let h_tables = make_srv(&mut m, k_tables, k_space_host);
        let h_shifts = make_srv(&mut m, k_shifts, k_space_host);
        let h_user = make_srv(&mut m, k0, k0); // non-host SRV: must NEVER be hoisted

        // Uniform root value from CBV c0.
        let cb_raw = m.call(b_entry, cb_load, vec![k59, h_user, k0]);
        let cb_f0 = m.extract(b_entry, cb_raw, 0);
        let cb_f1 = m.extract(b_entry, cb_raw, 1);
        let base_u = m.cast(b_entry, Cast::Bitcast, cb_f0, i32t);
        let cond_u = m.cast(b_entry, Cast::Bitcast, cb_f1, i32t);
        let cond = m.cmp(b_entry, pred::NE, cond_u, k0);
        m.terminate(b_entry, Term::CondBr(cond, b_left, b_right));

        // Diamond arms: identical t252 -> clamp -> t253 + heap descriptor chain, PLUS a user SRV load.
        let emit_chain = |m: &mut Module, blk: usize| -> V {
            let a = m.bin(blk, Bin::Add, base_u, k32);
            let s = m.bin(blk, Bin::LShr, a, k5);
            let off = m.bin(blk, Bin::Shl, s, k2);
            let t = m.call(blk, raw, vec![k139, h_tables, off, u, mask1, k4]);
            let tf = m.extract(blk, t, 0);
            let ti = m.cast(blk, Cast::Bitcast, tf, i32t);
            let neg = m.cmp(blk, pred::SLT, ti, k0);
            let safe = m.select(blk, neg, k_fallback, ti);
            let idx = m.call(blk, bin_i32, vec![k40, safe, k_cap]);
            let sh_off = m.bin(blk, Bin::Shl, idx, k2);
            let sh = m.call(blk, raw, vec![k139, h_shifts, sh_off, u, mask1, k4]);
            let sh_f = m.extract(blk, sh, 0);
            let sh_i = m.cast(blk, Cast::Bitcast, sh_f, i32t);
            let hh = m.call(blk, from_heap, vec![k218, idx, k_false, k_false]);
            let ah = m.call(blk, ann, vec![k216, hh, srv_props]);
            let payload = m.call(blk, raw, vec![k139, ah, sh_i, u, mask1, k4]);
            let pf = m.extract(blk, payload, 0);
            // User SRV load (must stay in its branch, never hoisted by root_table_loads).
            let ul = m.call(blk, raw, vec![k139, h_user, off, u, mask1, k4]);
            let uf = m.extract(blk, ul, 0);
            m.bin(blk, Bin::Add, pf, uf)
        };
        let vl = emit_chain(&mut m, b_left);
        m.terminate(b_left, Term::Br(b_join));
        let vr = emit_chain(&mut m, b_right);
        m.terminate(b_right, Term::Br(b_join));

        let v_diamond = m.phi(b_join, f32t);
        m.set_phi(v_diamond, vec![(vl, b_left), (vr, b_right)]);
        // b_join is the strict preheader (`Br(b_loop_hdr)`) for the loop below.
        m.terminate(b_join, Term::Br(b_loop_hdr));

        // Loop with unconditional loop-invariant t252 load in header.
        let iv = m.phi(b_loop_hdr, i32t);
        let loop_off = m.bin(b_loop_hdr, Bin::Shl, base_u, k2);
        let loop_t = m.call(b_loop_hdr, raw, vec![k139, h_tables, loop_off, u, mask1, k4]);
        let loop_f = m.extract(b_loop_hdr, loop_t, 0);
        let iv_next = m.bin(b_loop_hdr, Bin::Add, iv, k1);
        m.set_phi(iv, vec![(k0, b_join), (iv_next, b_loop_hdr)]);
        let keep_loop = m.cmp(b_loop_hdr, pred::IULT, iv_next, k4);
        m.terminate(b_loop_hdr, Term::CondBr(keep_loop, b_loop_hdr, b_after_loop));

        // Second diamond where b_disc_l executes dx.op.discard BEFORE the t252 load -> MUST NOT hoist.
        m.terminate(b_after_loop, Term::CondBr(cond, b_disc_l, b_disc_r));
        let disc_off = m.bin(b_after_loop, Bin::Add, base_u, k4);
        m.call(b_disc_l, discard, vec![k82, cond]);
        let dl = m.call(b_disc_l, raw, vec![k139, h_tables, disc_off, u, mask1, k4]);
        let dl_f = m.extract(b_disc_l, dl, 0);
        m.terminate(b_disc_l, Term::Br(b_exit));
        let dr = m.call(b_disc_r, raw, vec![k139, h_tables, disc_off, u, mask1, k4]);
        let dr_f = m.extract(b_disc_r, dr, 0);
        m.terminate(b_disc_r, Term::Br(b_exit));

        let v_disc = m.phi(b_exit, f32t);
        m.set_phi(v_disc, vec![(dl_f, b_disc_l), (dr_f, b_disc_r)]);
        let s1 = m.bin(b_exit, Bin::Add, v_diamond, loop_f);
        let s2 = m.bin(b_exit, Bin::Add, s1, v_disc);
        m.call(b_exit, sink, vec![s2]);
        m.terminate(b_exit, Term::Ret);

        // Run the exact 2-round root_table_loads + descriptors sequence + DCE.
        assert!(root_table_loads(&mut m), "round 1 must hoist t252 + loop load");
        assert!(root_table_loads(&mut m), "round 2 must cascade hoist t253 load");
        assert!(descriptors(&mut m), "descriptors must cascade hoist heap handle");
        m.optimise(super::super::opt::DEAD);

        let count_calls = |blk: usize, fn_name: &str, handle_opt: Option<V>| -> usize {
            m.blocks[blk]
                .body
                .iter()
                .filter(|&&i| {
                    matches!(
                        &m.insts[i as usize].op,
                        Op::Call(f, args)
                            if m.funcs[*f as usize].name == fn_name
                                && handle_opt.is_none_or(|h| args.get(1) == Some(&h))
                    )
                })
                .count()
        };

        // 1) Diamond t252, t253, and createHandleFromHeap all hoisted to b_entry.
        assert_eq!(count_calls(b_entry, "dx.op.rawBufferLoad.f32", Some(h_tables)), 1);
        assert_eq!(count_calls(b_entry, "dx.op.rawBufferLoad.f32", Some(h_shifts)), 1);
        assert_eq!(count_calls(b_entry, "dx.op.createHandleFromHeap", None), 1);
        assert_eq!(count_calls(b_left, "dx.op.rawBufferLoad.f32", Some(h_tables)), 0);
        assert_eq!(count_calls(b_right, "dx.op.rawBufferLoad.f32", Some(h_tables)), 0);
        assert_eq!(count_calls(b_left, "dx.op.rawBufferLoad.f32", Some(h_shifts)), 0);
        assert_eq!(count_calls(b_right, "dx.op.rawBufferLoad.f32", Some(h_shifts)), 0);
        assert_eq!(count_calls(b_left, "dx.op.createHandleFromHeap", None), 0);
        assert_eq!(count_calls(b_right, "dx.op.createHandleFromHeap", None), 0);
        // 2) Non-host user SRV must stay in b_left/b_right (never hoisted).
        assert_eq!(count_calls(b_entry, "dx.op.rawBufferLoad.f32", Some(h_user)), 0);
        assert_eq!(count_calls(b_left, "dx.op.rawBufferLoad.f32", Some(h_user)), 1);
        assert_eq!(count_calls(b_right, "dx.op.rawBufferLoad.f32", Some(h_user)), 1);
        // 3) Loop-invariant t252 load hoisted from b_loop_hdr into preheader b_join.
        assert_eq!(count_calls(b_join, "dx.op.rawBufferLoad.f32", Some(h_tables)), 1);
        assert_eq!(count_calls(b_loop_hdr, "dx.op.rawBufferLoad.f32", Some(h_tables)), 0);
        // 4) Discard-guarded diamond MUST NOT hoist into b_after_loop.
        assert_eq!(count_calls(b_after_loop, "dx.op.rawBufferLoad.f32", Some(h_tables)), 0);
        assert_eq!(count_calls(b_disc_l, "dx.op.rawBufferLoad.f32", Some(h_tables)), 1);
        assert_eq!(count_calls(b_disc_r, "dx.op.rawBufferLoad.f32", Some(h_tables)), 1);
    }

    #[test]
    fn v99_and_low_zero_mask_and_clamped_aligned_sum_coalesce() {
        crate::emit::with_v94_load_opt(true, || {
            let mut m = Module::default();
            let (void, i8t, i32t, f32t) = (m.void(), m.int(8), m.int(32), m.float());
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);

            let ann_ty = m.func_ty(handle, vec![i32t, handle, props_ty]);
            m.ptr(ann_ty);
            let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let raw_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            m.ptr(raw_ty);
            let raw = m.function("dx.op.rawBufferLoad.f32", raw_ty, Some(Attr::ReadOnly), false);
            let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(bin_ty);
            let bin_i32 = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
            let in_ty = m.func_ty(i32t, vec![i32t]);
            m.ptr(in_ty);
            let load_in = m.function("dx.op.loadInput.i32", in_ty, Some(Attr::ReadNone), false);
            let sink_ty = m.func_ty(void, vec![f32t, i32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.f32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b = m.new_block();
            let (k0, k1, k2, k4, k8, k11, k40, k139, k216) = (
                m.i32(0),
                m.i32(1),
                m.i32(2),
                m.i32(4),
                m.i32(8),
                m.i32(11),
                m.i32(40),
                m.i32(139),
                m.i32(216),
            );
            let k_neg4 = m.i32(!3u32);
            let k_most = m.i32(0x7fff_ffc0);
            let mask1 = m.i8(1);
            let u = m.undef(i32t);
            let srv_props = m.aggregate(props_ty, &[k11, k0]);
            let raw_h = m.undef(handle);
            let h = m.call(b, ann, vec![k216, raw_h, srv_props]);

            let in0 = m.call(b, load_in, vec![k0]);
            let in1 = m.call(b, load_in, vec![k1]);
            let in2 = m.call(b, load_in, vec![k2]);
            let base_a = m.bin(b, Bin::Shl, in0, k4); // 16B-aligned
            let base_b = m.bin(b, Bin::Shl, in1, k4); // 16B-aligned
            let only_4b = m.bin(b, Bin::Shl, in2, k2); // only 4B-aligned (NOT 16B!)

            // Positive: `UMin(base_a + ((base_b + 0/4/8/12) & -4), 0x7fff_ffc0)` ->
            // fold_and_mask removes all four `& -4`, then ClampedAligned sum coalesces
            // all 4 scalar loads into ONE mask=15 load!
            let b0 = m.bin(b, Bin::And, base_b, k_neg4);
            let s0 = m.bin(b, Bin::Add, base_a, b0);
            let c0 = m.call(b, bin_i32, vec![k40, s0, k_most]);
            let l0 = m.call(b, raw, vec![k139, h, c0, u, mask1, k4]);

            let b4_raw = m.bin(b, Bin::Add, base_b, k4);
            let b4 = m.bin(b, Bin::And, b4_raw, k_neg4);
            let s4 = m.bin(b, Bin::Add, base_a, b4);
            let c4 = m.call(b, bin_i32, vec![k40, s4, k_most]);
            let l4 = m.call(b, raw, vec![k139, h, c4, u, mask1, k4]);

            let b8_or = m.bin(b, Bin::Or, base_b, k8);
            let b8 = m.bin(b, Bin::And, b8_or, k_neg4);
            let s8 = m.bin(b, Bin::Add, base_a, b8);
            let c8 = m.call(b, bin_i32, vec![k40, s8, k_most]);
            let l8 = m.call(b, raw, vec![k139, h, c8, u, mask1, k4]);

            let b12_raw = m.bin(b, Bin::Add, b8_or, k4);
            let b12 = m.bin(b, Bin::And, b12_raw, k_neg4);
            let s12 = m.bin(b, Bin::Add, base_a, b12);
            let c12 = m.call(b, bin_i32, vec![k40, s12, k_most]);
            let l12 = m.call(b, raw, vec![k139, h, c12, u, mask1, k4]);

            // Negative 1: `in2 & -4` (unaligned input) MUST keep `& -4`!
            let keep_and = m.bin(b, Bin::And, in2, k_neg4);
            // Negative 2: `UMin(base_a + (only_4b + 0/4), 0x7fff_ffc0)` MUST NOT coalesce (not 16B-aligned!).
            let n0 = m.bin(b, Bin::Add, base_a, only_4b);
            let nc0 = m.call(b, bin_i32, vec![k40, n0, k_most]);
            let nl0 = m.call(b, raw, vec![k139, h, nc0, u, mask1, k4]);
            let o4 = m.bin(b, Bin::Add, only_4b, k4);
            let n4 = m.bin(b, Bin::Add, base_a, o4);
            let nc4 = m.call(b, bin_i32, vec![k40, n4, k_most]);
            let nl4 = m.call(b, raw, vec![k139, h, nc4, u, mask1, k4]);

            let mut acc = m.extract(b, l0, 0);
            for l in [l4, l8, l12, nl0, nl4] {
                let e = m.extract(b, l, 0);
                acc = m.bin(b, Bin::Add, acc, e);
            }
            m.call(b, sink, vec![acc, keep_and]);
            m.terminate(b, Term::Ret);

            m.optimise(
                super::super::opt::FOLD
                    | super::super::opt::LOADS
                    | super::super::opt::CROSS_REUSE
                    | super::super::opt::DEAD,
            );

            let and_count = m.blocks[b]
                .body
                .iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::And, _, _)))
                .count();
            assert_eq!(and_count, 1, "only unaligned `in2 & -4` should remain after fold_and_mask");

            let masks: Vec<u64> = m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| {
                    let Op::Call(f, args) = &m.insts[id as usize].op else {
                        return None;
                    };
                    (m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32")
                        .then(|| m.int_k(args[4]).unwrap().1)
                })
                .collect();
            assert_eq!(
                masks,
                vec![15, 1, 1],
                "4 aligned-sum loads must coalesce to mask=15 while 4B-aligned pair stays [1, 1]"
            );
        });
    }

    #[test]
    fn v10_lca_hoist_static_root_table_chains_and_budget_guard() {
        use super::super::pred;

        crate::emit::with_v94_load_opt(true, || {
            let mut m = Module::default();
            let (void, i1t, i8t, i32t, f32t) =
                (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let res_bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);

            let bind_ty = m.func_ty(handle, vec![i32t, res_bind_ty, i32t, i1t]);
            m.ptr(bind_ty);
            let from_binding =
                m.function("dx.op.createHandleFromBinding", bind_ty, Some(Attr::ReadNone), false);
            let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
            m.ptr(heap_ty);
            let from_heap =
                m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
            let ann_ty = m.func_ty(handle, vec![i32t, handle, props_ty]);
            m.ptr(ann_ty);
            let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let raw_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            m.ptr(raw_ty);
            let raw = m.function("dx.op.rawBufferLoad.f32", raw_ty, Some(Attr::ReadOnly), false);
            let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(bin_ty);
            let bin_i32 = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
            let cb_ty = m.func_ty(res_ret, vec![i32t, handle, i32t]);
            m.ptr(cb_ty);
            let cb_load =
                m.function("dx.op.cbufferLoadLegacy.f32", cb_ty, Some(Attr::ReadNone), false);
            let lane_ty = m.func_ty(i32t, vec![i32t]);
            m.ptr(lane_ty);
            let lane_idx =
                m.function("dx.op.waveGetLaneIndex", lane_ty, Some(Attr::ReadNone), false);
            let sink_ty = m.func_ty(void, vec![f32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.f32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b_hub = m.new_block();
            let b_a = m.new_block();
            let b_b_check = m.new_block();
            let b_b_use = m.new_block();
            let b_c_check = m.new_block();
            let b_c = m.new_block();
            let b_d_check = m.new_block();
            let b_d = m.new_block();
            let b_skip = m.new_block();
            let b_join = m.new_block();

            let (k0, k2, k4, k5, k11, k14, k40, k59, k64, k111, k139, k216, k217, k218) = (
                m.i32(0),
                m.i32(2),
                m.i32(4),
                m.i32(5),
                m.i32(11),
                m.i32(14),
                m.i32(40),
                m.i32(59),
                m.i32(64),
                m.i32(111),
                m.i32(139),
                m.i32(216),
                m.i32(217),
                m.i32(218),
            );
            let k_cap = m.i32(999_999);
            let k_space_host = m.i32(u32::from(ROOT_CBV_SPACE));
            let k_tables = m.i32(u32::from(SLOT_TABLES));
            let k_shifts = m.i32(u32::from(SLOT_SHIFTS));
            let k_class_srv = m.i8(0);
            let k_false = m.bool(false);
            let k_true = m.bool(true);
            let mask1 = m.i8(1);
            let u = m.undef(i32t);
            let srv_props = m.aggregate(props_ty, &[k11, k0]);
            let samp_props = m.aggregate(props_ty, &[k14, k0]);

            let make_srv = |m: &mut Module, slot_k: V, space_k: V| {
                let bind = m.aggregate(res_bind_ty, &[slot_k, slot_k, space_k, k_class_srv]);
                let h = m.call(b_hub, from_binding, vec![k217, bind, slot_k, k_false]);
                m.call(b_hub, ann, vec![k216, h, srv_props])
            };
            let h_tables = make_srv(&mut m, k_tables, k_space_host);
            let h_shifts = make_srv(&mut m, k_shifts, k_space_host);
            let h_cb = make_srv(&mut m, k0, k0);

            let cb_raw = m.call(b_hub, cb_load, vec![k59, h_cb, k0]);
            let cb_f0 = m.extract(b_hub, cb_raw, 0);
            let cb_f1 = m.extract(b_hub, cb_raw, 1);
            let raw_base = m.cast(b_hub, Cast::Bitcast, cb_f0, i32t);
            let cond_u = m.cast(b_hub, Cast::Bitcast, cb_f1, i32t);
            let shifted = m.bin(b_hub, Bin::LShr, raw_base, k5);
            let table_base = m.bin(b_hub, Bin::Shl, shifted, k2);
            let lane = m.call(b_hub, lane_idx, vec![k111]);
            let k3 = m.i32(3);
            let c0 = m.cmp(b_hub, pred::NE, cond_u, k0);
            let c1 = m.cmp(b_hub, pred::EQ, cond_u, k4);
            let c2 = m.cmp(b_hub, pred::EQ, cond_u, k2);
            let c3 = m.cmp(b_hub, pred::EQ, cond_u, k3);
            // Non-anticipated CFG: 4 active arms (`b_a`, `b_b_use`, `b_c`, `b_d`) +
            // empty `b_skip`, so NOTHING is anticipated at `b_hub`!
            m.terminate(b_hub, Term::CondBr(c0, b_a, b_b_check));
            m.terminate(b_b_check, Term::CondBr(c1, b_b_use, b_c_check));
            m.terminate(b_c_check, Term::CondBr(c2, b_c, b_d_check));
            m.terminate(b_d_check, Term::CondBr(c3, b_d, b_skip));

            let emit_slot = |m: &mut Module, blk: usize, byte_off: u32, with_chain: bool| -> V {
                let ko = m.i32(byte_off);
                let off = m.bin(blk, Bin::Add, table_base, ko);
                let t = m.call(blk, raw, vec![k139, h_tables, off, u, mask1, k4]);
                let tf = m.extract(blk, t, 0);
                if !with_chain {
                    return tf;
                }
                let ti = m.cast(blk, Cast::Bitcast, tf, i32t);
                let idx = m.call(blk, bin_i32, vec![k40, ti, k_cap]);
                let sh_off = m.bin(blk, Bin::Shl, idx, k2);
                let sh = m.call(blk, raw, vec![k139, h_shifts, sh_off, u, mask1, k4]);
                let sh_f = m.extract(blk, sh, 0);
                let sh_i = m.cast(blk, Cast::Bitcast, sh_f, i32t);
                let hh = m.call(blk, from_heap, vec![k218, idx, k_false, k_false]);
                let ah = m.call(blk, ann, vec![k216, hh, srv_props]);
                let pay = m.call(blk, raw, vec![k139, ah, sh_i, u, mask1, k4]);
                m.extract(blk, pay, 0)
            };

            let mut acc_a = m.f32(0);
            let mut acc_b = m.f32(0);
            let mut acc_c = m.f32(0);
            // Positive 1: adjacent `+4 B` pair (32, 36) with full t252->t253->heap chain across 3 arms (b_a, b_b_use, b_c).
            for off in [32u32, 36u32] {
                let va = emit_slot(&mut m, b_a, off, true);
                acc_a = m.bin(b_a, Bin::Add, acc_a, va);
                let vb = emit_slot(&mut m, b_b_use, off, true);
                acc_b = m.bin(b_b_use, Bin::Add, acc_b, vb);
                let vc = emit_slot(&mut m, b_c, off, true);
                acc_c = m.bin(b_c, Bin::Add, acc_c, vc);
            }
            // Positive 2: static constant sampler handle (index 64, sampler=true) across 3 arms.
            for (blk, acc) in [(b_a, &mut acc_a), (b_b_use, &mut acc_b), (b_c, &mut acc_c)] {
                let sh = m.call(blk, from_heap, vec![k218, k64, k_true, k_false]);
                let sa = m.call(blk, ann, vec![k216, sh, samp_props]);
                let sl = m.call(blk, raw, vec![k139, sa, k0, u, mask1, k4]);
                let sf = m.extract(blk, sl, 0);
                *acc = m.bin(blk, Bin::Add, *acc, sf);
            }
            // Negative 1: non-uniform t252 load (lane-indexed) across 3 arms -> MUST NOT LCA-hoist.
            for (blk, acc) in [(b_a, &mut acc_a), (b_b_use, &mut acc_b), (b_c, &mut acc_c)] {
                let lo = m.bin(blk, Bin::Shl, lane, k2);
                let nl = m.call(blk, raw, vec![k139, h_tables, lo, u, mask1, k4]);
                let nf = m.extract(blk, nl, 0);
                *acc = m.bin(blk, Bin::Add, *acc, nf);
            }
            // Negative 2: non-t252 unclamped dynamic heap descriptor -> MUST NOT LCA-hoist.
            for (blk, acc) in [(b_a, &mut acc_a), (b_b_use, &mut acc_b), (b_c, &mut acc_c)] {
                let dyn_idx = m.bin(blk, Bin::Add, raw_base, k4);
                let dh = m.call(blk, from_heap, vec![k218, dyn_idx, k_false, k_false]);
                let da = m.call(blk, ann, vec![k216, dh, srv_props]);
                let dl = m.call(blk, raw, vec![k139, da, k0, u, mask1, k4]);
                let df = m.extract(blk, dl, 0);
                *acc = m.bin(blk, Bin::Add, *acc, df);
            }
            // Negative 3: 2x-only t252 load (< MIN_LCA_OCCURRENCES = 3) in b_a & b_b_use -> MUST NOT hoist.
            let pair_a = emit_slot(&mut m, b_a, 96, false);
            acc_a = m.bin(b_a, Bin::Add, acc_a, pair_a);
            let pair_b = emit_slot(&mut m, b_b_use, 96, false);
            acc_b = m.bin(b_b_use, Bin::Add, acc_b, pair_b);

            // Budget & priority test: fill remaining MAX_LCA_HOISTS_PER_BLOCK slots (3x each)
            // spaced 16 B apart so they stay distinct in raw_loads(), and make the LAST offset (hot_off)
            // appear 4x (also in b_d) so it MUST beat the 3x entries under the cap.
            let extra_slots = MAX_LCA_HOISTS_PER_BLOCK;
            for n in 0..extra_slots {
                let off = 256 + (n as u32) * 16;
                let va = emit_slot(&mut m, b_a, off, false);
                acc_a = m.bin(b_a, Bin::Add, acc_a, va);
                let vb = emit_slot(&mut m, b_b_use, off, false);
                acc_b = m.bin(b_b_use, Bin::Add, acc_b, vb);
                let vc = emit_slot(&mut m, b_c, off, false);
                acc_c = m.bin(b_c, Bin::Add, acc_c, vc);
            }
            let hot_off = 256 + (extra_slots as u32) * 16;
            let ha = emit_slot(&mut m, b_a, hot_off, false);
            acc_a = m.bin(b_a, Bin::Add, acc_a, ha);
            let hb = emit_slot(&mut m, b_b_use, hot_off, false);
            acc_b = m.bin(b_b_use, Bin::Add, acc_b, hb);
            let hc = emit_slot(&mut m, b_c, hot_off, false);
            acc_c = m.bin(b_c, Bin::Add, acc_c, hc);
            let acc_d = emit_slot(&mut m, b_d, hot_off, false);

            m.terminate(b_a, Term::Br(b_join));
            m.terminate(b_b_use, Term::Br(b_join));
            m.terminate(b_c, Term::Br(b_join));
            m.terminate(b_d, Term::Br(b_join));
            let zero_f = m.f32(0);
            m.terminate(b_skip, Term::Br(b_join));
            let res = m.phi(b_join, f32t);
            m.set_phi(
                res,
                vec![
                    (acc_a, b_a),
                    (acc_b, b_b_use),
                    (acc_c, b_c),
                    (acc_d, b_d),
                    (zero_f, b_skip),
                ],
            );
            m.call(b_join, sink, vec![res]);
            m.terminate(b_join, Term::Ret);

            // Run full cross-reuse pipeline (exact same pass sequence as opt.rs).
            m.optimise(
                super::super::opt::FOLD
                    | super::super::opt::REUSE
                    | super::super::opt::CROSS_REUSE
                    | super::super::opt::LOADS
                    | super::super::opt::DEAD,
            );

            let t252_loads = |blk: usize| -> Vec<u64> {
                m.blocks[blk]
                    .body
                    .iter()
                    .filter_map(|&id| {
                        let Op::Call(f, args) = &m.insts[id as usize].op else {
                            return None;
                        };
                        (m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32"
                            && args[1] == h_tables)
                            .then(|| m.int_k(args[4]).unwrap().1)
                    })
                    .collect()
            };
            let count_fn = |blk: usize, name: &str, h_opt: Option<V>| -> usize {
                m.blocks[blk]
                    .body
                    .iter()
                    .filter(|&&id| {
                        matches!(
                            &m.insts[id as usize].op,
                            Op::Call(f, args)
                                if m.funcs[*f as usize].name == name
                                    && h_opt.is_none_or(|h| args.get(1) == Some(&h))
                        )
                    })
                    .count()
            };

            // 1) b_hub has at most MAX_LCA_HOISTS_PER_BLOCK t252 loads BEFORE coalescing;
            //    with (32, 36) coalesced into ONE mask=3 load, b_hub has MAX_LCA_HOISTS_PER_BLOCK - 1 loads
            //    and contains mask=3!
            let hub_masks = t252_loads(b_hub);
            assert!(
                hub_masks.contains(&3),
                "adjacent hoisted t252 (+32, +36) must coalesce into mask=3 in b_hub: {hub_masks:?}"
            );
            assert_eq!(
                hub_masks.len(),
                MAX_LCA_HOISTS_PER_BLOCK - 1,
                "per-block LCA budget must cap t252 hoists at {MAX_LCA_HOISTS_PER_BLOCK} (1 pair coalesced -> -1)"
            );
            // 2) The 4x hot_off MUST have been hoisted out of b_d into b_hub (priority over 3x extras).
            assert_eq!(
                t252_loads(b_d).len(),
                0,
                "4x hot_off must win LCA budget priority and hoist out of b_d"
            );
            // 3) Both t253 loads hoisted into b_hub (0 remaining in b_a / b_b_use / b_c).
            assert_eq!(count_fn(b_hub, "dx.op.rawBufferLoad.f32", Some(h_shifts)), 2);
            assert_eq!(count_fn(b_a, "dx.op.rawBufferLoad.f32", Some(h_shifts)), 0);
            assert_eq!(count_fn(b_b_use, "dx.op.rawBufferLoad.f32", Some(h_shifts)), 0);
            assert_eq!(count_fn(b_c, "dx.op.rawBufferLoad.f32", Some(h_shifts)), 0);
            // 4) 2 clamped t252 heap handles + 1 const sampler hoisted to b_hub (= 3),
            //    while non-t252 dynamic descriptor stays in b_a, b_b_use, b_c (= 1 each).
            assert_eq!(count_fn(b_hub, "dx.op.createHandleFromHeap", None), 3);
            assert_eq!(count_fn(b_a, "dx.op.createHandleFromHeap", None), 1);
            assert_eq!(count_fn(b_b_use, "dx.op.createHandleFromHeap", None), 1);
            assert_eq!(count_fn(b_c, "dx.op.createHandleFromHeap", None), 1);
            // 5) Remaining t252 loads:
            //    b_c = 1 (non-uniform) + 3 (over-budget 3x slots) = 4,
            //    b_a & b_b_use = 1 (non-uniform) + 1 (2x-only +96) + 3 (over-budget 3x slots) = 5.
            assert_eq!(t252_loads(b_c).len(), 4);
            assert_eq!(t252_loads(b_b_use).len(), 5);
            assert_eq!(t252_loads(b_a).len(), 5);
            m.write();
        });
    }
}
