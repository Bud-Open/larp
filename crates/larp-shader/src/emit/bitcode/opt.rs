//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

mod guarded_facts;

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::lower::host_max_wave;
use crate::emit::shader::{
    ROOT_CBV_SPACE, SLOT_CODE_TABLE, SLOT_CODE_TABLE_PS, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES,
    SLOT_TABLES,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Intra-block Wave32 dead / redundant `dx.op.barrier` elimination
/// (`LARP_W32_BARRIER_OPT`): drops covered adjacent barriers, read-after-read
/// TGSM-only `barrier(9)` between LDS loads, and dead trailing TGSM-only
/// `barrier(9)` before `Term::Ret`.
pub const BARRIERS: u32 = 128;
/// Rewrites connected `i32` `Select`/`Phi` bitcast webs into native `f32`
/// operations (`LARP_FLOAT_WEB_OPT`, Darner PR #728 `5a56bcf6`).
pub const FLOAT_WEB: u32 = 256;
/// Single-branch pure instruction and pure-call sinking across single-predecessor
/// edges (`LARP_SINK_OPT`, Darner PR #729 `d43cf548`).
pub const SINK: u32 = 512;
/// Native SM 6.2 16-bit float (`half`) lowering where the host supports it
/// and `LARP_NATIVE_FP16=1` (PR #759 `c6b195a`).
pub const NATIVE_F16: u32 = 1024;
/// Canonical comparisons (`canonical_cmp`), monotone guarded-demand select
/// unwrapping (`guarded_facts`), and CFG simplification (`simplify_cfg`,
/// `LARP_CFG_GUARD_OPT`, PR #781 `338edc2`).
pub const CFG_GUARD: u32 = 2048;
/// Pure loop-invariant code motion to dominating loop preheaders
/// (`LARP_LICM_OPT` + `LARP_LICM_CBUF`, curated PR #782 `dbacff9`, without
/// unsafe `HOIST` or redundant `BARRIERS`).
pub const LICM: u32 = 4096;
/// Cross-block wave-first-lane elimination, uniform heap descriptor reuse,
/// and raw SRV load narrowing/coalescing (`LARP_CROSS_BLOCK_REUSE`, PR #783 `8d28db6`).
pub const CROSS_REUSE: u32 = 8192;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST | NATIVE_F16;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// Native SM 6.2 16-bit integer or half-float values (`half` or `i16`).
    pub native_16bit: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts`, `types`, and `consts`, with
/// backward-shift deletion (zero tombstones, zero `Key`/`Vec<V>` heap clones; #1140).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

/// Context passed into [`InstSet`] hashing/equality for canonicalized compares
/// (`CFG_GUARD`) and commutative `dx.op.binary.i32` (`IMax`/`IMin`/`UMax`/`UMin`).
#[derive(Clone, Copy)]
struct KeyCtx {
    canonical_cmps: bool,
    binary_i32: Option<u32>,
}

#[inline]
fn is_comm_bin_i32_op(consts: &[(Ty, Const)], types: &[TypeDef], v: V) -> bool {
    let V::Const(c) = v else { return false };
    let Some((ty, Const::Int(x))) = consts.get(c as usize) else {
        return false;
    };
    let TypeDef::Int(bits) = types[ty.0 as usize] else {
        return false;
    };
    let op = (*x as u64) & mask(bits);
    matches!(op, 37..=40)
}

#[inline]
fn inst_key_hash(
    insts: &[Inst],
    types: &[TypeDef],
    consts: &[(Ty, Const)],
    ctx: KeyCtx,
    i: u32,
) -> Option<u64> {
    let inst = &insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            // Integer sums, products and bit operations whichever way round;
            // float ones as written (which NaN an operation of two NaNs gives
            // is the hardware's choice by operand).
            let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            let (cp, ca, cb) = if ctx.canonical_cmps {
                canonical_cmp(*p, *a, *b)
            } else {
                (*p, *a, *b)
            };
            h.add(2);
            h.add(u64::from(cp));
            ca.hash(&mut h);
            cb.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            if ctx.binary_i32 == Some(*f)
                && args.len() == 3
                && is_comm_bin_i32_op(consts, types, args[0])
                && args[2] < args[1]
            {
                args[0].hash(&mut h);
                args[2].hash(&mut h);
                args[1].hash(&mut h);
            } else {
                for a in args {
                    a.hash(&mut h);
                }
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(
    insts: &[Inst],
    types: &[TypeDef],
    consts: &[(Ty, Const)],
    ctx: KeyCtx,
    a_idx: u32,
    b_idx: u32,
) -> bool {
    let ia = &insts[a_idx as usize];
    let ib = &insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = matches!(op1, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ia.ty.0 as usize], TypeDef::Int(_));
            let c2 = matches!(op2, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ib.ty.0 as usize], TypeDef::Int(_));
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => {
            if ctx.canonical_cmps {
                canonical_cmp(*p1, *x1, *y1) == canonical_cmp(*p2, *x2, *y2)
            } else {
                p1 == p2 && x1 == x2 && y1 == y2
            }
        }
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => {
            if f1 != f2 || args1.len() != args2.len() {
                return false;
            }
            if ctx.binary_i32 == Some(*f1)
                && args1.len() == 3
                && args1[0] == args2[0]
                && is_comm_bin_i32_op(consts, types, args1[0])
            {
                let (a1, b1) = if args1[2] < args1[1] { (args1[2], args1[1]) } else { (args1[1], args1[2]) };
                let (a2, b2) = if args2[2] < args2[1] { (args2[2], args2[1]) } else { (args2[1], args2[2]) };
                a1 == a2 && b1 == b2
            } else {
                args1 == args2
            }
        }
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(
        &mut self,
        insts: &[Inst],
        types: &[TypeDef],
        consts: &[(Ty, Const)],
        ctx: KeyCtx,
        i: u32,
    ) -> Lookup {
        let Some(hash) = inst_key_hash(insts, types, consts, ctx, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(insts, types, consts, ctx, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`] so instruction loops
/// compare integer IDs instead of matching `dx.op.` strings (#1140).
struct FixedFuncs {
    buf_load: Vec<bool>,
    buf_write: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
    binary_i32: Option<u32>,
    barrier: Option<u32>,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Atomic64,
    TypedLoad,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
pub(super) struct Tree {
    pub(super) order: Vec<usize>,
    pub(super) children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    pub(super) preds: Vec<Vec<usize>>,
    /// Immediate dominator per block (`usize::MAX` for unreachable blocks).
    pub(super) idom: Vec<usize>,
}

fn dominates(idom: &[usize], a: usize, b: usize) -> bool {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    let mut cur = b;
    loop {
        if cur == a {
            return true;
        }
        if cur == 0 {
            return false;
        }
        cur = idom[cur];
    }
}

/// Canonical `(pred, a, b)` for comparison equivalence: symmetric predicates
/// order operands `a <= b`, and greater-than predicates flip to less-than by
/// swapping `(a, b)`. Preserves IEEE-754 NaN semantics for every float
/// predicate (ordered stays ordered, unordered stays unordered).
fn canonical_cmp(p: u8, a: V, b: V) -> (u8, V, V) {
    match p {
        pred::EQ
        | pred::NE
        | pred::OEQ
        | pred::UEQ
        | pred::ONE
        | pred::UNE
        | pred::ORD
        | pred::UNO => {
            if b < a {
                (p, b, a)
            } else {
                (p, a, b)
            }
        }
        pred::IUGT => (pred::IULT, b, a),
        pred::IUGE => (pred::IULE, b, a),
        pred::SGT => (pred::SLT, b, a),
        pred::SGE => (pred::SLE, b, a),
        pred::OGT => (pred::OLT, b, a),
        pred::OGE => (pred::OLE, b, a),
        pred::UGT => (pred::ULT, b, a),
        pred::UGE => (pred::ULE, b, a),
        _ => (p, a, b),
    }
}

/// Whether `bits` encodes an IEEE-754 binary32 signaling NaN (exponent `0xFF`,
/// quiet bit 22 clear, payload non-zero), which must not be folded into a
/// float constant without preserving bit-exact `i32` representation.
fn is_f32_snan(bits: u32) -> bool {
    (bits & 0x7fc0_0000) == 0x7f80_0000 && (bits & 0x003f_ffff) != 0
}

/// Whether `bits` encodes an IEEE-754 binary16 signaling NaN (exponent `0x1F`,
/// quiet bit 9 clear, payload non-zero).
fn is_f16_snan(bits: u16) -> bool {
    (bits & 0x7e00) == 0x7c00 && (bits & 0x01ff) != 0
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
/// A set hashed as [`FxHashMap`] is.
type FxHashSet<K> = std::collections::HashSet<K, std::hash::BuildHasherDefault<FxHasher>>;

struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
    /// Pairs of bits of which one holds (in the order of their values).
    either: FxHashSet<(V, V)>,
    either_undo: Vec<(V, V)>,
}

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
            either: FxHashSet::default(),
            either_undo: Vec::new(),
        }
    }

    /// Notes that `a` or `b` holds.
    fn either(&mut self, a: V, b: V) {
        let pair = (a.min(b), a.max(b));
        if a != b && self.either.insert(pair) {
            self.either_undo.push(pair);
        }
    }

    fn one_of(&self, a: V, b: V) -> bool {
        self.either.contains(&(a.min(b), a.max(b)))
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// Decodes IEEE-754 binary16 bits into `f32` (preserving Inf/NaN classification).
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21;
            let e = 127 - 14 - shift;
            let m = (mant << (shift + 13)) & 0x7F_FFFF;
            sign | (e << 23) | m
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13) | u32::from(mant != 0)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
pub(super) fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

/// Root address space of a pointer operand traced through `Op::Gep` chains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PtrRoot {
    /// Initialized constant table global (immutable).
    ConstGlobal,
    /// Thread-group shared memory global (`space == 3`, LDS/TGSM).
    SharedGlobal,
    /// Any other pointer (conservative).
    Unknown,
}

/// Intra-block `dx.op.barrier(mode)` state machine for [`BARRIERS`]:
/// 1. Adjacent covered barrier: `B1(m1) -> [Effect::Pure*] -> B2(m2)` with
///    `(m2 & m1) == m2` drops `B2`.
/// 2. Read-after-read TGSM-only middle barrier:
///    `B_anchor(m & 9 == 9) -> [>=1 LDS load] -> B_mid(9) -> [>=1 LDS load] -> B_end(m & 9 == 9) | Ret`
///    (with only pure ops, proven read-only SRV loads, or lane ops in between) drops `B_mid`.
/// 3. Dead trailing TGSM-only barrier before `Term::Ret`:
///    `B_tail(mode)` with `(mode & 1) != 0 && (mode & !(1 | 8)) == 0` (explicitly
///    excluding UAV/device fence bits `2 | 4` and fence-only `mode == 8`) followed
///    only by pure ops / const-table loads / proven read-only SRV reads / non-LDS
///    non-atomic sink stores and ending in `Term::Ret` drops `B_tail`.
#[derive(Default)]
struct BarrierState {
    adj: Option<u64>,
    rar: RarState,
    dead_tail: Option<usize>,
}

#[derive(Default, Clone, Copy)]
enum RarState {
    #[default]
    None,
    AfterAnchor {
        anchor_mode: u64,
        saw_lds_load: bool,
    },
    AfterMid {
        anchor_mode: u64,
        mid_mode: u64,
        mid_pos: usize,
        saw_lds_load: bool,
    },
    TailBeforeRet {
        mid_pos: usize,
    },
}

impl BarrierState {
    fn reset(&mut self) {
        self.adj = None;
        self.rar = RarState::None;
        self.dead_tail = None;
    }

    fn is_group_tgsm_only(mode: u64) -> bool {
        (mode & 1) != 0 && (mode & !(1 | 8)) == 0
    }

    fn on_load(&mut self, root: PtrRoot) {
        self.adj = None;
        match root {
            PtrRoot::ConstGlobal => {}
            PtrRoot::SharedGlobal => {
                self.dead_tail = None;
                match &mut self.rar {
                    RarState::AfterAnchor { saw_lds_load, .. }
                    | RarState::AfterMid { saw_lds_load, .. } => *saw_lds_load = true,
                    RarState::TailBeforeRet { .. } | RarState::None => {}
                }
            }
            PtrRoot::Unknown => self.reset(),
        }
    }

    fn on_readonly_srv_read(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterAnchor { anchor_mode, saw_lds_load } => {
                RarState::AfterAnchor { anchor_mode, saw_lds_load }
            }
            RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
                if mid_mode & (2 | 4) == 0 =>
            {
                RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }

    fn on_lanes(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterAnchor { anchor_mode, saw_lds_load } => {
                RarState::AfterAnchor { anchor_mode, saw_lds_load }
            }
            RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
                if Self::is_group_tgsm_only(mid_mode) =>
            {
                RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }

    fn on_non_lds_sink_store(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterMid { mid_mode, mid_pos, saw_lds_load: true, .. }
                if Self::is_group_tgsm_only(mid_mode) =>
            {
                RarState::TailBeforeRet { mid_pos }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }
}

/// A natural loop detected via the dominator tree for [`LICM`].
struct NaturalLoop {
    header: usize,
    in_loop: Vec<bool>,
    size: usize,
}

/// Classification of `Effect::Writes` `dx.op.*` calls for [`LICM`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LicmWriteKind {
    OutputOnly,
    ResourceMemory,
    Barrier,
    All,
}

fn licm_write_kind(f: &Func) -> LicmWriteKind {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    if name == "barrier" {
        LicmWriteKind::Barrier
    } else if name.starts_with("storeOutput")
        || name.starts_with("storeVertexOutput")
        || name.starts_with("storePrimitiveOutput")
        || matches!(
            name,
            "emitIndices" | "setMeshOutputCounts" | "emitStream" | "cutStream"
        )
    {
        LicmWriteKind::OutputOnly
    } else if name.starts_with("bufferStore")
        || name.starts_with("rawBufferStore")
        || name.starts_with("textureStore")
        || name.starts_with("atomicBinOp")
        || name.starts_with("atomicCompareExchange")
    {
        LicmWriteKind::ResourceMemory
    } else {
        LicmWriteKind::All
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes
            & (FOLD | REUSE | FACTS | LOADS | FIXED | BARRIERS | FLOAT_WEB | CFG_GUARD | LICM | CROSS_REUSE)
            != 0
        {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), a branch
            // that goes one way leaves blocks with one way in, and LICM
            // exposes hoisted pure values to REUSE/FOLD outside the loop.
            let rounds = if passes & (CFG_GUARD | LICM) != 0 { 6 } else { 4 };
            let mut licm_cheap: HashMap<usize, usize> = HashMap::new();
            let mut licm_live_added: HashMap<usize, usize> = HashMap::new();
            for _ in 0..rounds {
                let mut changed = self.merge(passes);
                if passes & FOLD != 0 && crate::emit::int_bit_opt() {
                    changed |= self.fold_nested_selects();
                    changed |= self.split_i64_pair_eq();
                }
                if passes & CFG_GUARD != 0 && passes & FOLD != 0 {
                    changed |= self.simplify_guarded_uses();
                    changed |= self.elide_masked_selects();
                }
                if passes & FOLD != 0 {
                    changed |= self.prune();
                }
                if passes & FLOAT_WEB != 0 {
                    changed |= self.eliminate_select_phi_bitcasts();
                }
                if passes & CFG_GUARD != 0 && passes & FOLD != 0 {
                    if passes & DEAD != 0 {
                        // Drop dead ALU and unread phis first so dead diamonds
                        // become empty trampolines for `simplify_cfg`.
                        self.drop_dead_insts();
                    }
                    changed |= self.simplify_cfg();
                }
                if passes & LICM != 0 {
                    changed |= self.licm(&mut licm_cheap, &mut licm_live_added);
                }
                if !changed {
                    break;
                }
            }
            if passes & CROSS_REUSE != 0 {
                if passes & FOLD != 0 && super::reuse::first_lanes(self) {
                    self.merge(passes);
                }
                if passes & REUSE != 0 {
                    for _ in 0..2 {
                        if super::reuse::root_table_loads(self) {
                            self.merge(passes);
                        } else {
                            break;
                        }
                    }
                    if super::reuse::descriptors(self) {
                        self.merge(passes);
                    }
                }
                if passes & LOADS != 0 && passes & DEAD != 0 {
                    super::reuse::raw_loads(self);
                }
            }
        }
        if passes & FOLD != 0 && super::super::mleg_fold_opt() {
            for _ in 0..3 {
                if passes & DEAD != 0 {
                    // Drop already-dead non-sink uses first so they cannot block
                    // live absorbing-sink folding (and drop dead ops between rounds).
                    self.drop_dead_insts();
                }
                if !self.fold_legacy_mul_sinks() {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
        if passes & BARRIERS != 0 {
            self.dedup_barriers();
        }
        if passes & SINK != 0 {
            self.sink_single_use();
        }
    }

    /// Splits 64-bit equality/inequality comparisons over packed 32-bit pairs
    /// `icmp eq/ne i64 ((zext hi1 << 32) | zext lo1), ((zext hi2 << 32) | zext lo2)`
    /// (including `zext`-only halves, `shl 32`-only halves, `add` without carry,
    /// and 64-bit constants) into native 32-bit comparisons combined by `and`/`or`:
    /// - `eq`: `(lo1 == lo2) & (hi1 == hi2)`
    /// - `ne`: `(lo1 != lo2) | (hi1 != hi2)`
    ///
    /// Eliminates synthetic 64-bit descriptor-waterfall pair packing (`zext` +
    /// `shl 32` + `or` + `icmp i64`) while leaving true 64-bit arithmetic and
    /// relational comparisons untouched.
    fn split_i64_pair_eq(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Half32 {
            Val(V),
            Const(u32),
        }

        let zext_i32 = |m: &Module, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            match m.insts[id as usize].op {
                Op::Cast(Cast::ZExt, src) if m.int_bits(m.type_of(src)) == Some(32) => Some(src),
                _ => None,
            }
        };
        let shl32_zext_i32 = |m: &Module, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            match m.insts[id as usize].op {
                Op::Bin(Bin::Shl, base, sh) if m.int_k(sh) == Some((64, 32)) => zext_i32(m, base),
                _ => None,
            }
        };
        let unpack = |m: &Module, v: V| -> Option<(Half32, Half32)> {
            if let Some((64, k)) = m.int_k(v) {
                return Some((Half32::Const(k as u32), Half32::Const((k >> 32) as u32)));
            }
            if let Some(lo) = zext_i32(m, v) {
                return Some((Half32::Val(lo), Half32::Const(0)));
            }
            if let Some(hi) = shl32_zext_i32(m, v) {
                return Some((Half32::Const(0), Half32::Val(hi)));
            }
            let V::Inst(id) = v else { return None };
            let Op::Bin(Bin::Or | Bin::Add, x, y) = m.insts[id as usize].op else {
                return None;
            };
            let match_ordered = |a: V, b: V| -> Option<(Half32, Half32)> {
                if let (Some(lo), Some(hi)) = (zext_i32(m, a), shl32_zext_i32(m, b)) {
                    return Some((Half32::Val(lo), Half32::Val(hi)));
                }
                if let (Some(hi), Some((64, k))) = (shl32_zext_i32(m, a), m.int_k(b))
                    && (k >> 32) == 0
                {
                    return Some((Half32::Const(k as u32), Half32::Val(hi)));
                }
                if let (Some(lo), Some((64, k))) = (zext_i32(m, a), m.int_k(b))
                    && (k & 0xffff_ffff) == 0
                {
                    return Some((Half32::Val(lo), Half32::Const((k >> 32) as u32)));
                }
                None
            };
            match_ordered(x, y).or_else(|| match_ordered(y, x))
        };

        let reached = self.reached();
        let mut changed = false;
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(body.len());
            for inst_id in body {
                if let Op::Cmp(p @ (pred::EQ | pred::NE), a, b_val) = self.insts[inst_id as usize].op
                    && self.int_bits(self.type_of(a)) == Some(64)
                    && let (Some((lo1, hi1)), Some((lo2, hi2))) = (unpack(self, a), unpack(self, b_val))
                {
                    let to_v = |m: &mut Module, h: Half32| match h {
                        Half32::Val(v) => v,
                        Half32::Const(k) => m.i32(k),
                    };
                    if hi1 == hi2 {
                        let l1 = to_v(self, lo1);
                        let l2 = to_v(self, lo2);
                        self.insts[inst_id as usize].op = Op::Cmp(p, l1, l2);
                        new_body.push(inst_id);
                    } else if lo1 == lo2 {
                        let h1 = to_v(self, hi1);
                        let h2 = to_v(self, hi2);
                        self.insts[inst_id as usize].op = Op::Cmp(p, h1, h2);
                        new_body.push(inst_id);
                    } else {
                        let i1t = self.insts[inst_id as usize].ty;
                        let l1 = to_v(self, lo1);
                        let l2 = to_v(self, lo2);
                        let h1 = to_v(self, hi1);
                        let h2 = to_v(self, hi2);
                        let cmp_lo_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1t,
                            op: Op::Cmp(p, l1, l2),
                        });
                        let cmp_hi_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1t,
                            op: Op::Cmp(p, h1, h2),
                        });
                        let comb = if p == pred::EQ { Bin::And } else { Bin::Or };
                        self.insts[inst_id as usize].op =
                            Op::Bin(comb, V::Inst(cmp_lo_id), V::Inst(cmp_hi_id));
                        new_body.push(cmp_lo_id);
                        new_body.push(cmp_hi_id);
                        new_body.push(inst_id);
                    }
                    changed = true;
                } else {
                    new_body.push(inst_id);
                }
            }
            self.blocks[b].body = new_body;
        }
        changed
    }

    /// Collapses single-use nested `Select` chains and boolean `Select`/`Or`/`And`
    /// EXEC-mask idioms so shared condition conjunctions/disjunctions CSE across blocks:
    /// - `select(c1, select(c2, T, F), F)` -> `select(c1 & c2, T, F)`
    /// - `select(c1, T, select(c2, T, F))` -> `select(c1 | c2, T, F)`
    /// - `select(c, A | F, F)` -> `(c & A) | F` (for `i1` when inner `Or` is single-use)
    /// - `select(c, T, T & B)` -> `T & (c | B)` (for `i1` when inner `And` is single-use)
    fn fold_nested_selects(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() || self.skip_paired_mleg_deep() {
            return false;
        }
        let reached = self.reached();
        let mut uses = vec![0u8; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            let mut bump = |v: V| {
                if let V::Inst(id) = v {
                    let s = &mut uses[id as usize];
                    *s = s.saturating_add(1).min(2);
                }
            };
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, &mut bump);
            }
            for &j in &blk.body {
                for_each_operand(&self.insts[j as usize].op, &mut bump);
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                bump(c);
            }
        }
        let mut changed = false;
        for b in 0..self.blocks.len() {
            if !reached[b] || self.blocks[b].body.is_empty() {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut next = Vec::with_capacity(body.len());
            for i in body {
                let ty = self.insts[i as usize].ty;
                let is_i1 = self.int_bits(ty) == Some(1);
                if let Op::Select(c1, t, f) = self.insts[i as usize].op {
                    // Case 1: `select(c1, select(c2, T, F), F)` -> `select(c1 & c2, T, F)`.
                    if let V::Inst(ti) = t
                        && uses.get(ti as usize).copied().unwrap_or(2) == 1
                        && let Op::Select(c2, t2, f2) = self.insts[ti as usize].op
                        && f2 == f
                    {
                        let cond_ty = self.type_of(c1);
                        let new_cond = self.insts.len() as u32;
                        self.insts.push(Inst { ty: cond_ty, op: Op::Bin(Bin::And, c1, c2) });
                        next.push(new_cond);
                        self.insts[i as usize].op = Op::Select(V::Inst(new_cond), t2, f);
                        next.push(i);
                        changed = true;
                        continue;
                    }
                    // Case 2: `select(c1, T, select(c2, T, F))` -> `select(c1 | c2, T, F)`.
                    if let V::Inst(fi) = f
                        && uses.get(fi as usize).copied().unwrap_or(2) == 1
                        && let Op::Select(c2, t2, f2) = self.insts[fi as usize].op
                        && t2 == t
                    {
                        let cond_ty = self.type_of(c1);
                        let new_cond = self.insts.len() as u32;
                        self.insts.push(Inst { ty: cond_ty, op: Op::Bin(Bin::Or, c1, c2) });
                        next.push(new_cond);
                        self.insts[i as usize].op = Op::Select(V::Inst(new_cond), t, f2);
                        next.push(i);
                        changed = true;
                        continue;
                    }
                    // Case 3: `i1` `select(c, A | F, F)` -> `(c & A) | F`.
                    if is_i1
                        && let V::Inst(ti) = t
                        && uses.get(ti as usize).copied().unwrap_or(2) == 1
                        && let Op::Bin(Bin::Or, a, b_op) = self.insts[ti as usize].op
                        && (a == f || b_op == f)
                    {
                        let other = if a == f { b_op } else { a };
                        let new_and = self.insts.len() as u32;
                        self.insts.push(Inst { ty, op: Op::Bin(Bin::And, c1, other) });
                        next.push(new_and);
                        self.insts[i as usize].op = Op::Bin(Bin::Or, V::Inst(new_and), f);
                        next.push(i);
                        changed = true;
                        continue;
                    }
                    // Case 4: `i1` `select(c, T, T & B)` -> `T & (c | B)`.
                    if is_i1
                        && let V::Inst(fi) = f
                        && uses.get(fi as usize).copied().unwrap_or(2) == 1
                        && let Op::Bin(Bin::And, a, b_op) = self.insts[fi as usize].op
                        && (a == t || b_op == t)
                    {
                        let other = if a == t { b_op } else { a };
                        let new_or = self.insts.len() as u32;
                        self.insts.push(Inst { ty, op: Op::Bin(Bin::Or, c1, other) });
                        next.push(new_or);
                        self.insts[i as usize].op = Op::Bin(Bin::And, t, V::Inst(new_or));
                        next.push(i);
                        changed = true;
                        continue;
                    }
                    // Case 5: `i1` `select(c, select(a, false, b), a & b)` -> `(c ^ a) & b`
                    // (truth table: c=1 -> (!a)&b = (1^a)&b; c=0 -> a&b = (0^a)&b).
                    if is_i1
                        && let (V::Inst(ti), V::Inst(fi)) = (t, f)
                        && (uses.get(ti as usize).copied().unwrap_or(2) == 1
                            || uses.get(fi as usize).copied().unwrap_or(2) == 1)
                        && let Op::Select(a_s, k_f, b_s) = self.insts[ti as usize].op
                        && self.int_k(k_f) == Some((1, 0))
                        && let Op::Bin(Bin::And, a1, a2) = self.insts[fi as usize].op
                        && ((a1 == a_s && a2 == b_s) || (a1 == b_s && a2 == a_s))
                    {
                        let new_xor = self.insts.len() as u32;
                        self.insts.push(Inst { ty, op: Op::Bin(Bin::Xor, c1, a_s) });
                        next.push(new_xor);
                        self.insts[i as usize].op = Op::Bin(Bin::And, V::Inst(new_xor), b_s);
                        next.push(i);
                        changed = true;
                        continue;
                    }
                }
                next.push(i);
            }
            self.blocks[b].body = next;
        }
        changed
    }

    /// Whether instruction `id` is a strictly pure, total, per-lane scalar op
    /// whose inactive-lane inputs can never trap, read/write memory, or leak
    /// across lanes/quads. Explicitly excludes quad derivatives (`83..=86`),
    /// wave/quad intrinsics, memory/texture/handle/barrier/atomic/discard ops,
    /// `Phi`, `Extract`, integer division/remainder, float-to-int casts, and
    /// non-constant shifts.
    fn is_pure_lane_scalar_op(&self, id: u32) -> bool {
        let inst = &self.insts[id as usize];
        let is_fp = matches!(self.types[inst.ty.0 as usize], TypeDef::Float | TypeDef::Half);
        match &inst.op {
            Op::Bin(op, _, b) => match op {
                Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor => true,
                Bin::UDiv | Bin::SDiv => is_fp,
                Bin::URem => false,
                Bin::Shl | Bin::LShr | Bin::AShr => self
                    .int_bits(inst.ty)
                    .is_some_and(|w| self.int_k(*b).is_some_and(|(_, k)| k < u64::from(w))),
            },
            Op::Cast(
                Cast::Bitcast
                | Cast::Trunc
                | Cast::ZExt
                | Cast::SExt
                | Cast::UiToFp
                | Cast::SiToFp
                | Cast::FpTrunc
                | Cast::FpExt,
                _,
            ) => true,
            Op::Cmp(..) | Op::Select(..) => true,
            Op::Call(f, args) => {
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return false;
                };
                match self.funcs[*f as usize].name.as_str() {
                    // Pure per-lane scalar unary float ops ONLY (FAbs=6 .. Round_z=29);
                    // strictly excludes DerivCoarse/Fine (83..=86).
                    "dx.op.unary.f32" | "dx.op.unary.f16" => (6..=29).contains(&code),
                    "dx.op.unaryBits.i32" => (30..=34).contains(&code),
                    "dx.op.binary.f32" | "dx.op.binary.f16" | "dx.op.binary.i32" => {
                        (35..=40).contains(&code)
                    }
                    "dx.op.tertiary.f32" | "dx.op.tertiary.f16" | "dx.op.tertiary.i32" => {
                        (46..=53).contains(&code)
                    }
                    "dx.op.legacyF32ToF16" | "dx.op.legacyF16ToF32" => matches!(code, 130 | 131),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Bit-exact intra-block backward elimination of predicated `select(c, t, f)`
    /// temporaries whose every reachable consumer lives in the same basic block
    /// and ignores the value whenever `c == false`.
    ///
    /// Complements [`Self::simplify_guarded_uses`]: on `Rule::LanePairs`
    /// (`self.paired == true`) and high-select shaders (`> 4000` selects),
    /// cross-block guarded demand unwrapping is skipped because splitting live
    /// ranges across distant blocks triggers Blackwell spilling (`2fc3a61c`).
    /// Confining propagation strictly to intra-block uses guarantees
    /// `Δcross_block_live_in <= 0` (replacing `s = select(c, t, f)` with `t`
    /// inside `s`'s own block never adds any value to any block's `live-in` set,
    /// while killing dead `f` live ranges and exposing `FMul` -> `FAdd`/`mleg`
    /// sinks directly).
    fn elide_masked_selects(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        let n = self.insts.len();
        let reached = self.reached();
        let mut total_selects = 0usize;
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                if matches!(self.insts[id as usize].op, Op::Select(..)) {
                    total_selects += 1;
                }
            }
        }
        if !self.paired && total_selects <= 4000 {
            return false;
        }
        let mut total_uses = vec![0u32; n];
        let mut def_block = vec![usize::MAX; n];
        let mut is_pure = vec![false; n];
        let mut sels_by_cond: HashMap<(usize, u32), Vec<u32>> = HashMap::new();
        let mut and1_by_cond: HashMap<(usize, u32), Vec<u32>> = HashMap::new();
        let mut cond_children: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut cond_order: Vec<(usize, u32)> = Vec::new();

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for &id in &blk.body {
                def_block[id as usize] = b;
                is_pure[id as usize] = self.is_pure_lane_scalar_op(id);
            }
        }

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            let mut bump = |v: V| {
                if let V::Inst(id) = v {
                    total_uses[id as usize] = total_uses[id as usize].saturating_add(1);
                }
            };
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, &mut bump);
            }
            for &id in &blk.body {
                let idx = id as usize;
                for_each_operand(&self.insts[idx].op, &mut bump);
                match self.insts[idx].op {
                    Op::Select(V::Inst(c), _, _) => {
                        let key = (b, c);
                        let list = sels_by_cond.entry(key).or_insert_with(|| {
                            cond_order.push(key);
                            Vec::new()
                        });
                        list.push(id);
                    }
                    Op::Bin(Bin::And, a, b_op) if self.int_bits(self.insts[idx].ty) == Some(1) => {
                        if let V::Inst(ai) = a {
                            and1_by_cond.entry((b, ai)).or_default().push(id);
                            cond_children.entry(ai).or_default().push(id);
                        }
                        if let V::Inst(bi) = b_op
                            && V::Inst(bi) != a
                        {
                            and1_by_cond.entry((b, bi)).or_default().push(id);
                            cond_children.entry(bi).or_default().push(id);
                        }
                    }
                    _ => {}
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                bump(c);
            }
        }
        if cond_order.is_empty() {
            return false;
        }

        let mut in_valid = vec![0u32; n];
        let mut and_seeded = vec![0u32; n];
        let mut rem_gen = vec![0u32; n];
        let mut rem_val = vec![0u32; n];
        let mut masked_gen = vec![0u32; n];
        let mut stamp = 0u32;
        let mut valid_cs: Vec<u32> = Vec::new();
        let mut bfs: Vec<(u32, u8)> = Vec::new();
        let mut queue: Vec<usize> = Vec::new();
        let mut replacements: HashMap<u32, V> = HashMap::new();

        for (blk_id, c) in cond_order {
            let slist = &sels_by_cond[&(blk_id, c)];
            let has_children = cond_children.contains_key(&c);
            let has_and1 = and1_by_cond.contains_key(&(blk_id, c));
            if slist.len() < 2 && !has_children && !has_and1 {
                continue;
            }
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                in_valid.fill(0);
                and_seeded.fill(0);
                rem_gen.fill(0);
                masked_gen.fill(0);
                stamp = 1;
            }
            valid_cs.clear();
            bfs.clear();
            bfs.push((c, 0));
            in_valid[c as usize] = stamp;
            valid_cs.push(c);
            let mut head = 0usize;
            while head < bfs.len() && valid_cs.len() < 64 {
                let (cur, depth) = bfs[head];
                head += 1;
                if depth >= 4 {
                    continue;
                }
                if let Some(kids) = cond_children.get(&cur) {
                    for &k in kids {
                        if in_valid[k as usize] != stamp && valid_cs.len() < 64 {
                            in_valid[k as usize] = stamp;
                            valid_cs.push(k);
                            bfs.push((k, depth + 1));
                        }
                    }
                }
            }

            queue.clear();
            // Strict intra-block guard: only decrement uses of pure instructions
            // defined in `blk_id`. Any cross-block use is never decremented, so
            // instructions with cross-block uses (or defined outside `blk_id`)
            // can never reach `rem == 0` -> guarantees Δcross_block_live_in <= 0.
            let dec_use = |op_id: usize,
                           def_block: &[usize],
                           blk_id: usize,
                           is_pure: &[bool],
                           total_uses: &[u32],
                           rem_gen: &mut [u32],
                           rem_val: &mut [u32],
                           masked_gen: &mut [u32],
                           queue: &mut Vec<usize>,
                           stamp: u32| {
                if def_block[op_id] != blk_id || !is_pure[op_id] || total_uses[op_id] == 0 {
                    return;
                }
                if rem_gen[op_id] != stamp {
                    rem_gen[op_id] = stamp;
                    rem_val[op_id] = total_uses[op_id];
                }
                if rem_val[op_id] > 0 {
                    rem_val[op_id] -= 1;
                    if rem_val[op_id] == 0 && masked_gen[op_id] != stamp {
                        masked_gen[op_id] = stamp;
                        queue.push(op_id);
                    }
                }
            };

            // Seed direct masked operand slots within `blk_id` (each edge visited once).
            for &uc in &valid_cs {
                if let Some(usels) = sels_by_cond.get(&(blk_id, uc)) {
                    for &sid in usels {
                        if let Op::Select(_, V::Inst(t_id), _) = self.insts[sid as usize].op {
                            dec_use(
                                t_id as usize,
                                &def_block,
                                blk_id,
                                &is_pure,
                                &total_uses,
                                &mut rem_gen,
                                &mut rem_val,
                                &mut masked_gen,
                                &mut queue,
                                stamp,
                            );
                        }
                    }
                }
                if let Some(ands) = and1_by_cond.get(&(blk_id, uc)) {
                    for &aid in ands {
                        if and_seeded[aid as usize] == stamp {
                            continue;
                        }
                        and_seeded[aid as usize] = stamp;
                        if let Op::Bin(Bin::And, a, b_op) = self.insts[aid as usize].op {
                            let a_valid =
                                matches!(a, V::Inst(ai) if in_valid[ai as usize] == stamp);
                            let b_valid =
                                matches!(b_op, V::Inst(bi) if in_valid[bi as usize] == stamp);
                            if b_valid
                                && let V::Inst(ai) = a
                            {
                                dec_use(
                                    ai as usize,
                                    &def_block,
                                    blk_id,
                                    &is_pure,
                                    &total_uses,
                                    &mut rem_gen,
                                    &mut rem_val,
                                    &mut masked_gen,
                                    &mut queue,
                                    stamp,
                                );
                            }
                            if a_valid
                                && let V::Inst(bi) = b_op
                            {
                                dec_use(
                                    bi as usize,
                                    &def_block,
                                    blk_id,
                                    &is_pure,
                                    &total_uses,
                                    &mut rem_gen,
                                    &mut rem_val,
                                    &mut masked_gen,
                                    &mut queue,
                                    stamp,
                                );
                            }
                        }
                    }
                }
            }

            // Propagate backward through strictly pure intra-block per-lane scalar ops.
            while let Some(u) = queue.pop() {
                match &self.insts[u].op {
                    Op::Select(uc, _, uf)
                        if matches!(*uc, V::Inst(ci) if in_valid[ci as usize] == stamp) =>
                    {
                        if let V::Inst(ci) = *uc {
                            dec_use(
                                ci as usize,
                                &def_block,
                                blk_id,
                                &is_pure,
                                &total_uses,
                                &mut rem_gen,
                                &mut rem_val,
                                &mut masked_gen,
                                &mut queue,
                                stamp,
                            );
                        }
                        if let V::Inst(fi) = *uf {
                            dec_use(
                                fi as usize,
                                &def_block,
                                blk_id,
                                &is_pure,
                                &total_uses,
                                &mut rem_gen,
                                &mut rem_val,
                                &mut masked_gen,
                                &mut queue,
                                stamp,
                            );
                        }
                    }
                    Op::Bin(Bin::And, a, b_op)
                        if and_seeded[u] == stamp
                            && self.int_bits(self.insts[u].ty) == Some(1) =>
                    {
                        let a_valid =
                            matches!(*a, V::Inst(ai) if in_valid[ai as usize] == stamp);
                        let b_valid =
                            matches!(*b_op, V::Inst(bi) if in_valid[bi as usize] == stamp);
                        if !b_valid
                            && let V::Inst(ai) = *a
                        {
                            dec_use(
                                ai as usize,
                                &def_block,
                                blk_id,
                                &is_pure,
                                &total_uses,
                                &mut rem_gen,
                                &mut rem_val,
                                &mut masked_gen,
                                &mut queue,
                                stamp,
                            );
                        }
                        if !a_valid
                            && let V::Inst(bi) = *b_op
                        {
                            dec_use(
                                bi as usize,
                                &def_block,
                                blk_id,
                                &is_pure,
                                &total_uses,
                                &mut rem_gen,
                                &mut rem_val,
                                &mut masked_gen,
                                &mut queue,
                                stamp,
                            );
                        }
                    }
                    op => {
                        for_each_operand(op, |v| {
                            if let V::Inst(op_id) = v {
                                dec_use(
                                    op_id as usize,
                                    &def_block,
                                    blk_id,
                                    &is_pure,
                                    &total_uses,
                                    &mut rem_gen,
                                    &mut rem_val,
                                    &mut masked_gen,
                                    &mut queue,
                                    stamp,
                                );
                            }
                        });
                    }
                }
            }

            for &sid in slist {
                if masked_gen[sid as usize] == stamp
                    && let Op::Select(_, t, _) = self.insts[sid as usize].op
                {
                    replacements.insert(sid, t);
                }
            }
        }

        if replacements.is_empty() {
            return false;
        }
        let max_hops = replacements.len();
        let resolve = |mut v: V| {
            for _ in 0..max_hops {
                match v {
                    V::Inst(id) => match replacements.get(&id) {
                        Some(&next) => v = next,
                        None => break,
                    },
                    _ => break,
                }
            }
            v
        };
        for blk in &self.blocks {
            for &p in &blk.phis {
                map_operands(&mut self.insts[p as usize].op, resolve);
            }
            for &id in &blk.body {
                map_operands(&mut self.insts[id as usize].op, resolve);
            }
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, ..)) = &mut blk.term {
                *c = resolve(*c);
            }
        }
        true
    }

    /// Drops redundant back-to-back `dx.op.barrier` calls within a block when no
    /// memory read, write, or non-`ReadNone` call stands between them and either
    /// barrier's fence flags cover the other (including dropping a weaker earlier
    /// barrier covered by a stronger immediately following one).
    fn dedup_barriers(&mut self) {
        let effects = self.effects();
        for b in 0..self.blocks.len() {
            if self.blocks[b].body.len() < 2 {
                continue;
            }
            let mut body = std::mem::take(&mut self.blocks[b].body);
            let mut keep = vec![true; body.len()];
            let mut last: Option<(usize, u64)> = None;
            let mut changed = false;
            for (pos, &inst_idx) in body.iter().enumerate() {
                if let Op::Call(f, args) = &self.insts[inst_idx as usize].op
                    && let Some(mode) = self.barrier_mode(*f, args)
                {
                    if let Some((prev_pos, prev_mode)) = last {
                        if (prev_mode & mode) == mode {
                            keep[pos] = false;
                            changed = true;
                        } else if (prev_mode & mode) == prev_mode {
                            keep[prev_pos] = false;
                            last = Some((pos, mode));
                            changed = true;
                        } else {
                            last = Some((pos, mode));
                        }
                    } else {
                        last = Some((pos, mode));
                    }
                } else {
                    let sync_break = match &self.insts[inst_idx as usize].op {
                        Op::Load(..)
                        | Op::Store(..)
                        | Op::AtomicRmw(..)
                        | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => {
                            let fi = *f as usize;
                            self.funcs[fi].name == "dx.op.barrier"
                                || effects[fi] != Effect::Pure
                                || self.funcs[fi].attr != Some(Attr::ReadNone)
                        }
                        _ => false,
                    };
                    if sync_break {
                        last = None;
                    }
                }
            }
            if changed {
                let mut k = 0;
                body.retain(|_| {
                    let r = keep[k];
                    k += 1;
                    r
                });
            }
            self.blocks[b].body = body;
        }
    }

    /// Per function: what a call of it does.
    pub(crate) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    pub(super) fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
        }
    }

    /// Conservative boolean implication (`x => y`): returns `true` only when
    /// every assignment making `x == true` also makes `y == true`.
    fn bool_implies(&self, repl: &[Option<V>], x: V, y: V, depth: u32) -> bool {
        let (x, y) = if repl.is_empty() {
            (x, y)
        } else {
            (resolve(repl, x), resolve(repl, y))
        };
        if x == y {
            return true;
        }
        let Some(d) = depth.checked_sub(1) else {
            return false;
        };
        if let V::Inst(yi) = y {
            match self.insts[yi as usize].op {
                Op::Bin(Bin::Or, a, b) => {
                    if self.bool_implies(repl, x, a, d) || self.bool_implies(repl, x, b, d) {
                        return true;
                    }
                }
                Op::Select(_, t, f) => {
                    if self.bool_implies(repl, x, t, d) && self.bool_implies(repl, x, f, d) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        if let V::Inst(xi) = x {
            match self.insts[xi as usize].op {
                Op::Bin(Bin::And, a, b) => {
                    if self.bool_implies(repl, a, y, d) || self.bool_implies(repl, b, y, d) {
                        return true;
                    }
                }
                Op::Select(_, t, f) => {
                    if self.bool_implies(repl, t, y, d) && self.bool_implies(repl, f, y, d) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(
        &self,
        repl: &[Option<V>],
        v: V,
        holds: bool,
        canonical: bool,
        int_bit: bool,
        facts: &mut Facts,
        depth: u32,
    ) {
        let v = resolve(repl, v);
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(repl, a, true, canonical, int_bit, facts, depth - 1);
                self.learn(repl, b, true, canonical, int_bit, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(repl, a, false, canonical, int_bit, facts, depth - 1);
                self.learn(repl, b, false, canonical, int_bit, facts, depth - 1);
            }
            // One term of an `or` that holds holds (the arm above takes
            // one that does not).
            Op::Bin(Bin::Or, a, b) if holds && int_bit => {
                facts.either(resolve(repl, a), resolve(repl, b));
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(repl, x, holds != (k != 0), canonical, int_bit, facts, depth - 1);
            }
            // A bit chosen by a bit (as `select(c, t, false)` is `c & t`).
            Op::Select(c, t, f)
                if int_bit && self.int_bits(self.insts[i as usize].ty) == Some(1) =>
            {
                let (c, t, f) = (resolve(repl, c), resolve(repl, t), resolve(repl, f));
                let (kt, kf) = (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1));
                match (holds, kt, kf) {
                    (true, Some(0), _) => {
                        self.learn(repl, c, false, canonical, int_bit, facts, depth - 1);
                        self.learn(repl, f, true, canonical, int_bit, facts, depth - 1);
                    }
                    (true, _, Some(0)) => {
                        self.learn(repl, c, true, canonical, int_bit, facts, depth - 1);
                        self.learn(repl, t, true, canonical, int_bit, facts, depth - 1);
                    }
                    (true, Some(1), _) => facts.either(c, f),
                    (false, Some(1), _) => {
                        self.learn(repl, c, false, canonical, int_bit, facts, depth - 1);
                        self.learn(repl, f, false, canonical, int_bit, facts, depth - 1);
                    }
                    (false, _, Some(1)) => {
                        self.learn(repl, c, true, canonical, int_bit, facts, depth - 1);
                        self.learn(repl, t, false, canonical, int_bit, facts, depth - 1);
                    }
                    // !c & f does not hold: c, or not f.
                    (false, Some(0), _) => {
                        if let V::Inst(n) = f
                            && let Op::Bin(Bin::Xor, x, y) = self.insts[n as usize].op
                        {
                            let (x, y) = (resolve(repl, x), resolve(repl, y));
                            match (self.int_k(x), self.int_k(y)) {
                                (None, Some((1, 1))) => facts.either(c, x),
                                (Some((1, 1)), None) => facts.either(c, y),
                                _ => {}
                            }
                        }
                    }
                    // Non-constant `select(c, t, f)`: if one arm implies the other,
                    // `holds == false` forces the stronger arm false and `holds == true`
                    // forces the weaker arm true.
                    (false, None, None) => {
                        if self.bool_implies(repl, f, t, 3) {
                            self.learn(repl, f, false, canonical, int_bit, facts, depth - 1);
                        } else if self.bool_implies(repl, t, f, 3) {
                            self.learn(repl, t, false, canonical, int_bit, facts, depth - 1);
                        }
                    }
                    (true, None, None) => {
                        if self.bool_implies(repl, t, f, 3) {
                            self.learn(repl, f, true, canonical, int_bit, facts, depth - 1);
                        } else if self.bool_implies(repl, f, t, 3) {
                            self.learn(repl, t, true, canonical, int_bit, facts, depth - 1);
                        }
                    }
                    _ => {}
                }
            }
            // The opposite comparison of the same operands (and when CFG_GUARD
            // is enabled, canonicalised so flipped operands hit the same entry).
            Op::Cmp(p, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                if canonical {
                    for (key, val) in [
                        (canonical_cmp(p, a, b), holds),
                        (canonical_cmp(opposite(p), a, b), !holds),
                    ] {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            facts.compares.entry(key)
                        {
                            e.insert(val);
                            facts.compares_undo.push(key);
                        }
                    }
                } else {
                    let key = (opposite(p), a, b);
                    if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key)
                    {
                        e.insert(!holds);
                        facts.compares_undo.push(key);
                    }
                }
            }
            _ => {}
        }
    }

    /// [`FACTS`]: the value of instruction `i` where one of each pair in
    /// `facts.either` holds, if that says it.
    fn with_either(&self, facts: &Facts, i: u32, yes: V) -> Option<V> {
        match self.insts[i as usize].op {
            Op::Bin(Bin::Or, a, b) if facts.one_of(a, b) => Some(yes),
            // c ? t : t & b, c ? t : (b ? t : _), where c or b holds: t.
            Op::Select(c, t, V::Inst(f)) => match self.insts[f as usize].op {
                Op::Bin(Bin::And, x, y)
                    if self.int_bits(self.insts[i as usize].ty) == Some(1)
                        && ((x == t && facts.one_of(c, y)) || (y == t && facts.one_of(c, x))) =>
                {
                    Some(t)
                }
                Op::Select(b, x, _) if x == t && facts.one_of(c, b) => Some(t),
                _ => None,
            },
            _ => None,
        }
    }

    pub(super) fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types.get(ty.0 as usize)? {
            TypeDef::Int(bits) => Some(*bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = self.consts.get(i as usize)? else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// A sound unsigned `u32` upper bound on integer `v` (up to `depth` ops deep),
    /// returning `None` if unbounded. Dynamic shift amounts must be proven `< bits`
    /// so potentially out-of-range shifts (LLVM poison/UB) never propagate a bound.
    pub(crate) fn u32_max_bound(&self, v: V, depth: u8) -> Option<u32> {
        if let Some((bits, k)) = self.int_k(v) {
            return (bits > 0 && bits <= 32).then_some(k as u32);
        }
        let V::Inst(i) = v else { return None };
        let next = depth.checked_sub(1)?;
        let bits = self.int_bits(self.insts[i as usize].ty)?;
        if bits == 0 || bits > 32 {
            return None;
        }
        let ty_max = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::ZExt, x) => {
                let xb = self.int_bits(self.type_of(*x))?;
                if xb == 0 || xb > 32 {
                    return None;
                }
                let x_max = if xb == 32 { u32::MAX } else { (1u32 << xb) - 1 };
                Some(self.u32_max_bound(*x, next).unwrap_or(x_max).min(ty_max))
            }
            Op::Cast(Cast::Trunc, x) => {
                Some(self.u32_max_bound(*x, next).map_or(ty_max, |b| b.min(ty_max)))
            }
            Op::Bin(Bin::And, a, b) => {
                match (self.u32_max_bound(*a, next), self.u32_max_bound(*b, next)) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x.min(ty_max)),
                    (None, None) => None,
                }
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                let ba = self.u32_max_bound(*a, next)?;
                let bb = self.u32_max_bound(*b, next)?;
                let union = ba | bb;
                let bound = if union == 0 {
                    0
                } else {
                    u32::MAX >> union.leading_zeros()
                };
                Some(bound.min(ty_max))
            }
            Op::Bin(Bin::LShr, a, b) => {
                let sh_k = self.int_k(*b).map(|(_, sh)| sh).or_else(|| {
                    crate::emit::v94_load_opt()
                        .then(|| self.const_u32_eval(*b, 3).map(u64::from))
                        .flatten()
                });
                if let Some(sh) = sh_k {
                    if sh >= u64::from(bits) {
                        return None;
                    }
                    let ba = self.u32_max_bound(*a, next).unwrap_or(ty_max);
                    Some(ba >> sh)
                } else if self.u32_max_bound(*b, next).is_some_and(|mb| mb < bits) {
                    self.u32_max_bound(*a, next)
                } else {
                    None
                }
            }
            Op::Bin(Bin::URem, a, b) => {
                let rem_max = if let Some((_, k)) = self.int_k(*b) {
                    (k > 0).then_some((k as u32) - 1)
                } else {
                    self.u32_max_bound(*b, next).and_then(|bb| bb.checked_sub(1))
                };
                match (self.u32_max_bound(*a, next), rem_max) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x.min(ty_max)),
                    (None, None) => None,
                }
            }
            Op::Bin(Bin::UDiv, a, b) => {
                if let Some((_, d)) = self.int_k(*b) {
                    if d == 0 {
                        return None;
                    }
                    let ba = self.u32_max_bound(*a, next).unwrap_or(ty_max);
                    Some(ba / (d as u32))
                } else {
                    self.u32_max_bound(*a, next)
                }
            }
            Op::Bin(Bin::Add, a, b) => {
                let ba = self.u32_max_bound(*a, next)?;
                let bb = self.u32_max_bound(*b, next)?;
                ba.checked_add(bb).filter(|&s| s <= ty_max)
            }
            Op::Bin(Bin::Mul, a, b) => {
                let ba = self.u32_max_bound(*a, next)?;
                let bb = self.u32_max_bound(*b, next)?;
                ba.checked_mul(bb).filter(|&s| s <= ty_max)
            }
            Op::Bin(Bin::Shl, a, b) => {
                let sh = self.int_k(*b).map(|(_, sh)| sh).or_else(|| {
                    crate::emit::v94_load_opt()
                        .then(|| self.const_u32_eval(*b, 3).map(u64::from))
                        .flatten()
                })?;
                if sh >= u64::from(bits) {
                    return None;
                }
                let ba = self.u32_max_bound(*a, next)?;
                let shifted = u64::from(ba) << sh;
                (shifted <= u64::from(ty_max)).then_some(shifted as u32)
            }
            Op::Select(_, t, f) => {
                Some(self.u32_max_bound(*t, next)?.max(self.u32_max_bound(*f, next)?))
            }
            Op::Phi(inc) => {
                if inc.is_empty() {
                    return None;
                }
                let mut m = 0u32;
                for &(val, _) in inc {
                    m = m.max(self.u32_max_bound(val, next)?);
                }
                Some(m)
            }
            Op::Call(f, args) => {
                let fname = self.funcs[*f as usize].name.as_str();
                let fname = fname.strip_prefix("dx.op.").unwrap_or(fname);
                if fname.starts_with("threadIdInGroup") {
                    return Some(
                        if args
                            .get(1)
                            .and_then(|&c| self.int_k(c))
                            .is_some_and(|(_, k)| k == 2)
                        {
                            63
                        } else {
                            1023
                        },
                    );
                }
                if fname.starts_with("flattenedThreadIdInGroup") {
                    return Some(1023);
                }
                if fname == "waveGetLaneIndex" {
                    return Some(127);
                }
                if fname.starts_with("binary.") && args.len() == 3 {
                    match self.int_k(args[0]) {
                        Some((_, 40)) => {
                            return match (
                                self.u32_max_bound(args[1], next),
                                self.u32_max_bound(args[2], next),
                            ) {
                                (Some(x), Some(y)) => Some(x.min(y)),
                                (Some(x), None) | (None, Some(x)) => Some(x.min(ty_max)),
                                (None, None) => None,
                            };
                        }
                        Some((_, 39)) => {
                            return Some(
                                self.u32_max_bound(args[1], next)?
                                    .max(self.u32_max_bound(args[2], next)?),
                            );
                        }
                        _ => {}
                    }
                }
                if fname.starts_with("tertiary.")
                    && args.len() == 4
                    && self.int_k(args[0]).is_some_and(|(_, op)| op == 52)
                {
                    let width_bound = self.u32_max_bound(args[1], next).map(|wb| {
                        if wb >= 32 {
                            u32::MAX
                        } else {
                            (1u32 << wb) - 1
                        }
                    });
                    let val_bound = self.u32_max_bound(args[3], next).map(|vb| {
                        if let Some((_, ok)) = self.int_k(args[2])
                            && ok < 32
                        {
                            vb >> ok
                        } else {
                            vb
                        }
                    });
                    return match (width_bound, val_bound) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (Some(a), None) | (None, Some(a)) => Some(a),
                        (None, None) => None,
                    };
                }
                None
            }
            _ => None,
        }
    }

    /// Number of guaranteed trailing zero bits on integer `v` (up to `depth` ops deep).
    /// Dynamic `Shl` requires proving the shift amount `< bits` to avoid LLVM poison/UB.
    pub(crate) fn even_low_bits(&self, v: V, depth: u8) -> u32 {
        if let Some((bits, k)) = self.int_k(v) {
            return if k == 0 {
                bits.min(32)
            } else {
                k.trailing_zeros().min(bits).min(32)
            };
        }
        let V::Inst(i) = v else { return 0 };
        let Some(next) = depth.checked_sub(1) else {
            return 0;
        };
        let bits = self.int_bits(self.insts[i as usize].ty).unwrap_or(32).min(32);
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b) => {
                self.even_low_bits(*a, next).min(self.even_low_bits(*b, next))
            }
            Op::Bin(Bin::And, a, b) => {
                self.even_low_bits(*a, next).max(self.even_low_bits(*b, next))
            }
            Op::Bin(Bin::Mul, a, b) => {
                (self.even_low_bits(*a, next) + self.even_low_bits(*b, next)).min(32)
            }
            Op::Bin(Bin::Shl, a, b) => {
                if let Some((_, sh)) = self.int_k(*b)
                    && sh < u64::from(bits)
                {
                    (self.even_low_bits(*a, next) + sh as u32).min(32)
                } else if self.u32_max_bound(*b, next).is_some_and(|mb| mb < bits) {
                    self.even_low_bits(*a, next)
                } else {
                    0
                }
            }
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((_, sh)) = self.int_k(*b)
                    && sh < u64::from(bits)
                {
                    self.even_low_bits(*a, next).saturating_sub(sh as u32)
                } else {
                    0
                }
            }
            Op::Select(_, t, f) => {
                self.even_low_bits(*t, next).min(self.even_low_bits(*f, next))
            }
            Op::Phi(inc) => inc
                .iter()
                .map(|&(val, _)| self.even_low_bits(val, next))
                .min()
                .unwrap_or(0),
            Op::Cast(Cast::ZExt | Cast::SExt, x) => self.even_low_bits(*x, next),
            Op::Call(f, args) => {
                let fname = self.funcs[*f as usize].name.as_str();
                let fname = fname.strip_prefix("dx.op.").unwrap_or(fname);
                if fname.starts_with("binary.")
                    && args.len() == 3
                    && self.int_k(args[0]).is_some_and(|(_, op)| (37..=40).contains(&op))
                {
                    self.even_low_bits(args[1], next)
                        .min(self.even_low_bits(args[2], next))
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    /// For a float that is statically proven finite (never `±Inf` or `NaN`),
    /// returns a power-of-two exponent `e` such that `|v| <= 2^e`.
    pub(crate) fn bounded(&self, v: V, depth: u32) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        let of = |v: V| self.bounded(v, depth);
        // A power that overflows, or might with rounding, is no bound.
        let held = |b: f32| (b < 126.0).then_some(b);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, x) => self
                .int_bits(self.type_of(*x))
                .filter(|&b| b <= 64)
                .map(|b| b as f32),
            Op::Cast(Cast::Bitcast, x) => match *x {
                V::Inst(j) => match self.insts[j as usize].op {
                    Op::Cast(Cast::Bitcast, y) if self.type_of(y) == self.type_of(v) => of(y),
                    _ => None,
                },
                _ => None,
            },
            Op::Bin(Bin::Mul, a, b) => held(of(*a)? + of(*b)?),
            Op::Bin(Bin::Add | Bin::Sub, a, b) => held(of(*a)?.max(of(*b)?) + 1.0),
            Op::Select(_, a, b) => Some(of(*a)?.max(of(*b)?)),
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    // Saturate, FAbs, Frc/Cos/Sin (of a finite input), Round_*.
                    (7, [_]) => Some(0.0),
                    (6, [x]) => of(*x),
                    (22 | 12 | 13, [x]) => of(*x).map(|_| 0.0),
                    (26..=29, [x]) => held(of(*x)? + 1.0),
                    // FMax (35) / FMin (36): both bounded, or clamp `min(max(x, c1), c2)`.
                    (35 | 36, [a, b]) => match (of(*a), of(*b)) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        _ => {
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, k) = if self.float_k(*b).is_some() { (*a, *b) } else { (*b, *a) };
                            let k = self.float_k(k).and_then(|_| of(k))?;
                            let V::Inst(j) = inner else { return None };
                            let Op::Call(_, inner) = &self.insts[j as usize].op else { return None };
                            let (_, code) = self.int_k(*inner.first()?)?;
                            let low = inner[1..].iter().find(|x| self.float_k(**x).is_some())?;
                            (code == other).then_some(())?;
                            Some(k.max(of(*low)?))
                        }
                    },
                    (46, [a, b, c]) => held((of(*a)? + of(*b)?).max(of(*c)?) + 1.0),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Whether `v` is a strictly positive, normal, finite `f32` constant
    /// (`f32::MIN_POSITIVE <= k <= f32::MAX`): can never be `±0.0` (even under
    /// FTZ), never negative, never `±Inf`, and never `NaN`.
    fn is_pos_normal_f32_const(&self, v: V) -> bool {
        matches!(
            v,
            V::Const(c) if matches!(
                self.consts[c as usize].1,
                Const::Float(bits) if (0x0080_0000..0x7f80_0000).contains(&bits)
            )
        )
    }

    /// Whether `v` is a strictly negative, normal, finite `f32` constant
    /// (`-f32::MAX <= k <= -f32::MIN_POSITIVE`): can never be `±0.0` (even
    /// under FTZ), never positive, never `±Inf`, and never `NaN`.
    fn is_neg_normal_f32_const(&self, v: V) -> bool {
        matches!(
            v,
            V::Const(c) if matches!(
                self.consts[c as usize].1,
                Const::Float(bits) if (0x8080_0000..0xff80_0000).contains(&bits)
            )
        )
    }

    /// Whether `v` is a nonzero, normal, finite `f32` constant of either sign
    /// (`f32::MIN_POSITIVE <= |k| <= f32::MAX`).
    fn is_nonzero_normal_f32_const(&self, v: V) -> bool {
        matches!(
            v,
            V::Const(c) if matches!(
                self.consts[c as usize].1,
                Const::Float(bits) if (0x0080_0000..0x7f80_0000).contains(&(bits & 0x7fff_ffff))
            )
        )
    }

    /// Whether `v` is statically proven to evaluate to a finite, nonzero,
    /// normal `f32` (`f32::MIN_POSITIVE <= |v| <= f32::MAX`) under both FTZ=0
    /// and FTZ=1 (never `±0.0`, never subnormal, never `±Inf`, never `NaN`).
    /// Covers constants (including bitcast/`fneg`/`FAbs` constant wrappers),
    /// `Select`/`Phi` whose arms are all nonzero normal, `±0.0 - x`, `FAbs(x)`,
    /// and round-trip `Bitcast`s.
    fn is_nonzero_normal_f32(&self, v: V, depth: u32) -> bool {
        if let Some(bits) = self.const_f32_bits(v, 2) {
            return (0x0080_0000..0x7f80_0000).contains(&(bits & 0x7fff_ffff));
        }
        let V::Inst(i) = v else {
            return false;
        };
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        if !matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float) {
            return false;
        }
        match &self.insts[i as usize].op {
            Op::Select(_, t, f) => {
                self.is_nonzero_normal_f32(*t, next) && self.is_nonzero_normal_f32(*f, next)
            }
            Op::Phi(arms) if !arms.is_empty() && arms.len() <= 8 => {
                arms.iter().all(|&(x, _)| self.is_nonzero_normal_f32(x, next))
            }
            Op::Bin(Bin::Sub, a, b) if self.float_k(*a) == Some(0.0) => {
                self.is_nonzero_normal_f32(*b, next)
            }
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.unary.f32"
                    && args.len() == 2
                    && self.int_k(args[0]).map(|k| k.1) == Some(6) =>
            {
                self.is_nonzero_normal_f32(args[1], next)
            }
            // Clamped finite nonzero normal range: `FMin(FMax(x, lo), hi)` or
            // `FMax(FMin(x, hi), lo)` where `[lo, hi]` lies strictly in
            // `[+MIN_POSITIVE, +MAX]` or `[-MAX, -MIN_POSITIVE]` (never ±0,
            // never subnormal, never ±Inf, never NaN).
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.binary.f32"
                    && args.len() == 3
                    && matches!(self.int_k(args[0]).map(|k| k.1), Some(35 | 36)) =>
            {
                let code = self.int_k(args[0]).unwrap().1;
                let other_code = if code == 35 { 36 } else { 35 };
                let split_const = |a: V, b: V| -> Option<(V, f32)> {
                    if let Some(k) = self.float_k(b).filter(|k| k.is_finite()) {
                        Some((a, k))
                    } else if let Some(k) = self.float_k(a).filter(|k| k.is_finite()) {
                        Some((b, k))
                    } else {
                        None
                    }
                };
                if let Some((inner, outer_k)) = split_const(args[1], args[2])
                    && let V::Inst(j) = inner
                    && let Op::Call(ifn, iargs) = &self.insts[j as usize].op
                    && self.funcs[*ifn as usize].name == "dx.op.binary.f32"
                    && iargs.len() == 3
                    && self.int_k(iargs[0]).map(|k| k.1) == Some(other_code)
                    && let Some((_, inner_k)) = split_const(iargs[1], iargs[2])
                {
                    let (lo, hi) = if code == 35 {
                        (outer_k, inner_k)
                    } else {
                        (inner_k, outer_k)
                    };
                    (lo >= f32::MIN_POSITIVE && hi >= lo)
                        || (hi <= -f32::MIN_POSITIVE && lo <= hi)
                } else {
                    false
                }
            }
            Op::Cast(Cast::Bitcast, x) => {
                if let V::Inst(j) = *x
                    && let Op::Cast(Cast::Bitcast, y) = self.insts[j as usize].op
                    && self.type_of(y) == self.insts[i as usize].ty
                {
                    self.is_nonzero_normal_f32(y, next)
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// Whether `v` is the exact `+0.0f32` constant (`0x0000_0000`, never `-0.0`).
    fn is_pos_zero_f32_const(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.consts[c as usize].1, Const::Float(0)))
    }

    /// Whether `v` is a `sitofp` from an integer `<= 32` bits to `f32`:
    /// always finite (`|v| <= 2^31`), exact `+0.0` at `0` (never `-0.0`), and
    /// `|v| >= 1.0` for all nonzero inputs (never subnormal under FTZ=0/1).
    fn is_sitofp_i32_f32(&self, v: V) -> bool {
        let V::Inst(i) = v else {
            return false;
        };
        if !matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float) {
            return false;
        }
        matches!(
            self.insts[i as usize].op,
            Op::Cast(Cast::SiToFp, src)
                if self.int_bits(self.type_of(src)).is_some_and(|w| w <= 32)
        )
    }

    /// Whether `v` is guaranteed not to evaluate to `-0.0` (nor a negative
    /// subnormal that flushes to `-0.0` under FTZ=1). Invariant under folding
    /// `v_mul_legacy_f32` selects because `float_nonneg_info` already requires
    /// both arms of a `Select` to be `nonneg_zero`.
    fn cannot_be_neg_zero(&self, v: V) -> bool {
        self.is_nonzero_normal_f32(v, 6)
            || self.is_pos_zero_f32_const(v)
            || self.is_sitofp_i32_f32(v)
            || self.float_nonneg_info(v, 8).nonneg_zero
    }

    /// Whether `FAbs(v)` is bit-exact identical to `v` under both FTZ=0 and
    /// FTZ=1 (never negative, never `-0.0`, never subnormal, never NaN).
    fn fabs_identity_f32(&self, v: V, depth: u32) -> bool {
        if let V::Const(c) = v {
            return matches!(
                self.consts.get(c as usize),
                Some((_, Const::Float(bits)))
                    if *bits == 0 || (0x0080_0000..=0x7f80_0000).contains(bits)
            );
        }
        let V::Inst(i) = v else {
            return false;
        };
        if !matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float) {
            return false;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp, x) => self.int_bits(self.type_of(*x)).is_some_and(|w| w <= 64),
            Op::Select(_, t, f) => {
                self.fabs_identity_f32(*t, next) && self.fabs_identity_f32(*f, next)
            }
            Op::Call(f, args) => {
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return false;
                };
                match (self.funcs[*f as usize].name.as_str(), code, &args[1..]) {
                    // FAbs(FAbs(x)) == FAbs(x) and FAbs(Saturate(x)) == Saturate(x)
                    // for all 2^32 f32 inputs under both FTZ=0 and FTZ=1.
                    ("dx.op.unary.f32", 6 | 7, [_]) => true,
                    ("dx.op.unary.f32", 22, [x]) => {
                        self.float_nonneg_info(*x, next).nonneg_zero
                            && self.bounded(*x, next).is_some()
                    }
                    ("dx.op.binary.f32", 35, [a, b]) => {
                        self.is_pos_normal_f32_const(*a) || self.is_pos_normal_f32_const(*b)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether `v` can never be strictly negative (`!(v < 0.0)`): every runtime
    /// value is `>= +0.0`, `-0.0`, `+Inf`, or `NaN`. For all such inputs,
    /// `Frc(v) = v - floor(v)` is strictly `< 1.0` (by Sterbenz's Lemma for
    /// `v >= 1.0`) or `NaN`, so `fcmp oge Frc(v), 1.0` is identically `false`.
    fn is_ge_zero_or_nan_f32(&self, v: V, depth: u32) -> bool {
        if let V::Const(c) = v {
            return matches!(
                self.consts.get(c as usize),
                Some((_, Const::Float(bits))) if !(f32::from_bits(*bits) < 0.0)
            );
        }
        if self.float_nonneg_info(v, depth.min(8)).nonneg_zero {
            return true;
        }
        let V::Inst(i) = v else {
            return false;
        };
        if !matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float) {
            return false;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp, x) => self.int_bits(self.type_of(*x)).is_some_and(|w| w <= 64),
            Op::Cast(Cast::Bitcast, x) => {
                if let V::Inst(j) = *x
                    && let Op::Cast(Cast::Bitcast, y) = self.insts[j as usize].op
                    && self.type_of(y) == self.insts[i as usize].ty
                {
                    self.is_ge_zero_or_nan_f32(y, next)
                } else {
                    false
                }
            }
            Op::Bin(Bin::Add, a, b) => {
                self.is_ge_zero_or_nan_f32(*a, next) && self.is_ge_zero_or_nan_f32(*b, next)
            }
            Op::Bin(Bin::Mul, a, b) => {
                a == b
                    || (self.is_ge_zero_or_nan_f32(*a, next)
                        && self.is_ge_zero_or_nan_f32(*b, next))
            }
            Op::Select(_, t, f) => {
                self.is_ge_zero_or_nan_f32(*t, next) && self.is_ge_zero_or_nan_f32(*f, next)
            }
            Op::Phi(arms) if !arms.is_empty() && arms.len() <= 8 => {
                arms.iter().all(|&(x, _)| self.is_ge_zero_or_nan_f32(x, next))
            }
            Op::Call(f, args) => {
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return false;
                };
                match (self.funcs[*f as usize].name.as_str(), code, &args[1..]) {
                    ("dx.op.unary.f32", 6 | 7 | 21 | 22 | 24, [_]) => true,
                    ("dx.op.unary.f32", 26..=29, [x]) => self.is_ge_zero_or_nan_f32(*x, next),
                    ("dx.op.binary.f32", 35, [a, b]) => {
                        (self.is_ge_zero_or_nan_f32(*a, next) && self.is_non_nan_f32(*a, next))
                            || (self.is_ge_zero_or_nan_f32(*b, next)
                                && self.is_non_nan_f32(*b, next))
                            || (self.is_ge_zero_or_nan_f32(*a, next)
                                && self.is_ge_zero_or_nan_f32(*b, next))
                    }
                    ("dx.op.binary.f32", 36, [a, b]) => {
                        self.is_ge_zero_or_nan_f32(*a, next)
                            && self.is_ge_zero_or_nan_f32(*b, next)
                    }
                    ("dx.op.tertiary.f32", 46, [a, b, c]) => {
                        (a == b
                            || (self.is_ge_zero_or_nan_f32(*a, next)
                                && self.is_ge_zero_or_nan_f32(*b, next)))
                            && self.is_ge_zero_or_nan_f32(*c, next)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Static IEEE-754 properties of an `f32` SSA value for bit-exact
    /// `v_{mul,mac,mad}_legacy_f32` select folding (`LARP_MLEG_FOLD`):
    /// - `bound`: `Some(e)` proves the value is strictly finite (`!Inf && !NaN`)
    ///   with `|v| <= 2^e` (`e <= 128.0`); derived arithmetic caps at `< 126.0`
    ///   to rule out overflow into `±Inf`.
    /// - `nonneg_zero`: proves the IEEE-754 sign bit is `0` for every non-NaN
    ///   outcome (never `-0.0`, never `-subnormal`, never `< 0.0`, under both
    ///   FTZ=0 and FTZ=1).
    /// - `unit_interval`: proves the value is finite in `[+0.0, 1.0]` with sign
    ///   bit `0`.
    fn float_nonneg_info(&self, v: V, depth: u32) -> FloatNonNeg {
        if let V::Const(c) = v {
            if let Const::Float(bits) = self.consts[c as usize].1 {
                let f = f32::from_bits(bits);
                let sign0 = (bits >> 31) == 0;
                if f.is_finite() {
                    let e = f.abs().max(1e-30).log2().ceil();
                    return FloatNonNeg {
                        bound: Some(e),
                        nonneg_zero: sign0,
                        unit_interval: sign0 && f <= 1.0,
                    };
                }
                return FloatNonNeg {
                    bound: None,
                    nonneg_zero: !f.is_nan() && sign0,
                    unit_interval: false,
                };
            }
            return FloatNonNeg::default();
        }
        let V::Inst(i) = v else {
            return FloatNonNeg::default();
        };
        if !matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float) {
            return FloatNonNeg::default();
        }
        let Some(depth) = depth.checked_sub(1) else {
            return FloatNonNeg::default();
        };
        let info = |x: V| self.float_nonneg_info(x, depth);
        let held = |e: f32| (e < 126.0).then_some(e);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp, x) => {
                let Some(bits) = self.int_bits(self.type_of(*x)) else {
                    return FloatNonNeg::default();
                };
                if bits <= 64 {
                    FloatNonNeg {
                        bound: Some(bits as f32),
                        nonneg_zero: true,
                        unit_interval: bits == 1,
                    }
                } else {
                    FloatNonNeg::default()
                }
            }
            Op::Cast(Cast::SiToFp, x) => {
                let Some(bits) = self.int_bits(self.type_of(*x)) else {
                    return FloatNonNeg::default();
                };
                if bits <= 64 {
                    FloatNonNeg {
                        bound: Some(bits as f32),
                        nonneg_zero: false,
                        unit_interval: false,
                    }
                } else {
                    FloatNonNeg::default()
                }
            }
            Op::Cast(Cast::FpExt, x) => {
                if let V::Inst(j) = *x
                    && let Op::Call(f, args) = &self.insts[j as usize].op
                    && self.funcs[*f as usize].name == "dx.op.unary.f16"
                    && let Some((_, code)) = args.first().and_then(|&a| self.int_k(a))
                {
                    return match code {
                        7 => FloatNonNeg {
                            bound: Some(0.0),
                            nonneg_zero: true,
                            unit_interval: true,
                        },
                        6 => FloatNonNeg {
                            bound: None,
                            nonneg_zero: true,
                            unit_interval: false,
                        },
                        _ => FloatNonNeg::default(),
                    };
                }
                FloatNonNeg::default()
            }
            Op::Cast(Cast::Bitcast, x) => {
                if let V::Inst(j) = *x
                    && let Op::Cast(Cast::Bitcast, y) = self.insts[j as usize].op
                    && self.type_of(y) == self.insts[i as usize].ty
                {
                    return info(y);
                }
                FloatNonNeg::default()
            }
            Op::Bin(Bin::Add, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea.max(eb) + 1.0)),
                    nonneg_zero: pa.nonneg_zero && pb.nonneg_zero,
                    unit_interval: false,
                }
            }
            Op::Bin(Bin::Sub, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                if pb.unit_interval
                    && let Some(ka) = self.float_k(*a)
                    && ka.is_finite()
                    && ka >= 1.0
                {
                    return FloatNonNeg {
                        bound: pa.bound,
                        nonneg_zero: true,
                        unit_interval: ka == 1.0,
                    };
                }
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea.max(eb) + 1.0)),
                    nonneg_zero: false,
                    unit_interval: false,
                }
            }
            Op::Bin(Bin::Mul, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                let same = a == b;
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea + eb)),
                    nonneg_zero: same || (pa.nonneg_zero && pb.nonneg_zero),
                    unit_interval: (pa.unit_interval && pb.unit_interval)
                        || (same && pa.bound.is_some_and(|e| e <= 0.0)),
                }
            }
            // In LLVM/DXIL bitcode, float division is lowered with `Bin::SDiv`
            // (and some tests construct `Bin::UDiv` on float types); both are `fdiv`.
            Op::Bin(Bin::UDiv | Bin::SDiv, a, b) => {
                if self.is_nonzero_normal_f32_const(*b)
                    && let Some(kb) = self.float_k(*b)
                {
                    let pa = info(*a);
                    // `is_nonzero_normal_f32_const` guarantees `|kb| >= f32::MIN_POSITIVE` (2^-126),
                    // so `log2().floor()` is strictly finite in `[-126.0, 127.0]`; NEVER clamp `|kb|`
                    // upward here (clamping would underestimate `ea - ek` and miss `+Inf` overflow!).
                    let ek = kb.abs().log2().floor();
                    return FloatNonNeg {
                        bound: pa.bound.and_then(|ea| held(ea - ek)),
                        nonneg_zero: pa.nonneg_zero && kb > 0.0,
                        unit_interval: pa.unit_interval && kb >= 1.0,
                    };
                }
                FloatNonNeg::default()
            }
            Op::Select(_, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).map(|(ea, eb)| ea.max(eb)),
                    nonneg_zero: pa.nonneg_zero && pb.nonneg_zero,
                    unit_interval: pa.unit_interval && pb.unit_interval,
                }
            }
            Op::Phi(incoming) => {
                if incoming.is_empty() || incoming.len() > 8 {
                    return FloatNonNeg::default();
                }
                let mut acc = info(incoming[0].0);
                for &(val, _) in &incoming[1..] {
                    let p = info(val);
                    acc.bound = acc.bound.zip(p.bound).map(|(ea, eb)| ea.max(eb));
                    acc.nonneg_zero &= p.nonneg_zero;
                    acc.unit_interval &= p.unit_interval;
                    if acc.bound.is_none() && !acc.nonneg_zero {
                        return FloatNonNeg::default();
                    }
                }
                acc
            }
            Op::Call(f, args) => {
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return FloatNonNeg::default();
                };
                match (self.funcs[*f as usize].name.as_str(), code, &args[1..]) {
                    // Saturate: D3D12/DXIL clamps to [+0.0, 1.0], NaN -> +0.0, -0.0 -> +0.0.
                    ("dx.op.unary.f32", 7, [_]) => FloatNonNeg {
                        bound: Some(0.0),
                        nonneg_zero: true,
                        unit_interval: true,
                    },
                    // FAbs: clears bit 31 unconditionally.
                    ("dx.op.unary.f32", 6, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: px.bound,
                            nonneg_zero: true,
                            unit_interval: px.unit_interval,
                        }
                    }
                    // Exp (2^x): sign bit is always 0 for non-NaN; bounded |x| <= 2^e <= 64 -> 2^x <= 2^(2^e).
                    ("dx.op.unary.f32", 21, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: px.bound.and_then(|e| (e <= 6.0).then(|| 2f32.powf(e).ceil())),
                            nonneg_zero: true,
                            unit_interval: false,
                        }
                    }
                    // Rsqrt: rsqrt(-0.0) == -Inf, so require x already nonneg_zero.
                    ("dx.op.unary.f32", 25, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: None,
                            nonneg_zero: px.nonneg_zero,
                            unit_interval: false,
                        }
                    }
                    // Sqrt: IEEE sqrt(-0.0) == -0.0, so require x already nonneg_zero.
                    ("dx.op.unary.f32", 24, [x]) => {
                        let px = info(*x);
                        if px.nonneg_zero {
                            FloatNonNeg {
                                bound: px.bound.map(|e| (e * 0.5).ceil()),
                                nonneg_zero: true,
                                unit_interval: px.unit_interval,
                            }
                        } else {
                            FloatNonNeg::default()
                        }
                    }
                    // Frc: finite input -> [0.0, 1.0); conservative on -0.0.
                    ("dx.op.unary.f32", 22, [x]) => {
                        let px = info(*x);
                        if px.bound.is_some() {
                            FloatNonNeg {
                                bound: Some(0.0),
                                nonneg_zero: px.nonneg_zero,
                                unit_interval: px.nonneg_zero,
                            }
                        } else {
                            FloatNonNeg::default()
                        }
                    }
                    // Cos / Sin of finite input -> [-1.0, 1.0].
                    ("dx.op.unary.f32", 12 | 13, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: px.bound.map(|_| 0.0),
                            nonneg_zero: false,
                            unit_interval: false,
                        }
                    }
                    // Round_ne / Round_ni / Round_pi / Round_z.
                    ("dx.op.unary.f32", 26..=29, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: px.bound.map(|e| e.max(0.0)),
                            nonneg_zero: px.nonneg_zero,
                            unit_interval: px.unit_interval,
                        }
                    }
                    // FMax / FMin: strictly positive normal constant in FMax guarantees
                    // result >= k > 0.0 (even for -0.0, -Inf, or NaN); FMax(x, +0.0) is
                    // intentionally NOT treated as nonneg_zero (IEEE-754-2008 max(-0.0, +0.0)).
                    ("dx.op.binary.f32", 35 | 36, [a, b]) => {
                        let (pa, pb) = (info(*a), info(*b));
                        let mut bound = pa.bound.zip(pb.bound).map(|(ea, eb)| ea.max(eb));
                        let mut clamp_unit = false;
                        if bound.is_none() {
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, outer_k) =
                                if self.float_k(*b).is_some() { (*a, *b) } else { (*b, *a) };
                            if let Some(ko) = self.float_k(outer_k).filter(|k| k.is_finite())
                                && let V::Inst(j) = inner
                                && let Op::Call(ifn, iargs) = &self.insts[j as usize].op
                                && self.funcs[*ifn as usize].name == "dx.op.binary.f32"
                                && iargs.first().and_then(|&x| self.int_k(x)).map(|x| x.1)
                                    == Some(other)
                                && let Some(&inner_k) =
                                    iargs[1..].iter().find(|&&x| self.float_k(x).is_some())
                                && let Some(ki) = self.float_k(inner_k).filter(|k| k.is_finite())
                            {
                                let eo = ko.abs().max(1e-30).log2().ceil();
                                let ei = ki.abs().max(1e-30).log2().ceil();
                                bound = Some(eo.max(ei));
                                clamp_unit = self.is_pos_normal_f32_const(outer_k)
                                    && self.is_pos_normal_f32_const(inner_k)
                                    && ko <= 1.0
                                    && ki <= 1.0;
                            }
                        }
                        let nonneg_zero = if code == 35 {
                            (pa.nonneg_zero && pb.nonneg_zero)
                                || self.is_pos_normal_f32_const(*a)
                                || self.is_pos_normal_f32_const(*b)
                        } else {
                            pa.nonneg_zero && pb.nonneg_zero
                        };
                        let unit_interval = (pa.unit_interval && pb.unit_interval) || clamp_unit;
                        FloatNonNeg {
                            bound,
                            nonneg_zero,
                            unit_interval,
                        }
                    }
                    // FMad(a, b, c) = a * b + c.
                    ("dx.op.tertiary.f32", 46, [a, b, c]) => {
                        let (pa, pb, pc) = (info(*a), info(*b), info(*c));
                        let ab_nonneg = (a == b) || (pa.nonneg_zero && pb.nonneg_zero);
                        FloatNonNeg {
                            bound: pa
                                .bound
                                .zip(pb.bound)
                                .zip(pc.bound)
                                .and_then(|((ea, eb), ec)| held((ea + eb).max(ec) + 1.0)),
                            nonneg_zero: ab_nonneg && pc.nonneg_zero,
                            unit_interval: false,
                        }
                    }
                    _ => FloatNonNeg::default(),
                }
            }
            _ => FloatNonNeg::default(),
        }
    }

    /// Whether `factor == ±0.0` holds under both FTZ=0 and FTZ=1 for the exact
    /// same inputs as `asked == ±0.0` (peeling sign-flip, `FAbs`, `FMin(_, +k)`,
    /// and `FMax(_, -k)` wrappers that preserve zero-equality bit-exactly).
    fn same_zero_f32(&self, mut factor: V, asked: V) -> bool {
        for _ in 0..4 {
            if factor == asked {
                return true;
            }
            let V::Inst(id) = factor else {
                return false;
            };
            match &self.insts[id as usize].op {
                Op::Bin(Bin::Sub, a, b) if self.float_k(*a) == Some(0.0) => {
                    factor = *b;
                }
                Op::Call(fn_id, args)
                    if self.funcs[*fn_id as usize].name == "dx.op.unary.f32"
                        && args.len() == 2
                        && self.int_k(args[0]).map(|k| k.1) == Some(6) =>
                {
                    factor = args[1];
                }
                Op::Call(fn_id, args)
                    if self.funcs[*fn_id as usize].name == "dx.op.binary.f32"
                        && args.len() == 3
                        && self.int_k(args[0]).map(|k| k.1) == Some(36) =>
                {
                    if self.is_pos_normal_f32_const(args[2]) {
                        factor = args[1];
                    } else if self.is_pos_normal_f32_const(args[1]) {
                        factor = args[2];
                    } else {
                        return false;
                    }
                }
                Op::Call(fn_id, args)
                    if self.funcs[*fn_id as usize].name == "dx.op.binary.f32"
                        && args.len() == 3
                        && self.int_k(args[0]).map(|k| k.1) == Some(35) =>
                {
                    if self.is_neg_normal_f32_const(args[2]) {
                        factor = args[1];
                    } else if self.is_neg_normal_f32_const(args[1]) {
                        factor = args[2];
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        factor == asked
    }

    /// Matches `v_{mul,mac,mad}_legacy_f32` zero-guard selects
    /// (`select(z, +0.0, fmul(a, b))`), returning `(a, b, single_guarded_x)`:
    /// - `Some((x, other, true))` for a single-factor guard `fcmp oeq x, +0.0`;
    /// - `Some((a, b, false))` for a two-factor guard (`FMin(FAbs(a), FAbs(b)) == +0.0`
    ///   on NVIDIA, or `(a == +0.0) || (b == +0.0)` on non-NVIDIA).
    fn match_legacy_mul_select(&self, cond: V, t: V, f: V) -> Option<(V, V, bool)> {
        if !self.is_pos_zero_f32_const(t) {
            return None;
        }
        let V::Inst(mul_id) = f else { return None };
        if self.types[self.insts[mul_id as usize].ty.0 as usize] != TypeDef::Float {
            return None;
        }
        let Op::Bin(Bin::Mul, a, b) = self.insts[mul_id as usize].op else {
            return None;
        };
        let is_oeq_zero = |v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            let Op::Cmp(pred::OEQ, x, y) = self.insts[id as usize].op else {
                return None;
            };
            if self.is_pos_zero_f32_const(y) {
                Some(x)
            } else if self.is_pos_zero_f32_const(x) {
                Some(y)
            } else {
                None
            }
        };
        let is_fabs = |v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            let Op::Call(fn_id, args) = &self.insts[id as usize].op else {
                return None;
            };
            if self.funcs[*fn_id as usize].name == "dx.op.unary.f32"
                && args.len() == 2
                && self.int_k(args[0]).map(|k| k.1) == Some(6)
            {
                Some(args[1])
            } else {
                None
            }
        };
        // Whether `arg` in `FMin(arg1, arg2) == 0.0` is a nonnegative magnitude
        // whose zero-set matches `factor` (handles `arg == factor` when `factor`
        // itself is `FAbs(x)` or proven `nonneg_zero`, plus `FAbs(factor)` and
        // zero-equivalent wrappers like `FAbs(-x)` -> `FAbs(x)`).
        let matches_abs_of = |arg: V, factor: V| -> bool {
            if arg == factor && self.float_nonneg_info(factor, 6).nonneg_zero {
                return true;
            }
            if let Some(inner) = is_fabs(arg) {
                return self.same_zero_f32(factor, inner);
            }
            self.float_nonneg_info(arg, 6).nonneg_zero && self.same_zero_f32(factor, arg)
        };
        // Shape 1: `fcmp oeq asked, +0.0` (either one factor — directly or via a
        // zero-preserving wrapper like `FMin(x, +1)` / `FMax(x, -1)` / `fneg` / `FAbs` —
        // or `FMin(|a|, |b|)`).
        if let Some(asked) = is_oeq_zero(cond) {
            if self.same_zero_f32(a, asked) {
                return Some((a, b, true));
            }
            if self.same_zero_f32(b, asked) {
                return Some((b, a, true));
            }
            if let V::Inst(mid) = asked
                && let Op::Call(fn_id, args) = &self.insts[mid as usize].op
                && self.funcs[*fn_id as usize].name == "dx.op.binary.f32"
                && args.len() == 3
                && self.int_k(args[0]).map(|k| k.1) == Some(36)
                && ((matches_abs_of(args[1], a) && matches_abs_of(args[2], b))
                    || (matches_abs_of(args[1], b) && matches_abs_of(args[2], a)))
            {
                return Some((a, b, false));
            }
            return None;
        }
        // Shape 2 (non-NVIDIA fallback): `(fcmp oeq a, +0.0) || (fcmp oeq b, +0.0)`.
        if let V::Inst(cid) = cond
            && let Op::Bin(Bin::Or, c1, c2) = self.insts[cid as usize].op
            && let (Some(x1), Some(x2)) = (is_oeq_zero(c1), is_oeq_zero(c2))
            && ((self.same_zero_f32(a, x1) && self.same_zero_f32(b, x2))
                || (self.same_zero_f32(b, x1) && self.same_zero_f32(a, x2)))
        {
            return Some((a, b, false));
        }
        None
    }

    /// Tier-1 (`LARP_MLEG_FOLD`): folds bit-exact `v_{mul,mac,mad}_legacy_f32`
    /// zero-guard selects (`select(z, +0.0, fmul(a, b))`) to plain `fmul(a, b)`
    /// when every possible runtime input yields the exact same 32-bit IEEE-754
    /// bit pattern (including `-0.0`/`+0.0` sign, FTZ subnormals, `±Inf`, and `NaN`).
    fn fold_legacy_mul_select(&self, cond: V, t: V, f: V) -> Option<V> {
        let (a, b, single) = self.match_legacy_mul_select(cond, t, f)?;
        const DEPTH: u32 = 8;
        let pa = self.float_nonneg_info(a, DEPTH);
        let pb = self.float_nonneg_info(b, DEPTH);
        let safe = if single {
            self.is_nonzero_normal_f32(a, 6)
                || ((pa.nonneg_zero || self.is_sitofp_i32_f32(a))
                    && pb.nonneg_zero
                    && pb.bound.is_some())
        } else {
            (self.is_nonzero_normal_f32(a, 6) && self.is_nonzero_normal_f32(b, 6))
                || (pa.nonneg_zero && pa.bound.is_some() && pb.nonneg_zero && pb.bound.is_some())
                || (self.is_pos_normal_f32_const(a) && pb.nonneg_zero)
                || (self.is_pos_normal_f32_const(b) && pa.nonneg_zero)
        };
        safe.then_some(f)
    }

    /// Whether `select(z, +0.0, fmul(a, b))` and bare `fmul(a, b)` can ONLY
    /// differ in the IEEE-754 sign bit of zero (`+0.0` vs `-0.0`) under both
    /// FTZ=0 and FTZ=1 (never `0 * Inf/NaN` mismatch, never subnormal mismatch).
    fn legacy_mul_only_zero_sign_diff(&self, a: V, b: V, single: bool) -> bool {
        const DEPTH: u32 = 8;
        let finite = |v: V| {
            self.bounded(v, DEPTH).is_some() || self.float_nonneg_info(v, DEPTH).bound.is_some()
        };
        if single {
            // Single-factor guard `fcmp oeq a, +0.0`: `b` is never tested against 0,
            // so `a * b` matches `select` whenever `b` is strictly finite (`!Inf && !NaN`).
            self.is_nonzero_normal_f32(b, 6) || finite(b)
        } else {
            self.is_nonzero_normal_f32(a, 6)
                || self.is_nonzero_normal_f32(b, 6)
                || (finite(a) && finite(b))
        }
    }

    /// Tier-2 & Tier-3 (`LARP_MLEG_FOLD`): folds `v_{mul,mac,mad}_legacy_f32`
    /// zero-guard selects to plain `fmul(a, b)` when **every** use of the select
    /// is bit-exact invariant to the select's difference from `fmul`:
    /// - Tier-2 (NaN + zero-sign absorbing, valid for any `a, b`):
    ///   - `dx.op.unary.f32(7)` (`Saturate` -> `GLSLstd450NClamp(x, +0.0, 1.0)`);
    ///   - `dx.op.binary.f32(35)` (`FMax(x, k)` with `k >= f32::MIN_POSITIVE`);
    ///   - `dx.op.binary.f32(36)` (`FMin(x, k)` with `k <= -f32::MIN_POSITIVE`).
    /// - Tier-3 (zero-sign-only absorbing, valid ONLY when
    ///   `legacy_mul_only_zero_sign_diff(a, b, single)` proves `NaN`/`Inf` never
    ///   diverge):
    ///   - float `Op::Cmp` (all 16 predicates treat `+0.0 == -0.0` identically);
    ///   - `Cast::FpToSi` / `Cast::FpToUi` (`±0.0 -> 0`);
    ///   - `dx.op.unary.f32` `FAbs(6)` / `Cos(12)` / `Exp(21)`;
    ///   - `Bin::Mul(u, u)` (squaring) or single-use `Bin::Mul` owned by an outer
    ///     `v_mul_legacy_f32` select;
    ///   - `Bin::Add(u, y)` when `y != u` and `cannot_be_neg_zero(y)`;
    ///   - `Bin::Sub(u, u)`, `Bin::Sub(u, k)` (`is_nonzero_normal_f32_const(k)`),
    ///     or `Bin::Sub(y, u)` (`cannot_be_neg_zero(y)`);
    ///   - `dx.op.tertiary.f32(46)` (`FMad(p, q, c)`): `u` in `p`/`q` when `p == q`
    ///     or `cannot_be_neg_zero(c)`; `u` in `c` when `p == q`, both `p,q` are
    ///     `nonneg_zero`, or `p * q` is a nonzero normal constant.
    fn fold_legacy_mul_sinks(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 || self.blocks.is_empty() {
            return false;
        }
        let unary_f32 = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.unary.f32")
            .map(|i| i as u32);
        let binary_f32 = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.binary.f32")
            .map(|i| i as u32);
        let tertiary_f32 = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.tertiary.f32")
            .map(|i| i as u32);

        let reached = self.reached();

        // Count live uses of every instruction so we can prove when an outer
        // `v_mul_legacy_f32`'s `fmul` has no escaping use outside its `select`.
        let mut use_count = vec![0u32; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        use_count[s as usize] = use_count[s as usize].saturating_add(1);
                    }
                });
            }
            for &j in &blk.body {
                for_each_operand(&self.insts[j as usize].op, |v| {
                    if let V::Inst(s) = v {
                        use_count[s as usize] = use_count[s as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = blk.term {
                use_count[s as usize] = use_count[s as usize].saturating_add(1);
            }
        }

        // Identify all reachable `v_mul_legacy_f32` selects and record which factor(s)
        // each single-use `fmul` guards against zero inside its outer `select`:
        // `None` = not an outer mleg mul; `Some(None)` = guards BOTH factors;
        // `Some(Some(x))` = single-factor guard that ONLY guards `x == 0`.
        let mut outer_mleg_guard: Vec<Option<Option<V>>> = vec![None; n];
        let mut candidates: Vec<(u32, V, bool)> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if use_count[i as usize] == 0 {
                    continue;
                }
                if let Op::Select(c, t, f) = self.insts[i as usize].op
                    && let Some((a, bb, single)) = self.match_legacy_mul_select(c, t, f)
                {
                    if let V::Inst(mul_id) = f
                        && use_count[mul_id as usize] == 1
                    {
                        outer_mleg_guard[mul_id as usize] = Some(if single { Some(a) } else { None });
                    }
                    let zsign_only = self.legacy_mul_only_zero_sign_diff(a, bb, single);
                    candidates.push((i, f, zsign_only));
                }
            }
        }
        if candidates.is_empty() {
            return false;
        }

        let is_sample_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let short = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                short.starts_with("sample.")
                    || short.starts_with("sampleBias.")
                    || short.starts_with("sampleLevel.")
                    || short.starts_with("sampleGrad.")
                    || short.starts_with("sampleCmp.")
                    || short.starts_with("sampleCmpLevelZero.")
                    || short.starts_with("textureGather.")
                    || short.starts_with("textureGatherCmp.")
                    || short.starts_with("calculateLOD")
            })
            .collect();
        let is_fp_ty = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Float | TypeDef::Half);

        let v94_deep = crate::emit::v94_mleg_deep() && !self.skip_paired_mleg_deep();
        if !v94_deep {
            let mut direct_nan_ok = vec![true; n];
            let mut direct_zsign_ok = vec![true; n];
            let mut select_users: Vec<Vec<u32>> = vec![Vec::new(); n];

            let const_prod_nonzero_normal = |p: V, q: V| -> bool {
                if let (Some(kp), Some(kq)) = (self.float_k(p), self.float_k(q)) {
                    // Both factors themselves must be normal (non-subnormal) so an
                    // input-FTZ GPU cannot flush a subnormal factor to ±0 before
                    // multiplying (e.g. -2^-149 * 2^126 -> -0 under FTZ).
                    if !kp.is_finite()
                        || !kq.is_finite()
                        || kp.abs() < f32::MIN_POSITIVE
                        || kq.abs() < f32::MIN_POSITIVE
                    {
                        return false;
                    }
                    let prod = kp * kq;
                    prod.is_finite() && prod.abs() >= f32::MIN_POSITIVE
                } else {
                    false
                }
            };

            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &p in &blk.phis {
                    for_each_operand(&self.insts[p as usize].op, |v| {
                        if let V::Inst(s) = v {
                            direct_nan_ok[s as usize] = false;
                            direct_zsign_ok[s as usize] = false;
                        }
                    });
                }
                for &j in &blk.body {
                    let op = &self.insts[j as usize].op;
                    let j_fp = is_fp_ty(self.insts[j as usize].ty);
                    let nan_safe_operand = match op {
                        Op::Call(f, args)
                            if Some(*f) == unary_f32
                                && args.len() == 2
                                && self.int_k(args[0]).map(|k| k.1) == Some(7) =>
                        {
                            Some(args[1])
                        }
                        Op::Call(f, args)
                            if Some(*f) == binary_f32
                                && args.len() == 3
                                && self.int_k(args[0]).map(|k| k.1) == Some(35) =>
                        {
                            if self.is_pos_normal_f32_const(args[2]) {
                                Some(args[1])
                            } else if self.is_pos_normal_f32_const(args[1]) {
                                Some(args[2])
                            } else {
                                None
                            }
                        }
                        Op::Call(f, args)
                            if Some(*f) == binary_f32
                                && args.len() == 3
                                && self.int_k(args[0]).map(|k| k.1) == Some(36) =>
                        {
                            if self.is_neg_normal_f32_const(args[2]) {
                                Some(args[1])
                            } else if self.is_neg_normal_f32_const(args[1]) {
                                Some(args[2])
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    for_each_operand(op, |v| {
                        let V::Inst(s) = v else { return };
                        if nan_safe_operand == Some(v) {
                            return;
                        }
                        if let Op::Select(cond, t, f) = op
                            && j_fp
                            && is_fp_ty(self.insts[s as usize].ty)
                            && v != *cond
                            && (*t == v || *f == v)
                        {
                            select_users[s as usize].push(j);
                            return;
                        }
                        direct_nan_ok[s as usize] = false;
                        if !direct_zsign_ok[s as usize] {
                            return;
                        }
                        let zsign_safe = match op {
                            Op::Cmp(_, _, _) | Op::Cast(Cast::FpToSi | Cast::FpToUi, _) => true,
                            Op::Call(f, _) if is_sample_fn[*f as usize] => true,
                            Op::Bin(Bin::Mul, a, b) => {
                                (*a == *b)
                                    || matches!(outer_mleg_guard[j as usize], Some(None))
                                    || matches!(outer_mleg_guard[j as usize], Some(Some(g)) if g == v)
                            }
                            Op::Bin(Bin::Add, a, b) => {
                                *a != *b
                                    && ((*a == v && self.cannot_be_neg_zero(*b))
                                        || (*b == v && self.cannot_be_neg_zero(*a)))
                            }
                            Op::Bin(Bin::Sub, a, b) => {
                                (*a == v && *b == v)
                                    || (*a == v && *b != v && self.is_nonzero_normal_f32(*b, 6))
                                    || (*b == v && *a != v && self.cannot_be_neg_zero(*a))
                            }
                            Op::Call(f, args)
                                if Some(*f) == unary_f32
                                    && args.len() == 2
                                    && matches!(self.int_k(args[0]).map(|k| k.1), Some(6 | 12 | 21)) =>
                            {
                                args[1] == v
                            }
                            Op::Call(f, args)
                                if Some(*f) == tertiary_f32
                                    && args.len() == 4
                                    && self.int_k(args[0]).map(|k| k.1) == Some(46) =>
                            {
                                let (p, q, c) = (args[1], args[2], args[3]);
                                if c != v && (p == v || q == v) {
                                    (p == q) || self.cannot_be_neg_zero(c)
                                } else if c == v && p != v && q != v {
                                    p == q
                                        || (self.float_nonneg_info(p, 8).nonneg_zero
                                            && self.float_nonneg_info(q, 8).nonneg_zero)
                                        || const_prod_nonzero_normal(p, q)
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        };
                        if !zsign_safe {
                            direct_zsign_ok[s as usize] = false;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(s), _, _)) = blk.term {
                    direct_nan_ok[s as usize] = false;
                    direct_zsign_ok[s as usize] = false;
                }
            }

            // Bounded 2-hop pass-through across `Op::Select` arms (predicated
            // lanes): `Select` is a pure value multiplexer, so if every use of
            // `Select` absorbs NaN or zero-sign within 2 hops, its arms inherit
            // the same absorption without widening any live ranges.
            let mut nan_sink_ok: Vec<bool> = (0..n)
                .map(|s| direct_nan_ok[s] && select_users[s].is_empty())
                .collect();
            let mut zsign_sink_ok: Vec<bool> = (0..n)
                .map(|s| direct_zsign_ok[s] && select_users[s].is_empty())
                .collect();
            for _ in 0..2 {
                let next_nan: Vec<bool> = (0..n)
                    .map(|s| {
                        direct_nan_ok[s]
                            && select_users[s].iter().all(|&sel| nan_sink_ok[sel as usize])
                    })
                    .collect();
                let next_zsign: Vec<bool> = (0..n)
                    .map(|s| {
                        direct_zsign_ok[s]
                            && select_users[s]
                                .iter()
                                .all(|&sel| zsign_sink_ok[sel as usize])
                    })
                    .collect();
                nan_sink_ok = next_nan;
                zsign_sink_ok = next_zsign;
            }

            let mut repl: Vec<Option<V>> = vec![None; n];
            let mut changed = false;
            for (i, f, zsign_only) in candidates {
                if nan_sink_ok[i as usize] || (zsign_only && zsign_sink_ok[i as usize]) {
                    repl[i as usize] = Some(f);
                    changed = true;
                }
            }
            if !changed {
                return false;
            }
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &p in &blk.phis {
                    map_operands(&mut self.insts[p as usize].op, |v| resolve(&repl, v));
                }
                for &i in &blk.body {
                    map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
            for (b, blk) in self.blocks.iter_mut().enumerate() {
                if reached[b]
                    && let Some(Term::CondBr(c, t, f)) = blk.term
                {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            return true;
        }

        // `LARP_V94_MLEG_DEEP`: multi-hop backward `zsign_sensitive` least fixed-point.
        // Every reachable use edge `j <- s` is classified as:
        // - `Absorb`: `j` produces the exact same bits for `+0.0` vs `-0.0` in `s`;
        // - `Propagate`: flipping `+0.0 <-> -0.0` in `s` can at most flip `+0.0 <-> -0.0`
        //   in `j`'s float result (`s` becomes sensitive iff `j` becomes sensitive);
        // - `Sensitive`: hard stop (`fdiv` denominator, `Rsqrt`, `Frc`, `Bitcast`, stores,
        //   atomics, lane ops, unknown calls) — immediately seeds `zsign_sensitive[s] = true`.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ZSignEdge {
            Absorb,
            Propagate,
            Sensitive,
        }

        let is_unary_fp: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| matches!(f.name.as_str(), "dx.op.unary.f32" | "dx.op.unary.f16"))
            .collect();
        let is_binary_fp: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| matches!(f.name.as_str(), "dx.op.binary.f32" | "dx.op.binary.f16"))
            .collect();
        let is_tertiary_fp: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| matches!(f.name.as_str(), "dx.op.tertiary.f32" | "dx.op.tertiary.f16"))
            .collect();

        let const_prod_nonzero_normal = |p: V, q: V| -> bool {
            if let (Some(kp), Some(kq)) = (self.float_k(p), self.float_k(q)) {
                if !kp.is_finite()
                    || !kq.is_finite()
                    || kp.abs() < f32::MIN_POSITIVE
                    || kq.abs() < f32::MIN_POSITIVE
                {
                    return false;
                }
                let prod = kp * kq;
                prod.is_finite() && prod.abs() >= f32::MIN_POSITIVE
            } else {
                false
            }
        };

        let mut direct_nan_ok = vec![true; n];
        let mut nan_select_users: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut nan_to_zsign_ok = vec![true; n];
        let mut zsign_sensitive = vec![false; n];
        let mut sensitive_work: Vec<u32> = Vec::new();
        let mut prop_sources: Vec<Vec<u32>> = vec![Vec::new(); n];

        let mark_sensitive = |s: u32, sensitive: &mut [bool], work: &mut Vec<u32>| {
            if !sensitive[s as usize] {
                sensitive[s as usize] = true;
                work.push(s);
            }
        };

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                let p_fp = is_fp_ty(self.insts[p as usize].ty);
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        direct_nan_ok[s as usize] = false;
                        nan_to_zsign_ok[s as usize] = false;
                        if p_fp && is_fp_ty(self.insts[s as usize].ty) {
                            prop_sources[p as usize].push(s);
                        } else {
                            mark_sensitive(s, &mut zsign_sensitive, &mut sensitive_work);
                        }
                    }
                });
            }
            for &j in &blk.body {
                let op = &self.insts[j as usize].op;
                let j_fp = is_fp_ty(self.insts[j as usize].ty);
                let nan_safe_operand = match op {
                    Op::Call(f, args)
                        if Some(*f) == unary_f32
                            && args.len() == 2
                            && self.int_k(args[0]).map(|k| k.1) == Some(7) =>
                    {
                        Some(args[1])
                    }
                    Op::Call(f, args)
                        if Some(*f) == binary_f32
                            && args.len() == 3
                            && self.int_k(args[0]).map(|k| k.1) == Some(35) =>
                    {
                        if self.is_pos_normal_f32_const(args[2]) {
                            Some(args[1])
                        } else if self.is_pos_normal_f32_const(args[1]) {
                            Some(args[2])
                        } else {
                            None
                        }
                    }
                    Op::Call(f, args)
                        if Some(*f) == binary_f32
                            && args.len() == 3
                            && self.int_k(args[0]).map(|k| k.1) == Some(36) =>
                    {
                        if self.is_neg_normal_f32_const(args[2]) {
                            Some(args[1])
                        } else if self.is_neg_normal_f32_const(args[1]) {
                            Some(args[2])
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                // `FMax(x, ±0.0)` and `FMin(x, ±0.0)` (`dx.op.binary.f32` op 35/36) map
                // `NaN` to `±0.0` (IEEE-754-2008 `maxNum`/`minNum`), converting any
                // `0 * Inf/NaN` divergence into at most a `+0.0` vs `-0.0` sign-bit
                // difference. Downstream zero-sign sensitivity is still enforced via
                // `ZSignEdge::Propagate` on `FMax`/`FMin`.
                let nan_to_zsign_operand = match op {
                    Op::Call(f, args)
                        if Some(*f) == binary_f32
                            && args.len() == 3
                            && matches!(self.int_k(args[0]).map(|k| k.1), Some(35 | 36)) =>
                    {
                        if self.float_k(args[2]) == Some(0.0) {
                            Some(args[1])
                        } else if self.float_k(args[1]) == Some(0.0) {
                            Some(args[2])
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                for_each_operand(op, |v| {
                    let V::Inst(s) = v else { return };
                    if nan_safe_operand == Some(v) {
                        return;
                    }
                    if let Op::Select(cond, t, f) = op
                        && j_fp
                        && is_fp_ty(self.insts[s as usize].ty)
                        && v != *cond
                        && (*t == v || *f == v)
                    {
                        nan_select_users[s as usize].push(j);
                    } else {
                        direct_nan_ok[s as usize] = false;
                    }
                    if nan_to_zsign_operand != Some(v) {
                        nan_to_zsign_ok[s as usize] = false;
                    }
                    if !is_fp_ty(self.insts[s as usize].ty) {
                        mark_sensitive(s, &mut zsign_sensitive, &mut sensitive_work);
                        return;
                    }
                    let edge = match op {
                        Op::Cmp(_, _, _) | Op::Cast(Cast::FpToSi | Cast::FpToUi, _) => {
                            ZSignEdge::Absorb
                        }
                        Op::Cast(Cast::FpTrunc | Cast::FpExt, _) if j_fp => ZSignEdge::Propagate,
                        Op::Select(cond, t, f) if j_fp && v != *cond && (*t == v || *f == v) => {
                            ZSignEdge::Propagate
                        }
                        Op::Bin(Bin::Mul, a, b) if j_fp => {
                            if (*a == *b)
                                || matches!(outer_mleg_guard[j as usize], Some(None))
                                || matches!(outer_mleg_guard[j as usize], Some(Some(g)) if g == v)
                            {
                                ZSignEdge::Absorb
                            } else {
                                ZSignEdge::Propagate
                            }
                        }
                        Op::Bin(Bin::Add, a, b) if j_fp => {
                            if *a != *b
                                && ((*a == v && self.cannot_be_neg_zero(*b))
                                    || (*b == v && self.cannot_be_neg_zero(*a)))
                            {
                                ZSignEdge::Absorb
                            } else {
                                ZSignEdge::Propagate
                            }
                        }
                        Op::Bin(Bin::Sub, a, b) if j_fp => {
                            if (*a == v && *b == v)
                                || (*a == v && *b != v && self.is_nonzero_normal_f32(*b, 6))
                                || (*b == v && *a != v && self.cannot_be_neg_zero(*a))
                            {
                                ZSignEdge::Absorb
                            } else {
                                ZSignEdge::Propagate
                            }
                        }
                        Op::Bin(Bin::SDiv, a, b) if j_fp && *a == v && *b != v => {
                            // Float division numerator only; denominator (`1 / ±0.0 = ±Inf`) is ALWAYS Sensitive.
                            ZSignEdge::Propagate
                        }
                        Op::Call(f, _) if is_sample_fn[*f as usize] => ZSignEdge::Absorb,
                        Op::Call(f, args)
                            if is_unary_fp[*f as usize] && args.len() == 2 && args[1] == v =>
                        {
                            match self.int_k(args[0]).map(|k| k.1) {
                                // FAbs(6), Saturate(7), Cos(12), Exp(21), Log2(23): identical for ±0.0.
                                Some(6 | 7 | 12 | 21 | 23) => ZSignEdge::Absorb,
                                // Sin(13), Sqrt(24), Round*(26..=29): map ±0.0 -> ±0.0.
                                // Rsqrt(25) (`±Inf`) and Frc(22) fall through as Sensitive.
                                Some(13 | 24 | 26 | 27 | 28 | 29) if j_fp => ZSignEdge::Propagate,
                                _ => ZSignEdge::Sensitive,
                            }
                        }
                        Op::Call(f, args)
                            if j_fp
                                && is_binary_fp[*f as usize]
                                && args.len() == 3
                                && (args[1] == v || args[2] == v)
                                && matches!(self.int_k(args[0]).map(|k| k.1), Some(35 | 36)) =>
                        {
                            ZSignEdge::Propagate
                        }
                        Op::Call(f, args)
                            if j_fp
                                && is_tertiary_fp[*f as usize]
                                && args.len() == 4
                                && self.int_k(args[0]).map(|k| k.1) == Some(46) =>
                        {
                            let (p, q, c) = (args[1], args[2], args[3]);
                            let absorbed = if c != v && (p == v || q == v) {
                                (p == q) || self.cannot_be_neg_zero(c)
                            } else if c == v && p != v && q != v {
                                p == q
                                    || (self.float_nonneg_info(p, 8).nonneg_zero
                                        && self.float_nonneg_info(q, 8).nonneg_zero)
                                    || const_prod_nonzero_normal(p, q)
                            } else {
                                false
                            };
                            if absorbed {
                                ZSignEdge::Absorb
                            } else if p == v || q == v || c == v {
                                ZSignEdge::Propagate
                            } else {
                                ZSignEdge::Sensitive
                            }
                        }
                        _ => ZSignEdge::Sensitive,
                    };
                    match edge {
                        ZSignEdge::Absorb => {}
                        ZSignEdge::Propagate => prop_sources[j as usize].push(s),
                        ZSignEdge::Sensitive => {
                            mark_sensitive(s, &mut zsign_sensitive, &mut sensitive_work);
                        }
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = blk.term {
                direct_nan_ok[s as usize] = false;
                nan_to_zsign_ok[s as usize] = false;
                mark_sensitive(s, &mut zsign_sensitive, &mut sensitive_work);
            }
        }

        let mut nan_sink_ok: Vec<bool> = (0..n)
            .map(|s| direct_nan_ok[s] && nan_select_users[s].is_empty())
            .collect();
        for _ in 0..2 {
            let next_nan: Vec<bool> = (0..n)
                .map(|s| {
                    direct_nan_ok[s]
                        && nan_select_users[s]
                            .iter()
                            .all(|&sel| nan_sink_ok[sel as usize])
                })
                .collect();
            nan_sink_ok = next_nan;
        }

        while let Some(u) = sensitive_work.pop() {
            for &src in &prop_sources[u as usize] {
                if !zsign_sensitive[src as usize] {
                    zsign_sensitive[src as usize] = true;
                    sensitive_work.push(src);
                }
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut changed = false;
        for (i, f, zsign_only) in candidates {
            if nan_sink_ok[i as usize]
                || ((zsign_only || nan_to_zsign_ok[i as usize]) && !zsign_sensitive[i as usize])
            {
                repl[i as usize] = Some(f);
                changed = true;
            }
        }
        if !changed {
            return false;
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                map_operands(&mut self.insts[p as usize].op, |v| resolve(&repl, v));
            }
            for &i in &blk.body {
                map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b]
                && let Some(Term::CondBr(c, t, f)) = blk.term
            {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        true
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// Reinterprets `v` as `dst_ty` without a new `Bitcast` when it already
    /// has `dst_ty`, is a `Bitcast` from `dst_ty`, or is a safe scalar constant
    /// (preserving the `is_f32_snan` guard on `i32 -> f32`).
    fn try_bitcast_value(&mut self, v: V, dst_ty: Ty) -> Option<V> {
        let from = self.type_of(v);
        if from == dst_ty {
            return Some(v);
        }
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, inner) = self.insts[j as usize].op
            && self.type_of(inner) == dst_ty
        {
            return Some(inner);
        }
        let V::Const(c) = v else { return None };
        let to_float = matches!(self.types[dst_ty.0 as usize], TypeDef::Float);
        let to_half = matches!(self.types[dst_ty.0 as usize], TypeDef::Half);
        let dst_int_bits = self.int_bits(dst_ty);
        match self.consts[c as usize].1 {
            Const::Int(bits)
                if to_float
                    && self.int_bits(from) == Some(32)
                    && !is_f32_snan(bits as u32) =>
            {
                Some(self.f32(bits as u32))
            }
            Const::Int(bits)
                if to_half
                    && self.int_bits(from) == Some(16)
                    && !is_f16_snan(bits as u16) =>
            {
                Some(self.f16(bits as u16))
            }
            Const::Float(bits) if dst_int_bits == Some(32) => {
                Some(self.int_const(dst_ty, i64::from(bits as i32)))
            }
            Const::Half(bits) if dst_int_bits == Some(16) => Some(self.i16(bits)),
            _ => None,
        }
    }

    /// Whether `f` (an `f32` SSA value) is statically proven never to be NaN
    /// (`±Inf` is permitted: `(bits & 0x7FFF_FFFF) <= 0x7F80_0000`).
    fn is_non_nan_f32(&self, v: V, depth: u32) -> bool {
        if let V::Const(c) = v {
            return matches!(
                self.consts.get(c as usize),
                Some((_, Const::Float(bits))) if (bits & 0x7FFF_FFFF) <= 0x7F80_0000
            );
        }
        if self.bounded(v, depth.min(8)).is_some() {
            return true;
        }
        let V::Inst(i) = v else { return false };
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => true,
            Op::Select(_, t, f) => self.is_non_nan_f32(*t, depth) && self.is_non_nan_f32(*f, depth),
            Op::Call(f, args) => {
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return false;
                };
                match (self.funcs[*f as usize].name.as_str(), code, &args[1..]) {
                    ("dx.op.unary.f32", 7, [_]) => true,
                    ("dx.op.unary.f32", 6, [x]) => self.is_non_nan_f32(*x, depth),
                    // IEEE-754-2008 minNum/maxNum returns the non-NaN operand if either is non-NaN.
                    ("dx.op.binary.f32", 35 | 36, [a, b]) => {
                        self.is_non_nan_f32(*a, depth) || self.is_non_nan_f32(*b, depth)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether the 32-bit integer `src` is statically proven to hold the bit
    /// pattern of a non-NaN `f32` (so `(src & 0x7FFF_FFFF) <=u 0x7F80_0000`).
    fn is_non_nan_f32_bits(&self, src: V, depth: u32) -> bool {
        if let Some((32, k)) = self.int_k(src) {
            return ((k as u32) & 0x7FFF_FFFF) <= 0x7F80_0000;
        }
        let V::Inst(j) = src else { return false };
        match self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, f)
                if matches!(self.types[self.type_of(f).0 as usize], TypeDef::Float) =>
            {
                self.is_non_nan_f32(f, 8)
            }
            Op::Select(_, t, f) if depth > 0 => {
                self.is_non_nan_f32_bits(t, depth - 1) && self.is_non_nan_f32_bits(f, depth - 1)
            }
            _ => false,
        }
    }

    /// Matches post-fold 9-op `med3(x, k1, k2)` where `k1 <= k2` are non-NaN f32
    /// constants (`Select(is_nan(x), FMin(lo, k2), FMax(lo, FMin(hi, k2)))` with
    /// `lo = FMin(x, k1)`, `hi = FMax(x, k1)`) and collapses directly to `FMin(hi, k2)`
    /// (bit-exact including `NaN -> k1` and `-0.0/+0.0`).
    fn fold_med3_const_clamp(&self, cond: V, least: V, median: V) -> Option<V> {
        let fbin = |v: V, want: u64| -> Option<(V, V)> {
            let V::Inst(id) = v else { return None };
            let Op::Call(f, args) = &self.insts[id as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name == "dx.op.binary.f32"
                && args.len() == 3
                && self.int_k(args[0]).map(|k| k.1) == Some(want)
            {
                Some((args[1], args[2]))
            } else {
                None
            }
        };
        let (la, lb) = fbin(least, 36)?;
        let (lo, k2) = if self.float_k(lb).is_some_and(|y| !y.is_nan()) {
            (la, lb)
        } else if self.float_k(la).is_some_and(|y| !y.is_nan()) {
            (lb, la)
        } else {
            return None;
        };
        let y = self.float_k(k2)?;
        let (ma, mb) = fbin(median, 35)?;
        let t = if ma == lo {
            mb
        } else if mb == lo {
            ma
        } else {
            return None;
        };
        let (ta, tb) = fbin(t, 36)?;
        let hi = if tb == k2 {
            ta
        } else if ta == k2 {
            tb
        } else {
            return None;
        };
        let (lo_a, lo_b) = fbin(lo, 36)?;
        let (x, k1) = if self.float_k(lo_b).is_some_and(|xk| !xk.is_nan() && xk <= y) {
            (lo_a, lo_b)
        } else if self.float_k(lo_a).is_some_and(|xk| !xk.is_nan() && xk <= y) {
            (lo_b, lo_a)
        } else {
            return None;
        };
        let (hi_a, hi_b) = fbin(hi, 35)?;
        if !((hi_a == x && hi_b == k1) || (hi_a == k1 && hi_b == x)) {
            return None;
        }
        // Verify `cond` is `(bits(x) & 0x7FFF_FFFF) >u 0x7F80_0000`.
        let V::Inst(ci) = cond else { return None };
        let masked = match self.insts[ci as usize].op {
            Op::Cmp(pred::IUGT, a, b) if self.int_k(b) == Some((32, 0x7F80_0000)) => a,
            Op::Cmp(pred::IULT, a, b) if self.int_k(a) == Some((32, 0x7F80_0000)) => b,
            _ => return None,
        };
        let V::Inst(ai) = masked else { return None };
        let Op::Bin(Bin::And, u, v) = self.insts[ai as usize].op else {
            return None;
        };
        let raw_bits = match (self.int_k(u), self.int_k(v)) {
            (None, Some((32, 0x7FFF_FFFF))) => u,
            (Some((32, 0x7FFF_FFFF)), None) => v,
            _ => return None,
        };
        let same_val = match raw_bits {
            V::Inst(bi) if matches!(self.insts[bi as usize].op, Op::Cast(Cast::Bitcast, f) if f == x) => true,
            _ => matches!(x, V::Inst(xi) if matches!(self.insts[xi as usize].op, Op::Cast(Cast::Bitcast, b) if b == raw_bits)),
        };
        same_val.then_some(t)
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(
        &mut self,
        i: u32,
        int_bit: bool,
        v93_opt: bool,
        v94_load_opt: bool,
        v94_mleg_deep: bool,
        select_uses: &[u8],
        changed: &mut bool,
    ) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    _ if int_bit => self.fold_int_bin(i, op, a, b, bits, changed),
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                if let (V::Const(x), V::Const(y)) = (a, b) {
                    let (x, y) = match (&self.consts[x as usize].1, &self.consts[y as usize].1) {
                        (Const::Float(x), Const::Float(y)) => (f32::from_bits(*x), f32::from_bits(*y)),
                        (Const::Half(x), Const::Half(y)) => (f16_to_f32(*x), f16_to_f32(*y)),
                        _ => return None,
                    };
                    let unordered = x.is_nan() || y.is_nan();
                    // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                    // or unordered.
                    let holds = if unordered {
                        p & 8 != 0
                    } else {
                        (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                    };
                    return Some(self.bool(holds));
                }
                // `Frc(x)` for any `x` with `!(x < 0.0)` is strictly `< 1.0` (Sterbenz's
                // Lemma) or `NaN`: ordered `>= 1.0`/`> 1.0` is identically `false`,
                // and unordered `< 1.0`/`<= 1.0` is identically `true`.
                let frc_arg = |v: V| -> Option<V> {
                    let V::Inst(id) = v else { return None };
                    let Op::Call(fn_id, args) = &self.insts[id as usize].op else {
                        return None;
                    };
                    (self.funcs[*fn_id as usize].name == "dx.op.unary.f32"
                        && args.len() == 2
                        && self.int_k(args[0]).map(|k| k.1) == Some(22))
                    .then(|| args[1])
                };
                if let Some(x) = frc_arg(a)
                    && self.float_k(b).is_some_and(|k| !k.is_nan() && k >= 1.0)
                    && self.is_ge_zero_or_nan_f32(x, 8)
                {
                    if matches!(p, pred::OGE | pred::OGT) {
                        return Some(self.bool(false));
                    }
                    if matches!(p, pred::ULT | pred::ULE) {
                        return Some(self.bool(true));
                    }
                }
                if let Some(x) = frc_arg(b)
                    && self.float_k(a).is_some_and(|k| !k.is_nan() && k >= 1.0)
                    && self.is_ge_zero_or_nan_f32(x, 8)
                {
                    if matches!(p, pred::OLE | pred::OLT) {
                        return Some(self.bool(false));
                    }
                    if matches!(p, pred::UGT | pred::UGE) {
                        return Some(self.bool(true));
                    }
                }
                // `LARP_V94_MLEG_DEEP`: `fcmp oeq (FMin(u_pos_normal, v), ±0.0)`
                // -> `fcmp oeq x, +0.0` (stripping outer `FAbs` when `v = FAbs(x)`).
                // Exact under both FTZ=0 and FTZ=1 for all 2^32 f32 values of `v`
                // whenever `u` is strictly positive normal `>= f32::MIN_POSITIVE`.
                if v94_mleg_deep && p == pred::OEQ {
                    let target = if self.float_k(b) == Some(0.0) {
                        Some(a)
                    } else if self.float_k(a) == Some(0.0) {
                        Some(b)
                    } else {
                        None
                    };
                    if let Some(V::Inst(mid)) = target {
                        let fabs_arg = |v: V| -> Option<V> {
                            let V::Inst(id) = v else { return None };
                            let Op::Call(fn_id, args) = &self.insts[id as usize].op else {
                                return None;
                            };
                            (self.funcs[*fn_id as usize].name == "dx.op.unary.f32"
                                && args.len() == 2
                                && self.int_k(args[0]).map(|k| k.1) == Some(6))
                            .then(|| args[1])
                        };
                        let is_pos_normal_arm = |v: V| -> bool {
                            self.is_pos_normal_f32_const(v)
                                || (self.is_nonzero_normal_f32(v, 6)
                                    && self.float_nonneg_info(v, 6).nonneg_zero)
                        };
                        let simplified_x = if let Op::Call(fn_id, args) = &self.insts[mid as usize].op
                            && self.funcs[*fn_id as usize].name == "dx.op.binary.f32"
                            && args.len() == 3
                            && self.int_k(args[0]).map(|k| k.1) == Some(36)
                        {
                            let (u, v) = (args[1], args[2]);
                            if is_pos_normal_arm(u) {
                                Some(fabs_arg(v).unwrap_or(v))
                            } else if is_pos_normal_arm(v) {
                                Some(fabs_arg(u).unwrap_or(u))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(x) = simplified_x {
                            let zero = self.f32(0);
                            self.insts[i as usize].op = Op::Cmp(pred::OEQ, x, zero);
                            *changed = true;
                        }
                    }
                }
                None
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                // Proven non-NaN bit-pattern check: `(bitcast(f) & 0x7FFF_FFFF) >u/<=u 0x7F80_0000`.
                if v93_opt {
                    let nan_cmp = if self.int_k(b) == Some((32, 0x7F80_0000))
                        && matches!(p, pred::IUGT | pred::IULE)
                    {
                        Some((a, p == pred::IULE))
                    } else if self.int_k(a) == Some((32, 0x7F80_0000))
                        && matches!(p, pred::IULT | pred::IUGE)
                    {
                        Some((b, p == pred::IUGE))
                    } else {
                        None
                    };
                    if let Some((x, is_le)) = nan_cmp
                        && let V::Inst(ai) = x
                        && let Op::Bin(Bin::And, u, v) = self.insts[ai as usize].op
                        && let Some(src) = match (self.int_k(u), self.int_k(v)) {
                            (None, Some((32, 0x7FFF_FFFF))) => Some(u),
                            (Some((32, 0x7FFF_FFFF)), None) => Some(v),
                            _ => None,
                        }
                        && self.is_non_nan_f32_bits(src, 4)
                    {
                        return Some(self.bool(is_le));
                    }
                }
                if int_bit {
                    self.fold_int_cmp(i, p, a, b, changed)
                } else {
                    None
                }
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // On a condition's opposite: the operands the other way round.
                let mut inner = false;
                if int_bit {
                    while let Some(x) = self.bool_not(c) {
                        (c, t, f, inner) = (x, f, t, true);
                    }
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                // A bit chosen by a bit: the condition, its opposite, or
                // an `or` or `and` with it.
                if self.int_bits(ty) == Some(1) {
                    if int_bit {
                        // Simplify `t`/`f` under the known value of `c`.
                        if self.bool_not(t) == Some(c) {
                            (t, inner) = (self.bool(false), true);
                        } else if let V::Inst(ti) = t {
                            match self.insts[ti as usize].op {
                                Op::Bin(Bin::And, a, b) if a == c => (t, inner) = (b, true),
                                Op::Bin(Bin::And, a, b) if b == c => (t, inner) = (a, true),
                                Op::Bin(Bin::And, a, b)
                                    if self.bool_not(a) == Some(c)
                                        || self.bool_not(b) == Some(c) =>
                                {
                                    (t, inner) = (self.bool(false), true);
                                }
                                Op::Bin(Bin::Or, a, b) if a == c || b == c => {
                                    return self.rewrite(i, Op::Bin(Bin::Or, c, f), changed);
                                }
                                Op::Bin(Bin::Or, a, b) if self.bool_not(a) == Some(c) => {
                                    (t, inner) = (b, true);
                                }
                                Op::Bin(Bin::Or, a, b) if self.bool_not(b) == Some(c) => {
                                    (t, inner) = (a, true);
                                }
                                _ => {}
                            }
                        }
                        if self.bool_not(f) == Some(c) {
                            (f, inner) = (self.bool(true), true);
                        } else if let V::Inst(fi) = f {
                            match self.insts[fi as usize].op {
                                Op::Bin(Bin::Or, a, b) if a == c => (f, inner) = (b, true),
                                Op::Bin(Bin::Or, a, b) if b == c => (f, inner) = (a, true),
                                Op::Bin(Bin::Or, a, b)
                                    if self.bool_not(a) == Some(c)
                                        || self.bool_not(b) == Some(c) =>
                                {
                                    (f, inner) = (self.bool(true), true);
                                }
                                Op::Bin(Bin::And, a, b) if a == c || b == c => {
                                    return self.rewrite(i, Op::Bin(Bin::And, c, t), changed);
                                }
                                Op::Bin(Bin::And, a, b) if self.bool_not(a) == Some(c) => {
                                    (f, inner) = (b, true);
                                }
                                Op::Bin(Bin::And, a, b) if self.bool_not(b) == Some(c) => {
                                    (f, inner) = (a, true);
                                }
                                _ => {}
                            }
                        }
                        if t == f {
                            return Some(t);
                        }
                        if self.bool_not(t) == Some(f) {
                            return self.rewrite(i, Op::Bin(Bin::Xor, c, f), changed);
                        }
                        if t == c {
                            return self.rewrite(i, Op::Bin(Bin::Or, c, f), changed);
                        }
                        if f == c {
                            return self.rewrite(i, Op::Bin(Bin::And, c, t), changed);
                        }
                    }
                    match (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1)) {
                        (Some(1), Some(0)) => return Some(c),
                        (Some(0), Some(1)) if int_bit => {
                            let yes = self.bool(true);
                            return self.rewrite(i, Op::Bin(Bin::Xor, c, yes), changed);
                        }
                        (Some(1), _) if int_bit => {
                            return self.rewrite(i, Op::Bin(Bin::Or, c, f), changed);
                        }
                        (_, Some(0)) if int_bit => {
                            return self.rewrite(i, Op::Bin(Bin::And, c, t), changed);
                        }
                        (Some(0), None) if int_bit && self.bool_implies(&[], f, c, 3) => {
                            return Some(self.bool(false));
                        }
                        (None, Some(1)) if int_bit && self.bool_implies(&[], c, t, 3) => {
                            return Some(self.bool(true));
                        }
                        _ => {}
                    }
                }
                if matches!(self.types[ty.0 as usize], TypeDef::Float)
                    && crate::emit::mleg_fold_opt()
                    && let Some(prod) = self.fold_legacy_mul_select(c, t, f)
                {
                    return Some(prod);
                }
                if matches!(self.types[ty.0 as usize], TypeDef::Float)
                    && crate::emit::lower::host_float_bits() & 4 != 0
                    && let Some(clamped) = self.fold_med3_const_clamp(c, t, f)
                {
                    return Some(clamped);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if v93_opt {
                            if let Some(v) = self.try_bitcast_value(x, ty) {
                                return Some(v);
                            }
                            // `Bitcast(Select(c, ta, fb))` -> `Select(c, a0, b0)` when both arms
                            // reinterpret cleanly. Always collapse when `a0 == b0`; otherwise
                            // require `si` to be single-use so we never duplicate a live `Select`
                            // (which inflated `be6ce5d8` / `922e1d0e` by +208 insts).
                            if let V::Inst(si) = x
                                && let Op::Select(c, ta, fb) = self.insts[si as usize].op
                                && let (Some(a0), Some(b0)) = (
                                    self.try_bitcast_value(ta, ty),
                                    self.try_bitcast_value(fb, ty),
                                )
                            {
                                if a0 == b0 {
                                    return Some(a0);
                                }
                                if select_uses.get(si as usize).copied().unwrap_or(2) == 1 {
                                    self.insts[i as usize].op = Op::Select(c, a0, b0);
                                    *changed = true;
                                }
                                return None;
                            }
                            return None;
                        }
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        let to_half = matches!(self.types[ty.0 as usize], TypeDef::Half);
                        match self.consts[c as usize].1 {
                            Const::Int(bits)
                                if to_float
                                    && self.int_bits(from) == Some(32)
                                    && !is_f32_snan(bits as u32) =>
                            {
                                Some(self.f32(bits as u32))
                            }
                            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => {
                                Some(self.f16(bits as u16))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            Const::Half(bits) if self.int_bits(ty) == Some(16) => {
                                Some(self.i16(bits))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, ref args) => {
                let (is_bin, is_tert, is_unary_f32) = {
                    let name = self.funcs[f as usize].name.as_str();
                    (
                        name == "dx.op.binary.i32" && args.len() == 3,
                        name == "dx.op.tertiary.i32" && args.len() == 4,
                        name == "dx.op.unary.f32" && args.len() == 2,
                    )
                };
                if is_unary_f32 && v94_mleg_deep {
                    let (op_v, x) = (args[0], args[1]);
                    if self.int_k(op_v).map(|k| k.1) == Some(6) {
                        if let V::Const(c) = x
                            && let Const::Float(bits) = self.consts[c as usize].1
                        {
                            let mag = bits & 0x7fff_ffff;
                            // Strictly `±0.0`, normal finite, or `±Inf`: excludes subnormals
                            // (FTZ-sensitive) and NaNs (sNaN/payload-sensitive).
                            if mag == 0 || (0x0080_0000..=0x7f80_0000).contains(&mag) {
                                return Some(self.f32(mag));
                            }
                        }
                        if self.fabs_identity_f32(x, 6) {
                            return Some(x);
                        }
                        if let V::Inst(si) = x
                            && let Op::Select(_, ta, fb) = self.insts[si as usize].op
                            && let (Some(b1), Some(b2)) = (
                                self.const_f32_bits(ta, 2),
                                self.const_f32_bits(fb, 2),
                            )
                        {
                            let m1 = b1 & 0x7fff_ffff;
                            let m2 = b2 & 0x7fff_ffff;
                            if m1 == m2 && (m1 == 0 || (0x0080_0000..=0x7f80_0000).contains(&m1)) {
                                return Some(self.f32(m1));
                            }
                        }
                    }
                    return None;
                }
                if is_bin {
                    let (op_v, a, b) = (args[0], args[1], args[2]);
                    let (_, op) = self.int_k(op_v)?;
                    if !matches!(op, 37..=40) {
                        return None;
                    }
                    if a == b {
                        return Some(a);
                    }
                    let (ka, kb) = (
                        self.int_k(a).map(|k| k.1 as u32),
                        self.int_k(b).map(|k| k.1 as u32),
                    );
                    if let (Some(x), Some(y)) = (ka, kb) {
                        let r = match op {
                            37 => (x as i32).max(y as i32) as u32,
                            38 => (x as i32).min(y as i32) as u32,
                            39 => x.max(y),
                            _ => x.min(y),
                        };
                        return Some(self.i32(r));
                    }
                    let (abs, dyn_v) = match (ka, kb) {
                        (Some(k), None) => (k, b),
                        (None, Some(k)) => (k, a),
                        _ => return None,
                    };
                    let smin = i32::MIN as u32;
                    let smax = i32::MAX as u32;
                    let folded = match (op, abs) {
                        (37, k) if k == smax => Some(self.i32(smax)),
                        (37, k) if k == smin => Some(dyn_v),
                        (38, k) if k == smin => Some(self.i32(smin)),
                        (38, k) if k == smax => Some(dyn_v),
                        (39, u32::MAX) => Some(self.i32(u32::MAX)),
                        (39, 0) => Some(dyn_v),
                        (40, 0) => Some(self.i32(0)),
                        (40, u32::MAX) => Some(dyn_v),
                        _ => None,
                    };
                    if folded.is_some() {
                        return folded;
                    }
                    if v94_load_opt && op == 40 {
                        if self.u32_max_bound(dyn_v, 8).is_some_and(|hi| hi <= abs) {
                            return Some(dyn_v);
                        }
                        let inner_pair = if let V::Inst(inner_id) = dyn_v
                            && let Op::Call(inner_f, inner_args) = &self.insts[inner_id as usize].op
                            && *inner_f == f
                            && inner_args.len() == 3
                            && self.int_k(inner_args[0]).map(|k| k.1) == Some(40)
                        {
                            match (
                                self.int_k(inner_args[1]).map(|k| k.1 as u32),
                                self.int_k(inner_args[2]).map(|k| k.1 as u32),
                            ) {
                                (Some(k2), None) => Some((inner_args[2], k2)),
                                (None, Some(k2)) => Some((inner_args[1], k2)),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if let Some((x, k2)) = inner_pair {
                            if k2 <= abs {
                                return Some(dyn_v);
                            }
                            let merged = self.i32(abs);
                            self.insts[i as usize].op = Op::Call(f, vec![op_v, x, merged]);
                            *changed = true;
                        }
                    }
                    None
                } else if is_tert {
                    let (op_v, w, off, val) = (args[0], args[1], args[2], args[3]);
                    let (_, op) = self.int_k(op_v)?;
                    if !matches!(op, 51 | 52) {
                        return None;
                    }
                    let (kw, ko, kv) = (
                        self.int_k(w).map(|k| k.1 as u32),
                        self.int_k(off).map(|k| k.1 as u32),
                        self.int_k(val).map(|k| k.1 as u32),
                    );
                    if kw == Some(0) {
                        return Some(self.i32(0));
                    }
                    if let (Some(wk), Some(ok), Some(v)) = (kw, ko, kv)
                        && ok < 32
                        && wk <= 32 - ok
                    {
                        let r = if wk == 32 {
                            v
                        } else if op == 51 {
                            (((v << (32 - wk - ok)) as i32) >> (32 - wk)) as u32
                        } else {
                            (v << (32 - wk - ok)) >> (32 - wk)
                        };
                        return Some(self.i32(r));
                    }
                    None
                } else if int_bit {
                    self.fold_call_int_bits(i, changed)
                } else {
                    None
                }
            }
            // A ballot's words above the host's lanes (WaveLaneCountMax == 32).
            Op::Extract(V::Inst(r), n) if int_bit => {
                let Op::Call(f, _) = self.insts[r as usize].op else {
                    return None;
                };
                (n >= 1
                    && self.funcs[f as usize].name == "dx.op.waveActiveBallot"
                    && host_max_wave() == 32)
                    .then(|| self.k(ty, 32, 0))
            }
            _ => None,
        }
    }

    /// Gives instruction `i` the operation `op` (simpler, of the same value).
    fn rewrite(&mut self, i: u32, op: Op, changed: &mut bool) -> Option<V> {
        self.insts[i as usize].op = op;
        *changed = true;
        None
    }

    /// `x` where `v` is `x ^ true`.
    fn bool_not(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Xor, x, k) | Op::Bin(Bin::Xor, k, x) if self.int_k(k) == Some((1, 1)) => {
                Some(x)
            }
            _ => None,
        }
    }

    /// A bound the 32-bit integer `v` does not pass (`u32::MAX`: none known).
    fn u32_upper_bound(&self, v: V, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return k as u32;
        }
        let (V::Inst(i), Some(depth)) = (v, depth.checked_sub(1)) else {
            return u32::MAX;
        };
        let of = |v: V| self.u32_upper_bound(v, depth);
        match &self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => of(*a).min(of(*b)),
            Op::Bin(Bin::LShr, a, b) => match self.int_k(*b) {
                Some((32, s)) if s < 32 => of(*a) >> s,
                _ => u32::MAX,
            },
            Op::Bin(Bin::Add, a, b) => of(*a).saturating_add(of(*b)),
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(bits) if bits < 32 => mask(bits) as u32,
                _ => u32::MAX,
            },
            Op::Select(_, t, f) => match self.mbcnt_excess(v) {
                Some(x) if of(x) < u32::MAX => of(x).saturating_sub(32),
                _ => of(*t).max(of(*f)),
            },
            Op::Call(f, args) => match (self.funcs[*f as usize].name.as_str(), &args[..]) {
                // UMin
                ("dx.op.binary.i32", [op, a, b]) if self.int_k(*op) == Some((32, 40)) => {
                    of(*a).min(of(*b))
                }
                // (The cache keys on a host of 32 lanes, not on other widths.)
                ("dx.op.waveGetLaneIndex", _) if host_max_wave() == 32 => 31,
                _ => u32::MAX,
            },
            _ => u32::MAX,
        }
    }

    /// How many of the 32-bit integer `v`'s low bits are known zero.
    fn low_zero_bits(&self, v: V) -> u32 {
        let zeros = |k: V| {
            self.int_k(k)
                .map_or(0, |(_, k)| (k as u32).trailing_zeros())
        };
        if self.int_k(v).is_some() {
            return zeros(v);
        }
        let V::Inst(i) = v else { return 0 };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Shl, _, s) => match self.int_k(s) {
                Some((_, s)) if s < 32 => s as u32,
                _ => 0,
            },
            Op::Bin(Bin::Mul | Bin::And, a, b) => zeros(a).max(zeros(b)),
            _ => 0,
        }
    }

    /// `(x, k)` where `v` is `x + k` or `x - (-k)`, `k` a constant of `bits` bits.
    fn split_add_sub_k(&self, bits: u32, v: V) -> Option<(V, u64)> {
        let V::Inst(i) = v else { return None };
        let k = |v: V| self.int_k(v).filter(|k| k.0 == bits).map(|k| k.1);
        match self.insts[i as usize].op {
            Op::Bin(Bin::Add, x, y) => match (k(x), k(y)) {
                (_, Some(k)) => Some((x, k)),
                (Some(k), _) => Some((y, k)),
                _ => None,
            },
            Op::Bin(Bin::Sub, x, y) => Some((x, k(y)?.wrapping_neg())),
            _ => None,
        }
    }

    /// `x` where `v` is `x` at most 32: `UMin(x, 32)` or its select (the
    /// count of a `v_mbcnt` over the low half).
    fn mbcnt_clamped(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let k32 = |v: V| self.int_k(v) == Some((32, 32));
        match &self.insts[i as usize].op {
            Op::Select(c, t, f) => {
                let V::Inst(c) = *c else { return None };
                let Op::Cmp(p, x, k) = self.insts[c as usize].op else {
                    return None;
                };
                let clamped = k32(k)
                    && match p {
                        pred::IUGE => k32(*t) && *f == x,
                        pred::IULT => k32(*f) && *t == x,
                        _ => false,
                    };
                clamped.then_some(x)
            }
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                match &args[..] {
                    [op, a, b] if self.int_k(*op) == Some((32, 40)) && k32(*b) => Some(*a),
                    [op, a, b] if self.int_k(*op) == Some((32, 40)) && k32(*a) => Some(*b),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// `x` where `v` is what `x` passes 32 by, 0 below it (the lane a
    /// `v_mbcnt` over the high half counts to).
    fn mbcnt_excess(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Select(V::Inst(c), t, f) = self.insts[i as usize].op else {
            return None;
        };
        let Op::Cmp(p, x, k) = self.insts[c as usize].op else {
            return None;
        };
        let less = |v: V| {
            let V::Inst(s) = v else { return false };
            matches!(self.insts[s as usize].op,
                Op::Bin(Bin::Sub, a, b) if a == x && self.int_k(b) == Some((32, 32)))
        };
        let zero = |v: V| self.int_k(v) == Some((32, 0));
        let excess = self.int_k(k) == Some((32, 32))
            && match p {
                pred::IULT => zero(t) && less(f),
                pred::IUGE => zero(f) && less(t),
                _ => false,
            };
        excess.then_some(x)
    }

    /// `s` where `v` is `(1 << s) - 1`.
    fn low_mask_of(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Bin(Bin::Sub, shl, one) = self.insts[i as usize].op else {
            return None;
        };
        let V::Inst(shl) = shl else { return None };
        let Op::Bin(Bin::Shl, one2, s) = self.insts[shl as usize].op else {
            return None;
        };
        (self.int_k(one) == Some((32, 1)) && self.int_k(one2) == Some((32, 1))).then_some(s)
    }

    /// Whether `s` is `x & 31`.
    fn is_m31_of(&self, s: V, x: V) -> bool {
        let V::Inst(s) = s else { return false };
        matches!(self.insts[s as usize].op,
            Op::Bin(Bin::And, a, k) if a == x && self.int_k(k) == Some((32, 31)))
    }

    /// [`FOLD`] of an integer operation `i` (`op` of `a` and `b`, of `bits`
    /// bits, not both constants) beyond [`Module::simplify`]'s identities.
    fn fold_int_bin(
        &mut self,
        i: u32,
        op: Bin,
        a: V,
        b: V,
        bits: u32,
        changed: &mut bool,
    ) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
        match (op, ka, kb) {
            (Bin::Sub | Bin::Xor, _, _) if a == b => Some(self.k(ty, bits, 0)),
            (Bin::And | Bin::Or, _, _)
                if bits == 1 && (self.bool_not(a) == Some(b) || self.bool_not(b) == Some(a)) =>
            {
                Some(self.bool(op == Bin::Or))
            }
            // Constants added in a row: one sum.
            (Bin::Add | Bin::Sub, _, Some(k)) | (Bin::Add, Some(k), _) => {
                let (x, k) = match (op, kb) {
                    (Bin::Sub, _) => (a, k.wrapping_neg()),
                    (_, Some(_)) => (a, k),
                    _ => (b, k),
                };
                let (y, inner) = self.split_add_sub_k(bits, x)?;
                let net = inner.wrapping_add(k) & mask(bits);
                if net == 0 {
                    return Some(y);
                }
                let net = self.k(ty, bits, net);
                self.rewrite(i, Op::Bin(Bin::Add, y, net), changed)
            }
            // Unsigned division by a power of two: a shift, a mask.
            (Bin::UDiv, _, Some(k)) if k.is_power_of_two() => {
                let s = self.k(ty, bits, u64::from(k.trailing_zeros()));
                self.rewrite(i, Op::Bin(Bin::LShr, a, s), changed)
            }
            (Bin::URem, _, Some(k)) if k.is_power_of_two() => {
                let m = self.k(ty, bits, k - 1);
                self.rewrite(i, Op::Bin(Bin::And, a, m), changed)
            }
            (Bin::And, _, Some(m)) | (Bin::And, Some(m), _) if bits == 32 => {
                let (x, m_v) = if kb.is_some() { (a, b) } else { (b, a) };
                self.fold_and_mask(i, x, m_v, m as u32, changed)
            }
            // A shift back that drops no bit the shift there kept.
            (Bin::LShr, _, Some(s)) if bits == 32 && s < 32 => {
                let V::Inst(l) = a else { return None };
                let Op::Bin(Bin::Shl, x, s1) = self.insts[l as usize].op else {
                    return None;
                };
                let Some((32, s1)) = self.int_k(s1) else {
                    return None;
                };
                if s1 == 0 || s1 > s || self.u32_upper_bound(x, 4) > u32::MAX >> s1 {
                    return None;
                }
                if s1 == s {
                    return Some(x);
                }
                let s = self.k(ty, 32, s - s1);
                self.rewrite(i, Op::Bin(Bin::LShr, x, s), changed)
            }
            (Bin::Add, None, None) => {
                // The counts of a `v_mbcnt` over both halves: the lane.
                for (lo, hi) in [(a, b), (b, a)] {
                    if let (Some(x), Some(y)) = (self.mbcnt_clamped(lo), self.mbcnt_excess(hi))
                        && x == y
                    {
                        return Some(x);
                    }
                }
                // countbits(c ? 0 : x) + countbits(c ? x : 0): countbits(x).
                let count_of_select = |v: V| -> Option<(u32, V, V, V, bool)> {
                    let V::Inst(n) = v else { return None };
                    let Op::Call(f, args) = &self.insts[n as usize].op else {
                        return None;
                    };
                    let &[op, V::Inst(s)] = &args[..] else {
                        return None;
                    };
                    if self.funcs[*f as usize].name != "dx.op.unaryBits.i32"
                        || self.int_k(op) != Some((32, 31))
                    {
                        return None;
                    }
                    let Op::Select(c, t, e) = self.insts[s as usize].op else {
                        return None;
                    };
                    if self.int_k(t) == Some((32, 0)) {
                        Some((*f, op, c, e, false))
                    } else if self.int_k(e) == Some((32, 0)) {
                        Some((*f, op, c, t, true))
                    } else {
                        None
                    }
                };
                let (Some((f, op, c, x, on)), Some((_, _, c2, x2, on2))) =
                    (count_of_select(a), count_of_select(b))
                else {
                    return None;
                };
                if c != c2 || x != x2 || on == on2 {
                    return None;
                }
                self.rewrite(i, Op::Call(f, vec![op, x]), changed)
            }
            _ => None,
        }
    }

    /// [`FOLD`] of `i`, `x & m` with the constant `m_v` (`m`, neither 0 nor
    /// all ones).
    fn fold_and_mask(&mut self, i: u32, x: V, m_v: V, m: u32, changed: &mut bool) -> Option<V> {
        if m == 0 || m == u32::MAX {
            return None;
        }
        // ((y << s) >> s) & m, with no bit of m above 32 - s: y & m.
        if let V::Inst(l) = x
            && let Op::Bin(Bin::LShr, shl, s) = self.insts[l as usize].op
            && let Some((32, s)) = self.int_k(s)
            && (1..32).contains(&s)
            && let V::Inst(shl) = shl
            && let Op::Bin(Bin::Shl, y, s2) = self.insts[shl as usize].op
            && self.int_k(s2) == Some((32, s))
            && m >> (32 - s) == 0
        {
            return self.rewrite(i, Op::Bin(Bin::And, y, m_v), changed);
        }
        // High-bits alignment mask (`m = !(2^k - 1)`, e.g. `-4`, `-8`, `-16`):
        // if the low `k` bits of `x` are already provably zero, `x & m == x`
        // for all 2^32 values.
        let low_cleared = !m;
        if low_cleared != 0
            && low_cleared.wrapping_add(1).is_power_of_two()
            && self.even_low_bits(x, 8) >= low_cleared.count_ones()
        {
            return Some(x);
        }
        // The low bits alone, of a value with no other.
        if !m.wrapping_add(1).is_power_of_two() {
            return None;
        }
        if self.u32_upper_bound(x, 4) <= m {
            return Some(x);
        }
        // Of a sum with a term whose low bits are zero: the other term's.
        let V::Inst(s) = x else { return None };
        let Op::Bin(Bin::Add, y, z) = self.insts[s as usize].op else {
            return None;
        };
        let low = (m + 1).trailing_zeros();
        let rest = if self.low_zero_bits(y) >= low {
            z
        } else if self.low_zero_bits(z) >= low {
            y
        } else {
            return None;
        };
        if self.u32_upper_bound(rest, 4) <= m {
            return Some(rest);
        }
        self.rewrite(i, Op::Bin(Bin::And, rest, m_v), changed)
    }

    /// [`FOLD`] of the integer comparison `i` (`p` of `a` and `b`) beyond
    /// [`Module::simplify`]'s.
    fn fold_int_cmp(&mut self, i: u32, p: u8, a: V, b: V, changed: &mut bool) -> Option<V> {
        // Of a value below the constant it is compared with (either side).
        if let Some((32, k)) = self.int_k(b)
            && self.u32_upper_bound(a, 4) < k as u32
        {
            match p {
                pred::IULT | pred::IULE | pred::NE => return Some(self.bool(true)),
                pred::IUGE | pred::IUGT | pred::EQ => return Some(self.bool(false)),
                _ => {}
            }
        }
        if let Some((32, k)) = self.int_k(a)
            && self.u32_upper_bound(b, 4) < k as u32
        {
            match p {
                pred::IUGT | pred::IUGE | pred::NE => return Some(self.bool(true)),
                pred::IULT | pred::IULE | pred::EQ => return Some(self.bool(false)),
                _ => {}
            }
        }
        if !matches!(p, pred::EQ | pred::NE) {
            return None;
        }
        for (x, k_v) in [(a, b), (b, a)] {
            let (Some((_, k)), V::Inst(xi)) = (self.int_k(k_v), x) else {
                continue;
            };
            // countbits(y) and UMin(y, nonzero) are zero where y is.
            if k == 0
                && let Op::Call(f, args) = &self.insts[xi as usize].op
            {
                let name = self.funcs[*f as usize].name.as_str();
                let nonzero = |v: V| self.int_k(v).is_some_and(|k| k.1 != 0);
                let y = match (name, &args[..]) {
                    ("dx.op.unaryBits.i32", &[op, y]) if self.int_k(op) == Some((32, 31)) => {
                        Some(y)
                    }
                    ("dx.op.binary.i32", &[op, y, n]) if self.int_k(op) == Some((32, 40)) => {
                        if nonzero(n) {
                            Some(y)
                        } else {
                            nonzero(y).then_some(n)
                        }
                    }
                    _ => None,
                };
                if let Some(y) = y {
                    return self.rewrite(i, Op::Cmp(p, y, k_v), changed);
                }
            }
            // A select of two constants compared with a constant: its
            // condition, the opposite, or a constant.
            if let Op::Select(c, t, f) = self.insts[xi as usize].op
                && let (Some((_, kt)), Some((_, kf))) = (self.int_k(t), self.int_k(f))
                && self.int_bits(self.type_of(c)) == Some(1)
            {
                let eq = p == pred::EQ;
                return match (k == kt, k == kf) {
                    (true, false) | (false, true) if eq == (k == kt) => Some(c),
                    (true, false) | (false, true) => {
                        let yes = self.bool(true);
                        self.rewrite(i, Op::Bin(Bin::Xor, c, yes), changed)
                    }
                    (false, false) => Some(self.bool(!eq)),
                    (true, true) => None,
                };
            }
        }
        None
    }

    /// [`FOLD`] of `dx.op` bit/unary integer calls on constants and bit counts of masks.
    fn fold_call_int_bits(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let k = |v: V| self.int_k(v).filter(|k| k.0 == 32).map(|k| k.1 as u32);
        let r = match (name, &args[..]) {
            // Countbits, FirstbitLo (-1 for none).
            ("dx.op.unaryBits.i32", &[op, x]) => match (k(op), k(x)) {
                (Some(31), Some(x)) => Some(x.count_ones()),
                (Some(32), Some(0)) => Some(u32::MAX),
                (Some(32), Some(x)) => Some(x.trailing_zeros()),
                (Some(31), None) => return self.fold_count_of_mask(i, x, changed),
                _ => None,
            },
            // Bfrev.
            ("dx.op.unary.i32", &[op, x]) if k(op) == Some(30) => k(x).map(u32::reverse_bits),
            _ => None,
        };
        r.map(|r| self.k(ty, 32, u64::from(r)))
    }

    /// [`FOLD`] of `i`, countbits(`x`): of `(1 << s) - 1` with `s` below
    /// 32, `s`; of such a mask that is all ones from `s` = 32 on, `s`
    /// clamped to 32 (`v_mbcnt`).
    fn fold_count_of_mask(&mut self, i: u32, x: V, changed: &mut bool) -> Option<V> {
        if let Some(s) = self.low_mask_of(x) {
            let below_32 = match s {
                V::Inst(m) => matches!(self.insts[m as usize].op,
                    Op::Bin(Bin::And, _, k) if self.int_k(k) == Some((32, 31))),
                _ => false,
            };
            return (below_32 || self.u32_upper_bound(s, 4) < 32).then_some(s);
        }
        let V::Inst(sel) = x else { return None };
        let Op::Select(c, t, f) = self.insts[sel as usize].op else {
            return None;
        };
        let V::Inst(cmp) = c else { return None };
        let Op::Cmp(p, s, k32) = self.insts[cmp as usize].op else {
            return None;
        };
        if self.int_k(k32) != Some((32, 32)) {
            return None;
        }
        let ones = |v: V| self.int_k(v) == Some((32, 0xffff_ffff));
        let mask_of_s = |v: V| {
            self.low_mask_of(v)
                .is_some_and(|m| m == s || self.is_m31_of(m, s))
        };
        let op = match p {
            pred::IUGE if ones(t) && mask_of_s(f) => Op::Select(c, k32, s),
            pred::IULT if ones(f) && mask_of_s(t) => Op::Select(c, s, k32),
            _ => return None,
        };
        self.rewrite(i, op, changed)
    }

    /// What kind of instruction `i` is for merging.
    pub(crate) fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored (walk
                // arbitrarily deep GEP chains).
                let mut cur = *p;
                for _ in 0..=self.insts.len() {
                    match cur {
                        V::Global(g)
                            if self.globals[g as usize].init.is_some()
                                && !self.globals[g as usize].mutable =>
                        {
                            return Effect::Pure;
                        }
                        V::Inst(g) => match &self.insts[g as usize].op {
                            Op::Gep(_, base, _) => cur = *base,
                            _ => break,
                        },
                        _ => break,
                    }
                }
                Effect::Reads
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, args) => {
                if self.pure_reads.contains(&i) {
                    return Effect::Pure;
                }
                let effect = effects[*f as usize];
                if effect == Effect::Pure
                    && self.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy")
                    && args.get(2).is_none_or(|&row| self.int_k(row).is_none())
                {
                    Effect::Reads
                } else {
                    effect
                }
            }
        }
    }

    /// Whether `ty` is an indivisible scalar leaf (never a struct/array aggregate).
    fn is_scalar_ty(&self, ty: Ty) -> bool {
        matches!(
            self.types[ty.0 as usize],
            TypeDef::Int(_) | TypeDef::Half | TypeDef::Float | TypeDef::Double | TypeDef::Ptr(..)
        )
    }

    /// Whether `p` is a provably in-bounds constant pointer to a scalar of
    /// type `val_ty` inside an immutable constant global (safe to load
    /// speculatively during [`LICM`]).
    fn is_in_bounds_const_global_ptr(&self, mut v: V, val_ty: Ty) -> bool {
        let mut hops: Vec<(Ty, Ty, Vec<V>)> = Vec::new();
        for _ in 0..=self.insts.len() {
            match v {
                V::Global(g) => {
                    let global = &self.globals[g as usize];
                    if global.init.is_none() || global.mutable {
                        return false;
                    }
                    let mut cur_ty = global.ty;
                    let g_space = global.space;
                    let mut path: Vec<u64> = Vec::new();
                    let mut parent_array_len: Option<u32> = None;
                    for (gep_ty, res_ty, idx) in hops.into_iter().rev() {
                        if gep_ty != cur_ty || idx.is_empty() {
                            return false;
                        }
                        let mut consts = Vec::with_capacity(idx.len());
                        for ix in idx {
                            let Some((bits, k)) = self.int_k(ix) else {
                                return false;
                            };
                            if bits == 0 {
                                return false;
                            }
                            consts.push(signed(bits, k));
                        }
                        let s0 = consts[0];
                        if s0 != 0 {
                            let (Some(len), Some(last)) = (parent_array_len, path.last_mut())
                            else {
                                return false;
                            };
                            let next = i128::from(*last) + i128::from(s0);
                            if next < 0 || next >= i128::from(len) {
                                return false;
                            }
                            *last = next as u64;
                        }
                        for &s in &consts[1..] {
                            if s < 0 {
                                return false;
                            }
                            match &self.types[cur_ty.0 as usize] {
                                TypeDef::Array(len, elem) if (s as u64) < u64::from(*len) => {
                                    path.push(s as u64);
                                    parent_array_len = Some(*len);
                                    cur_ty = *elem;
                                }
                                TypeDef::Struct(_, fields) if (s as u64) < fields.len() as u64 => {
                                    path.push(s as u64);
                                    parent_array_len = None;
                                    cur_ty = fields[s as usize];
                                }
                                _ => return false,
                            }
                        }
                        if !matches!(
                            self.types[res_ty.0 as usize],
                            TypeDef::Ptr(pt, sp) if pt == cur_ty && sp == g_space
                        ) {
                            return false;
                        }
                    }
                    return self.is_scalar_ty(cur_ty) && cur_ty == val_ty;
                }
                V::Inst(id) => {
                    let inst = &self.insts[id as usize];
                    let Op::Gep(gep_ty, base, idx) = &inst.op else {
                        return false;
                    };
                    hops.push((*gep_ty, inst.ty, idx.clone()));
                    v = *base;
                }
                _ => return false,
            }
        }
        false
    }

    /// Whether `h` is statically proven to be a read-only SRV/CBV handle (never
    /// a UAV and never the `SLOT_MEMORY` root SRV that aliases writable memory).
    fn is_ro_handle(&self, h: V) -> bool {
        let V::Inst(id) = h else { return false };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        match self.funcs[*f as usize].name.as_str() {
            "dx.op.annotateHandle" => {
                let Some(&V::Const(props)) = args.get(2) else {
                    return false;
                };
                let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                    return false;
                };
                let Some(&kind_c) = fields.first() else {
                    return false;
                };
                if !matches!(
                    self.int_k(V::Const(kind_c)),
                    Some((32, k)) if (k & 0x7000) == 0 && (1..=13).contains(&(k & 0xff))
                ) {
                    return false;
                }
                if let Some(&V::Inst(inner)) = args.get(1)
                    && let Op::Call(inner_f, _) = &self.insts[inner as usize].op
                    && self.funcs[*inner_f as usize].name == "dx.op.createHandleFromBinding"
                {
                    return self.is_ro_handle(V::Inst(inner));
                }
                true
            }
            "dx.op.createHandleFromBinding" => {
                let Some(&V::Const(bind)) = args.get(1) else {
                    return false;
                };
                let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                    return false;
                };
                let Some(&class_c) = fields.get(3) else {
                    return false;
                };
                if !matches!(self.int_k(V::Const(class_c)), Some((_, 0 | 2))) {
                    return false;
                }
                let is_slot_memory = matches!(
                    (
                        fields.first().and_then(|&c| self.int_k(V::Const(c))),
                        fields.get(1).and_then(|&c| self.int_k(V::Const(c))),
                        fields.get(2).and_then(|&c| self.int_k(V::Const(c))),
                    ),
                    (Some((_, lo)), Some((_, hi)), Some((_, space)))
                        if space == u64::from(ROOT_CBV_SPACE)
                            && lo <= u64::from(SLOT_MEMORY)
                            && u64::from(SLOT_MEMORY) <= hi
                );
                !is_slot_memory
            }
            _ => false,
        }
    }

    fn natural_loops(&self, tree: &Tree) -> Vec<NaturalLoop> {
        let mut latches_by_header: HashMap<usize, Vec<usize>> = HashMap::new();
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if dominates(&tree.idom, s, b) {
                    latches_by_header.entry(s).or_default().push(b);
                }
            }
        }
        let n_blocks = self.blocks.len();
        let mut loops: Vec<NaturalLoop> = Vec::with_capacity(latches_by_header.len());
        for (header, latches) in latches_by_header {
            if header == 0 {
                continue;
            }
            let mut in_loop = vec![false; n_blocks];
            in_loop[header] = true;
            let mut work = Vec::new();
            for latch in latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let size = in_loop.iter().filter(|&&x| x).count();
            loops.push(NaturalLoop {
                header,
                in_loop,
                size,
            });
        }
        loops.sort_by_key(|l| (l.size, l.header));
        loops
    }

    fn can_hoist(
        &self,
        effects: &[Effect],
        i: u32,
        guaranteed: bool,
        loop_has_no_writes: bool,
        v94_load_opt: bool,
        ff: &FixedFuncs,
    ) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(Bin::UDiv | Bin::URem, _, rhs) => {
                self.int_k(*rhs).is_some_and(|(_, k)| k != 0)
            }
            Op::Bin(Bin::SDiv, _, rhs) => self
                .int_k(*rhs)
                .is_some_and(|(bits, k)| k != 0 && signed(bits, k) != -1),
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => true,
            Op::Load(p) => {
                self.class(effects, i) == Effect::Pure
                    && (guaranteed
                        || self.is_in_bounds_const_global_ptr(*p, self.insts[i as usize].ty))
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                // Never hoist implicit quad-derivative, eval, or lane/wave intrinsics
                // out of loops (even if declared ReadNone).
                if name.starts_with("deriv")
                    || name.starts_with("calculateLOD")
                    || name.starts_with("eval")
                    || name.starts_with("wave")
                    || name.starts_with("quad")
                {
                    return false;
                }
                let class = self.class(effects, i);
                if class == Effect::Reads {
                    if !guaranteed {
                        return false;
                    }
                    // Host root tables (`SLOT_TABLES`/`SLOT_SHIFTS`/`SLOT_STRIDES`/
                    // `SLOT_CODE_TABLE*`) are strictly immutable to shaders, so a
                    // guaranteed header read can hoist even when the loop body writes
                    // to other resources/TGSM/ray queries.
                    if v94_load_opt && self.fixed_read(i, false, ff) {
                        return true;
                    }
                    if !loop_has_no_writes {
                        return false;
                    }
                    if name.starts_with("cbufferLoad") {
                        return true;
                    }
                    if name.starts_with("rawBufferLoad")
                        || name.starts_with("bufferLoad")
                        || name.starts_with("textureLoad")
                    {
                        return args.get(1).is_some_and(|&h| self.is_ro_handle(h));
                    }
                    return false;
                }
                if class != Effect::Pure {
                    return false;
                }
                if guaranteed {
                    return true;
                }
                if Self::is_speculatable_pure_call(name) {
                    return true;
                }
                let cbuf_lvl = crate::emit::licm_cbuf();
                (cbuf_lvl >= 1
                    && name.starts_with("cbufferLoadLegacy")
                    && args.get(2).is_some_and(|&ix| self.int_k(ix).is_some()))
                    || (cbuf_lvl >= 2 && name == "createHandleFromBinding")
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => false,
        }
    }

    fn operands_invariant(
        &self,
        i: u32,
        in_loop: &[bool],
        def_block: &[usize],
        idom: &[usize],
        dom_target: usize,
    ) -> bool {
        let mut ok = true;
        for_each_operand(&self.insts[i as usize].op, |v| {
            if let V::Inst(op) = v {
                let b = def_block[op as usize];
                if b == usize::MAX || in_loop[b] || !dominates(idom, b, dom_target) {
                    ok = false;
                }
            }
        });
        ok
    }

    fn split_preheader(
        &mut self,
        entry_pred: usize,
        header: usize,
        tree: &mut Tree,
        loops: &mut [NaturalLoop],
        cur_idx: usize,
    ) -> usize {
        let ph = self.new_block();
        self.blocks[ph].term = Some(Term::Br(header));
        match self.blocks[entry_pred].term {
            Some(Term::CondBr(c, t, f)) => {
                let t = if t == header { ph } else { t };
                let f = if f == header { ph } else { f };
                self.blocks[entry_pred].term = Some(Term::CondBr(c, t, f));
            }
            _ => unreachable!("split_preheader called on non-CondBr predecessor"),
        }
        for n in 0..self.blocks[header].phis.len() {
            let p = self.blocks[header].phis[n];
            if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                for (_, from) in incoming {
                    if *from == entry_pred {
                        *from = ph;
                    }
                }
            }
        }
        tree.idom.push(entry_pred);
        tree.idom[header] = ph;
        tree.preds.push(vec![entry_pred]);
        for p in &mut tree.preds[header] {
            if *p == entry_pred {
                *p = ph;
            }
        }
        tree.children.push(vec![header]);
        for c in &mut tree.children[entry_pred] {
            if *c == header {
                *c = ph;
            }
        }
        if let Some(pos) = tree.order.iter().position(|&b| b == header) {
            tree.order.insert(pos, ph);
        }
        for (k, lp) in loops.iter_mut().enumerate() {
            let in_outer = k != cur_idx && lp.in_loop[entry_pred] && lp.in_loop[header];
            lp.in_loop.push(in_outer);
            if in_outer {
                lp.size += 1;
            }
        }
        ph
    }

    /// Computes exact SSA live-in value counts for every block in `self`,
    /// indexing only cross-block SSA values so bitsets stay compact even on
    /// 60k-instruction shaders.
    fn block_live_in_counts(&self, tree: &Tree, def_block: &[usize]) -> Vec<usize> {
        let nb = self.blocks.len();
        let ni = self.insts.len();
        let mut slot = vec![usize::MAX; ni];
        let mut num_cross = 0usize;
        let mark = |v: V, slot: &mut [usize], num_cross: &mut usize| {
            if let V::Inst(id) = v {
                let u = id as usize;
                if u < def_block.len() && def_block[u] != usize::MAX && slot[u] == usize::MAX {
                    slot[u] = *num_cross;
                    *num_cross += 1;
                }
            }
        };

        for &b in &tree.order {
            let blk = &self.blocks[b];
            for &i in &blk.phis {
                mark(V::Inst(i), &mut slot, &mut num_cross);
                if let Op::Phi(inc) = &self.insts[i as usize].op {
                    for &(v, _) in inc {
                        mark(v, &mut slot, &mut num_cross);
                    }
                }
            }
            for &i in &blk.body {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(id) = v
                        && (id as usize) < def_block.len()
                        && def_block[id as usize] != b
                    {
                        mark(v, &mut slot, &mut num_cross);
                    }
                });
            }
            if let Some(Term::CondBr(c, ..)) = blk.term
                && let V::Inst(id) = c
                && (id as usize) < def_block.len()
                && def_block[id as usize] != b
            {
                mark(c, &mut slot, &mut num_cross);
            }
        }

        if num_cross == 0 {
            return vec![0; nb];
        }

        let words = num_cross.div_ceil(64);
        let mut uses = vec![0u64; nb * words];
        let mut defs = vec![0u64; nb * words];
        let mut phi_defs = vec![0u64; nb * words];
        let mut phi_edge_uses: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        let set_bit = |buf: &mut [u64], b: usize, idx: usize| {
            buf[b * words + (idx >> 6)] |= 1u64 << (idx & 63);
        };

        for &b in &tree.order {
            let blk = &self.blocks[b];
            for &i in &blk.phis {
                let s = slot[i as usize];
                if s != usize::MAX {
                    set_bit(&mut phi_defs, b, s);
                }
                if let Op::Phi(inc) = &self.insts[i as usize].op {
                    for &(v, pred) in inc {
                        if let V::Inst(id) = v {
                            let s = slot[id as usize];
                            if s != usize::MAX {
                                phi_edge_uses.entry((pred, b)).or_default().push(s);
                            }
                        }
                    }
                }
            }
            for &i in &blk.body {
                let ds = slot[i as usize];
                if ds != usize::MAX {
                    set_bit(&mut defs, b, ds);
                }
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(id) = v
                        && def_block[id as usize] != b
                    {
                        let s = slot[id as usize];
                        if s != usize::MAX {
                            set_bit(&mut uses, b, s);
                        }
                    }
                });
            }
            if let Some(Term::CondBr(c, ..)) = blk.term
                && let V::Inst(id) = c
                && def_block[id as usize] != b
            {
                let s = slot[id as usize];
                if s != usize::MAX {
                    set_bit(&mut uses, b, s);
                }
            }
        }

        let mut live_in = vec![0u64; nb * words];
        let mut out_tmp = vec![0u64; words];
        for _ in 0..64 {
            let mut changed = false;
            for &b in tree.order.iter().rev() {
                out_tmp.fill(0);
                for &s in successors(self.blocks[b].term).iter() {
                    let s_off = s * words;
                    for w in 0..words {
                        out_tmp[w] |= live_in[s_off + w] & !phi_defs[s_off + w];
                    }
                    if let Some(edge_slots) = phi_edge_uses.get(&(b, s)) {
                        for &idx in edge_slots {
                            out_tmp[idx >> 6] |= 1u64 << (idx & 63);
                        }
                    }
                }
                let b_off = b * words;
                for w in 0..words {
                    let new_w = uses[b_off + w] | (out_tmp[w] & !defs[b_off + w]) | phi_defs[b_off + w];
                    if new_w != live_in[b_off + w] {
                        live_in[b_off + w] = new_w;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let mut counts = vec![0usize; nb];
        for &b in &tree.order {
            let b_off = b * words;
            counts[b] = live_in[b_off..b_off + words]
                .iter()
                .map(|w| w.count_ones() as usize)
                .sum();
        }
        counts
    }

    /// Peak per-block SSA live-in count across all reachable blocks in `tree`.
    fn peak_live_in(&self, tree: &Tree) -> usize {
        if self.blocks.len() < 2 || self.insts.is_empty() {
            return 0;
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }
        self.block_live_in_counts(tree, &def_block)
            .into_iter()
            .max()
            .unwrap_or(0)
    }

    /// High-pressure `LanePairs` shaders (`paired == true` and `peak_live_in >= 220`,
    /// e.g. `CS_ShadowRenderTiledCascadesCB` `be6ce5d8` at `live_in = 271`, `pk32 = 251`)
    /// sit right on Blackwell's 255-VGPR hardware spill cliff; skipping `v94_mleg_deep`
    /// prevents extra Shared/Local memory spills while keeping all normal and smaller
    /// `LanePairs` shaders (`804b342c`, `0bb64e3e`, etc.) fully enabled.
    const MLEG_DEEP_PAIRED_LIVE_IN_CAP: usize = 220;

    /// Skip cross-block CSE of cheap 1-cycle float zero tests (`fcmp oeq x, ±0.0`,
    /// such as those canonicalized by `v94_mleg_deep`) when `paired == true` or
    /// `peak_live_in >= 140` so NVIDIA's 7 hardware predicate registers (`P0..P6`)
    /// are not overflowed across dozens of basic blocks while keeping regular
    /// `EXEC`/branch comparisons eligible for cross-block CSE.
    const CMP_CROSS_CSE_LIVE_IN_CAP: usize = 140;

    pub(super) fn skip_paired_mleg_deep(&self) -> bool {
        if !self.paired || self.blocks.len() < 2 {
            return false;
        }
        let tree = self.dominator_tree();
        self.peak_live_in(&tree) >= Self::MLEG_DEEP_PAIRED_LIVE_IN_CAP
    }

    /// [`LICM`]: hoists pure, non-trapping loop-invariant instructions out of
    /// natural loops (innermost first) to their dominating preheader, bounded
    /// by loop body peak SSA live-in register-pressure caps.
    fn licm(
        &mut self,
        licm_cheap: &mut HashMap<usize, usize>,
        licm_live_added: &mut HashMap<usize, usize>,
    ) -> bool {
        /// Skip LICM hoisting on loops whose peak body/preheader live-in is
        /// already `>= 140` SSA values so Blackwell occupancy / 255-VGPR spill
        /// thresholds are respected (including outer loops wrapping dense inner loops).
        const LICM_LIVE_IN_CAP: usize = 140;
        /// Cap net newly live-across values hoisted out of any single loop across
        /// all optimisation rounds (preserves FinalGather's +16 win while blocking
        /// +40 spill explosions like `CS_Gather_Classified_0`).
        const LICM_MAX_HOIST_LIVE_PER_LOOP: usize = 16;

        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let ff = self.fixed_funcs();
        let v94_load_opt = crate::emit::v94_load_opt();
        let mut tree = self.dominator_tree();
        let mut loops = self.natural_loops(&tree);
        if loops.is_empty() {
            return false;
        }

        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }
        let live_in_counts = self.block_live_in_counts(&tree, &def_block);

        let mut in_loop_uses = vec![0u32; self.insts.len()];
        let mut touched_uses: Vec<u32> = Vec::new();
        let mut hoisted_in_loop = vec![false; self.insts.len()];
        let mut touched_hoisted: Vec<u32> = Vec::new();
        let mut op_counts: Vec<(u32, u32)> = Vec::new();

        let mut any_changed = false;
        for idx in 0..loops.len() {
            let header = loops[idx].header;
            let outside_preds: Vec<usize> = tree.preds[header]
                .iter()
                .copied()
                .filter(|&p| !loops[idx].in_loop[p])
                .collect();
            if outside_preds.len() != 1 {
                continue;
            }
            let entry_pred = outside_preds[0];
            let loop_blocks: Vec<usize> = tree
                .order
                .iter()
                .copied()
                .filter(|&b| loops[idx].in_loop[b])
                .collect();
            // Measure peak live-in across the entire loop body (including any
            // nested inner loops) AND the entry predecessor: hoisting out of an
            // outer loop extends a value's live range across every block inside
            // it, so an outer loop with low header live-in can still spill a
            // high-pressure inner loop (e.g. `CS_Gather_Classified_0`).
            let base_live = loop_blocks
                .iter()
                .map(|&lb| live_in_counts.get(lb).copied().unwrap_or(0))
                .chain(std::iter::once(
                    live_in_counts.get(entry_pred).copied().unwrap_or(0),
                ))
                .max()
                .unwrap_or(0);
            let prev_added = *licm_live_added.get(&header).unwrap_or(&0);
            if base_live >= LICM_LIVE_IN_CAP || prev_added >= LICM_MAX_HOIST_LIVE_PER_LOOP {
                continue;
            }
            let live_budget = (LICM_LIVE_IN_CAP - base_live)
                .min(LICM_MAX_HOIST_LIVE_PER_LOOP - prev_added);
            let mut preheader = match self.blocks[entry_pred].term {
                Some(Term::Br(t)) if t == header => Some(entry_pred),
                Some(Term::CondBr(_, t, f)) if (t == header) != (f == header) => None,
                _ => continue,
            };

            let mut guaranteed_blocks = vec![false; self.blocks.len()];
            let mut cur = header;
            loop {
                if guaranteed_blocks[cur] {
                    break;
                }
                guaranteed_blocks[cur] = true;
                let has_barrier_exit = self.blocks[cur].body.iter().any(|&inst_id| {
                    matches!(self.insts[inst_id as usize].op, Op::Call(f, _)
                        if effects[f as usize] == Effect::Writes
                            && licm_write_kind(&self.funcs[f as usize]) == LicmWriteKind::All)
                });
                if has_barrier_exit {
                    break;
                }
                match self.blocks[cur].term {
                    Some(Term::Br(next))
                        if loops[idx].in_loop[next]
                            && next != header
                            && tree.preds[next].len() == 1
                            && tree.preds[next][0] == cur =>
                    {
                        cur = next;
                    }
                    _ => break,
                }
            }
            let loop_has_no_writes = !loop_blocks.iter().any(|&lb| {
                self.blocks[lb].body.iter().any(|&inst_id| {
                    match &self.insts[inst_id as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                        _ => false,
                    }
                })
            });

            // Count exact in-loop uses for every SSA value so we track the true
            // net live-across register increase (intermediate hoisted chains whose
            // in-loop uses drop to 0 cancel out rather than consuming budget).
            for &u in &touched_uses {
                in_loop_uses[u as usize] = 0;
            }
            touched_uses.clear();
            for &u in &touched_hoisted {
                hoisted_in_loop[u as usize] = false;
            }
            touched_hoisted.clear();
            let mut bump_use = |v: V| {
                if let V::Inst(id) = v {
                    let u = id as usize;
                    if u < in_loop_uses.len() {
                        if in_loop_uses[u] == 0 {
                            touched_uses.push(id);
                        }
                        in_loop_uses[u] += 1;
                    }
                }
            };
            for &lb in &loop_blocks {
                for &i in self.blocks[lb].phis.iter().chain(&self.blocks[lb].body) {
                    for_each_operand(&self.insts[i as usize].op, &mut bump_use);
                }
                if let Some(Term::CondBr(c, ..)) = self.blocks[lb].term {
                    bump_use(c);
                }
            }

            const MAX_CHEAP_HOIST: usize = 32;
            let hoisted_cheap = licm_cheap.entry(header).or_insert(0);
            let mut hoisted_live: usize = 0;
            loop {
                let mut round_changed = false;
                for &b in &loop_blocks {
                    let mut guaranteed = guaranteed_blocks[b];
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        if let Op::Call(f, _) = self.insts[i as usize].op
                            && effects[f as usize] == Effect::Writes
                            && licm_write_kind(&self.funcs[f as usize]) == LicmWriteKind::All
                        {
                            guaranteed = false;
                        }
                        let dom_target = preheader.unwrap_or(entry_pred);
                        let is_expensive =
                            matches!(self.insts[i as usize].op, Op::Call(..) | Op::Load(..));
                        let under_budget = is_expensive || *hoisted_cheap < MAX_CHEAP_HOIST;
                        if under_budget
                            && self.can_hoist(
                                &effects,
                                i,
                                guaranteed,
                                loop_has_no_writes,
                                v94_load_opt,
                                &ff,
                            )
                            && self.operands_invariant(
                                i,
                                &loops[idx].in_loop,
                                &def_block,
                                &tree.idom,
                                dom_target,
                            )
                        {
                            op_counts.clear();
                            for_each_operand(&self.insts[i as usize].op, |v| {
                                if let V::Inst(u) = v {
                                    if let Some(entry) = op_counts.iter_mut().find(|(id, _)| *id == u) {
                                        entry.1 += 1;
                                    } else {
                                        op_counts.push((u, 1));
                                    }
                                }
                            });
                            let freed: isize = op_counts
                                .iter()
                                .filter(|&&(u, cnt)| {
                                    (u as usize) < hoisted_in_loop.len()
                                        && hoisted_in_loop[u as usize]
                                        && in_loop_uses[u as usize] > 0
                                        && in_loop_uses[u as usize] <= cnt
                                })
                                .count() as isize;
                            let added: isize = if in_loop_uses[i as usize] > 0 { 1 } else { 0 };
                            let next_live = hoisted_live as isize + added - freed;
                            if next_live > live_budget as isize {
                                kept.push(i);
                                continue;
                            }

                            for &(u, cnt) in &op_counts {
                                if (u as usize) < in_loop_uses.len() {
                                    in_loop_uses[u as usize] = in_loop_uses[u as usize].saturating_sub(cnt);
                                }
                            }
                            if !hoisted_in_loop[i as usize] {
                                hoisted_in_loop[i as usize] = true;
                                touched_hoisted.push(i);
                            }
                            hoisted_live = next_live.max(0) as usize;
                            if !is_expensive {
                                *hoisted_cheap += 1;
                            }
                            let ph = match preheader {
                                Some(ph) => ph,
                                None => {
                                    let ph = self.split_preheader(
                                        entry_pred,
                                        header,
                                        &mut tree,
                                        &mut loops,
                                        idx,
                                    );
                                    preheader = Some(ph);
                                    ph
                                }
                            };
                            self.blocks[ph].body.push(i);
                            def_block[i as usize] = ph;
                            round_changed = true;
                            any_changed = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if !round_changed {
                    break;
                }
            }
            if hoisted_live > 0 {
                *licm_live_added.entry(header).or_insert(0) += hoisted_live;
            }
        }
        any_changed
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut buf_write = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        let mut binary_i32 = None;
        let mut barrier = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            buf_write.push(
                short.starts_with("bufferStore")
                    || short.starts_with("rawBufferStore")
                    || short.starts_with("atomic")
                    || short.starts_with("bufferUpdateCounter")
                    || short == "barrier",
            );
            match name {
                "dx.op.annotateHandle" => annotate = Some(idx as u32),
                "dx.op.createHandleFromBinding" => binding = Some(idx as u32),
                "dx.op.binary.i32" => binary_i32 = Some(idx as u32),
                "dx.op.barrier" => barrier = Some(idx as u32),
                _ => {}
            }
        }
        FixedFuncs {
            buf_load,
            buf_write,
            annotate,
            binding,
            binary_i32,
            barrier,
        }
    }

    /// For each block `b`, whether ANY reachable control-flow path from entry `0`
    /// to the start of `b` executes a buffer write, atomic, counter update, or
    /// barrier (`ff.buf_write`), including paths through loop back-edges.
    fn buf_store_reaches_in(&self, tree: &Tree, ff: &FixedFuncs) -> Vec<bool> {
        let nb = self.blocks.len();
        let mut reachable = vec![false; nb];
        for &b in &tree.order {
            reachable[b] = true;
        }
        let mut store_in = vec![false; nb];
        let mut store_out = vec![false; nb];
        let mut work = Vec::new();
        for &b in &tree.order {
            if self.blocks[b].body.iter().any(|&i| {
                matches!(self.insts[i as usize].op, Op::Call(f, _) if ff.buf_write[f as usize])
            }) {
                store_out[b] = true;
                work.push(b);
            }
        }
        while let Some(b) = work.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !reachable[s] {
                    continue;
                }
                if !store_in[s] {
                    store_in[s] = true;
                    if !store_out[s] {
                        store_out[s] = true;
                        work.push(s);
                    }
                }
            }
        }
        store_in
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [
                SLOT_TABLES,
                SLOT_SHIFTS,
                SLOT_STRIDES,
                SLOT_CODE_TABLE,
                SLOT_CODE_TABLE_PS,
            ]
            .map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    /// Whether a `dx.op.*` name is a pure value-only math intrinsic safe to
    /// execute speculatively (never accesses descriptors, resources, inputs,
    /// or memory, and never traps on any bit pattern).
    pub(super) fn is_speculatable_pure_call(name: &str) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        matches!(
            base,
            "unary"
                | "unaryBits"
                | "binary"
                | "tertiary"
                | "quaternary"
                | "isSpecialFloat"
                | "legacyF16ToF32"
                | "legacyF32ToF16"
                | "bitcastI16toF16"
                | "bitcastF16toI16"
                | "makeDouble"
                | "splitDouble"
                | "dot2AddHalf"
                | "dot2"
                | "dot3"
                | "dot4"
        )
    }

    /// Traces a pointer operand through `Op::Gep` chains (bounded depth) to
    /// identify its underlying global address space.
    fn ptr_root(&self, mut ptr: V) -> PtrRoot {
        for _ in 0..16 {
            match ptr {
                V::Inst(g) => match &self.insts[g as usize].op {
                    Op::Gep(_, base, _) => ptr = *base,
                    _ => return PtrRoot::Unknown,
                },
                V::Global(g) => {
                    let global = &self.globals[g as usize];
                    if global.init.is_some() && !global.mutable {
                        return PtrRoot::ConstGlobal;
                    }
                    if global.space == 3 {
                        return PtrRoot::SharedGlobal;
                    }
                    return PtrRoot::Unknown;
                }
                _ => return PtrRoot::Unknown,
            }
        }
        PtrRoot::Unknown
    }

    /// Constant `mode` argument of a `dx.op.barrier(80, mode)` call.
    fn barrier_mode(&self, f: u32, args: &[V]) -> Option<u64> {
        if self.funcs[f as usize].name != "dx.op.barrier" {
            return None;
        }
        if args.first().and_then(|&op| self.int_k(op)).map(|k| k.1) != Some(80) {
            return None;
        }
        args.get(1).and_then(|&m| self.int_k(m)).map(|k| k.1)
    }

    /// Whether a `dx.op.*` read call is proven to target a read-only SRV (never a UAV).
    fn is_readonly_srv_read(
        &self,
        i: u32,
        f: u32,
        args: &[V],
        every_buf_ro: bool,
        ff: &FixedFuncs,
    ) -> bool {
        if self.fixed_read(i, every_buf_ro, ff) {
            return true;
        }
        let name = self.funcs[f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        let is_srv_op = name.starts_with("sample")
            || name.starts_with("textureGather")
            || name.starts_with("textureLoad")
            || name.starts_with("bufferLoad")
            || name.starts_with("rawBufferLoad");
        if !is_srv_op {
            return false;
        }
        // Check handle annotation: bit 0x1000 marks a UAV; absent means SRV.
        let Some(&V::Inst(ann)) = args.get(1) else {
            return false;
        };
        let Op::Call(af, aargs) = &self.insts[ann as usize].op else {
            return false;
        };
        if ff.annotate != Some(*af) {
            return false;
        }
        let Some(&V::Const(props)) = aargs.get(2) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
            return false;
        };
        match fields.first().map(|&idx| &self.consts[idx as usize].1) {
            Some(Const::Int(kind)) => (*kind & 0x1000) == 0,
            _ => false,
        }
    }

    /// Whether a `dx.op.*` call is a non-atomic, non-LDS sink store (stage outputs or
    /// buffer/texture stores) that does not read LDS and is unaffected by a TGSM-only barrier.
    fn is_non_lds_sink_store(&self, f: u32) -> bool {
        let name = self.funcs[f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        name.starts_with("storeOutput")
            || name.starts_with("storeVertexOutput")
            || name.starts_with("storePrimitiveOutput")
            || name == "emitIndices"
            || name.starts_with("bufferStore")
            || name.starts_with("rawBufferStore")
            || name.starts_with("textureStore")
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`], [`FIXED`] and [`BARRIERS`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let ff = self.fixed_funcs();
        let no_buf_stores = if passes & (FIXED | BARRIERS) != 0 {
            !self.stores_to_buffers()
        } else {
            false
        };
        let fixed = (passes & FIXED != 0).then_some(no_buf_stores);
        let canonical_cmps = passes & CFG_GUARD != 0;
        let int_bit = crate::emit::int_bit_opt();
        let v93_opt = crate::emit::v93_opt();
        let v94_load_opt = crate::emit::v94_load_opt();
        let has_float_zero_cmp = || {
            self.blocks.iter().any(|blk| {
                blk.body.iter().any(|&i| {
                    matches!(
                        self.insts[i as usize].op,
                        Op::Cmp(pred::OEQ, a, b)
                            if self.float_k(a) == Some(0.0) || self.float_k(b) == Some(0.0)
                    )
                })
            })
        };
        let need_peak_live = self.blocks.len() >= 2
            && ((self.paired && (passes & FOLD != 0) && crate::emit::v94_mleg_deep())
                || (!self.paired
                    && (passes & REUSE != 0)
                    && self.insts.len() >= Self::CMP_CROSS_CSE_LIVE_IN_CAP
                    && has_float_zero_cmp()));
        let peak_live_in = if need_peak_live {
            self.peak_live_in(&tree)
        } else {
            0
        };
        let v94_mleg_deep = crate::emit::v94_mleg_deep()
            && !(self.paired && peak_live_in >= Self::MLEG_DEEP_PAIRED_LIVE_IN_CAP);
        let local_cmp_only = self.paired || peak_live_in >= Self::CMP_CROSS_CSE_LIVE_IN_CAP;
        let store_in: Vec<bool> = if passes & FIXED != 0 && v94_load_opt && !no_buf_stores {
            self.buf_store_reaches_in(&tree, &ff)
        } else {
            Vec::new()
        };
        let mut select_uses: Vec<u8> = Vec::new();
        if passes & FOLD != 0 && v93_opt {
            select_uses.resize(self.insts.len(), 0);
            for &b in &tree.order {
                let blk = &self.blocks[b];
                let mut count_v = |v: V| {
                    if let V::Inst(id) = v
                        && matches!(self.insts[id as usize].op, Op::Select(..))
                    {
                        let slot = &mut select_uses[id as usize];
                        *slot = slot.saturating_add(1).min(2);
                    }
                };
                for &p in &blk.phis {
                    for_each_operand(&self.insts[p as usize].op, &mut count_v);
                }
                for &j in &blk.body {
                    for_each_operand(&self.insts[j as usize].op, &mut count_v);
                }
                if let Some(Term::CondBr(c, _, _)) = blk.term {
                    count_v(c);
                }
            }
        }
        let key_ctx = KeyCtx {
            canonical_cmps,
            binary_i32: ff.binary_i32,
        };
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known = InstSet::default();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet::default();
        // Intra-block `Op::Cmp` CSE table used when cross-block predicate CSE is suppressed.
        let mut local_cmp = InstSet::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, bits_mark, cmp_mark, either_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    for pair in facts.either_undo.drain(either_mark..) {
                        facts.either.remove(&pair);
                    }
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            let either_mark = facts.either_undo.len();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(&repl, c, b == t, canonical_cmps, int_bit, &mut facts, 8);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            read.clear();
            local_cmp.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            let mut barriers = BarrierState::default();
            let mut dropped_kept = false;
            let mut prefix_ro = !store_in.is_empty() && !store_in[b];
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if passes & FACTS != 0
                    && !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&if canonical_cmps {
                        canonical_cmp(p, x, y)
                    } else {
                        (p, x, y)
                    })
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(
                        i,
                        int_bit,
                        v93_opt,
                        v94_load_opt,
                        v94_mleg_deep,
                        &select_uses,
                        &mut changed,
                    )
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if passes & FACTS != 0
                    && int_bit
                    && !facts.either.is_empty()
                    && let Some(v) = self.with_either(&facts, i, yes)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed
                        .is_some_and(|every| self.fixed_read(i, every || prefix_ro, &ff)),
                    _ => false,
                };
                if unchanging {
                    let is_float_zero_cmp = matches!(
                        self.insts[i as usize].op,
                        Op::Cmp(pred::OEQ, a, b)
                            if self.float_k(a) == Some(0.0) || self.float_k(b) == Some(0.0)
                    );
                    if local_cmp_only && is_float_zero_cmp {
                        if let Lookup::Hit(first) = local_cmp.get_or_insert(
                            &self.insts,
                            &self.types,
                            &self.consts,
                            key_ctx,
                            i,
                        ) {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                    } else {
                        match known.get_or_insert(
                            &self.insts,
                            &self.types,
                            &self.consts,
                            key_ctx,
                            i,
                        ) {
                            Lookup::Hit(first) => {
                                if self.strict_fp.contains(&i)
                                    && let V::Inst(prev) = first
                                {
                                    self.strict_fp.insert(prev);
                                }
                                repl[i as usize] = Some(first);
                                changed = true;
                                continue;
                            }
                            Lookup::Inserted(hash) => known_undo.push((hash, i)),
                            Lookup::Unkeyable => {}
                        }
                    }
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Lookup::Hit(first) =
                        read.get_or_insert(&self.insts, &self.types, &self.consts, key_ctx, i)
                {
                    repl[i as usize] = Some(first);
                    changed = true;
                    continue;
                }
                if passes & BARRIERS != 0 {
                    match &self.insts[i as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                            barriers.reset();
                        }
                        Op::Load(ptr) => {
                            let root = self.ptr_root(*ptr);
                            barriers.on_load(root);
                        }
                        Op::Call(f, args) => {
                            let f = *f;
                            if ff.barrier == Some(f) {
                                if let Some(mode) = self.barrier_mode(f, args) {
                                    // 1. Adjacent covered barrier: drop B2 if prev covers all its bits.
                                    if let Some(prev) = barriers.adj
                                        && (mode & prev) == mode
                                    {
                                        changed = true;
                                        continue;
                                    }
                                    // 2. RAR TGSM-only middle barrier bounded on the right by a covering group+TGSM barrier.
                                    if let RarState::AfterMid {
                                        anchor_mode,
                                        mid_mode,
                                        mid_pos,
                                        saw_lds_load: true,
                                    } = barriers.rar
                                        && (mode & 9) == 9
                                        && BarrierState::is_group_tgsm_only(mid_mode)
                                        && (mid_mode & anchor_mode) == mid_mode
                                        && (mid_mode & mode) == mid_mode
                                    {
                                        kept[mid_pos] = u32::MAX;
                                        dropped_kept = true;
                                        changed = true;
                                    }
                                    let pos = kept.len();
                                    barriers.adj = Some(mode);
                                    barriers.dead_tail =
                                        BarrierState::is_group_tgsm_only(mode).then_some(pos);
                                    barriers.rar = if (mode & 9) == 9 {
                                        match barriers.rar {
                                            RarState::AfterAnchor {
                                                anchor_mode,
                                                saw_lds_load: true,
                                            } if BarrierState::is_group_tgsm_only(mode)
                                                && (mode & anchor_mode) == mode =>
                                            {
                                                RarState::AfterMid {
                                                    anchor_mode,
                                                    mid_mode: mode,
                                                    mid_pos: pos,
                                                    saw_lds_load: false,
                                                }
                                            }
                                            _ => RarState::AfterAnchor {
                                                anchor_mode: mode,
                                                saw_lds_load: false,
                                            },
                                        }
                                    } else {
                                        RarState::None
                                    };
                                } else {
                                    barriers.reset();
                                }
                            } else {
                                match class {
                                    Effect::Pure => {}
                                    Effect::Reads => {
                                        if self.is_readonly_srv_read(i, f, args, no_buf_stores, &ff) {
                                            barriers.on_readonly_srv_read();
                                        } else {
                                            barriers.reset();
                                        }
                                    }
                                    Effect::Lanes => barriers.on_lanes(),
                                    Effect::Writes => {
                                        if self.is_non_lds_sink_store(f) {
                                            barriers.on_non_lds_sink_store();
                                        } else {
                                            barriers.reset();
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if prefix_ro
                    && matches!(self.insts[i as usize].op, Op::Call(f, _) if ff.buf_write[f as usize])
                {
                    prefix_ro = false;
                }
                if class == Effect::Writes {
                    read.clear();
                }
                kept.push(i);
            }
            if passes & BARRIERS != 0 && matches!(self.blocks[b].term, Some(Term::Ret)) {
                if let RarState::AfterMid {
                    mid_mode,
                    mid_pos,
                    saw_lds_load: true,
                    ..
                } = barriers.rar
                    && BarrierState::is_group_tgsm_only(mid_mode)
                {
                    kept[mid_pos] = u32::MAX;
                    dropped_kept = true;
                    changed = true;
                } else if let RarState::TailBeforeRet { mid_pos } = barriers.rar {
                    kept[mid_pos] = u32::MAX;
                    dropped_kept = true;
                    changed = true;
                }
                if let Some(pos) = barriers.dead_tail
                    && kept[pos] != u32::MAX
                {
                    kept[pos] = u32::MAX;
                    dropped_kept = true;
                    changed = true;
                }
            }
            if dropped_kept {
                kept.retain(|&x| x != u32::MAX);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = resolve(&repl, c);
                let c = if has_bits { known_bit(&facts.bits, c) } else { c };
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(known_mark, bits_mark, cmp_mark, either_mark));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Simplifies the CFG in place by folding identical-target conditional
    /// branches (`CondBr(_, t, t)` -> `Br(t)`), coalescing single-predecessor
    /// unconditional chains (`a: Br(b)` into `a`), and threading empty phi-free
    /// trampolines into phi-free targets.
    fn simplify_cfg(&mut self) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let mut reached = self.reached();
        let mut pred_count = vec![0usize; n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                pred_count[s] += 1;
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut any_changed = false;
        let mut any_phi_replaced = false;

        loop {
            let mut round = false;

            // 1. Fold `CondBr(_, t, t)` -> `Br(t)` when every phi in `t`
            // agrees on a single incoming value for `b`.
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let mut can_fold = true;
                for &p in &self.blocks[t].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        can_fold = false;
                        break;
                    };
                    let mut vals = incoming
                        .iter()
                        .filter(|&&(_, from)| from == b)
                        .map(|&(v, _)| resolve(&repl, v));
                    if let Some(first) = vals.next()
                        && !vals.all(|v| v == first)
                    {
                        can_fold = false;
                        break;
                    }
                }
                if !can_fold {
                    continue;
                }
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from == b {
                                if kept_one {
                                    return false;
                                }
                                kept_one = true;
                            }
                            true
                        });
                    }
                }
                self.blocks[b].term = Some(Term::Br(t));
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            // 2. Coalesce single-predecessor unconditional fallthrough `a -> b`.
            for a in 0..n {
                if !reached[a] {
                    continue;
                }
                while let Some(Term::Br(b)) = self.blocks[a].term {
                    if b == 0 || b == a || pred_count[b] != 1 {
                        break;
                    }
                    let mut phi_vals: Vec<(u32, V)> = Vec::new();
                    let mut ok = true;
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut from_a = incoming
                            .iter()
                            .filter(|&&(_, from)| from == a)
                            .map(|&(v, _)| resolve(&repl, v));
                        let Some(first) = from_a.next() else {
                            ok = false;
                            break;
                        };
                        if !from_a.all(|v| v == first) {
                            ok = false;
                            break;
                        }
                        if let V::Inst(id) = first
                            && self.blocks[b].phis.contains(&id)
                        {
                            ok = false;
                            break;
                        }
                        phi_vals.push((p, first));
                    }
                    if !ok {
                        break;
                    }
                    for (p, v) in phi_vals {
                        repl[p as usize] = Some(v);
                        any_phi_replaced = true;
                    }
                    let b_body = std::mem::take(&mut self.blocks[b].body);
                    let b_term = self.blocks[b].term.take();
                    self.blocks[b].phis.clear();
                    self.blocks[a].body.extend(b_body);
                    self.blocks[a].term = b_term;
                    reached[b] = false;
                    pred_count[b] = 0;

                    let succs = successors(b_term);
                    for (idx, &s) in succs.iter().enumerate() {
                        if succs[..idx].contains(&s) {
                            continue;
                        }
                        for &q in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                                for (_, from) in incoming.iter_mut() {
                                    if *from == b {
                                        *from = a;
                                    }
                                }
                            }
                        }
                    }
                    round = true;
                    any_changed = true;
                }
            }

            // 3. Thread jumps through empty phi-free trampolines (`e: Br(t)`)
            // into phi-free targets `t` (`e != 0`, `t != e`).
            for e in 1..n {
                if !reached[e] {
                    continue;
                }
                if !self.blocks[e].phis.is_empty() || !self.blocks[e].body.is_empty() {
                    continue;
                }
                let Some(Term::Br(t)) = self.blocks[e].term else {
                    continue;
                };
                if t == e || !self.blocks[t].phis.is_empty() {
                    continue;
                }
                for p in 0..n {
                    if !reached[p] || p == e {
                        continue;
                    }
                    match self.blocks[p].term {
                        Some(Term::Br(dst)) if dst == e => {
                            self.blocks[p].term = Some(Term::Br(t));
                            pred_count[e] -= 1;
                            pred_count[t] += 1;
                        }
                        Some(Term::CondBr(c, mut a, mut b)) if a == e || b == e => {
                            if a == e {
                                a = t;
                                pred_count[e] -= 1;
                                pred_count[t] += 1;
                            }
                            if b == e {
                                b = t;
                                pred_count[e] -= 1;
                                pred_count[t] += 1;
                            }
                            self.blocks[p].term = Some(Term::CondBr(c, a, b));
                        }
                        _ => {}
                    }
                }
                debug_assert_eq!(pred_count[e], 0);
                reached[e] = false;
                self.blocks[e].term = None;
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            if !round {
                break;
            }
        }

        if any_phi_replaced {
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
        }

        any_changed
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// Removes dead instructions and phis from reachable blocks and empties
    /// unreachable blocks (leaving function/table cleanup to [`Self::drop_dead`]).
    fn drop_dead_insts(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        self.drop_dead_insts();
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let native16 = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native_16bit |= native16(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let ot = self.type_of(v);
                    u.int64 |= wide(ot);
                    u.native_16bit |= native16(ot);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
impl Module {
    pub(crate) fn inst_effect(&self, effects: &[Effect], v: V) -> Effect {
        let V::Inst(i) = v else {
            panic!("expected instruction value, got {v:?}");
        };
        self.class(effects, i)
    }

    pub(crate) fn call_info(&self, v: V) -> Option<(&str, Vec<V>)> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        Some((&self.funcs[*f as usize].name, args.clone()))
    }

    pub(crate) fn int_k_val(&self, v: V) -> Option<u64> {
        self.int_k(v).map(|k| k.1)
    }

    pub(crate) fn block_call_names(&self, block: usize) -> Vec<String> {
        self.blocks[block]
            .body
            .iter()
            .filter_map(|&i| match &self.insts[i as usize].op {
                Op::Call(f, _) => Some(self.funcs[*f as usize].name.clone()),
                _ => None,
            })
            .collect()
    }

    pub(crate) fn cbuffer_load_rows(&self, block: usize) -> Vec<Option<u64>> {
        self.blocks[block]
            .body
            .iter()
            .filter_map(|&i| match &self.insts[i as usize].op {
                Op::Call(f, args) if self.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy") => {
                    Some(args.get(2).and_then(|&r| self.int_k(r).map(|k| k.1)))
                }
                _ => None,
            })
            .collect()
    }

    pub(crate) fn barrier_modes(&self) -> Vec<u64> {
        let mut modes = Vec::new();
        for blk in &self.blocks {
            for &i in &blk.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && let Some(mode) = self.barrier_mode(*f, args)
                {
                    modes.push(mode);
                }
            }
        }
        modes
    }
}

impl Module {
    /// Finds the existing `Ty` for `i32` and `f32` without mutating the type
    /// table if either is absent.
    fn find_i32_f32_types(&self) -> Option<(Ty, Ty)> {
        let mut i32_ty = None;
        let mut f32_ty = None;
        for (idx, td) in self.types.iter().enumerate() {
            match td {
                TypeDef::Int(32) => i32_ty = Some(Ty(idx as u32)),
                TypeDef::Float => f32_ty = Some(Ty(idx as u32)),
                _ => {}
            }
        }
        Some((i32_ty?, f32_ty?))
    }

    /// If `v` (of type `i32`) can be converted to `f32` with zero new
    /// instructions (it is a `Bitcast` from `f32`, an already-converted value,
    /// a 32-bit integer constant, or `Undef`), returns
    /// `Some((unpacked_f32, source_bitcast_inst))`.
    fn unpack_i32_to_f32_free(
        &mut self,
        v: V,
        f32_ty: Ty,
        repl_f32: &[Option<V>],
    ) -> Option<(V, Option<u32>)> {
        match v {
            V::Inst(k) => {
                if let Some(already) = repl_f32.get(k as usize).copied().flatten() {
                    return Some((already, None));
                }
                if let Op::Cast(Cast::Bitcast, inner) = self.insts[k as usize].op
                    && self.type_of(inner) == f32_ty
                {
                    return Some((inner, Some(k)));
                }
                None
            }
            V::Const(c) => match self.consts[c as usize].1 {
                Const::Int(bits)
                    if self.int_bits(self.consts[c as usize].0) == Some(32)
                        && !is_f32_snan(bits as u32) =>
                {
                    Some((self.f32(bits as u32), None))
                }
                Const::Undef => Some((self.undef(f32_ty), None)),
                _ => None,
            },
            _ => None,
        }
    }

    /// [`FLOAT_WEB`]: converts connected webs of `i32` `Select` and `Phi` nodes
    /// sitting inside `f32 -> i32 -> Select/Phi -> f32` round-trips (including
    /// loop-carried guarded float registers) into native `f32` operations
    /// whenever doing so strictly reduces `Bitcast` count.
    ///
    /// Exact for every 32-bit pattern (including NaN payloads and `-0.0`):
    /// `Select` and `Phi` transfer raw bits without canonicalisation.
    fn eliminate_select_phi_bitcasts(&mut self) -> bool {
        let Some((i32_ty, f32_ty)) = self.find_i32_f32_types() else {
            return false;
        };
        let reached = self.reached();
        let n_insts = self.insts.len();
        if n_insts == 0 {
            return false;
        }
        let mut def_block = vec![usize::MAX; n_insts];
        let mut is_phi_node = vec![false; n_insts];
        let mut candidate = vec![false; n_insts];
        let mut total_uses = vec![0u32; n_insts];
        let mut bc_f32_uses = vec![0u32; n_insts];

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                let idx = p as usize;
                def_block[idx] = b;
                is_phi_node[idx] = true;
                if self.insts[idx].ty == i32_ty
                    && let Op::Phi(inc) = &self.insts[idx].op
                    && !inc.is_empty()
                    && inc.iter().all(|&(_, from)| reached[from])
                {
                    candidate[idx] = true;
                }
            }
            for &i in &blk.body {
                let idx = i as usize;
                def_block[idx] = b;
                if self.insts[idx].ty == i32_ty && matches!(self.insts[idx].op, Op::Select(..)) {
                    candidate[idx] = true;
                }
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                let is_bc_to_f32 = self.insts[i as usize].ty == f32_ty
                    && matches!(self.insts[i as usize].op, Op::Cast(Cast::Bitcast, _));
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        total_uses[u as usize] = total_uses[u as usize].saturating_add(1);
                        if is_bc_to_f32 {
                            bc_f32_uses[u as usize] = bc_f32_uses[u as usize].saturating_add(1);
                        }
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                total_uses[c as usize] = total_uses[c as usize].saturating_add(1);
            }
        }

        // Build undirected adjacency among candidate `i32` Select/Phi data edges.
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n_insts];
        for u in 0..n_insts {
            if !candidate[u] {
                continue;
            }
            let mut link = |v: V| {
                if let V::Inst(k) = v
                    && (k as usize) < n_insts
                    && candidate[k as usize]
                    && k as usize != u
                {
                    adj[u].push(k);
                    adj[k as usize].push(u as u32);
                }
            };
            match &self.insts[u].op {
                Op::Select(_, t, f) => {
                    link(*t);
                    link(*f);
                }
                Op::Phi(inc) => {
                    for &(v, _) in inc {
                        link(v);
                    }
                }
                _ => {}
            }
        }

        // Partition candidates into connected components (webs) and evaluate
        // each web's exact bitcast delta before rewriting.
        let mut comp_id = vec![u32::MAX; n_insts];
        let mut next_comp = 0u32;
        let mut webs_to_convert: Vec<Vec<u32>> = Vec::new();
        let mut stack: Vec<u32> = Vec::new();
        let mut in_web_uses = vec![0u32; n_insts];
        let mut touched_inputs: Vec<u32> = Vec::new();

        for start in 0..n_insts {
            if !candidate[start] || comp_id[start] != u32::MAX {
                continue;
            }
            let cid = next_comp;
            next_comp += 1;
            let mut web: Vec<u32> = Vec::new();
            comp_id[start] = cid;
            stack.push(start as u32);
            while let Some(u) = stack.pop() {
                web.push(u);
                for &v in &adj[u as usize] {
                    if comp_id[v as usize] == u32::MAX {
                        comp_id[v as usize] = cid;
                        stack.push(v);
                    }
                }
            }
            // Fast skip: no node in the web feeds any `Bitcast(-> f32)`.
            let saved_out: u32 = web.iter().map(|&u| bc_f32_uses[u as usize]).sum();
            if saved_out == 0 {
                continue;
            }
            let mut internal_uses: HashMap<u32, u32> = HashMap::new();
            let mut added = 0u32;
            touched_inputs.clear();
            let inspect_input = |v: V,
                                 duplicate: bool,
                                 internal_uses: &mut HashMap<u32, u32>,
                                 added: &mut u32,
                                 in_web_uses: &mut [u32],
                                 touched_inputs: &mut Vec<u32>| {
                if let V::Inst(k) = v
                    && (k as usize) < n_insts
                    && comp_id[k as usize] == cid
                {
                    *internal_uses.entry(k).or_insert(0) += 1;
                    return;
                }
                if duplicate {
                    return;
                }
                match v {
                    V::Inst(k) => {
                        if let Op::Cast(Cast::Bitcast, inner) = self.insts[k as usize].op
                            && self.type_of(inner) == f32_ty
                        {
                            if in_web_uses[k as usize] == 0 {
                                touched_inputs.push(k);
                            }
                            in_web_uses[k as usize] = in_web_uses[k as usize].saturating_add(1);
                        } else {
                            *added += 1;
                        }
                    }
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits)
                            if self.int_bits(self.consts[c as usize].0) == Some(32)
                                && !is_f32_snan(bits as u32) => {}
                        Const::Undef => {}
                        _ => *added += 1,
                    },
                    _ => *added += 1,
                }
            };
            for &u in &web {
                match &self.insts[u as usize].op {
                    Op::Select(_, t, f) => {
                        inspect_input(
                            *t,
                            false,
                            &mut internal_uses,
                            &mut added,
                            &mut in_web_uses,
                            &mut touched_inputs,
                        );
                        inspect_input(
                            *f,
                            *f == *t,
                            &mut internal_uses,
                            &mut added,
                            &mut in_web_uses,
                            &mut touched_inputs,
                        );
                    }
                    Op::Phi(inc) => {
                        for &(v, _) in inc {
                            inspect_input(
                                v,
                                false,
                                &mut internal_uses,
                                &mut added,
                                &mut in_web_uses,
                                &mut touched_inputs,
                            );
                        }
                    }
                    _ => {}
                }
            }
            let mut saved = saved_out;
            for &k in &touched_inputs {
                if in_web_uses[k as usize] == total_uses[k as usize] {
                    saved += 1;
                }
                in_web_uses[k as usize] = 0;
            }
            for &u in &web {
                let int_u = internal_uses.get(&u).copied().unwrap_or(0);
                let ext_other = total_uses[u as usize]
                    .saturating_sub(bc_f32_uses[u as usize])
                    .saturating_sub(int_u);
                if ext_other > 0 {
                    added += 1;
                }
            }
            if saved > added {
                webs_to_convert.push(web);
            }
        }

        if webs_to_convert.is_empty() {
            return false;
        }

        let mut converted_to_f32: Vec<Option<V>> = vec![None; n_insts];
        let mut has_ext_other = vec![false; n_insts];
        for web in &webs_to_convert {
            let cid = comp_id[web[0] as usize];
            let mut internal_uses: HashMap<u32, u32> = HashMap::new();
            for &u in web {
                match &self.insts[u as usize].op {
                    Op::Select(_, t, f) => {
                        for v in [*t, *f] {
                            if let V::Inst(k) = v
                                && (k as usize) < n_insts
                                && comp_id[k as usize] == cid
                            {
                                *internal_uses.entry(k).or_insert(0) += 1;
                            }
                        }
                    }
                    Op::Phi(inc) => {
                        for &(v, _) in inc {
                            if let V::Inst(k) = v
                                && (k as usize) < n_insts
                                && comp_id[k as usize] == cid
                            {
                                *internal_uses.entry(k).or_insert(0) += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
            for &u in web {
                let int_u = internal_uses.get(&u).copied().unwrap_or(0);
                let ext_other = total_uses[u as usize]
                    .saturating_sub(bc_f32_uses[u as usize])
                    .saturating_sub(int_u);
                if ext_other > 0 {
                    has_ext_other[u as usize] = true;
                    let f32_id = self.insts.len() as u32;
                    let orig_op = self.insts[u as usize].op.clone();
                    self.insts.push(Inst {
                        ty: f32_ty,
                        op: orig_op,
                    });
                    converted_to_f32[u as usize] = Some(V::Inst(f32_id));
                } else {
                    converted_to_f32[u as usize] = Some(V::Inst(u));
                }
            }
        }

        let mut prepend_to_block: HashMap<usize, Vec<u32>> = HashMap::new();
        let mut select_pre_casts: HashMap<u32, Vec<u32>> = HashMap::new();

        for web in &webs_to_convert {
            for &u in web {
                let V::Inst(f32_id) = converted_to_f32[u as usize].unwrap() else {
                    unreachable!()
                };
                if is_phi_node[u as usize] {
                    let Op::Phi(inc) = self.insts[u as usize].op.clone() else {
                        unreachable!()
                    };
                    let mut new_inc = Vec::with_capacity(inc.len());
                    for (v, from) in inc {
                        let val = if let Some((unpacked, _)) =
                            self.unpack_i32_to_f32_free(v, f32_ty, &converted_to_f32)
                        {
                            unpacked
                        } else {
                            let bc_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: f32_ty,
                                op: Op::Cast(Cast::Bitcast, v),
                            });
                            self.blocks[from].body.push(bc_id);
                            V::Inst(bc_id)
                        };
                        new_inc.push((val, from));
                    }
                    self.insts[f32_id as usize].ty = f32_ty;
                    self.insts[f32_id as usize].op = Op::Phi(new_inc);
                    if has_ext_other[u as usize] {
                        let b = def_block[u as usize];
                        for slot in &mut self.blocks[b].phis {
                            if *slot == u {
                                *slot = f32_id;
                                break;
                            }
                        }
                        self.insts[u as usize].op = Op::Cast(Cast::Bitcast, V::Inst(f32_id));
                        prepend_to_block.entry(b).or_default().push(u);
                    }
                } else {
                    let Op::Select(c, t, f) = self.insts[u as usize].op else {
                        unreachable!()
                    };
                    let mut pre = Vec::new();
                    let new_t = if let Some((unpacked, _)) =
                        self.unpack_i32_to_f32_free(t, f32_ty, &converted_to_f32)
                    {
                        unpacked
                    } else {
                        let bc_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: f32_ty,
                            op: Op::Cast(Cast::Bitcast, t),
                        });
                        pre.push(bc_id);
                        V::Inst(bc_id)
                    };
                    let new_f = if f == t {
                        new_t
                    } else if let Some((unpacked, _)) =
                        self.unpack_i32_to_f32_free(f, f32_ty, &converted_to_f32)
                    {
                        unpacked
                    } else {
                        let bc_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: f32_ty,
                            op: Op::Cast(Cast::Bitcast, f),
                        });
                        pre.push(bc_id);
                        V::Inst(bc_id)
                    };
                    self.insts[f32_id as usize].ty = f32_ty;
                    self.insts[f32_id as usize].op = Op::Select(c, new_t, new_f);
                    if has_ext_other[u as usize] {
                        self.insts[u as usize].op = Op::Cast(Cast::Bitcast, V::Inst(f32_id));
                        pre.push(f32_id);
                    }
                    if !pre.is_empty() {
                        select_pre_casts.insert(u, pre);
                    }
                }
            }
        }

        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if !reached[b] {
                continue;
            }
            let pre_phi = prepend_to_block.remove(&b);
            let has_sel_insert = blk.body.iter().any(|id| select_pre_casts.contains_key(id));
            if pre_phi.is_none() && !has_sel_insert {
                continue;
            }
            let old = std::mem::take(&mut blk.body);
            let mut new_body = Vec::with_capacity(old.len() + 4);
            if let Some(p) = pre_phi {
                new_body.extend(p);
            }
            for id in old {
                if let Some(pre) = select_pre_casts.remove(&id) {
                    new_body.extend(pre);
                }
                new_body.push(id);
            }
            blk.body = new_body;
        }

        let total_now = self.insts.len();
        let mut bc_repl: Vec<Option<V>> = vec![None; total_now];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.insts[i as usize].ty == f32_ty
                    && let Op::Cast(Cast::Bitcast, V::Inst(src)) = self.insts[i as usize].op
                    && (src as usize) < n_insts
                    && let Some(new_f32) = converted_to_f32[src as usize]
                {
                    bc_repl[i as usize] = Some(new_f32);
                }
            }
        }

        let (blocks, insts) = (&mut self.blocks, &mut self.insts);
        for (b, blk) in blocks.iter_mut().enumerate() {
            if !reached[b] {
                continue;
            }
            blk.body.retain(|&i| bc_repl[i as usize].is_none());
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&bc_repl, v));
            }
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&bc_repl, c), t, f));
            }
        }
        true
    }

    /// [`SINK`]: whether a call instruction calling `f` is pure and safe to sink
    /// along a single-predecessor edge `a -> b`.
    ///
    /// Keeps resource handle constructors/annotations and any implicit-derivative
    /// / quad-gradient intrinsics pinned outside divergent branches, and strictly
    /// rejects `Effect::Reads`, `Effect::Lanes`, and `Effect::Writes`.
    fn is_sinkable_call(&self, effects: &[Effect], f: u32) -> bool {
        if effects[f as usize] != Effect::Pure {
            return false;
        }
        let name = self.funcs[f as usize]
            .name
            .strip_prefix("dx.op.")
            .unwrap_or(&self.funcs[f as usize].name);
        if matches!(
            name,
            "createHandleFromBinding"
                | "createHandle"
                | "createHandleFromHeap"
                | "createHandleForLib"
                | "annotateHandle"
        ) {
            return false;
        }
        if name.starts_with("deriv")
            || name.starts_with("calculateLOD")
            || name.starts_with("sample")
            || name.starts_with("eval")
        {
            return false;
        }
        true
    }

    /// [`SINK`]: sinks pure instructions and sinkable pure calls whose every use
    /// lies in a single dominated child block `b` with sole predecessor `a`
    /// (`preds[b] == [a]`) from `a` into the start of `b`.
    ///
    /// Because `preds[b] == [a]` rejects every loop header (which has preheader +
    /// back-edge) and every join block, this never sinks into loops and never moves
    /// `Phi` operands (pinned via `usize::MAX`).
    fn sink_single_use(&mut self) {
        if self.blocks.len() <= 1 {
            return;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let n_insts = self.insts.len();
        let mut use_block: Vec<Option<usize>> = vec![None; n_insts];
        let mut prepend: Vec<Vec<u32>> = vec![Vec::new(); self.blocks.len()];
        for _ in 0..4 {
            use_block.fill(None);
            let note = |ub: &mut [Option<usize>], v: V, blk: usize| {
                let V::Inst(i) = v else { return };
                let slot = &mut ub[i as usize];
                match *slot {
                    None => *slot = Some(blk),
                    Some(prev) if prev == blk => {}
                    Some(_) => *slot = Some(usize::MAX),
                }
            };
            for &b in &tree.order {
                let blk = &self.blocks[b];
                for &p in &blk.phis {
                    for_each_operand(&self.insts[p as usize].op, |v| {
                        note(&mut use_block, v, usize::MAX);
                    });
                }
                for &i in &blk.body {
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        note(&mut use_block, v, b);
                    });
                }
                if let Some(Term::CondBr(c, ..)) = blk.term {
                    note(&mut use_block, c, b);
                }
            }
            let mut changed = false;
            for &a in tree.order.iter().rev() {
                if self.blocks[a].body.is_empty() {
                    continue;
                }
                let mut touched: Vec<usize> = Vec::new();
                let mut kept = Vec::with_capacity(self.blocks[a].body.len());
                for &i in self.blocks[a].body.iter().rev() {
                    let sinkable = match &self.insts[i as usize].op {
                        Op::Bin(..)
                        | Op::Cast(..)
                        | Op::Cmp(..)
                        | Op::Select(..)
                        | Op::Extract(..)
                        | Op::Gep(..) => true,
                        Op::Call(f, _) => self.is_sinkable_call(&effects, *f),
                        _ => false,
                    };
                    if sinkable
                        && let Some(b) = use_block[i as usize]
                        && b != a
                        && b != usize::MAX
                        && tree.preds[b].len() == 1
                        && tree.preds[b][0] == a
                    {
                        if prepend[b].is_empty() {
                            touched.push(b);
                        }
                        prepend[b].push(i);
                        changed = true;
                        continue;
                    }
                    kept.push(i);
                }
                if !touched.is_empty() {
                    kept.reverse();
                    self.blocks[a].body = kept;
                    for b in touched {
                        let mut moved = std::mem::take(&mut prepend[b]);
                        moved.reverse();
                        moved.extend_from_slice(&self.blocks[b].body);
                        self.blocks[b].body = moved;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
}

#[cfg(test)]
mod barrier_opt_tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn emit_barrier(s: &mut Shader, b: usize, mode: u32) {
        let m = s.m.i32(mode);
        let void = s.t.void;
        s.op(b, "barrier", Attr::NoDuplicate, void, 80, &[m]);
    }

    #[test]
    fn adj_covered_barrier_dropped_and_stronger_kept() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let a = s.m.i32(3);
        let c = s.m.i32(5);
        emit_barrier(&mut s, b, 11); // group + UAV + TGSM
        let _sum = s.m.bin(b, Bin::Add, a, c);
        emit_barrier(&mut s, b, 9); // covered by 11 across pure ALU -> drop
        emit_barrier(&mut s, b, 15); // strictly covers 11 -> dedup_barriers keeps only [15]
        s.m.terminate(b, Term::Ret);
        s.m.optimise(BARRIERS);
        assert_eq!(s.m.barrier_modes(), vec![15]);

        // Incomparable masks (11 = group|UAV|TGSM vs 13 = group|device|TGSM) must both survive.
        let mut s2 = Shader::new(false);
        let b2 = s2.entry;
        emit_barrier(&mut s2, b2, 11);
        emit_barrier(&mut s2, b2, 13);
        s2.m.terminate(b2, Term::Ret);
        s2.m.optimise(BARRIERS);
        assert_eq!(s2.m.barrier_modes(), vec![11, 13]);
    }

    #[test]
    fn rar_lds_middle_barrier_dropped_and_intervening_store_kept() {
        // Positive: B(9) -> LDS load -> B(9) -> LDS load -> B(9) -> store -> Ret
        // Middle B(9) is RAR and dropped; trailing B(9) is followed by LDS store so kept.
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        let b = s.entry;
        let lds = s.lds();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let p0 = s.m.element(b, lds, zero);
        let p1 = s.m.element(b, lds, one);
        s.m.store(b, p0, one);
        emit_barrier(&mut s, b, 9);
        let x = s.m.load(b, p0);
        emit_barrier(&mut s, b, 9); // RAR middle -> drop
        let y = s.m.load(b, p1);
        let sum = s.m.bin(b, Bin::Add, x, y);
        emit_barrier(&mut s, b, 9); // WAR before store -> keep
        s.m.store(b, p0, sum);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(BARRIERS);
        assert_eq!(s.m.barrier_modes(), vec![9, 9]);

        // Negative: B(9) -> LDS load -> LDS store -> B(9) -> LDS load -> Ret
        // Store between reads makes second B(9) a live RAW sync -> both must stay.
        let mut neg = Shader::new(false);
        neg.lds_dwords = 4;
        let b = neg.entry;
        let lds = neg.lds();
        let zero = neg.m.i32(0);
        let one = neg.m.i32(1);
        let p0 = neg.m.element(b, lds, zero);
        let p1 = neg.m.element(b, lds, one);
        emit_barrier(&mut neg, b, 9);
        let x = neg.m.load(b, p0);
        neg.m.store(b, p1, x);
        emit_barrier(&mut neg, b, 9); // live RAW -> must keep
        let _y = neg.m.load(b, p1);
        neg.m.terminate(b, Term::Ret);
        neg.m.optimise(BARRIERS);
        assert_eq!(neg.m.barrier_modes(), vec![9, 9]);
    }

    #[test]
    fn dead_trailing_tgsm_barrier_dropped_while_uav_and_fence_only_kept() {
        // Positive: trailing B(9) before Ret with no subsequent LDS read/write is dropped.
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        let b = s.entry;
        let lds = s.lds();
        let zero = s.m.i32(0);
        let p0 = s.m.element(b, lds, zero);
        s.m.store(b, p0, zero);
        emit_barrier(&mut s, b, 9); // live before load
        let v = s.m.load(b, p0);
        emit_barrier(&mut s, b, 9); // dead tail before Ret -> drop
        let uav = s.root_uav_handle(0);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let void = s.t.void;
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, undef, v, undef, undef, undef, mask, align]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(BARRIERS);
        assert_eq!(s.m.barrier_modes(), vec![9]);

        // Negative 1: trailing B(11) has UAV fence bit 2 -> must stay.
        let mut uav_b = Shader::new(false);
        let b = uav_b.entry;
        emit_barrier(&mut uav_b, b, 11);
        uav_b.m.terminate(b, Term::Ret);
        uav_b.m.optimise(BARRIERS);
        assert_eq!(uav_b.m.barrier_modes(), vec![11]);

        // Negative 2: trailing B(8) is fence-only (no group sync bit 0) -> must stay.
        let mut fence_only = Shader::new(false);
        let b = fence_only.entry;
        emit_barrier(&mut fence_only, b, 8);
        fence_only.m.terminate(b, Term::Ret);
        fence_only.m.optimise(BARRIERS);
        assert_eq!(fence_only.m.barrier_modes(), vec![8]);
    }

    #[test]
    fn pr728_select_and_phi_bitcast_webs_rewrite_to_native_f32() {
        let count_bitcasts = |m: &Module| -> usize {
            let reached = m.reached();
            m.blocks
                .iter()
                .enumerate()
                .filter(|(b, _)| reached[*b])
                .flat_map(|(_, blk)| blk.body.iter())
                .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _)))
                .count()
        };

        // 1. Loop Phi + chained Select web carrying f32 values through i32 registers.
        let mut s = Shader::new(false);
        let b = s.entry;
        let (i32t, f32t, voidt) = (s.t.i32, s.t.f32, s.t.void);
        let r_ty = s.m.func_ty(i32t, vec![i32t]);
        let reads = s.m.function("dx.op.loadInput.i32", r_ty, Some(Attr::ReadNone), false);
        let f_ty = s.m.func_ty(f32t, vec![f32t, f32t]);
        let f_op = s.m.function("dx.op.binary.f32", f_ty, Some(Attr::ReadNone), false);
        let store_ty = s.m.func_ty(voidt, vec![f32t]);
        let f_store = s.m.function("dx.op.bufferStore.f32", store_ty, None, false);

        let (k0, k1, k2) = (s.m.i32(0), s.m.i32(1), s.m.i32(2));
        let a_i = s.m.call(b, reads, vec![k0]);
        let b_i = s.m.call(b, reads, vec![k1]);
        let lim = s.m.call(b, reads, vec![k2]);
        let a_f = s.m.cast(b, Cast::Bitcast, a_i, f32t);
        let b_f = s.m.cast(b, Cast::Bitcast, b_i, f32t);
        let init_f = s.m.call(b, f_op, vec![a_f, b_f]);
        let init_i = s.m.cast(b, Cast::Bitcast, init_f, i32t);

        let head = s.m.new_block();
        let exit = s.m.new_block();
        s.m.terminate(b, Term::Br(head));

        let iv = s.m.phi(head, i32t);
        let acc_i = s.m.phi(head, i32t);
        let acc_f = s.m.cast(head, Cast::Bitcast, acc_i, f32t);
        let stepped_f = s.m.call(head, f_op, vec![acc_f, b_f]);
        let stepped_i = s.m.cast(head, Cast::Bitcast, stepped_f, i32t);
        let c1 = s.m.cmp(head, pred::EQ, iv, k0);
        let s1 = s.m.select(head, c1, stepped_i, acc_i);
        let c2 = s.m.cmp(head, pred::NE, iv, k1);
        let s2 = s.m.select(head, c2, s1, init_i);
        let next_iv = s.m.bin(head, Bin::Add, iv, k1);
        let more = s.m.cmp(head, pred::IULT, next_iv, lim);
        s.m.terminate(head, Term::CondBr(more, head, exit));
        s.m.set_phi(iv, vec![(k0, b), (next_iv, head)]);
        s.m.set_phi(acc_i, vec![(init_i, b), (s2, head)]);

        let out_f = s.m.cast(exit, Cast::Bitcast, acc_i, f32t);
        s.m.call(exit, f_store, vec![out_f]);
        s.m.terminate(exit, Term::Ret);

        let before_bc = count_bitcasts(&s.m);
        s.m.optimise(MODULE | FLOAT_WEB);
        let after_bc = count_bitcasts(&s.m);
        assert_eq!(before_bc, 6);
        assert_eq!(after_bc, 2, "phi + chained select web must drop all 4 round-trip bitcasts");
        assert_eq!(s.m.type_of(acc_i), f32t);
        assert_eq!(s.m.type_of(s1), f32t);
        assert_eq!(s.m.type_of(s2), f32t);
        assert!(!s.m.write().is_empty());

        // 2. Mixed i32 + f32 consumer on a Select: reduces bitcasts and emits valid bitcode.
        let mut sm = Shader::new(false);
        let b = sm.entry;
        let (i32t, f32t, voidt) = (sm.t.i32, sm.t.f32, sm.t.void);
        let load_ty = sm.m.func_ty(i32t, vec![i32t, i32t]);
        let load_in = sm.m.function("dx.op.loadInput.i32", load_ty, Some(Attr::ReadNone), false);
        let f_store_ty = sm.m.func_ty(voidt, vec![i32t, f32t]);
        let f_store = sm.m.function("dx.op.bufferStore.f32", f_store_ty, None, false);
        let i_store_ty = sm.m.func_ty(voidt, vec![i32t, i32t]);
        let i_store = sm.m.function("dx.op.bufferStore.i32", i_store_ty, None, false);
        let (m0, m1, m2, mask_xor) = (sm.m.i32(0), sm.m.i32(1), sm.m.i32(2), sm.m.i32(0x5555_5555));
        let flag = sm.m.call(b, load_in, vec![m0, m0]);
        let x_i = sm.m.call(b, load_in, vec![m1, m0]);
        let y_i = sm.m.call(b, load_in, vec![m2, m0]);
        let x_f = sm.m.cast(b, Cast::Bitcast, x_i, f32t);
        let y_f = sm.m.cast(b, Cast::Bitcast, y_i, f32t);
        let fx = sm.m.bin(b, Bin::Add, x_f, y_f);
        let fy = sm.m.bin(b, Bin::Sub, y_f, x_f);
        let ix = sm.m.cast(b, Cast::Bitcast, fx, i32t);
        let iy = sm.m.cast(b, Cast::Bitcast, fy, i32t);
        let cond = sm.m.cmp(b, pred::NE, flag, m0);
        let sel = sm.m.select(b, cond, ix, iy);
        let f_use1 = sm.m.cast(b, Cast::Bitcast, sel, f32t);
        let f_use2 = sm.m.cast(b, Cast::Bitcast, sel, f32t);
        let f_sum = sm.m.bin(b, Bin::Add, f_use1, f_use2);
        sm.m.call(b, f_store, vec![m1, f_sum]);
        let i_xor = sm.m.bin(b, Bin::Xor, sel, mask_xor);
        sm.m.call(b, i_store, vec![m0, i_xor]);
        sm.m.terminate(b, Term::Ret);

        let before_mix = count_bitcasts(&sm.m);
        sm.m.optimise(MODULE | FLOAT_WEB);
        let after_mix = count_bitcasts(&sm.m);
        assert!(after_mix < before_mix, "mixed select web must reduce bitcasts ({before_mix} -> {after_mix})");
        assert_eq!(sm.m.type_of(sel), i32t, "original node becomes i32 back-cast for external i32 user");
        assert!(!sm.m.write().is_empty());
    }

    #[test]
    fn pr729_sink_moves_single_branch_pure_chains_and_guards_handles_lanes_derivs_loads_loops() {
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        let b = s.entry;
        let lds = s.lds();
        let (i32t, voidt) = (s.t.i32, s.t.void);
        let cbuf_ty = s.m.func_ty(i32t, vec![i32t, i32t]);
        let cbuf = s.m.function("dx.op.cbufferLoadLegacy.i32", cbuf_ty, Some(Attr::ReadOnly), false);
        let bind_ty = s.m.func_ty(i32t, vec![i32t]);
        let bind = s.m.function("dx.op.createHandleFromBinding", bind_ty, Some(Attr::ReadNone), false);
        let heap = s.m.function("dx.op.createHandleFromHeap", bind_ty, Some(Attr::ReadNone), false);
        let ann = s.m.function("dx.op.annotateHandle", bind_ty, Some(Attr::ReadNone), false);
        let wave = s.m.function("dx.op.waveReadLaneFirst.i32", bind_ty, Some(Attr::ReadOnly), false);
        let deriv = s.m.function("dx.op.derivFineX.f32", bind_ty, Some(Attr::ReadNone), false);
        let srv_load = s.m.function("dx.op.rawBufferLoad.i32", cbuf_ty, Some(Attr::ReadOnly), false);
        let load_ty = s.m.func_ty(i32t, vec![i32t, i32t]);
        let load_in = s.m.function("dx.op.loadInput.i32", load_ty, Some(Attr::ReadNone), false);
        let store_ty = s.m.func_ty(voidt, vec![i32t, i32t]);
        let writes = s.m.function("dx.op.bufferStore.i32", store_ty, None, false);

        let (k0, k1, k4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
        let flag = s.m.call(b, load_in, vec![k0, k0]);
        let cond = s.m.cmp(b, pred::NE, flag, k0);
        // Handles & annotations stay pinned in entry even though used only in `then_b`.
        let h_bind = s.m.call(b, bind, vec![k0]);
        let h_heap = s.m.call(b, heap, vec![k1]);
        let h_ann = s.m.call(b, ann, vec![h_heap]);
        // Pure CBV load + pure ALU chain used only in `then_b` -> must sink in SSA order.
        let c_val = s.m.call(b, cbuf, vec![h_bind, k1]);
        let shifted = s.m.bin(b, Bin::Shl, c_val, k1);
        let sum = s.m.bin(b, Bin::Add, shifted, k4);
        // Negative controls used only in `then_b`: wave op, deriv op, SRV read, LDS load.
        let lane_val = s.m.call(b, wave, vec![flag]);
        let deriv_val = s.m.call(b, deriv, vec![flag]);
        let srv_val = s.m.call(b, srv_load, vec![h_ann, k0]);
        let lds_ptr = s.m.element(b, lds, k0);
        let lds_val = s.m.load(b, lds_ptr);
        // Loop invariant used in loop header (2 preds) -> must NOT sink into loop.
        let loop_inv = s.m.bin(b, Bin::Add, flag, k4);

        let then_b = s.m.new_block();
        let loop_h = s.m.new_block();
        let exit = s.m.new_block();
        s.m.terminate(b, Term::CondBr(cond, then_b, loop_h));

        let t0 = s.m.bin(then_b, Bin::Xor, sum, lane_val);
        let t1 = s.m.bin(then_b, Bin::Xor, t0, deriv_val);
        let t2 = s.m.bin(then_b, Bin::Xor, t1, srv_val);
        let out_then = s.m.bin(then_b, Bin::Xor, t2, lds_val);
        s.m.call(then_b, writes, vec![k0, out_then]);
        s.m.terminate(then_b, Term::Br(exit));

        let iv = s.m.phi(loop_h, i32t);
        let step = s.m.bin(loop_h, Bin::Add, iv, loop_inv);
        let more = s.m.cmp(loop_h, pred::IULT, step, k4);
        s.m.terminate(loop_h, Term::CondBr(more, loop_h, exit));
        s.m.set_phi(iv, vec![(k0, b), (step, loop_h)]);

        s.m.call(exit, writes, vec![k1, k0]);
        s.m.terminate(exit, Term::Ret);

        let inst_id = |v: V| match v {
            V::Inst(id) => id,
            _ => unreachable!(),
        };
        let (h_bind_id, h_heap_id, h_ann_id) = (inst_id(h_bind), inst_id(h_heap), inst_id(h_ann));
        let (c_val_id, shifted_id, sum_id) = (inst_id(c_val), inst_id(shifted), inst_id(sum));
        let (lane_id, deriv_id, srv_id, lds_id, inv_id) = (
            inst_id(lane_val),
            inst_id(deriv_val),
            inst_id(srv_val),
            inst_id(lds_val),
            inst_id(loop_inv),
        );

        s.m.optimise(SINK);

        // Positive: pure CBV + ALU chain sank into `then_b` preserving SSA order.
        assert!(!s.m.blocks[b].body.contains(&c_val_id));
        assert!(!s.m.blocks[b].body.contains(&shifted_id));
        assert!(!s.m.blocks[b].body.contains(&sum_id));
        let p_c = s.m.blocks[then_b].body.iter().position(|&id| id == c_val_id).unwrap();
        let p_sh = s.m.blocks[then_b].body.iter().position(|&id| id == shifted_id).unwrap();
        let p_sum = s.m.blocks[then_b].body.iter().position(|&id| id == sum_id).unwrap();
        assert!(p_c < p_sh && p_sh < p_sum, "sunk chain must preserve SSA dependency order");

        // Negative controls: handles, wave op, deriv op, SRV read, LDS load, and loop invariant stay pinned.
        assert!(s.m.blocks[b].body.contains(&h_bind_id), "createHandleFromBinding stays pinned");
        assert!(s.m.blocks[b].body.contains(&h_heap_id), "createHandleFromHeap stays pinned");
        assert!(s.m.blocks[b].body.contains(&h_ann_id), "annotateHandle stays pinned");
        assert!(s.m.blocks[b].body.contains(&lane_id), "wave op must not sink into branch");
        assert!(s.m.blocks[b].body.contains(&deriv_id), "deriv op must not sink into divergent branch");
        assert!(s.m.blocks[b].body.contains(&srv_id), "Effect::Reads SRV load must not sink");
        assert!(s.m.blocks[b].body.contains(&lds_id), "Op::Load (LDS) must not sink");
        assert!(s.m.blocks[b].body.contains(&inv_id), "loop invariant must not sink into loop");
        assert!(!s.m.write().is_empty());
    }

    #[test]
    fn pr758_binary_i32_and_bfe_constant_folding_and_commutative_cse() {
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        let b = s.entry;
        let lds = s.lds();
        let i32t = s.t.i32;
        let (k0, k1, k4, k8, kf, k1234) = (
            s.m.i32(0),
            s.m.i32(1),
            s.m.i32(4),
            s.m.i32(8),
            s.m.i32(0xF),
            s.m.i32(0x1234_5678),
        );
        let x = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let y = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[k1]);

        // Commutative CSE: UMin(x, y) and UMin(y, x) collapse to a single call.
        let umin_xy = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[x, y]);
        let umin_yx = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[y, x]);
        // Identity & absorbing folds: UMax(x, 0) -> x; UMin(x, 0) -> 0; IMax(x, x) -> x.
        let umax_id = s.op(b, "binary.i32", Attr::ReadNone, i32t, 39, &[x, k0]);
        let umin_zero = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[x, k0]);
        let imax_same = s.op(b, "binary.i32", Attr::ReadNone, i32t, 37, &[y, y]);
        // Constant Ibfe/Ubfe folds: Ubfe(w=8, off=4, 0x1234_5678) = 0x67; Ibfe(w=4, off=0, 0xF) = -1; w=0 -> 0.
        let ubfe_k = s.op(b, "tertiary.i32", Attr::ReadNone, i32t, 52, &[k8, k4, k1234]);
        let ibfe_k = s.op(b, "tertiary.i32", Attr::ReadNone, i32t, 51, &[k4, k0, kf]);
        let bfe_w0 = s.op(b, "tertiary.i32", Attr::ReadNone, i32t, 52, &[k0, y, x]);

        let sum1 = s.m.bin(b, Bin::Add, umin_xy, umin_yx);
        let sum2 = s.m.bin(b, Bin::Add, umax_id, umin_zero);
        let sum3 = s.m.bin(b, Bin::Add, imax_same, ubfe_k);
        let sum4 = s.m.bin(b, Bin::Add, ibfe_k, bfe_w0);
        let t1 = s.m.bin(b, Bin::Add, sum1, sum2);
        let t2 = s.m.bin(b, Bin::Add, sum3, sum4);
        let total = s.m.bin(b, Bin::Add, t1, t2);

        let ptr = s.m.element(b, lds, k0);
        s.m.store(b, ptr, total);
        s.m.terminate(b, Term::Ret);

        s.m.optimise(MODULE);

        let bin_calls = s.m.call_args("dx.op.binary.i32").count();
        let tert_calls = s.m.call_args("dx.op.tertiary.i32").count();
        assert_eq!(bin_calls, 1, "UMin(x,y)+UMin(y,x) CSEs to 1 call and identity/absorbing folds vanish");
        assert_eq!(tert_calls, 0, "constant Ubfe/Ibfe and width==0 must fold away completely");
        assert!(
            s.m.blocks[b].body.iter().any(|&id| {
                matches!(s.m.insts[id as usize].op, Op::Bin(Bin::Add, a, b)
                    if s.m.int_k(a).map(|k| k.1 as u32) == Some(0x67)
                    || s.m.int_k(b).map(|k| k.1 as u32) == Some(0x67)
                    || s.m.int_k(a).map(|k| k.1 as u32) == Some(0x66)
                    || s.m.int_k(b).map(|k| k.1 as u32) == Some(0x66))
            }),
            "folded Ubfe(8,4,0x12345678)=0x67 + Ibfe(4,0,0xF)=-1 must remain observable"
        );
    }

    #[test]
    fn pr759_folds_half_i16_bitcasts_half_compares_and_tracks_native_16bit_usage() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i16t = m.int(16);
        let f16t = m.half();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let sink_ty = m.func_ty(void, vec![f16t, i16t, i1t, i1t, i1t]);
        let sink = m.function("test.sink", sink_ty, None, false);

        let b = m.new_block();
        let one_i16 = m.i16(0x3C00);
        let two_h = m.f16(0x4000);
        let nan_h = m.f16(0x7E00);
        let one_h = m.f16(0x3C00);
        let sub_h = m.f16(0x0001);
        let zero_h = m.f16(0x0000);
        let h_from_i = m.cast(b, Cast::Bitcast, one_i16, f16t);
        let i_from_h = m.cast(b, Cast::Bitcast, two_h, i16t);
        let lt = m.cmp(b, pred::OLT, one_h, two_h);
        let nan_ord = m.cmp(b, pred::ORD, nan_h, two_h);
        let sub_gt = m.cmp(b, pred::OGT, sub_h, zero_h);
        m.call(b, sink, vec![h_from_i, i_from_h, lt, nan_ord, sub_gt]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | DEAD);
        let Some(sink_call) = m.blocks[b].body.iter().copied().find(|&i| {
            matches!(&m.insts[i as usize].op, Op::Call(_, args) if args.len() == 5)
        }) else {
            panic!("missing sink call");
        };
        let Op::Call(_, args) = &m.insts[sink_call as usize].op else {
            unreachable!();
        };
        let args = args.clone();
        assert_eq!(args[0], m.f16(0x3C00));
        assert_eq!(args[1], m.i16(0x4000));
        assert_eq!(args[2], m.bool(true));
        assert_eq!(args[3], m.bool(false));
        assert_eq!(args[4], m.bool(true));

        let mut m2 = Module::default();
        let void2 = m2.void();
        let main_ty2 = m2.func_ty(void2, vec![]);
        m2.function("main", main_ty2, None, true);
        let b2 = m2.new_block();
        let a = m2.f16(0x3C00);
        let c = m2.f16(0x4000);
        let _dead = m2.bin(b2, Bin::Add, a, c);
        m2.terminate(b2, Term::Ret);
        assert!(m2.usage().native_16bit);
        m2.optimise(DEAD);
        assert!(!m2.usage().native_16bit);
    }

    #[test]
    fn pr781_canonical_cmp_guarded_demand_simplify_cfg_and_snan_guard() {
        let make_kit = || {
            let mut m = Module::default();
            let i32t = m.int(32);
            let void = m.void();
            let fty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(fty);
            let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
            let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let b = m.new_block();
            (m, b, reads, writes)
        };
        let stores = |m: &Module, b: usize| -> Vec<Vec<V>> {
            m.blocks[b]
                .body
                .iter()
                .filter_map(|&i| match &m.insts[i as usize].op {
                    Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                        Some(args.clone())
                    }
                    _ => None,
                })
                .collect()
        };

        // 1. Canonical facts propagate flipped comparisons under CFG_GUARD (and stay separate when OFF).
        for cfg_on in [false, true] {
            let (mut m, b, reads, writes) = make_kit();
            let (one, two) = (m.i32(1), m.i32(2));
            let x = m.call(b, reads, vec![one, one]);
            let y = m.call(b, reads, vec![two, two]);
            let c = m.cmp(b, pred::IULT, x, y);
            let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(c, then, other));
            m.terminate(then, Term::Br(join));
            m.terminate(other, Term::Br(join));
            m.terminate(join, Term::Ret);
            let flipped_true = m.cmp(then, pred::IUGT, y, x);
            let flipped_false = m.cmp(then, pred::IULE, y, x);
            let s1 = m.select(then, flipped_true, x, y);
            let s2 = m.select(then, flipped_false, x, y);
            m.call(then, writes, vec![s1, s2]);
            let o1 = m.cmp(other, pred::IULE, y, x);
            let o2 = m.cmp(other, pred::IUGT, y, x);
            let s3 = m.select(other, o1, x, y);
            let s4 = m.select(other, o2, x, y);
            m.call(other, writes, vec![s3, s4]);
            let flags = FOLD | FACTS | DEAD | if cfg_on { CFG_GUARD } else { 0 };
            m.optimise(flags);
            if cfg_on {
                assert_eq!(stores(&m, then), [[x, y]]);
                assert_eq!(stores(&m, other), [[x, y]]);
            } else {
                assert_ne!(stores(&m, then), [[x, y]]);
            }
            m.write();
        }

        // 2. Monotone guarded demand unwraps redundant select chains + preserves traps/lanes/reads/narrow false arm.
        {
            let (mut m, b, reads, writes) = make_kit();
            let i32t = m.int(32);
            let fty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(fty);
            let wave_sum = m.function("dx.op.waveActiveAllOp.i32", fty, Some(Attr::NoUnwind), false);
            let (z, k1, k2, k3, k4) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4));
            let r0 = m.call(b, reads, vec![z, k1]);
            let r1 = m.call(b, reads, vec![z, k2]);
            let d = m.call(b, reads, vec![z, k3]);
            let old = m.call(b, reads, vec![z, k4]);
            let g1 = m.cmp(b, pred::NE, r0, z);
            let c2 = m.cmp(b, pred::NE, r1, z);
            let g2 = m.bin(b, Bin::And, g1, c2);

            // Positive: pure inner select under g1 consumed under g2=(g1&c2) unwraps!
            let inner_ok = m.select(b, g1, d, old);
            let plus = m.bin(b, Bin::Add, inner_ok, k1);
            let out_ok = m.select(b, g2, plus, old);

            // Negative controls: UDiv trap, wave op, memory read, false arm of narrowed guard.
            let safe_div = m.select(b, g1, d, k1);
            let q = m.bin(b, Bin::UDiv, r1, safe_div);
            let out_div = m.select(b, g1, q, old);
            let lane_in = m.select(b, g1, d, z);
            let wsum = m.call(b, wave_sum, vec![k1, lane_in]);
            let out_wave = m.select(b, g1, wsum, old);
            let safe_idx = m.select(b, g1, d, k2);
            let loaded = m.call(b, reads, vec![safe_idx, k1]);
            let out_load = m.select(b, g1, loaded, old);
            let outer_g1 = m.select(b, g1, d, old);
            let out_narrow_f = m.select(b, g2, r1, outer_g1);

            let s1 = m.bin(b, Bin::Add, out_div, out_wave);
            let s2 = m.bin(b, Bin::Add, out_load, out_narrow_f);
            let s3 = m.bin(b, Bin::Add, s1, s2);
            let total = m.bin(b, Bin::Add, s3, out_ok);
            m.call(b, writes, vec![total, z]);
            m.terminate(b, Term::Ret);
            m.optimise(FOLD | REUSE | DEAD | CFG_GUARD);
            let selects = m.blocks[b]
                .body
                .iter()
                .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
                .count();
            // 1 unwrapped (`inner_ok` dropped) + 1 kept (`out_ok`) + 8 negative-control selects = 9.
            assert_eq!(selects, 9, "guarded demand must unwrap pure inner select and preserve all 8 negative controls");
            m.write();
        }

        // 3. MAX_SET=8 saturation stays sound and conservative for both true & false arms.
        for true_arm in [true, false] {
            let (mut m, b, reads, writes) = make_kit();
            let z = m.i32(0);
            let preds: Vec<V> = (1..=10)
                .map(|k| {
                    let kk = m.i32(k);
                    let r = m.call(b, reads, vec![z, kk]);
                    m.cmp(b, pred::NE, r, z)
                })
                .collect();
            let (k20, k21, k22, k23) = (m.i32(20), m.i32(21), m.i32(22), m.i32(23));
            let a_hi = m.call(b, reads, vec![z, k20]);
            let b_hi = m.call(b, reads, vec![z, k21]);
            let c_hi = m.call(b, reads, vec![z, k22]);
            let d_hi = m.call(b, reads, vec![z, k23]);
            let olds: Vec<V> = (30..40)
                .map(|k| {
                    let kk = m.i32(k);
                    m.call(b, reads, vec![z, kk])
                })
                .collect();
            let inner_kept = if true_arm {
                m.select(b, preds[0], a_hi, b_hi)
            } else {
                m.select(b, preds[0], b_hi, a_hi)
            };
            let inner_overflow = if true_arm {
                m.select(b, preds[9], c_hi, d_hi)
            } else {
                m.select(b, preds[9], d_hi, c_hi)
            };
            let mut cur = m.bin(b, Bin::Add, inner_kept, inner_overflow);
            for i in (0..10).rev() {
                cur = if true_arm {
                    m.select(b, preds[i], cur, olds[i])
                } else {
                    m.select(b, preds[i], olds[i], cur)
                };
            }
            m.call(b, writes, vec![cur, z]);
            m.terminate(b, Term::Ret);
            m.optimise(FOLD | REUSE | DEAD | CFG_GUARD);
            let selects: Vec<V> = m.blocks[b]
                .body
                .iter()
                .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
                .map(|&i| V::Inst(i))
                .collect();
            assert_eq!(selects.len(), 11);
            assert!(!selects.contains(&inner_kept));
            assert!(selects.contains(&inner_overflow));
            m.write();
        }

        // 4. simplify_cfg collapses dead diamond + coalesces chains to unlock within-block LOADS.
        {
            let (mut m, b, reads, writes) = make_kit();
            let i32t = m.int(32);
            let (one, two) = (m.i32(1), m.i32(2));
            let x = m.call(b, reads, vec![one, one]);
            let y = m.call(b, reads, vec![two, two]);
            let c = m.cmp(b, pred::IULT, x, y);
            let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(c, then, other));
            let _dead_then = m.bin(then, Bin::Add, x, y);
            let _dead_other = m.bin(other, Bin::Xor, x, y);
            m.terminate(then, Term::Br(join));
            m.terminate(other, Term::Br(join));
            let p = m.phi(join, i32t);
            m.set_phi(p, vec![(x, then), (x, other)]);
            m.call(join, writes, vec![p, y]);
            m.terminate(join, Term::Ret);
            m.optimise(ALL | CFG_GUARD);
            assert_eq!(m.reached().iter().filter(|&&r| r).count(), 1);
            assert!(matches!(m.blocks[b].term, Some(Term::Ret)));
            assert_eq!(stores(&m, b), [[x, y]]);
            m.write();
        }

        // 5. sNaN constant bitcast guard: simplify() and FLOAT_WEB must NOT fold sNaN i32 to f32 const.
        {
            let (mut m, b, _reads, writes) = make_kit();
            let f32t = m.float();
            let i32t = m.int(32);
            let snan = m.i32(0x7f80_0001);
            let inf = m.i32(0x7f80_0000);
            let bc_snan = m.cast(b, Cast::Bitcast, snan, f32t);
            let bc_inf = m.cast(b, Cast::Bitcast, inf, f32t);
            let s1 = m.cast(b, Cast::FpToUi, bc_snan, i32t);
            let s2 = m.cast(b, Cast::FpToUi, bc_inf, i32t);
            m.call(b, writes, vec![s1, s2]);
            m.terminate(b, Term::Ret);
            m.optimise(FOLD | DEAD);
            // bc_snan stays as Cast::Bitcast, bc_inf folds to Const::Float(0x7f80_0000)
            let has_snan_cast = m.blocks[b].body.iter().any(|&id| {
                matches!(m.insts[id as usize].op, Op::Cast(Cast::Bitcast, v) if v == snan)
            });
            let has_inf_cast = m.blocks[b].body.iter().any(|&id| {
                matches!(m.insts[id as usize].op, Op::Cast(Cast::Bitcast, v) if v == inf)
            });
            assert!(has_snan_cast, "sNaN i32 bitcast must not fold to float const");
            assert!(!has_inf_cast, "+Inf i32 bitcast should still fold to float const");
            m.write();
        }
    }

    #[test]
    fn pr782_licm_hoists_invariant_ops_and_dedup_barriers_drops_weaker_predecessor() {
        // 1. Natural loop with split preheader: hoists pure ALU + const CBV + RO SRV load,
        //    but pins SLOT_MEMORY load, derivFineX, and conditional createHandleFromHeap.
        let mut s = Shader::new(false);
        let e = s.entry;
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        let hty = s.t.handle;
        let ud = s.user_data_handle();
        let (k0, k1, k2, k4) = (s.m.i32(0), s.m.i32(1), s.m.i32(2), s.m.i32(4));
        let cbuf_ret = s.m.named_struct("dx.types.CBufRet.f32", vec![f32t; 4]);
        let res_ret = s.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let seed_cb = s.op(e, "cbufferLoadLegacy.f32", Attr::ReadOnly, cbuf_ret, 59, &[ud, k0]);
        let seed = s.m.extract(e, seed_cb, 0);
        let seed_i = s.m.cast(e, Cast::FpToUi, seed, i32t);
        let enter = s.m.cmp(e, pred::NE, seed_i, k0);
        let head = s.m.new_block();
        let cond_blk = s.m.new_block();
        let latch = s.m.new_block();
        let exit = s.m.new_block();
        s.m.terminate(e, Term::CondBr(enter, head, exit));

        // Pre-built read-only SRV handle (not SLOT_MEMORY) & SLOT_MEMORY handle in entry
        let ro_srv = s.heap_handle(e, k1, false, false, (11, 0));
        let mem_srv = s.root_srv_handle(SLOT_MEMORY);

        let iv = s.m.phi(head, i32t);
        let acc = s.m.phi(head, i32t);
        // Loop-invariant pure math + const CBV + RO SRV load (must hoist to split preheader)
        let inv_alu = s.m.bin(head, Bin::Add, seed_i, k4);
        let inv_cb = s.op(head, "cbufferLoadLegacy.f32", Attr::ReadOnly, cbuf_ret, 59, &[ud, k1]);
        let inv_cb0 = s.m.extract(head, inv_cb, 0);
        let undef = s.m.undef(i32t);
        let mask1 = s.m.i8(1);
        let inv_srv = s.op(head, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[ro_srv, k0, undef, mask1, k4]);
        let inv_srv0 = s.m.extract(head, inv_srv, 0);
        // SLOT_MEMORY load in header must NOT hoist!
        let mem_ld = s.op(head, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[mem_srv, k0, undef, mask1, k4]);
        let mem_ld0 = s.m.extract(head, mem_ld, 0);
        // derivFineX in header must NOT hoist!
        let deriv = s.op(head, "derivFineX.f32", Attr::ReadNone, f32t, 83, &[seed]);
        let do_cond = s.m.cmp(head, pred::NE, iv, k0);
        s.m.terminate(head, Term::CondBr(do_cond, cond_blk, latch));

        // Conditional createHandleFromHeap inside loop must NOT hoist (even if licm_cbuf >= 2)
        let f_const = s.m.bool(false);
        let cond_heap = s.op(cond_blk, "createHandleFromHeap", Attr::ReadNone, hty, 218, &[seed_i, f_const, f_const]);
        let cond_ann = s.annotate(cond_blk, cond_heap, 11, 0);
        let cond_ld = s.op(cond_blk, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[cond_ann, k0, undef, mask1, k4]);
        let cond_ld0 = s.m.extract(cond_blk, cond_ld, 0);
        s.m.terminate(cond_blk, Term::Br(latch));

        let picked = s.m.phi(latch, f32t);
        s.m.set_phi(picked, vec![(cond_ld0, cond_blk), (seed, head)]);
        let mix_f = s.m.bin(latch, Bin::Add, inv_cb0, inv_srv0);
        let mix_f2 = s.m.bin(latch, Bin::Add, mem_ld0, deriv);
        let mix_f3 = s.m.bin(latch, Bin::Add, mix_f, mix_f2);
        let mix_f4 = s.m.bin(latch, Bin::Add, mix_f3, picked);
        let mix_i = s.m.cast(latch, Cast::Bitcast, mix_f4, i32t);
        let next_acc = s.m.bin(latch, Bin::Add, acc, inv_alu);
        let next_acc2 = s.m.bin(latch, Bin::Add, next_acc, mix_i);
        let next_iv = s.m.bin(latch, Bin::Add, iv, k1);
        let more = s.m.cmp(latch, pred::IULT, next_iv, k4);
        s.m.terminate(latch, Term::CondBr(more, head, exit));
        s.m.set_phi(iv, vec![(k0, e), (next_iv, latch)]);
        s.m.set_phi(acc, vec![(k0, e), (next_acc2, latch)]);

        let out_phi = s.m.phi(exit, i32t);
        s.m.set_phi(out_phi, vec![(k0, e), (next_acc2, latch)]);
        let uav = s.heap_handle(exit, k2, false, false, (11 | 0x1000, 0));
        let out_f = s.m.cast(exit, Cast::Bitcast, out_phi, f32t);
        let uf = s.m.undef(f32t);
        s.op(exit, "rawBufferStore.f32", Attr::NoUnwind, s.t.void, 140, &[uav, k0, undef, out_f, uf, uf, uf, mask1, k4]);
        s.m.terminate(exit, Term::Ret);

        s.m.optimise(FOLD | REUSE | DEAD | LICM);
        let block_of = |m: &Module, v: V| -> Option<usize> {
            let V::Inst(id) = v else { return None };
            m.blocks.iter().position(|b| b.body.contains(&id))
        };
        assert_ne!(block_of(&s.m, inv_alu), Some(head), "invariant ALU must hoist out of header");
        assert_ne!(block_of(&s.m, inv_cb), Some(head), "invariant const CBV must hoist out of header");
        assert_ne!(block_of(&s.m, inv_srv), Some(head), "invariant RO SRV load in write-free loop must hoist");
        assert_eq!(block_of(&s.m, mem_ld), Some(head), "SLOT_MEMORY load must stay in header");
        assert_eq!(block_of(&s.m, deriv), Some(head), "derivFineX must stay in header");
        assert_eq!(block_of(&s.m, cond_heap), Some(cond_blk), "conditional createHandleFromHeap must NEVER hoist");

        // 2. dedup_barriers drops a weaker earlier barrier immediately followed by a stronger covering one.
        let mut sb = Shader::new(false);
        let b0 = sb.entry;
        emit_barrier(&mut sb, b0, 9);  // TGSM + group (weaker)
        emit_barrier(&mut sb, b0, 11); // TGSM + UAV + group (stronger, covers 9)
        sb.m.terminate(b0, Term::Ret);
        sb.m.optimise(BARRIERS);
        assert_eq!(sb.m.barrier_modes(), vec![11], "stronger subsequent barrier must drop weaker predecessor");
    }

    #[test]
    fn pr783_dynamic_shift_bounds_and_path_sensitive_sink_guards() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let deriv_ty = m.func_ty(f32t, vec![i32t, f32t]);
        let deriv_fn = m.function("dx.op.derivFineX.f32", deriv_ty, Some(Attr::ReadNone), false);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let i8t = m.int(8);
        let raw_ty = m.func_ty(res_ret, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        let raw_fn = m.function("dx.op.rawBufferLoad.f32", raw_ty, Some(Attr::ReadOnly), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);

        // 1. Dynamic LShr / Shl sound bounds: masked `< 32` passes; unmasked / `>= 32` rejected!
        let b = m.new_block();
        let (k0, k1, k4, k16, k31, k32) = (
            m.i32(0),
            m.i32(1),
            m.i32(4),
            m.i32(16),
            m.i32(31),
            m.i32(32),
        );
        let x = m.call(b, reads, vec![k0, k1]);
        let dyn_sh = m.call(b, reads, vec![k1, k0]);
        let bounded_x = m.bin(b, Bin::And, x, k31); // <= 31
        let masked_sh = m.bin(b, Bin::And, dyn_sh, k31); // < 32
        let lshr_ok = m.bin(b, Bin::LShr, bounded_x, masked_sh);
        let lshr_unmasked = m.bin(b, Bin::LShr, bounded_x, dyn_sh);
        let lshr_oob = m.bin(b, Bin::LShr, bounded_x, k32);
        assert_eq!(m.u32_max_bound(lshr_ok, 4), Some(31), "masked dynamic LShr keeps bound");
        assert_eq!(m.u32_max_bound(lshr_unmasked, 4), None, "unmasked dynamic LShr must be rejected");
        assert_eq!(m.u32_max_bound(lshr_oob, 4), None, "const >=32 LShr must be rejected");

        let aligned16 = m.bin(b, Bin::Shl, x, k4);
        let shl_ok = m.bin(b, Bin::Shl, aligned16, masked_sh);
        let shl_unmasked = m.bin(b, Bin::Shl, aligned16, dyn_sh);
        let shl_oob = m.bin(b, Bin::Shl, aligned16, k32);
        assert!(m.even_low_bits(shl_ok, 4) >= 4, "masked dynamic Shl keeps alignment");
        assert_eq!(m.even_low_bits(shl_unmasked, 4), 0, "unmasked dynamic Shl must return 0");
        assert_eq!(m.even_low_bits(shl_oob, 4), 0, "const >=32 Shl must return 0");

        // 2. Module::sink() sinks safe rawBufferLoad to single consumer branch, pins quad-feeding load.
        let cond = m.cmp(b, pred::NE, x, k0);
        let (br_safe, br_deriv, join) = (m.new_block(), m.new_block(), m.new_block());
        let undef = m.undef(i32t);
        let m1 = m.i8(1);
        let k139 = m.i32(139);
        let k83 = m.i32(83);
        let r_safe = m.call(b, raw_fn, vec![k139, k0, k16, undef, m1, k4]);
        let ex_safe = m.extract(b, r_safe, 0);
        let r_deriv = m.call(b, raw_fn, vec![k139, k0, k32, undef, m1, k4]);
        let ex_deriv = m.extract(b, r_deriv, 0);
        m.terminate(b, Term::CondBr(cond, br_safe, br_deriv));

        let safe_i = m.cast(br_safe, Cast::Bitcast, ex_safe, i32t);
        m.call(br_safe, writes, vec![safe_i, k0]);
        m.terminate(br_safe, Term::Br(join));

        let dv = m.call(br_deriv, deriv_fn, vec![k83, ex_deriv]);
        let dv_i = m.cast(br_deriv, Cast::Bitcast, dv, i32t);
        m.call(br_deriv, writes, vec![dv_i, k1]);
        m.terminate(br_deriv, Term::Br(join));
        m.terminate(join, Term::Ret);

        let moved = m.sink();
        assert!(moved >= 2);
        let home = |v: V| -> Option<usize> {
            let V::Inst(id) = v else { return None };
            m.blocks.iter().position(|blk| blk.body.contains(&id))
        };
        assert_eq!(home(r_safe), Some(br_safe), "write-free rawBufferLoad must sink into consumer branch");
        assert_eq!(home(ex_safe), Some(br_safe), "extract of sunk load must sink with it");
        assert_eq!(home(r_deriv), Some(b), "quad-derivative-feeding rawBufferLoad must stay pinned");
        assert_eq!(home(ex_deriv), Some(b), "quad-derivative-feeding extract must stay pinned");
        m.write();
    }

    #[test]
    fn pr844_mutable_private_global_not_cse_or_licm_hoisted_and_blocks_mesh_fold() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);

        let (k0, k1, k4) = (m.i32(0), m.i32(1), m.i32(4));
        let stuck = m.private_global("loop_stuck", k0);
        let entry = m.new_block();
        let head = m.new_block();
        let exit = m.new_block();

        let seed = m.call(entry, reads, vec![k0, k1]);
        let ld_before = m.load(entry, stuck);
        m.terminate(entry, Term::Br(head));

        let iv = m.phi(head, i32t);
        let ld_loop = m.load(head, stuck);
        let hit = m.cmp(head, pred::EQ, iv, seed);
        let next_flag = m.select(head, hit, k1, ld_loop);
        m.store(head, stuck, next_flag);
        let ld_after = m.load(head, stuck);
        let next_iv = m.bin(head, Bin::Add, iv, k1);
        let more = m.cmp(head, pred::IULT, next_iv, k4);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(iv, vec![(k0, entry), (next_iv, head)]);

        let mix = m.bin(exit, Bin::Add, ld_before, ld_after);
        m.call(exit, writes, vec![mix, k0]);
        m.terminate(exit, Term::Ret);

        // Mutable private global load MUST be Effect::Reads (not Pure), must NOT be CSE'd
        // across store or hoisted by LICM, and must refuse fold_mesh_wave32!
        let effects = m.effects();
        let V::Inst(ld_loop_id) = ld_loop else { unreachable!() };
        assert_eq!(m.class(&effects, ld_loop_id), Effect::Reads);
        assert!(!m.fold_mesh_wave32(2, i32t));

        m.optimise(ALL | CFG_GUARD | LICM | CROSS_REUSE);
        let head_loads = m.blocks[head]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Load(p) if p == stuck))
            .count();
        assert_eq!(
            head_loads, 2,
            "mutable loop_stuck loads before/after store must both stay in loop header"
        );
        m.write();
    }
}

/// Where an instruction's result is read: by another instruction, or at
/// the end of a block (a join's value from that block, a branch's
/// condition).
#[derive(Clone, Copy)]
enum SinkReader {
    Inst(u32),
    End(usize),
}

/// The calls a sunk read may pass: outputs, which no read of memory sees.
const SINK_OUTPUTS: [&str; 6] = [
    "storeOutput",
    "storePatchConstant",
    "storeVertexOutput",
    "storePrimitiveOutput",
    "emitIndices",
    "setMeshOutputCounts",
];

/// The reads of memory a sunk read may be: none takes a derivative.
const SUNK_READS: [&str; 5] = [
    "rawBufferLoad",
    "bufferLoad",
    "textureLoad",
    "sampleLevel",
    "textureGather",
];

fn is_quad_or_deriv_name(n: &str) -> bool {
    n.starts_with("deriv")
        || n.starts_with("quad")
        || n.starts_with("wave")
        || n == "sample"
        || n.starts_with("sample.")
        || n == "sampleBias"
        || n.starts_with("sampleBias.")
        || n == "sampleCmp"
        || n.starts_with("sampleCmp.")
        || n == "calculateLOD"
        || n.starts_with("calculateLOD.")
        || n == "checkAccessFullyMapped"
        || n.starts_with("checkAccessFullyMapped.")
}

impl Module {
    /// Whether `p` traces through `Gep` chains to a private (`space == 0`) or
    /// LDS (`space == 3`) global variable.
    fn is_private_or_lds_ptr(&self, mut p: V) -> bool {
        for _ in 0..=self.insts.len() {
            match p {
                V::Global(g) => {
                    let g = &self.globals[g as usize];
                    return (g.init.is_none() || g.mutable) && matches!(g.space, 0 | 3);
                }
                V::Inst(i) => match self.insts[i as usize].op {
                    Op::Gep(_, base, _) => p = base,
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    /// Moves reads of constant buffers, stage inputs, view dimensions,
    /// constant/zero-arg system values, and (along write-free paths) buffers
    /// and images, with the casts and fields taken of them, down to the block
    /// where their result is first needed: the nearest block every reader's
    /// block is dominated by, before its first reader there. Never into a loop
    /// the value was not computed in, and never across a memory write or a
    /// non-TGSM barrier on any path from a memory read to its destination.
    /// Cross-block sinking is blocked when the value transitively reaches a
    /// quad-derivative, wave, or implicit-LOD texture op.
    /// One walk, readers before what they read. Returns how many moved.
    pub(crate) fn sink(&mut self) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        // The blocks of each natural loop, one set per header.
        let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
        for &b in &tree.order {
            for &h in successors(self.blocks[b].term).iter() {
                if !dominates(&tree.idom, h, b) {
                    continue;
                }
                let at = match loops.iter().position(|l| l.0 == h) {
                    Some(at) => at,
                    None => {
                        let mut blocks = vec![false; n];
                        blocks[h] = true;
                        loops.push((h, blocks));
                        loops.len() - 1
                    }
                };
                let mut stack = vec![b];
                while let Some(x) = stack.pop() {
                    if !loops[at].1[x] {
                        loops[at].1[x] = true;
                        stack.extend(tree.preds[x].iter().copied());
                    }
                }
            }
        }
        let mut depth = vec![0usize; n];
        for &b in &tree.order[1..] {
            depth[b] = depth[tree.idom[b]] + 1;
        }
        let mut is_write = vec![false; self.insts.len()];
        let mut has_write = vec![false; n];
        let mut first_write_pos = vec![None::<usize>; n];
        let mut last_write_pos = vec![None::<usize>; n];
        let mut sunk = vec![false; self.funcs.len()];
        let mut is_sunk_read_fn = vec![false; self.funcs.len()];
        let mut is_sysval_fn = vec![false; self.funcs.len()];
        let mut is_quad_fn = vec![false; self.funcs.len()];
        let mut has_quad = false;
        {
            let name = |f: usize| {
                let name = &self.funcs[f].name;
                name.strip_prefix("dx.op.").unwrap_or(name)
            };
            for f in 0..self.funcs.len() {
                let n = name(f);
                let base = n.split('.').next().unwrap_or(n);
                if is_quad_or_deriv_name(n) {
                    is_quad_fn[f] = true;
                    has_quad = true;
                }
                match effects[f] {
                    Effect::Pure => {
                        if matches!(base, "cbufferLoadLegacy" | "getDimensions" | "loadInput") {
                            sunk[f] = true;
                        } else if matches!(
                            base,
                            "threadId"
                                | "threadIdInGroup"
                                | "groupId"
                                | "flattenedThreadIdInGroup"
                                | "coverage"
                                | "sampleIndex"
                                | "isFrontFace"
                        ) {
                            sunk[f] = true;
                            is_sysval_fn[f] = true;
                        }
                    }
                    Effect::Reads => {
                        if SUNK_READS.iter().any(|r| n.starts_with(r)) {
                            sunk[f] = true;
                            is_sunk_read_fn[f] = true;
                        }
                    }
                    _ => {}
                }
            }
            let is_write_inst = |i: u32| -> bool {
                match &self.insts[i as usize].op {
                    Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) => {
                        !self.is_private_or_lds_ptr(*p)
                    }
                    Op::Call(f, args) => {
                        let f = *f as usize;
                        if effects[f] != Effect::Writes {
                            return false;
                        }
                        let n = name(f);
                        if SINK_OUTPUTS.iter().any(|o| n.starts_with(o)) {
                            return false;
                        }
                        if n == "barrier"
                            && args.len() == 2
                            && self.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                            && self.int_k(args[1]).is_some_and(|(_, m)| m == 8)
                        {
                            return false;
                        }
                        true
                    }
                    _ => false,
                }
            };
            for &b in &tree.order {
                for (pos, &i) in self.blocks[b].body.iter().enumerate() {
                    if is_write_inst(i) {
                        is_write[i as usize] = true;
                        has_write[b] = true;
                        first_write_pos[b].get_or_insert(pos);
                        last_write_pos[b] = Some(pos);
                    }
                }
            }
        }
        let movable = |op: &Op| match op {
            Op::Cast(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let f = *f as usize;
                sunk[f] && (!is_sysval_fn[f] || args.iter().all(|&a| matches!(a, V::Const(_))))
            }
            _ => false,
        };
        let mut home = vec![usize::MAX; self.insts.len()];
        let mut readers: Vec<Vec<SinkReader>> = vec![Vec::new(); self.insts.len()];
        // Read on an edge from a block the entry does not reach: stays.
        let mut pinned = vec![false; self.insts.len()];
        for &b in &tree.order {
            let blk = &self.blocks[b];
            for &i in blk.phis.iter().chain(&blk.body) {
                home[i as usize] = b;
            }
            for &i in &blk.phis {
                if let Op::Phi(inc) = &self.insts[i as usize].op {
                    for &(v, from) in inc {
                        if let V::Inst(j) = v {
                            readers[j as usize].push(SinkReader::End(from));
                            pinned[j as usize] |= tree.idom[from] == usize::MAX;
                        }
                    }
                }
            }
            for &i in &blk.body {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        readers[j as usize].push(SinkReader::Inst(i));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(j), ..)) = blk.term {
                readers[j as usize].push(SinkReader::End(b));
            }
        }
        let feeds_quad = if has_quad {
            let mut feeds = vec![false; self.insts.len()];
            let mut q = Vec::new();
            for &blk_id in &tree.order {
                let blk = &self.blocks[blk_id];
                for &inst_id in blk.phis.iter().chain(&blk.body) {
                    if let Op::Call(f, _) = &self.insts[inst_id as usize].op
                        && is_quad_fn[*f as usize]
                        && !feeds[inst_id as usize]
                    {
                        feeds[inst_id as usize] = true;
                        q.push(inst_id);
                    }
                }
            }
            while let Some(u) = q.pop() {
                for_each_operand(&self.insts[u as usize].op, |v| {
                    if let V::Inst(j) = v
                        && !feeds[j as usize]
                    {
                        feeds[j as usize] = true;
                        q.push(j);
                    }
                });
            }
            feeds
        } else {
            Vec::new()
        };
        let common = |mut a: usize, mut b: usize| {
            while depth[a] > depth[b] {
                a = tree.idom[a];
            }
            while depth[b] > depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };
        let mut visit_mark = vec![0u32; n];
        let mut mark = 0u32;
        let mut stack = Vec::new();
        let mut moved = 0;
        for &b in tree.order.iter().rev() {
            for &i in self.blocks[b].body.clone().iter().rev() {
                if !movable(&self.insts[i as usize].op)
                    || readers[i as usize].is_empty()
                    || pinned[i as usize]
                {
                    continue;
                }
                let is_read = matches!(
                    &self.insts[i as usize].op,
                    Op::Call(f, _) if is_sunk_read_fn[*f as usize]
                );
                let at = |r: &SinkReader| match *r {
                    SinkReader::Inst(u) => home[u as usize],
                    SinkReader::End(e) => e,
                };
                let rs = &readers[i as usize];
                let mut to = rs[1..].iter().fold(at(&rs[0]), |t, r| common(t, at(r)));
                while loops.iter().any(|l| l.1[to] && !l.1[b]) {
                    to = tree.idom[to];
                }
                let first = |body: &[u32]| {
                    rs.iter()
                        .filter_map(|r| match *r {
                            SinkReader::Inst(u) if home[u as usize] == to => {
                                body.iter().position(|&x| x == u)
                            }
                            _ => None,
                        })
                        .min()
                        .unwrap_or(body.len())
                };
                let Some(cur) = self.blocks[b].body.iter().position(|&x| x == i) else {
                    continue;
                };
                if to == b {
                    let pos = first(self.blocks[b].body.as_slice());
                    if pos <= cur + 1 {
                        continue;
                    }
                    if is_read {
                        let clear = !has_write[b]
                            || first_write_pos[b].is_some_and(|w| w >= pos)
                            || last_write_pos[b].is_some_and(|w| w <= cur)
                            || !self.blocks[b].body[cur + 1..pos]
                                .iter()
                                .any(|&x| is_write[x as usize]);
                        if !clear {
                            continue;
                        }
                    }
                    let body = &mut self.blocks[b].body;
                    body.remove(cur);
                    body.insert(pos - 1, i);
                    if let Some(fw) = &mut first_write_pos[b]
                        && *fw > cur
                        && *fw < pos
                    {
                        *fw -= 1;
                    }
                    if let Some(lw) = &mut last_write_pos[b]
                        && *lw > cur
                        && *lw < pos
                    {
                        *lw -= 1;
                    }
                } else {
                    if feeds_quad.get(i as usize).copied().unwrap_or(false) {
                        continue;
                    }
                    let pos = first(self.blocks[to].body.as_slice());
                    if is_read {
                        if last_write_pos[b].is_some_and(|w| w > cur)
                            || first_write_pos[to].is_some_and(|w| w < pos)
                        {
                            continue;
                        }
                        if !tree.preds[to].iter().all(|&p| p == b) {
                            if mark == u32::MAX {
                                visit_mark.fill(0);
                                mark = 0;
                            }
                            mark += 1;
                            visit_mark[b] = mark;
                            visit_mark[to] = mark;
                            stack.clear();
                            for &p in &tree.preds[to] {
                                if visit_mark[p] != mark {
                                    visit_mark[p] = mark;
                                    stack.push(p);
                                }
                            }
                            let mut blocked = false;
                            while let Some(u) = stack.pop() {
                                if has_write[u] {
                                    blocked = true;
                                    break;
                                }
                                for &p in &tree.preds[u] {
                                    if visit_mark[p] != mark {
                                        visit_mark[p] = mark;
                                        stack.push(p);
                                    }
                                }
                            }
                            if blocked {
                                continue;
                            }
                        }
                    }
                    self.blocks[b].body.remove(cur);
                    if let Some(fw) = &mut first_write_pos[b]
                        && *fw > cur
                    {
                        *fw -= 1;
                    }
                    if let Some(lw) = &mut last_write_pos[b]
                        && *lw > cur
                    {
                        *lw -= 1;
                    }
                    self.blocks[to].body.insert(pos, i);
                    if let Some(fw) = &mut first_write_pos[to]
                        && *fw >= pos
                    {
                        *fw += 1;
                    }
                    if let Some(lw) = &mut last_write_pos[to]
                        && *lw >= pos
                    {
                        *lw += 1;
                    }
                    home[i as usize] = to;
                }
                moved += 1;
            }
        }
        moved
    }
}

#[cfg(test)]
mod pressure_guard_tests {
    use super::*;

    /// Build a minimal module containing a guarded `select(c, select(c, a, b), d)`
    /// pattern plus `extra_selects` unrelated selects, returning `(module, inner_sel_id)`.
    fn make_guarded_select_module(extra_selects: usize) -> (Module, u32) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let b0 = m.new_block();
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        let sink_fn = m.function("dx.op.testSink.i32", sink_ty, Some(Attr::NoUnwind), false);

        let k93 = m.i32(93);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k2 = m.i32(2);
        let k7 = m.i32(7);
        let x = m.call(b0, tid_fn, vec![k93, k0]);
        let y = m.call(b0, tid_fn, vec![k93, k1]);
        let z = m.call(b0, tid_fn, vec![k93, k2]);
        let cond = m.cmp(b0, pred::NE, x, k0);
        // Inner select guarded by the exact same `cond` in the true arm of outer select:
        // `guarded_facts` simplifies `inner` to `y`.
        let inner = m.select(b0, cond, y, z);
        let mut acc = m.select(b0, cond, inner, k7);
        for n in 0..extra_selects {
            let kn = m.i32(n as u32 + 10);
            let cn = m.cmp(b0, pred::NE, y, kn);
            acc = m.select(b0, cn, acc, z);
        }
        m.call(b0, sink_fn, vec![k0, acc]);
        m.terminate(b0, Term::Ret);
        let V::Inst(inner_id) = inner else { unreachable!() };
        (m, inner_id)
    }

    #[test]
    fn guarded_facts_skipped_when_paired_or_high_select_count() {
        // Control: normal module (<= 4000 selects, !paired) simplifies guarded inner select.
        let (mut normal, inner_id) = make_guarded_select_module(0);
        assert!(normal.simplify_guarded_uses(), "control module should simplify guarded select");
        // Verify outer select no longer reads `inner_id`.
        let still_read = normal.blocks[0].body.iter().any(|&id| {
            let mut hit = false;
            for_each_operand(&normal.insts[id as usize].op, |v| {
                if v == V::Inst(inner_id) {
                    hit = true;
                }
            });
            hit
        });
        assert!(!still_read, "inner guarded select should be unwrapped on normal module");

        // Guard 1a: `paired == true` (LanePairs) must skip `simplify_guarded_uses`.
        let (mut paired, _) = make_guarded_select_module(0);
        paired.paired = true;
        assert!(!paired.simplify_guarded_uses(), "LanePairs module must skip simplify_guarded_uses");

        // Guard 1b: high select density (`> 4000` selects) must skip `simplify_guarded_uses`.
        let (mut dense, _) = make_guarded_select_module(4005);
        assert!(!dense.simplify_guarded_uses(), "module with >4000 selects must skip simplify_guarded_uses");
    }

    /// Build a natural loop whose header has `pre_live` live-in values defined in
    /// the entry block and used inside the loop, plus `hoistable` loop-invariant
    /// expressions computed inside the loop body and consumed in the loop.
    fn make_licm_pressure_module(pre_live: usize, hoistable: usize) -> (Module, usize, usize) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let b_entry = m.new_block();
        let b_hdr = m.new_block();
        let b_exit = m.new_block();

        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        let sink_fn = m.function("dx.op.testSink.i32", sink_ty, Some(Attr::NoUnwind), false);

        let k93 = m.i32(93);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k10 = m.i32(10);
        let base = m.call(b_entry, tid_fn, vec![k93, k0]);

        // Create `pre_live` distinct values defined in entry and used inside the loop.
        let mut outside_vals = Vec::with_capacity(pre_live);
        for n in 0..pre_live {
            let kn = m.i32(n as u32 + 100);
            outside_vals.push(m.bin(b_entry, Bin::Xor, base, kn));
        }
        m.terminate(b_entry, Term::Br(b_hdr));

        // Loop header with induction variable `iv` and accumulator `acc`.
        let iv = m.phi(b_hdr, i32t);
        let acc = m.phi(b_hdr, i32t);
        let mut sum = acc;
        for &ov in &outside_vals {
            sum = m.bin(b_hdr, Bin::Add, sum, ov);
        }
        // `hoistable` loop-invariant 2-step chains (`tmp = base + c; inv = tmp ^ 123`)
        // whose intermediate `tmp` dies once `inv` is also hoisted (net +1 live each).
        let k123 = m.i32(123);
        for n in 0..hoistable {
            let kn = m.i32(n as u32 + 1000);
            let tmp = m.bin(b_hdr, Bin::Add, base, kn);
            let inv = m.bin(b_hdr, Bin::Xor, tmp, k123);
            sum = m.bin(b_hdr, Bin::Add, sum, inv);
        }
        let next_iv = m.bin(b_hdr, Bin::Add, iv, k1);
        let keep_going = m.cmp(b_hdr, pred::IULT, next_iv, k10);
        m.terminate(b_hdr, Term::CondBr(keep_going, b_hdr, b_exit));
        m.set_phi(iv, vec![(k0, b_entry), (next_iv, b_hdr)]);
        m.set_phi(acc, vec![(k0, b_entry), (sum, b_hdr)]);

        m.call(b_exit, sink_fn, vec![k0, sum]);
        m.terminate(b_exit, Term::Ret);
        (m, b_entry, b_hdr)
    }

    #[test]
    fn licm_respects_loop_live_in_cap_and_per_loop_hoist_budget() {
        // Guard 2a: loop already at >= 140 live-in must skip LICM completely.
        let (mut high_live, b_entry, b_hdr) = make_licm_pressure_module(145, 4);
        let pre_entry_len = high_live.blocks[b_entry].body.len();
        let mut cheap = HashMap::new();
        let mut live_added = HashMap::new();
        assert!(
            !high_live.licm(&mut cheap, &mut live_added),
            "loop with >=140 live-in must skip LICM hoisting"
        );
        assert_eq!(high_live.blocks[b_entry].body.len(), pre_entry_len);
        assert_eq!(live_added.get(&b_hdr).copied().unwrap_or(0), 0);

        // Guard 2b: low-pressure loop hoists up to 16 net live-across values (accounting for
        // 2-op chains where the intermediate dies in preheader -> 32 hoisted insts for 16 live)
        // and stops once the +16 per-loop cap is reached.
        let (mut low_live, b_entry2, b_hdr2) = make_licm_pressure_module(10, 24);
        let pre_entry_len2 = low_live.blocks[b_entry2].body.len();
        let mut cheap2 = HashMap::new();
        let mut live_added2 = HashMap::new();
        assert!(low_live.licm(&mut cheap2, &mut live_added2));
        let hoisted_insts = low_live.blocks[b_entry2].body.len() - pre_entry_len2;
        assert_eq!(
            live_added2.get(&b_hdr2).copied().unwrap_or(0),
            16,
            "net live-across hoisted count must be capped at 16"
        );
        assert!(
            hoisted_insts >= 16 && hoisted_insts <= 32,
            "expected 16..=32 hoisted instructions for 16 net live chains, got {hoisted_insts}"
        );
        // A second LICM round on the same header must not exceed the +16 per-loop cap.
        assert!(
            !low_live.licm(&mut cheap2, &mut live_added2),
            "subsequent LICM rounds must respect accumulated per-loop +16 budget"
        );

        // Guard 2c: multi-block loop whose header has low live-in (<140) but an
        // internal body block has >=140 live-in must also skip LICM so hoisting
        // out of an outer loop cannot push a dense inner block into spills.
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let b_entry = m.new_block();
        let b_hdr = m.new_block();
        let b_inner = m.new_block();
        let b_exit = m.new_block();

        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        let sink_fn = m.function("dx.op.testSink.i32", sink_ty, Some(Attr::NoUnwind), false);

        let k93 = m.i32(93);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k10 = m.i32(10);
        let k123 = m.i32(123);
        let base = m.call(b_entry, tid_fn, vec![k93, k0]);
        m.terminate(b_entry, Term::Br(b_hdr));

        let iv = m.phi(b_hdr, i32t);
        let acc = m.phi(b_hdr, i32t);
        // Loop-invariant expression in header (would hoist if only header live-in were checked).
        let inv = m.bin(b_hdr, Bin::Xor, base, k123);
        // 145 loop-variant values defined in `b_hdr` and consumed in `b_inner`,
        // keeping `live_in[b_hdr]` tiny (~3) while `live_in[b_inner] >= 145`.
        let mut body_vals = Vec::with_capacity(145);
        for n in 0..145 {
            let kn = m.i32(n as u32 + 500);
            body_vals.push(m.bin(b_hdr, Bin::Add, iv, kn));
        }
        m.terminate(b_hdr, Term::Br(b_inner));

        let mut sum = m.bin(b_inner, Bin::Add, acc, inv);
        for &bv in &body_vals {
            sum = m.bin(b_inner, Bin::Xor, sum, bv);
        }
        let next_iv = m.bin(b_inner, Bin::Add, iv, k1);
        let keep_going = m.cmp(b_inner, pred::IULT, next_iv, k10);
        m.terminate(b_inner, Term::CondBr(keep_going, b_hdr, b_exit));
        m.set_phi(iv, vec![(k0, b_entry), (next_iv, b_inner)]);
        m.set_phi(acc, vec![(k0, b_entry), (sum, b_inner)]);

        m.call(b_exit, sink_fn, vec![k0, sum]);
        m.terminate(b_exit, Term::Ret);

        let pre_entry_len3 = m.blocks[b_entry].body.len();
        let mut cheap3 = HashMap::new();
        let mut live_added3 = HashMap::new();
        assert!(
            !m.licm(&mut cheap3, &mut live_added3),
            "loop whose inner block has >=140 live-in must skip LICM even when header live-in is low"
        );
        assert_eq!(m.blocks[b_entry].body.len(), pre_entry_len3);
    }
}

#[cfg(test)]
mod inst_set_tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum RefKey {
        Bin(u8, V, V),
        Cast(u8, Ty, V),
        Cmp(u8, V, V),
        Select(V, V, V),
        Extract(V, u32),
        Call(u32, Vec<V>),
        Gep(Ty, V, Vec<V>),
        Load(V),
    }

    fn ref_key(
        insts: &[Inst],
        types: &[TypeDef],
        consts: &[(Ty, Const)],
        ctx: KeyCtx,
        i: u32,
    ) -> Option<RefKey> {
        let inst = &insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                RefKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                if ctx.canonical_cmps {
                    let (cp, ca, cb) = canonical_cmp(*p, *a, *b);
                    RefKey::Cmp(cp, ca, cb)
                } else {
                    RefKey::Cmp(*p, *a, *b)
                }
            }
            Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
            Op::Extract(a, n) => RefKey::Extract(*a, *n),
            Op::Call(f, args) => {
                if ctx.binary_i32 == Some(*f)
                    && args.len() == 3
                    && is_comm_bin_i32_op(consts, types, args[0])
                    && args[2] < args[1]
                {
                    RefKey::Call(*f, vec![args[0], args[2], args[1]])
                } else {
                    RefKey::Call(*f, args.clone())
                }
            }
            Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => RefKey::Load(*p),
            _ => return None,
        })
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));
        // Const(0) = 37 (IMax, commutative), Const(1) = 40 (UMin, commutative), Const(2) = 10 (non-comm)
        let consts = vec![
            (i32t, Const::Int(37)),
            (i32t, Const::Int(40)),
            (i32t, Const::Int(10)),
            (i32t, Const::Int(100)),
            (i32t, Const::Int(200)),
            (i32t, Const::Int(300)),
        ];
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        let mut insts = Vec::new();
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y) });
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y) });
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y) });
                    // Flipped comparisons (IUGT vs IULT) to exercise canonical_cmps!
                    insts.push(Inst { ty: i1t, op: Op::Cmp(pred::IULT, x, y) });
                    insts.push(Inst { ty: i1t, op: Op::Cmp(pred::IUGT, y, x) });
                    // Commutative dx.op.binary.i32 (fn 0) with op 37/40 vs non-comm op 10!
                    insts.push(Inst { ty: i32t, op: Op::Call(0, vec![vals[0], x, y]) });
                    insts.push(Inst { ty: i32t, op: Op::Call(0, vec![vals[2], x, y]) });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4) });
                insts.push(Inst { ty: i32t, op: Op::Call(1 + (k % 2), vec![vals[0], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]) });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]) });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]) });
        }

        for canonical_cmps in [false, true] {
            let ctx = KeyCtx { canonical_cmps, binary_i32: Some(0) };
            let mut set = InstSet::default();
            let mut ref_map: HashMap<RefKey, V> = HashMap::new();
            let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
            let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ u64::from(canonical_cmps);
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };

            for step in 0..2_000 {
                let action = next() % 10;
                if action == 0 && !active.is_empty() && step % 37 == 0 {
                    set.clear();
                    ref_map.clear();
                    active.clear();
                    assert_eq!(set.len, 0);
                } else if action < 4 && !active.is_empty() {
                    let pos = (next() as usize) % active.len();
                    let (hash, idx, key) = active.swap_remove(pos);
                    set.remove(hash, idx);
                    assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
                    assert_eq!(set.len, ref_map.len());
                } else {
                    let idx = (next() as usize % insts.len()) as u32;
                    let rk = ref_key(&insts, &types, &consts, ctx, idx);
                    match (set.get_or_insert(&insts, &types, &consts, ctx, idx), rk) {
                        (Lookup::Unkeyable, None) => {}
                        (Lookup::Hit(got), Some(key)) => {
                            assert_eq!(ref_map.get(&key).copied(), Some(got));
                        }
                        (Lookup::Inserted(hash), Some(key)) => {
                            assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                            active.push((hash, idx, key));
                        }
                        other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                    }
                    assert_eq!(set.len, ref_map.len());
                }
            }
            while let Some((hash, idx, key)) = active.pop() {
                set.remove(hash, idx);
                assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
            }
            assert_eq!(set.len, 0);
            assert!(ref_map.is_empty());
        }
    }
}

/// Static IEEE-754 properties tracked by [`Module::float_nonneg_info`].
#[derive(Clone, Copy, Default)]
struct FloatNonNeg {
    bound: Option<f32>,
    nonneg_zero: bool,
    unit_interval: bool,
}

/// Bitwise equality of two `f32` values (treats `-0.0` vs `+0.0` as distinct).
#[cfg(test)]
mod mleg_fold_tests {
    use super::*;
    use crate::emit::TEST_MLEG_FOLD;
    use crate::emit::shader::Shader;

    fn with_mleg_fold<R>(on: bool, f: impl FnOnce() -> R) -> R {
        struct Reset(Option<bool>);
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_MLEG_FOLD.with(|c| c.set(self.0));
            }
        }
        let prev = TEST_MLEG_FOLD.with(|c| c.replace(Some(on)));
        let _guard = Reset(prev);
        f()
    }

    fn emit_legacy_mul_nvidia_const(s: &mut Shader, b: usize, x: V, k: V) -> V {
        let m = s.m.bin(b, Bin::Mul, x, k);
        let zero = s.m.f32(0);
        let z = s.m.cmp(b, pred::OEQ, x, zero);
        s.m.select(b, z, zero, m)
    }

    fn emit_legacy_mul_nvidia_min(s: &mut Shader, b: usize, a: V, bb: V) -> V {
        let m = s.m.bin(b, Bin::Mul, a, bb);
        let f32t = s.t.f32;
        let aa = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[a]);
        let ab = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[bb]);
        let mn = s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[aa, ab]);
        let zero = s.m.f32(0);
        let z = s.m.cmp(b, pred::OEQ, mn, zero);
        s.m.select(b, z, zero, m)
    }

    fn emit_legacy_mul_generic(s: &mut Shader, b: usize, a: V, bb: V) -> V {
        let m = s.m.bin(b, Bin::Mul, a, bb);
        let zero = s.m.f32(0);
        let az = s.m.cmp(b, pred::OEQ, a, zero);
        let bz = s.m.cmp(b, pred::OEQ, bb, zero);
        let z = s.m.bin(b, Bin::Or, az, bz);
        s.m.select(b, z, zero, m)
    }

    fn count_selects(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count()
    }

    fn load_unknown_f32(s: &mut Shader, b: usize, row: u32) -> (V, V) {
        let h = s.user_data_handle();
        s.user_data = s.user_data.max(row * 4 + 4);
        let row_v = s.m.i32(row);
        let r = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, row_v]);
        let xi = s.m.extract(b, r, 0);
        let xf = s.m.cast(b, Cast::Bitcast, xi, s.t.f32);
        (xi, xf)
    }

    fn sink_f32(s: &mut Shader, b: usize, v: V) {
        let u = s.root_uav_handle(0);
        let zero = s.m.i32(0);
        let iu = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let fu = s.m.undef(s.t.f32);
        let _ = s.op(
            b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[u, zero, iu, v, fu, fu, fu, mask, align],
        );
    }

    #[test]
    fn folds_bit_exact_tier1_positive_cases_and_respects_switch() {
        let build = |shape: u8, mode: u8| -> Shader {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let f32t = s.t.f32;
            let (ui, xf) = load_unknown_f32(&mut s, b, 0);
            let (_, yf) = load_unknown_f32(&mut s, b, 1);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
            let abs_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
            let u2f = s.m.cast(b, Cast::UiToFp, ui, f32t);
            let one = s.m.f32(1.0f32.to_bits());
            let one_minus_sat = s.m.bin(b, Bin::Sub, one, sat_x);
            let eps = s.m.f32(1e-5f32.to_bits());
            let pos_max = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[xf, eps]);
            let sqrt_sat = s.op(b, "unary.f32", Attr::ReadNone, f32t, 24, &[sat_x]);
            let k_pos = s.m.f32(2.5f32.to_bits());

            let res = match (shape, mode) {
                (0, 0) => emit_legacy_mul_nvidia_const(&mut s, b, sat_x, k_pos),
                (0, 1) => emit_legacy_mul_nvidia_const(&mut s, b, abs_x, k_pos),
                (0, 2) => emit_legacy_mul_nvidia_const(&mut s, b, pos_max, k_pos),
                (0, 3) => emit_legacy_mul_nvidia_const(&mut s, b, one_minus_sat, k_pos),
                (1, 0) => emit_legacy_mul_nvidia_min(&mut s, b, sat_x, sat_y),
                (1, 1) => emit_legacy_mul_nvidia_min(&mut s, b, u2f, one_minus_sat),
                (1, 2) => emit_legacy_mul_nvidia_min(&mut s, b, sqrt_sat, sat_y),
                (2, 0) => emit_legacy_mul_generic(&mut s, b, sat_x, sat_y),
                _ => emit_legacy_mul_generic(&mut s, b, abs_x, k_pos),
            };
            sink_f32(&mut s, b, res);
            s.m.terminate(b, Term::Ret);
            s
        };

        for (shape, mode) in [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1)] {
            let mut on = build(shape, mode);
            with_mleg_fold(true, || on.m.optimise(FOLD | DEAD));
            assert_eq!(count_selects(&on.m), 0, "expected fold for shape={shape} mode={mode}");
            on.m.verify_ssa().expect("SSA after mleg fold");

            let mut off = build(shape, mode);
            with_mleg_fold(false, || off.m.optimise(FOLD | DEAD));
            assert_eq!(count_selects(&off.m), 1, "LARP_MLEG_FOLD=0 must keep select for shape={shape} mode={mode}");
        }
    }

    #[test]
    fn refuses_all_unsafe_neg_zero_inf_nan_and_overflow_traps() {
        let build_trap = |case: u8| -> Shader {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let f32t = s.t.f32;
            let (si, xf) = load_unknown_f32(&mut s, b, 0);
            let (_, yf) = load_unknown_f32(&mut s, b, 1);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let abs_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[yf]);
            let s2f = s.m.cast(b, Cast::SiToFp, si, f32t);
            let zero = s.m.f32(0);
            let fmax_zero = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[xf, zero]);
            let sqrt_unk = s.op(b, "unary.f32", Attr::ReadNone, f32t, 24, &[xf]);
            let half = s.m.f32(0.5f32.to_bits());
            let half_minus_sat = s.m.bin(b, Bin::Sub, half, sat_x);
            let big = s.m.f32(1e30f32.to_bits());
            let huge = s.m.bin(b, Bin::Mul, big, big);
            let k_pos = s.m.f32(2.0f32.to_bits());
            let k_neg = s.m.f32((-2.0f32).to_bits());
            let k_subnorm = s.m.f32(0x0000_0001); // positive subnormal (FTZ -> +0.0!)
            let k_neg_zero = s.m.f32(0x8000_0000);

            let res = match case {
                // 0: negative const * saturate (-2.0 * +0.0 = -0.0 != +0.0)
                0 => emit_legacy_mul_nvidia_const(&mut s, b, sat_x, k_neg),
                // 1: -0.0 const * saturate
                1 => emit_legacy_mul_nvidia_min(&mut s, b, sat_x, k_neg_zero),
                // 2: SiToFp * (-2.0) (0 * -2.0 == -0.0 != +0.0!)
                2 => emit_legacy_mul_nvidia_const(&mut s, b, s2f, k_neg),
                // 11: two-factor FMin(FAbs(SiToFp), FAbs(sat_x)) (-1.0 * +0.0 == -0.0 != +0.0!)
                11 => emit_legacy_mul_nvidia_min(&mut s, b, s2f, sat_x),
                // 3: FMax(x, +0.0) * 2.0 (IEEE-754-2008 max(-0.0, +0.0) can be -0.0)
                3 => emit_legacy_mul_nvidia_const(&mut s, b, fmax_zero, k_pos),
                // 4: Sqrt(unknown) * 2.0 (sqrt(-0.0) == -0.0)
                4 => emit_legacy_mul_nvidia_const(&mut s, b, sqrt_unk, k_pos),
                // 5: Saturate * FAbs(unknown) (+0.0 * +Inf == NaN != +0.0!)
                5 => emit_legacy_mul_nvidia_min(&mut s, b, sat_x, abs_y),
                // 6: Saturate * unknown (+0.0 * NaN/Inf or -1.0)
                6 => emit_legacy_mul_nvidia_min(&mut s, b, sat_x, yf),
                // 7: positive subnormal const * FAbs(unknown) (FTZ flushes k to +0.0 -> +0.0 * +Inf = NaN!)
                7 => emit_legacy_mul_nvidia_min(&mut s, b, abs_y, k_subnorm),
                // 8: (0.5 - saturate(x)) * 2.0 (can be negative!)
                8 => emit_legacy_mul_nvidia_const(&mut s, b, half_minus_sat, k_pos),
                // 9: overflowing product (1e30 * 1e30 = +Inf) * saturate(x) (+Inf * +0.0 = NaN!)
                9 => emit_legacy_mul_nvidia_min(&mut s, b, huge, sat_x),
                // 10: non-NVIDIA generic shape with Saturate * FAbs(unknown)
                _ => emit_legacy_mul_generic(&mut s, b, sat_x, abs_y),
            };
            sink_f32(&mut s, b, res);
            s.m.terminate(b, Term::Ret);
            s
        };

        for case in 0..=11u8 {
            let mut s = build_trap(case);
            with_mleg_fold(true, || s.m.optimise(FOLD | DEAD));
            assert_eq!(count_selects(&s.m), 1, "unsafe trap case {case} must NOT be folded");
        }
    }

    #[test]
    fn exhaustive_ieee754_oracle_bit_exact_under_ftz0_and_ftz1() {
        let flush = |x: f32, ftz: bool| -> f32 {
            if ftz && x.is_subnormal() {
                if x.to_bits() >> 31 != 0 { -0.0 } else { 0.0 }
            } else {
                x
            }
        };
        let legacy_mul_ref = |a: f32, b: f32, ftz: bool| -> u32 {
            let (fa, fb) = (flush(a, ftz), flush(b, ftz));
            if fa == 0.0 || fb == 0.0 {
                0.0f32.to_bits()
            } else {
                flush(fa * fb, ftz).to_bits()
            }
        };
        let plain_mul = |a: f32, b: f32, ftz: bool| -> u32 {
            flush(flush(a, ftz) * flush(b, ftz), ftz).to_bits()
        };

        let nonneg_finite: &[f32] = &[
            0.0,
            f32::from_bits(1),           // min +subnormal
            f32::from_bits(0x007f_ffff), // max +subnormal
            f32::MIN_POSITIVE,
            0.5,
            1.0,
            2.5,
            1e30,
            f32::MAX,
        ];
        let pos_normal: &[f32] = &[f32::MIN_POSITIVE, 0.5, 1.0, 2.5, 255.0, 1e30, f32::MAX];
        let nonneg_any: &[f32] = &[
            0.0,
            f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
            1.0,
            1e30,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ];

        for ftz in [false, true] {
            // Theorem 1: NonNegFinite * NonNegFinite -> 100% bit-exact (even on overflow to +Inf!).
            for &a in nonneg_finite {
                for &b in nonneg_finite {
                    assert_eq!(
                        legacy_mul_ref(a, b, ftz),
                        plain_mul(a, b, ftz),
                        "NonNegFinite mismatch: a={a:?} b={b:?} ftz={ftz}"
                    );
                }
            }
            // Theorem 2: PosNormalConst * NonNegAny (including +Inf and +NaN!) -> 100% bit-exact.
            for &k in pos_normal {
                for &x in nonneg_any {
                    let l = legacy_mul_ref(k, x, ftz);
                    let p = plain_mul(k, x, ftz);
                    if x.is_nan() {
                        assert!(f32::from_bits(l).is_nan() && f32::from_bits(p).is_nan());
                    } else {
                        assert_eq!(l, p, "PosNormalConst mismatch: k={k:?} x={x:?} ftz={ftz}");
                    }
                }
            }
            // Theorem 3 (Tier-2 sinks): over ALL signed/Inf/NaN/subnormal `(a, b)` pairs,
            // `NMax(x, k)` (k >= f32::MIN_POSITIVE) and D3D12/NV/AMD `Saturate(x)` yield
            // bit-identical results for `legacy_mul(a, b)` and `plain_mul(a, b)`.
            let all_vals: &[f32] = &[
                0.0,
                -0.0,
                f32::from_bits(1),
                f32::from_bits(0x8000_0001),
                f32::from_bits(0x007f_ffff),
                f32::from_bits(0x807f_ffff),
                f32::MIN_POSITIVE,
                -f32::MIN_POSITIVE,
                0.5,
                -0.5,
                1.0,
                -1.0,
                1e30,
                -1e30,
                f32::MAX,
                -f32::MAX,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
            ];
            let nmax = |x: f32, k: f32| -> u32 {
                if x.is_nan() || x < k {
                    k.to_bits()
                } else {
                    x.to_bits()
                }
            };
            let sat_hw = |x: f32| -> u32 {
                if x.is_nan() || x <= 0.0 {
                    0.0f32.to_bits()
                } else if x >= 1.0 {
                    1.0f32.to_bits()
                } else {
                    x.to_bits()
                }
            };
            for &a in all_vals {
                for &b in all_vals {
                    let lv = f32::from_bits(legacy_mul_ref(a, b, ftz));
                    let pv = f32::from_bits(plain_mul(a, b, ftz));
                    assert_eq!(
                        sat_hw(lv),
                        sat_hw(pv),
                        "Saturate sink mismatch: a={a:?} b={b:?} ftz={ftz}"
                    );
                    for &k in &[f32::MIN_POSITIVE, 1e-6f32, 0.5, 1.0, f32::MAX] {
                        assert_eq!(
                            nmax(lv, k),
                            nmax(pv, k),
                            "FMax sink mismatch: a={a:?} b={b:?} k={k:?} ftz={ftz}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tier2_absorbing_sinks_fold_all_shapes_and_refuse_unsafe_sinks() {
        let build_sink_case = |shape: u8, sink_kind: u8| -> Shader {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let f32t = s.t.f32;
            let (_, xf) = load_unknown_f32(&mut s, b, 0);
            let (_, yf) = load_unknown_f32(&mut s, b, 1);
            let k_neg = s.m.f32((-2.0f32).to_bits());
            let sel = match shape {
                0 => emit_legacy_mul_nvidia_min(&mut s, b, xf, yf),
                1 => emit_legacy_mul_nvidia_const(&mut s, b, xf, k_neg),
                2 => emit_legacy_mul_generic(&mut s, b, xf, yf),
                // Unrelated select (NOT a legacy_mul zero guard): must NEVER fold!
                _ => {
                    let prod = s.m.bin(b, Bin::Mul, xf, yf);
                    let one = s.m.f32(1.0f32.to_bits());
                    let zero = s.m.f32(0);
                    let cond = s.m.cmp(b, pred::OGT, xf, one);
                    s.m.select(b, cond, zero, prod)
                }
            };
            let out = match sink_kind {
                // Positive sinks:
                0 => s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[sel]), // Saturate
                1 => {
                    let k = s.m.f32(0.5f32.to_bits());
                    s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[sel, k]) // FMax(sel, 0.5)
                }
                2 => {
                    let k = s.m.f32(f32::MIN_POSITIVE.to_bits());
                    s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[k, sel]) // FMax(MIN_POSITIVE, sel)
                }
                3 => {
                    // Multiple uses, ALL absorbing sinks: Saturate(sel) + FMax(sel, 0.25)
                    let a = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[sel]);
                    let k = s.m.f32(0.25f32.to_bits());
                    let b2 = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[sel, k]);
                    s.m.bin(b, Bin::Add, a, b2)
                }
                // Unsafe sinks (MUST refuse):
                4 => {
                    let k = s.m.f32(0); // +0.0 (maxNum(-0.0, +0.0) may be -0.0)
                    s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[sel, k])
                }
                5 => {
                    let k = s.m.f32(0x0000_0001); // +subnormal (FTZ -> +0.0!)
                    s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[sel, k])
                }
                6 => {
                    let k = s.m.f32((-0.5f32).to_bits()); // negative constant
                    s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[sel, k])
                }
                7 => {
                    let k = s.m.f32(f32::INFINITY.to_bits()); // +Inf
                    s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[sel, k])
                }
                8 => {
                    let k = s.m.f32(f32::NAN.to_bits()); // NaN
                    s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[sel, k])
                }
                9 => s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[sel, yf]), // dynamic FMax
                _ => {
                    // Mixed: Saturate(sel) + raw FAdd(sel, yf) (non-absorbing use!)
                    let a = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[sel]);
                    let b2 = s.m.bin(b, Bin::Add, sel, yf);
                    s.m.bin(b, Bin::Add, a, b2)
                }
            };
            sink_f32(&mut s, b, out);
            s.m.terminate(b, Term::Ret);
            s
        };

        // All 3 legacy_mul shapes fold on every positive sink (0..=3) and respect LARP_MLEG_FOLD=0.
        for shape in 0..=2u8 {
            for sink_kind in 0..=3u8 {
                let mut on = build_sink_case(shape, sink_kind);
                with_mleg_fold(true, || on.m.optimise(FOLD | DEAD));
                assert_eq!(
                    count_selects(&on.m),
                    0,
                    "Tier-2 must fold shape={shape} sink={sink_kind}"
                );
                on.m.verify_ssa().expect("Tier-2 SSA");

                let mut off = build_sink_case(shape, sink_kind);
                with_mleg_fold(false, || off.m.optimise(FOLD | DEAD));
                assert_eq!(
                    count_selects(&off.m),
                    1,
                    "LARP_MLEG_FOLD=0 must keep select for shape={shape} sink={sink_kind}"
                );
            }
        }
        // Unrelated non-legacy_mul select (shape=3) must NEVER fold even into Saturate!
        let mut unrelated = build_sink_case(3, 0);
        with_mleg_fold(true, || unrelated.m.optimise(FOLD | DEAD));
        assert_eq!(count_selects(&unrelated.m), 1, "unrelated select must NEVER fold");

        // All unsafe sinks (4..=10) must NEVER fold!
        for sink_kind in 4..=10u8 {
            let mut bad = build_sink_case(0, sink_kind);
            with_mleg_fold(true, || bad.m.optimise(FOLD | DEAD));
            assert_eq!(
                count_selects(&bad.m),
                1,
                "unsafe sink_kind={sink_kind} must NOT fold"
            );
        }

        // Phi use feeding Saturate must NOT fold (sel is consumed by a Phi, not directly by Saturate).
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b0 = s.entry;
        let b1 = s.m.new_block();
        let b2 = s.m.new_block();
        let bj = s.m.new_block();
        let f32t = s.t.f32;
        let (xi, xf) = load_unknown_f32(&mut s, b0, 0);
        let (_, yf) = load_unknown_f32(&mut s, b0, 1);
        let zero_i = s.m.i32(0);
        let cond = s.m.cmp(b0, pred::NE, xi, zero_i);
        s.m.terminate(b0, Term::CondBr(cond, b1, b2));
        let sel = emit_legacy_mul_nvidia_min(&mut s, b1, xf, yf);
        s.m.terminate(b1, Term::Br(bj));
        s.m.terminate(b2, Term::Br(bj));
        let phi = s.m.phi(bj, f32t);
        s.m.set_phi(phi, vec![(sel, b1), (yf, b2)]);
        let sat = s.op(bj, "unary.f32", Attr::ReadNone, f32t, 7, &[phi]);
        sink_f32(&mut s, bj, sat);
        s.m.terminate(bj, Term::Ret);
        with_mleg_fold(true, || s.m.optimise(FOLD | DEAD));
        assert_eq!(count_selects(&s.m), 1, "phi-consumed select must NOT fold");
    }

    #[test]
    fn tier3_zero_sign_sinks_and_float_nonneg_extensions_fold_and_guard_traps() {
        let build_tier3 = |kind: u8| -> Shader {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let f32t = s.t.f32;
            let i32t = s.t.i32;
            let (si, xf) = load_unknown_f32(&mut s, b, 0);
            let (_, yf) = load_unknown_f32(&mut s, b, 1);
            let k_neg = s.m.f32((-0.25f32).to_bits());
            let k_pos = s.m.f32(2.0f32.to_bits());
            let one = s.m.f32(1.0f32.to_bits());
            let zero = s.m.f32(0);
            let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
            let s2f = s.m.cast(b, Cast::SiToFp, si, f32t);

            let out = match kind {
                // Tier-3A float_nonneg_info: x*x + y*y -> rsqrt -> mleg(* 2.0) folds at Tier-1!
                0 => {
                    let x2 = s.m.bin(b, Bin::Mul, xf, xf);
                    let len2 = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[yf, yf, x2]);
                    let inv = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[len2]);
                    emit_legacy_mul_nvidia_const(&mut s, b, inv, k_pos)
                }
                // Tier-3A: Exp(sat_y) -> mleg(* 2.0) and (sat_y / 255.0) -> mleg(* sat_y)
                1 => {
                    let e = s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[sat_y]);
                    emit_legacy_mul_nvidia_const(&mut s, b, e, k_pos)
                }
                2 => {
                    let d = s.m.bin(b, Bin::UDiv, sat_y, k_pos);
                    emit_legacy_mul_nvidia_min(&mut s, b, d, sat_y)
                }
                // Tier-2: FMin(unbounded mleg, -0.5) folds even for unbounded a*b
                3 => {
                    let sel = emit_legacy_mul_nvidia_min(&mut s, b, xf, yf);
                    let k = s.m.f32((-0.5f32).to_bits());
                    s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[sel, k])
                }
                // Tier-3B: const mleg (k < 0, |k| < 1) feeding FCmp
                4 => {
                    let sel = emit_legacy_mul_nvidia_const(&mut s, b, xf, k_neg);
                    let cmp = s.m.cmp(b, pred::OGT, sel, one);
                    let ci = s.m.cast(b, Cast::ZExt, cmp, i32t);
                    s.m.cast(b, Cast::Bitcast, ci, f32t)
                }
                // Tier-3B: const mleg feeding FpToUi
                5 => {
                    let sel = emit_legacy_mul_nvidia_const(&mut s, b, xf, k_neg);
                    let ui = s.m.cast(b, Cast::FpToUi, sel, i32t);
                    s.m.cast(b, Cast::Bitcast, ui, f32t)
                }
                // Tier-3B: const mleg feeding FAbs / Cos / Exp
                6 => {
                    let sel = emit_legacy_mul_nvidia_const(&mut s, b, xf, k_neg);
                    s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[sel])
                }
                // Tier-3B: const mleg feeding FAdd(sel, +1.0) and FSub(+0.0, sel)
                7 => {
                    let sel = emit_legacy_mul_nvidia_const(&mut s, b, xf, k_neg);
                    let a = s.m.bin(b, Bin::Add, sel, one);
                    let b2 = s.m.bin(b, Bin::Sub, zero, sel);
                    s.m.bin(b, Bin::Add, a, b2)
                }
                // Tier-3B: const mleg feeding FMad(sel, yf, sat_y) (c is nonneg_zero!)
                8 => {
                    let sel = emit_legacy_mul_nvidia_const(&mut s, b, xf, k_neg);
                    s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[sel, yf, sat_y])
                }
                // Tier-3B: signed finite var*var (SiToFp * sat_y) feeding FMad(xf, xf, sel)
                9 => {
                    let sel = emit_legacy_mul_nvidia_min(&mut s, b, s2f, sat_y);
                    s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[xf, xf, sel])
                }
                // Tier-3B: chained mleg(mleg(xf, -0.25), yf) -> inner folds, outer remains (1 select!)
                10 => {
                    let inner = emit_legacy_mul_nvidia_const(&mut s, b, xf, k_neg);
                    emit_legacy_mul_nvidia_min(&mut s, b, inner, yf)
                }
                // Tier-3B: const mleg feeding squaring Mul(sel, sel)
                11 => {
                    let sel = emit_legacy_mul_nvidia_const(&mut s, b, xf, k_neg);
                    s.m.bin(b, Bin::Mul, sel, sel)
                }
                // --- NEGATIVE TRAPS (MUST KEEP 1 SELECT) ---
                // 20: unbounded var*var feeding FCmp (0 * Inf -> NaN vs +0.0 changes FCmp!)
                20 => {
                    let sel = emit_legacy_mul_nvidia_min(&mut s, b, xf, yf);
                    let cmp = s.m.cmp(b, pred::OGT, sel, one);
                    let ci = s.m.cast(b, Cast::ZExt, cmp, i32t);
                    s.m.cast(b, Cast::Bitcast, ci, f32t)
                }
                // 21: unbounded var*var feeding Exp (0 * Inf -> NaN != +0.0!)
                21 => {
                    let sel = emit_legacy_mul_nvidia_min(&mut s, b, xf, yf);
                    s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[sel])
                }
                // 22: const mleg feeding FAdd(sel, yf) where yf may be -0.0
                22 => {
                    let sel = emit_legacy_mul_nvidia_const(&mut s, b, xf, k_neg);
                    s.m.bin(b, Bin::Add, sel, yf)
                }
                // 23: const mleg feeding FAdd(sel, sel) (-0.0 + -0.0 == -0.0 != +0.0!)
                23 => {
                    let sel = emit_legacy_mul_nvidia_const(&mut s, b, xf, k_neg);
                    s.m.bin(b, Bin::Add, sel, sel)
                }
                // 24: const mleg feeding FSub(sel, +0.0) (-0.0 - +0.0 == -0.0 != +0.0!)
                24 => {
                    let sel = emit_legacy_mul_nvidia_const(&mut s, b, xf, k_neg);
                    s.m.bin(b, Bin::Sub, sel, zero)
                }
                // 25: const mleg feeding FMad(sel, yf, yf) where c may be -0.0
                25 => {
                    let sel = emit_legacy_mul_nvidia_const(&mut s, b, xf, k_neg);
                    s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[sel, yf, yf])
                }
                // 26: FMin(unbounded mleg, -subnormal) -> under FTZ=1, -subnormal flushes to -0.0!
                26 => {
                    let sel = emit_legacy_mul_nvidia_min(&mut s, b, xf, yf);
                    let neg_sub = s.m.f32(0x8000_0001);
                    s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[sel, neg_sub])
                }
                // 27: FMin(unbounded mleg, +0.5) -> min(+0.0, 0.5) = +0.0 != min(NaN, 0.5) = 0.5!
                27 => {
                    let sel = emit_legacy_mul_nvidia_min(&mut s, b, xf, yf);
                    let pos = s.m.f32(0.5f32.to_bits());
                    s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[sel, pos])
                }
                // 28: small normal divisor (1e-35): s2f / 1e-35 can overflow to ±Inf (2^20 / 1e-35 = +Inf),
                // so mleg(sat_y, s2f / 1e-35) into FCmp MUST NOT treat quotient as finite!
                28 => {
                    let tiny = s.m.f32(1e-35f32.to_bits());
                    let q = s.m.bin(b, Bin::UDiv, s2f, tiny);
                    let sel = emit_legacy_mul_nvidia_min(&mut s, b, sat_y, q);
                    let cmp = s.m.cmp(b, pred::OGT, sel, one);
                    let ci = s.m.cast(b, Cast::ZExt, cmp, i32t);
                    s.m.cast(b, Cast::Bitcast, ci, f32t)
                }
                // 29: sat_y / f32::MIN_POSITIVE (exact 2^-126): bound ea - (-126) = 126 >= 126 -> unbounded!
                29 => {
                    let min_pos = s.m.f32(f32::MIN_POSITIVE.to_bits());
                    let q = s.m.bin(b, Bin::UDiv, sat_y, min_pos);
                    emit_legacy_mul_nvidia_min(&mut s, b, sat_y, q)
                }
                // 30: FMad(-min_subnormal, 2^126, mleg(sat_y, -0.25)): host product is normal,
                // but under input-FTZ the subnormal factor flushes to -0.0, flipping -0 + (+0) -> -0 + (-0).
                _ => {
                    let sub_neg = s.m.f32(0x8000_0001u32);
                    let scale = s.m.f32((2.0f32).powi(126).to_bits());
                    let neg_quarter = s.m.f32((-0.25f32).to_bits());
                    let sel = emit_legacy_mul_nvidia_min(&mut s, b, sat_y, neg_quarter);
                    s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[sub_neg, scale, sel])
                }
            };
            sink_f32(&mut s, b, out);
            s.m.terminate(b, Term::Ret);
            s
        };

        for kind in 0..=11u8 {
            let expected_on = if kind == 10 { 1 } else { 0 };
            let expected_off = if kind == 10 { 2 } else { 1 };
            let mut on = build_tier3(kind);
            with_mleg_fold(true, || on.m.optimise(FOLD | DEAD));
            assert_eq!(
                count_selects(&on.m),
                expected_on,
                "Tier-3 positive kind={kind} expected {expected_on} select(s)"
            );
            on.m.verify_ssa().expect("Tier-3 SSA");

            let mut off = build_tier3(kind);
            with_mleg_fold(false, || off.m.optimise(FOLD | DEAD));
            assert_eq!(
                count_selects(&off.m),
                expected_off,
                "LARP_MLEG_FOLD=0 must preserve {expected_off} select(s) for kind={kind}"
            );
        }

        for trap in 20..=30u8 {
            let mut bad = build_tier3(trap);
            with_mleg_fold(true, || bad.m.optimise(FOLD | DEAD));
            assert_eq!(count_selects(&bad.m), 1, "Tier-3 trap={trap} must NOT fold");
        }
    }

    #[test]
    fn tier3_ieee754_ftz0_ftz1_oracle_bit_exactness() {
        let vals: [u32; 17] = [
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // +min subnormal
            0x8000_0001, // -min subnormal
            0x007f_ffff, // +max subnormal
            0x807f_ffff, // -max subnormal
            0x0080_0000, // +MIN_POSITIVE
            0x8080_0000, // -MIN_POSITIVE
            0x3f00_0000, // +0.5
            0xbf00_0000, // -0.5
            0x3f80_0000, // +1.0
            0xbf80_0000, // -1.0
            0x4000_0000, // +2.0
            0x7f7f_ffff, // +MAX
            0x7f80_0000, // +Inf
            0xff80_0000, // -Inf
            0x7fc0_0000, // qNaN
        ];
        let fl = |v: f32, ftz: bool| -> f32 {
            let b = v.to_bits();
            if ftz && (b & 0x7f80_0000) == 0 && (b & 0x007f_ffff) != 0 {
                f32::from_bits(b & 0x8000_0000)
            } else {
                v
            }
        };
        let same_bits = |a: f32, b: f32| -> bool {
            (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
        };
        let mleg = |a: f32, b: f32, ftz: bool| -> f32 {
            let (af, bf) = (fl(a, ftz), fl(b, ftz));
            let m = fl(af * bf, ftz);
            if af == 0.0 || bf == 0.0 { 0.0 } else { m }
        };
        let plain = |a: f32, b: f32, ftz: bool| -> f32 { fl(fl(a, ftz) * fl(b, ftz), ftz) };

        let ks: [f32; 6] = [
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            0.25,
            -0.25,
            2.0,
            -f32::MAX,
        ];
        let c_nonneg: [f32; 5] = [0.0, f32::MIN_POSITIVE, 1.0, -1.0, -f32::MIN_POSITIVE];

        for ftz in [false, true] {
            // 1. Tier-2 FMin(mleg(a, b), k < 0) over ALL pairs (a, b) including Inf/NaN.
            for &ab in &vals {
                for &bb in &vals {
                    let (a, b) = (f32::from_bits(ab), f32::from_bits(bb));
                    let u = mleg(a, b, ftz);
                    let p = plain(a, b, ftz);
                    for &kn in &[-f32::MIN_POSITIVE, -0.5, -f32::MAX] {
                        let nmin = |x: f32, y: f32| if x.is_nan() { y } else if y.is_nan() { x } else { x.min(y) };
                        assert!(
                            same_bits(nmin(u, kn), nmin(p, kn)),
                            "FMin mismatch ftz={ftz} a={ab:#x} b={bb:#x} k={kn}"
                        );
                    }
                }
            }
            // 2. Tier-3 zero-sign sinks over all x and nonzero normal k.
            for &xb in &vals {
                let x = f32::from_bits(xb);
                for &k in &ks {
                    let u = mleg(x, k, ftz);
                    let p = plain(x, k, ftz);
                    assert_eq!(u.abs().to_bits() == p.abs().to_bits() || (u.is_nan() && p.is_nan()), true);
                    assert_eq!(u == 0.0, p == 0.0);
                    assert_eq!(u < 1.0, p < 1.0);
                    assert_eq!(u > -1.0, p > -1.0);
                    assert!(same_bits(u.exp2(), p.exp2()));
                    assert!(same_bits(u.cos(), p.cos()));
                    assert!(same_bits(fl(u * u, ftz), fl(p * p, ftz)));
                    assert!(same_bits(fl(u - u, ftz), fl(p - p, ftz)));
                    for &c in &c_nonneg {
                        assert!(same_bits(fl(u + c, ftz), fl(p + c, ftz)));
                        assert!(same_bits(fl(c - u, ftz), fl(c - p, ftz)));
                        if c != 0.0 {
                            assert!(same_bits(fl(u - c, ftz), fl(p - c, ftz)));
                        }
                        for &qb in &vals {
                            let q = f32::from_bits(qb);
                            let fu = fl(fl(u, ftz).mul_add(fl(q, ftz), fl(c, ftz)), ftz);
                            let fp = fl(fl(p, ftz).mul_add(fl(q, ftz), fl(c, ftz)), ftz);
                            assert!(
                                same_bits(fu, fp),
                                "FMad mismatch ftz={ftz} x={xb:#x} k={k} q={qb:#x} c={c}"
                            );
                        }
                    }
                    // Outer mleg(u, y) == outer mleg(p, y) for ALL y (even Inf/NaN).
                    for &yb in &vals {
                        let y = f32::from_bits(yb);
                        assert!(same_bits(mleg(u, y, ftz), mleg(p, y, ftz)));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod fold_tests {
    use super::*;
    use crate::emit::{lower, with_int_bit_opt};

    /// `main` with one block, a read of an input (`bufferLoad` of the
    /// input's number) and a store.
    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    impl Kit {
        /// Input `n`.
        fn input(&mut self, n: u32) -> V {
            let n = self.m.i32(n);
            self.m.call(self.b, self.reads, vec![n, n])
        }

        fn store(&mut self, v: V) {
            let ty = self.m.type_of(v);
            let v = match self.m.int_bits(ty) {
                Some(32) => v,
                Some(_) => {
                    let i32t = self.m.int(32);
                    self.m.cast(self.b, Cast::ZExt, v, i32t)
                }
                None => panic!("an integer"),
            };
            let z = self.m.i32(0);
            self.m.call(self.b, self.writes, vec![z, v]);
        }

        /// `dx.op.<name>` of `opcode` and `args`.
        fn op(&mut self, name: &str, ret: Ty, opcode: u32, args: &[V]) -> V {
            let i32t = self.m.int(32);
            let mut params = vec![i32t];
            params.extend(args.iter().map(|&a| self.m.type_of(a)));
            let fty = self.m.func_ty(ret, params);
            self.m.ptr(fty);
            let f = self
                .m
                .function(&format!("dx.op.{name}"), fty, Some(Attr::ReadNone), false);
            let mut call = vec![self.m.i32(opcode)];
            call.extend_from_slice(args);
            self.m.call(self.b, f, call)
        }
    }

    /// Runs `m` on `inputs`: the values it stores, in order.
    fn run(m: &Module, inputs: &[u32]) -> Vec<u64> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut stored = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(_) => m.int_k(v).expect("an integer constant").1,
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..1000 {
            let blk = &m.blocks[b];
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty).unwrap_or(0);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let shift = || {
                            assert!(y < u64::from(bits), "a shift by the width or more");
                            y
                        };
                        let r = match op {
                            Bin::Add => x.wrapping_add(y),
                            Bin::Sub => x.wrapping_sub(y),
                            Bin::Mul => x.wrapping_mul(y),
                            Bin::UDiv => x / y,
                            Bin::URem => x % y,
                            Bin::And => x & y,
                            Bin::Or => x | y,
                            Bin::Xor => x ^ y,
                            Bin::Shl => x << shift(),
                            Bin::LShr => x >> shift(),
                            Bin::AShr => (signed(bits, x) >> shift()) as u64,
                            Bin::SDiv => panic!("no signed division here"),
                        };
                        r & mask(bits)
                    }
                    Op::Cmp(p, x, y) => {
                        let w = m.int_bits(m.type_of(*x)).expect("integers");
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let (sx, sy) = (signed(w, x), signed(w, y));
                        u64::from(match *p {
                            pred::EQ => x == y,
                            pred::NE => x != y,
                            pred::IUGT => x > y,
                            pred::IUGE => x >= y,
                            pred::IULT => x < y,
                            pred::IULE => x <= y,
                            pred::SGT => sx > sy,
                            pred::SGE => sx >= sy,
                            pred::SLT => sx < sy,
                            _ => sx <= sy,
                        })
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from = m.int_bits(m.type_of(*x)).expect("integers");
                        let x = eval(&vals, *x);
                        match op {
                            Cast::SExt => signed(from, x) as u64 & mask(bits),
                            _ => x & mask(bits),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let x = |n: usize| a[n] as u32;
                        u64::from(match (m.funcs[*f as usize].name.as_str(), x(0)) {
                            ("dx.op.bufferLoad.i32", n) => inputs[n as usize],
                            ("dx.op.bufferStore.i32", _) => {
                                stored.push(a[1]);
                                0
                            }
                            ("dx.op.unaryBits.i32", 31) => x(1).count_ones(),
                            ("dx.op.unaryBits.i32", 32) if x(1) == 0 => u32::MAX,
                            ("dx.op.unaryBits.i32", 32) => x(1).trailing_zeros(),
                            ("dx.op.unary.i32", 30) => x(1).reverse_bits(),
                            ("dx.op.binary.i32", 37) => (x(1) as i32).max(x(2) as i32) as u32,
                            ("dx.op.binary.i32", 38) => (x(1) as i32).min(x(2) as i32) as u32,
                            ("dx.op.binary.i32", 39) => x(1).max(x(2)),
                            ("dx.op.binary.i32", 40) => x(1).min(x(2)),
                            (name, code) => panic!("a call the tests do not make: {name} {code}"),
                        })
                    }
                    op => panic!("an instruction the tests do not make: {op:?}"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => return stored,
                Term::Br(t) => t,
                Term::CondBr(c, t, _) if eval(&vals, c) != 0 => t,
                Term::CondBr(_, _, f) => f,
            };
        }
        panic!("still running")
    }

    fn inputs() -> Vec<[u32; 4]> {
        const EDGES: [u32; 16] = [
            0,
            1,
            2,
            7,
            31,
            32,
            33,
            63,
            64,
            255,
            4096,
            0x7fff_ffff,
            0x8000_0000,
            0x8000_0001,
            0xffff_fffe,
            0xffff_ffff,
        ];
        let mut all = Vec::new();
        for a in EDGES {
            for b in EDGES {
                all.push([a, b, a ^ b.rotate_left(7), b.wrapping_sub(a)]);
            }
        }
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..256 {
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng as u32
            };
            all.push([next(), next() >> (next() & 31), next(), next() & 63]);
        }
        all
    }

    fn same<T>(passes: u32, build: impl Fn(&mut Kit) -> T) -> (Module, T) {
        let mut plain = kit();
        build(&mut plain);
        plain.m.terminate(plain.b, Term::Ret);
        let mut k = kit();
        let made = build(&mut k);
        k.m.terminate(k.b, Term::Ret);
        with_int_bit_opt(true, || k.m.optimise(passes));
        for inputs in inputs() {
            assert_eq!(
                run(&plain.m, &inputs),
                run(&k.m, &inputs),
                "inputs {inputs:#x?}"
            );
        }
        k.m.write();
        (k.m, made)
    }

    fn ops(m: &Module) -> Vec<&Op> {
        let reached = m.reached();
        let blocks = m.blocks.iter().enumerate().filter(|(b, _)| reached[*b]);
        blocks
            .flat_map(|(_, blk)| blk.phis.iter().chain(&blk.body))
            .map(|&i| &m.insts[i as usize].op)
            .collect()
    }

    fn stored(m: &Module) -> Vec<V> {
        ops(m)
            .into_iter()
            .filter_map(|op| match op {
                Op::Call(f, args) if m.funcs[*f as usize].name.contains("Store") => Some(args[1]),
                _ => None,
            })
            .collect()
    }

    fn count(m: &Module, f: impl Fn(&Op) -> bool) -> usize {
        ops(m).into_iter().filter(|op| f(op)).count()
    }

    fn calls(m: &Module, name: &str) -> usize {
        count(
            m,
            |op| matches!(op, Op::Call(f, _) if m.funcs[*f as usize].name == name),
        )
    }

    #[test]
    fn constants_added_in_a_row_are_one_sum() {
        let (m, x) = same(ALL, |k| {
            let x = k.input(0);
            let (big, five, seven, three, minus3) = (
                k.m.i32(17336),
                k.m.i32(5),
                k.m.i32(7),
                k.m.i32(3),
                k.m.i32(-3i32 as u32),
            );
            let a = k.m.bin(k.b, Bin::Add, x, big);
            let a = k.m.bin(k.b, Bin::Sub, a, big);
            k.store(a);
            let b = k.m.bin(k.b, Bin::Sub, x, five);
            let b = k.m.bin(k.b, Bin::Add, seven, b);
            k.store(b);
            let c = k.m.bin(k.b, Bin::Add, three, x);
            let c = k.m.bin(k.b, Bin::Add, c, minus3);
            k.store(c);
            let d = k.m.bin(k.b, Bin::Sub, five, x);
            let d = k.m.bin(k.b, Bin::Add, d, seven);
            k.store(d);
            x
        });
        let s = stored(&m);
        assert_eq!((s[0], s[2]), (x, x));
        let two = m.consts.iter().position(|c| c.1 == Const::Int(2));
        assert!(
            matches!(m.insts[s[1].inst()].op, Op::Bin(Bin::Add, a, V::Const(k))
            if a == x && Some(k as usize) == two)
        );
        assert!(matches!(m.insts[s[3].inst()].op, Op::Bin(Bin::Add, ..)));
    }

    #[test]
    fn a_value_less_itself_is_zero() {
        let (m, _) = same(ALL, |k| {
            let x = k.input(0);
            let a = k.m.bin(k.b, Bin::Sub, x, x);
            let b = k.m.bin(k.b, Bin::Xor, x, x);
            k.store(a);
            k.store(b);
            let y = k.input(1);
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let yes = k.m.bool(true);
            let nc = k.m.bin(k.b, Bin::Xor, c, yes);
            let both = k.m.bin(k.b, Bin::And, c, nc);
            let either = k.m.bin(k.b, Bin::Or, nc, c);
            k.store(both);
            k.store(either);
        });
        assert_eq!(count(&m, |op| matches!(op, Op::Bin(..) | Op::Cmp(..))), 0);
    }

    #[test]
    fn unsigned_division_by_a_power_of_two_shifts() {
        let (m, _) = same(ALL, |k| {
            let x = k.input(0);
            for (op, d) in [
                (Bin::UDiv, 8),
                (Bin::UDiv, 0x8000_0000),
                (Bin::UDiv, 6),
                (Bin::URem, 32),
                (Bin::URem, 1),
                (Bin::URem, 0x8000_0000),
                (Bin::URem, 12),
            ] {
                let d = k.m.i32(d);
                let r = k.m.bin(k.b, op, x, d);
                k.store(r);
            }
        });
        let div = |op: &&Op, n: Bin| matches!(op, Op::Bin(b, ..) if *b == n);
        let ops = ops(&m);
        assert_eq!(ops.iter().filter(|op| div(op, Bin::UDiv)).count(), 1);
        assert_eq!(ops.iter().filter(|op| div(op, Bin::URem)).count(), 1);
        assert_eq!(ops.iter().filter(|op| div(op, Bin::LShr)).count(), 2);
    }

    #[test]
    fn shifts_there_and_back_that_drop_nothing() {
        let (m, _) = same(ALL, |k| {
            let x = k.input(0);
            let (k8, k12, k16, ff, ffff, wider) = (
                k.m.i32(8),
                k.m.i32(12),
                k.m.i32(16),
                k.m.i32(0xff),
                k.m.i32(0xffff),
                k.m.i32(0x1ffff),
            );
            let up = k.m.bin(k.b, Bin::Shl, x, k16);
            let back = k.m.bin(k.b, Bin::LShr, up, k16);
            let a = k.m.bin(k.b, Bin::And, back, ffff);
            k.store(a);
            let b = k.m.bin(k.b, Bin::And, wider, back);
            k.store(b);
            let low = k.m.bin(k.b, Bin::And, x, ff);
            let up = k.m.bin(k.b, Bin::Shl, low, k8);
            let c = k.m.bin(k.b, Bin::LShr, up, k12);
            k.store(c);
            let up = k.m.bin(k.b, Bin::Shl, low, k12);
            let d = k.m.bin(k.b, Bin::LShr, up, k12);
            k.store(d);
            let up = k.m.bin(k.b, Bin::Shl, x, k8);
            let e = k.m.bin(k.b, Bin::LShr, up, k12);
            k.store(e);
        });
        let s = stored(&m);
        assert!(matches!(m.insts[s[0].inst()].op, Op::Bin(Bin::And, ..)));
        assert!(
            matches!(m.insts[s[2].inst()].op, Op::Bin(Bin::LShr, V::Inst(l), _)
            if matches!(m.insts[l as usize].op, Op::Bin(Bin::And, ..)))
        );
        assert!(matches!(m.insts[s[3].inst()].op, Op::Bin(Bin::And, ..)));
        assert!(
            matches!(m.insts[s[4].inst()].op, Op::Bin(Bin::LShr, V::Inst(l), _)
            if matches!(m.insts[l as usize].op, Op::Bin(Bin::Shl, ..)))
        );
        assert_eq!(count(&m, |op| matches!(op, Op::Bin(Bin::Shl, ..))), 2);
    }

    #[test]
    fn masks_and_compares_of_bounded_values() {
        let (m, _) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let i32t = k.m.int(32);
            let (k15, k16, k17, k28, ff, fff, one) = (
                k.m.i32(15),
                k.m.i32(16),
                k.m.i32(17),
                k.m.i32(28),
                k.m.i32(0xff),
                k.m.i32(0xfff),
                k.m.i32(1),
            );
            let low = k.m.bin(k.b, Bin::And, x, ff);
            let a = k.m.bin(k.b, Bin::And, fff, low);
            k.store(a);
            let top = k.m.bin(k.b, Bin::LShr, x, k28);
            let b = k.m.bin(k.b, Bin::And, top, k15);
            k.store(b);
            let bit = k.m.cmp(k.b, pred::IULT, x, y);
            let wide = k.m.cast(k.b, Cast::ZExt, bit, i32t);
            let c = k.m.bin(k.b, Bin::And, wide, one);
            k.store(c);
            let sum = k.m.bin(k.b, Bin::Add, top, wide);
            for p in [
                pred::IULT,
                pred::IULE,
                pred::NE,
                pred::IUGE,
                pred::IUGT,
                pred::EQ,
                pred::SLT,
            ] {
                let c = k.m.cmp(k.b, p, sum, k17);
                k.store(c);
            }
            // Symmetric constant-on-left compare (`17 > sum` is true, `17 <= sum` is false).
            let sym_t = k.m.cmp(k.b, pred::IUGT, k17, sum);
            let sym_f = k.m.cmp(k.b, pred::IULE, k17, sum);
            k.store(sym_t);
            k.store(sym_f);
            let sel = k.m.select(k.b, bit, top, low);
            let k256 = k.m.i32(256);
            let d = k.m.cmp(k.b, pred::IULT, sel, k256);
            k.store(d);
            let min = k.op("binary.i32", i32t, 40, &[y, k15]);
            let e = k.m.cmp(k.b, pred::IULT, min, k16);
            k.store(e);
        });
        let s = stored(&m);
        assert!(matches!(
            m.insts[s[0].inst()].op,
            Op::Bin(Bin::And, _, V::Const(_))
        ));
        assert!(matches!(m.insts[s[1].inst()].op, Op::Bin(Bin::LShr, ..)));
        assert!(matches!(m.insts[s[2].inst()].op, Op::Cast(Cast::ZExt, _)));
        assert_eq!(count(&m, |op| matches!(op, Op::Cmp(..))), 2);
    }

    #[test]
    fn the_low_bits_of_a_sum_with_an_aligned_term() {
        let (m, _) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let (minus32, k31, k32, k5, k64) = (
                k.m.i32(-32i32 as u32),
                k.m.i32(31),
                k.m.i32(32),
                k.m.i32(5),
                k.m.i32(64),
            );
            let aligned = k.m.bin(k.b, Bin::And, x, minus32);
            let lane = k.m.bin(k.b, Bin::And, y, k31);
            let sum = k.m.bin(k.b, Bin::Add, aligned, lane);
            let a = k.m.bin(k.b, Bin::URem, sum, k32);
            k.store(a);
            let up = k.m.bin(k.b, Bin::Shl, x, k5);
            let sum = k.m.bin(k.b, Bin::Add, y, up);
            let b = k.m.bin(k.b, Bin::And, sum, k31);
            k.store(b);
            let times = k.m.bin(k.b, Bin::Mul, k64, x);
            let sum = k.m.bin(k.b, Bin::Add, times, y);
            let c = k.m.bin(k.b, Bin::And, sum, k31);
            k.store(c);
            let k16 = k.m.i32(16);
            let times = k.m.bin(k.b, Bin::Mul, x, k16);
            let sum = k.m.bin(k.b, Bin::Add, times, y);
            let d = k.m.bin(k.b, Bin::And, sum, k31);
            k.store(d);
            lane
        });
        let s = stored(&m);
        assert!(matches!(m.insts[s[0].inst()].op, Op::Bin(Bin::And, ..)));
        for v in &s[..3] {
            let Op::Bin(Bin::And, a, _) = m.insts[v.inst()].op else {
                panic!("a mask")
            };
            assert!(matches!(m.insts[a.inst()].op, Op::Call(..)), "of the read");
        }
        assert!(
            matches!(m.insts[s[3].inst()].op, Op::Bin(Bin::And, V::Inst(a), _)
            if matches!(m.insts[a as usize].op, Op::Bin(Bin::Add, ..)))
        );
    }

    #[test]
    fn compares_with_zero_of_counts_minima_and_selects() {
        let (m, (x, c)) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let i32t = k.m.int(32);
            let (z, k4096, ones, five, two, one) = (
                k.m.i32(0),
                k.m.i32(4096),
                k.m.i32(u32::MAX),
                k.m.i32(5),
                k.m.i32(2),
                k.m.i32(1),
            );
            let min = k.op("binary.i32", i32t, 40, &[k4096, x]);
            let a = k.m.cmp(k.b, pred::NE, min, z);
            k.store(a);
            let min0 = k.op("binary.i32", i32t, 40, &[x, z]);
            let a0 = k.m.cmp(k.b, pred::EQ, z, min0);
            k.store(a0);
            let n = k.op("unaryBits.i32", i32t, 31, &[x]);
            let b = k.m.cmp(k.b, pred::EQ, n, z);
            k.store(b);
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let sel = k.m.select(k.b, c, ones, z);
            for (p, kv) in [
                (pred::EQ, ones),
                (pred::NE, ones),
                (pred::EQ, z),
                (pred::NE, z),
                (pred::EQ, five),
                (pred::NE, five),
            ] {
                let t = k.m.cmp(k.b, p, sel, kv);
                k.store(t);
            }
            let sel = k.m.select(k.b, c, one, two);
            let t = k.m.cmp(k.b, pred::EQ, two, sel);
            k.store(t);
            (x, c)
        });
        let s = stored(&m);
        let wide = |v: V| match m.insts[v.inst()].op {
            Op::Cast(Cast::ZExt, b) => b,
            _ => panic!("a widened bit"),
        };
        assert!(matches!(m.insts[wide(s[0]).inst()].op, Op::Cmp(pred::NE, a, _) if a == x));
        assert!(matches!(m.insts[wide(s[2]).inst()].op, Op::Cmp(pred::EQ, a, _) if a == x));
        let not_c = |v: V| matches!(m.insts[v.inst()].op, Op::Bin(Bin::Xor, a, _) if a == c);
        assert_eq!(wide(s[3]), c);
        assert!(not_c(wide(s[4])));
        assert!(not_c(wide(s[5])));
        assert_eq!(wide(s[6]), c);
        assert_eq!(
            (m.int_k(s[7]), m.int_k(s[8])),
            (Some((32, 0)), Some((32, 1)))
        );
        assert!(not_c(wide(s[9])));
        assert_eq!(count(&m, |op| matches!(op, Op::Select(..))), 0);
        assert_eq!(calls(&m, "dx.op.unaryBits.i32"), 0);
    }

    #[test]
    fn selects_of_bits_and_on_opposites() {
        let (m, (c, d)) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let (yes, no) = (k.m.bool(true), k.m.bool(false));
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let d = k.m.cmp(k.b, pred::SLT, x, y);
            let a = k.m.select(k.b, c, no, yes);
            k.store(a);
            let b = k.m.select(k.b, c, yes, d);
            k.store(b);
            let e = k.m.select(k.b, c, d, no);
            k.store(e);
            let not_c = k.m.bin(k.b, Bin::Xor, yes, c);
            let f = k.m.select(k.b, not_c, x, y);
            k.store(f);
            (c, d)
        });
        let s = stored(&m);
        let wide = |v: V| match m.insts[v.inst()].op {
            Op::Cast(Cast::ZExt, b) => b,
            _ => panic!("a widened bit"),
        };
        assert!(matches!(m.insts[wide(s[0]).inst()].op, Op::Bin(Bin::Xor, a, _) if a == c));
        assert!(
            matches!(m.insts[wide(s[1]).inst()].op, Op::Bin(Bin::Or, a, b) if (a, b) == (c, d))
        );
        assert!(
            matches!(m.insts[wide(s[2]).inst()].op, Op::Bin(Bin::And, a, b) if (a, b) == (c, d))
        );
        assert!(matches!(m.insts[s[3].inst()].op, Op::Select(a, ..) if a == c));
    }

    #[test]
    fn integer_intrinsics_of_constants() {
        let (m, _) = same(ALL, |k| {
            let i32t = k.m.int(32);
            let (z, one, minus1, f0) = (k.m.i32(0), k.m.i32(1), k.m.i32(u32::MAX), k.m.i32(0xf0));
            for (name, code, args) in [
                ("unaryBits.i32", 31, vec![f0]),
                ("unaryBits.i32", 31, vec![minus1]),
                ("unaryBits.i32", 32, vec![z]),
                ("unaryBits.i32", 32, vec![f0]),
                ("unary.i32", 30, vec![one]),
                ("binary.i32", 37, vec![minus1, one]),
                ("binary.i32", 38, vec![minus1, one]),
                ("binary.i32", 39, vec![minus1, one]),
                ("binary.i32", 40, vec![minus1, one]),
            ] {
                let r = k.op(name, i32t, code, &args);
                k.store(r);
            }
        });
        let s: Vec<_> = stored(&m)
            .into_iter()
            .map(|v| m.int_k(v).expect("a constant").1)
            .collect();
        assert_eq!(
            s,
            [
                4,
                32,
                0xffff_ffff,
                4,
                0x8000_0000,
                1,
                0xffff_ffff,
                0xffff_ffff,
                1
            ]
        );
    }

    #[test]
    fn counts_of_masks_and_of_split_selects() {
        let (m, (x, sh)) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let i32t = k.m.int(32);
            let (z, one, k31, k32, ones) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(31),
                k.m.i32(32),
                k.m.i32(u32::MAX),
            );
            let sh = k.m.bin(k.b, Bin::And, x, k31);
            let bit = k.m.bin(k.b, Bin::Shl, one, sh);
            let below = k.m.bin(k.b, Bin::Sub, bit, one);
            let a = k.op("unaryBits.i32", i32t, 31, &[below]);
            k.store(a);
            let full = k.m.cmp(k.b, pred::IUGE, x, k32);
            let mask = k.m.select(k.b, full, ones, below);
            let b = k.op("unaryBits.i32", i32t, 31, &[mask]);
            k.store(b);
            let low = k.m.cmp(k.b, pred::IULT, x, k32);
            let mask = k.m.select(k.b, low, below, ones);
            let b2 = k.op("unaryBits.i32", i32t, 31, &[mask]);
            k.store(b2);
            let less = k.m.bin(k.b, Bin::Sub, x, k32);
            let over = k.m.select(k.b, low, z, less);
            let c = k.m.bin(k.b, Bin::Add, b, over);
            k.store(c);
            let min = k.op("binary.i32", i32t, 40, &[x, k32]);
            let c2 = k.m.bin(k.b, Bin::Add, over, min);
            k.store(c2);
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let s0 = k.m.select(k.b, c, z, y);
            let s1 = k.m.select(k.b, c, y, z);
            let (n0, n1) = (
                k.op("unaryBits.i32", i32t, 31, &[s0]),
                k.op("unaryBits.i32", i32t, 31, &[s1]),
            );
            let d = k.m.bin(k.b, Bin::Add, n0, n1);
            k.store(d);
            (x, sh)
        });
        let s = stored(&m);
        assert_eq!(s[0], sh);
        assert!(
            matches!(m.insts[s[1].inst()].op, Op::Select(_, k, v) if v == x && m.int_k(k) == Some((32, 32)))
        );
        assert!(
            matches!(m.insts[s[2].inst()].op, Op::Select(_, v, k) if v == x && m.int_k(k) == Some((32, 32)))
        );
        assert_eq!((s[3], s[4]), (x, x));
        assert_eq!(calls(&m, "dx.op.unaryBits.i32"), 1);
    }

    #[test]
    fn a_host_of_32_lanes_bounds_the_lane_and_the_ballot() {
        for (lanes, known) in [(Some(32), 4), (Some(64), 0), (None, 0)] {
            let before = lower::TEST_WAVE_MAX.replace(lanes);
            let mut k = kit();
            let i32t = k.m.int(32);
            let four = k.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let lane = k.op("waveGetLaneIndex", i32t, 111, &[]);
            let k32 = k.m.i32(32);
            let low = k.m.cmp(k.b, pred::IULT, lane, k32);
            k.store(low);
            let yes = k.m.bool(true);
            let ballot = k.op("waveActiveBallot", four, 116, &[yes]);
            for n in 0..4 {
                let w = k.m.extract(k.b, ballot, n);
                k.store(w);
            }
            k.m.terminate(k.b, Term::Ret);
            with_int_bit_opt(true, || k.m.optimise(ALL));
            lower::TEST_WAVE_MAX.set(before);
            let s = stored(&k.m);
            let constants = s.iter().filter(|&&v| k.m.int_k(v).is_some()).count();
            assert_eq!(constants, known, "{lanes:?} lanes");
            k.m.write();
        }
    }

    fn cleaned(build: impl Fn(&mut Kit)) -> Module {
        let mut k = kit();
        build(&mut k);
        k.m.terminate(k.b, Term::Ret);
        with_int_bit_opt(true, || k.m.optimise(ALL));
        k.m.write();
        k.m
    }

    #[test]
    fn division_by_zero_is_left_as_it_is() {
        let m = cleaned(|k| {
            let x = k.input(0);
            let (z, eight) = (k.m.i32(0), k.m.i32(8));
            for op in [Bin::UDiv, Bin::URem] {
                for a in [x, eight] {
                    let r = k.m.bin(k.b, op, a, z);
                    k.store(r);
                }
            }
        });
        let div = |n: Bin| count(&m, |op| matches!(op, Op::Bin(b, ..) if *b == n));
        assert_eq!((div(Bin::UDiv), div(Bin::URem)), (2, 2));
        assert_eq!(div(Bin::LShr) + div(Bin::And), 0);
    }

    #[test]
    fn shifts_by_the_width_or_more_are_left_as_they_are() {
        let m = cleaned(|k| {
            let x = k.input(0);
            let (one, k32, k33, ffff) = (k.m.i32(1), k.m.i32(32), k.m.i32(33), k.m.i32(0xffff));
            let a = k.m.bin(k.b, Bin::Shl, one, k32);
            k.store(a);
            let b = k.m.bin(k.b, Bin::LShr, ffff, k33);
            k.store(b);
            let top = k.m.bin(k.b, Bin::LShr, x, k32);
            let c = k.m.bin(k.b, Bin::And, top, one);
            k.store(c);
            let d = k.m.cmp(k.b, pred::IULT, top, one);
            k.store(d);
            let up = k.m.bin(k.b, Bin::Shl, x, k32);
            let back = k.m.bin(k.b, Bin::LShr, up, k32);
            let e = k.m.bin(k.b, Bin::And, back, ffff);
            k.store(e);
        });
        let by_32_or_more = |n: Bin| {
            count(&m, |op| matches!(op, Op::Bin(b, _, s) if *b == n
                && m.int_k(*s).is_some_and(|(_, s)| s >= 32)))
        };
        assert_eq!((by_32_or_more(Bin::Shl), by_32_or_more(Bin::LShr)), (2, 3));
        assert!(stored(&m).iter().all(|&v| m.int_k(v).is_none()));
        assert_eq!(count(&m, |op| matches!(op, Op::Bin(Bin::And, ..))), 2);
        assert_eq!(count(&m, |op| matches!(op, Op::Cmp(..))), 1);
    }

    #[test]
    fn masks_of_no_bits_and_of_every_bit() {
        let (m, x) = same(ALL, |k| {
            let x = k.input(0);
            let (z, all, ff) = (k.m.i32(0), k.m.i32(u32::MAX), k.m.i32(0xff));
            let low = k.m.bin(k.b, Bin::And, x, ff);
            for v in [x, low] {
                for (op, mask) in [(Bin::And, z), (Bin::And, all), (Bin::Or, z), (Bin::Or, all)] {
                    let r = k.m.bin(k.b, op, v, mask);
                    k.store(r);
                    let r = k.m.bin(k.b, op, mask, v);
                    k.store(r);
                }
            }
            x
        });
        let s = stored(&m);
        for (n, &v) in s.iter().enumerate() {
            let k = match n % 8 {
                0 | 1 => Some(0),
                6 | 7 => Some(u64::from(u32::MAX)),
                _ => None,
            };
            assert_eq!(m.int_k(v).map(|k| k.1), k, "store {n}");
        }
        assert!(s[2..6].iter().all(|&v| v == x));
        assert!(s[10..14].iter().all(|&v| v == s[10]));
    }

    #[test]
    fn a_host_of_32_lanes_bounds_the_lane_at_31() {
        for (lanes, known) in [(Some(32), 3), (Some(64), 0), (None, 0)] {
            let before = lower::TEST_WAVE_MAX.replace(lanes);
            let mut k = kit();
            let i32t = k.m.int(32);
            let lane = k.op("waveGetLaneIndex", i32t, 111, &[]);
            for (p, n) in [
                (pred::IULT, 32),
                (pred::IUGE, 32),
                (pred::EQ, 32),
                (pred::IULT, 31),
                (pred::IUGE, 31),
                (pred::EQ, 31),
                (pred::IULE, 31),
            ] {
                let n = k.m.i32(n);
                let c = k.m.cmp(k.b, p, lane, n);
                k.store(c);
            }
            k.m.terminate(k.b, Term::Ret);
            with_int_bit_opt(true, || k.m.optimise(ALL));
            lower::TEST_WAVE_MAX.set(before);
            let s = stored(&k.m);
            let constants: Vec<_> = s.iter().map(|&v| k.m.int_k(v).map(|k| k.1)).collect();
            let expect: &[Option<u64>] = if known > 0 {
                &[Some(1), Some(0), Some(0), None, None, None, None]
            } else {
                &[None; 7]
            };
            assert_eq!(constants, expect, "{lanes:?} lanes");
            k.m.write();
        }
    }

    #[test]
    fn int_bit_opt_off_leaves_new_folds_untouched() {
        let before = lower::TEST_WAVE_MAX.replace(Some(32));
        let mut k = kit();
        let i32t = k.m.int(32);
        let x = k.input(0);
        let k8 = k.m.i32(8);
        let q = k.m.bin(k.b, Bin::UDiv, x, k8);
        k.store(q);
        let lane = k.op("waveGetLaneIndex", i32t, 111, &[]);
        let k32 = k.m.i32(32);
        let cmp = k.m.cmp(k.b, pred::IULT, lane, k32);
        k.store(cmp);
        k.m.terminate(k.b, Term::Ret);
        with_int_bit_opt(false, || k.m.optimise(ALL));
        lower::TEST_WAVE_MAX.set(before);
        assert_eq!(count(&k.m, |op| matches!(op, Op::Bin(Bin::UDiv, ..))), 1);
        assert_eq!(count(&k.m, |op| matches!(op, Op::Cmp(pred::IULT, ..))), 1);
    }

    impl V {
        fn inst(self) -> usize {
            match self {
                V::Inst(i) => i as usize,
                _ => panic!("an instruction: {self:?}"),
            }
        }
    }
}

#[cfg(test)]
mod facts_tests {
    use super::*;
    use crate::emit::with_int_bit_opt;

    struct Kit {
        m: Module,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        Kit { m, reads, writes }
    }

    impl Kit {
        fn bit(&mut self, b: usize, n: u32) -> V {
            let (n, z) = (self.m.i32(n), self.m.i32(0));
            let x = self.m.call(b, self.reads, vec![n, n]);
            self.m.cmp(b, pred::NE, x, z)
        }

        fn store(&mut self, b: usize, v: V) {
            let i32t = self.m.int(32);
            let v = self.m.cast(b, Cast::ZExt, v, i32t);
            let z = self.m.i32(0);
            self.m.call(b, self.writes, vec![z, v]);
        }

        fn not(&mut self, b: usize, v: V) -> V {
            let t = self.m.bool(true);
            self.m.bin(b, Bin::Xor, v, t)
        }
    }

    fn run(m: &Module, inputs: u32) -> Vec<u64> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut stored = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                _ => m.int_k(v).expect("an integer constant").1,
            }
        };
        let mut b = 0;
        loop {
            let blk = &m.blocks[b];
            assert!(blk.phis.is_empty(), "no joins here");
            for &i in &blk.body {
                let r = match &m.insts[i as usize].op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match op {
                            Bin::And => x & y,
                            Bin::Or => x | y,
                            Bin::Xor => x ^ y,
                            op => panic!("an operation the tests do not make: {op:?}"),
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        u64::from(if *p == pred::EQ { x == y } else { x != y })
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(_, x) => eval(&vals, *x),
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        if m.funcs[*f as usize].name.contains("Store") {
                            stored.push(a[1]);
                            0
                        } else {
                            u64::from(inputs >> a[0] & 1)
                        }
                    }
                    op => panic!("an instruction the tests do not make: {op:?}"),
                };
                vals[i as usize] = Some(r);
            }
            b = match blk.term.expect("a terminator") {
                Term::Ret => return stored,
                Term::Br(t) => t,
                Term::CondBr(c, t, _) if eval(&vals, c) != 0 => t,
                Term::CondBr(_, _, f) => f,
            };
        }
    }

    fn same<T>(build: impl Fn(&mut Kit) -> T) -> (Module, T) {
        let mut plain = kit();
        build(&mut plain);
        let mut k = kit();
        let made = build(&mut k);
        with_int_bit_opt(true, || k.m.optimise(ALL));
        for inputs in 0..256 {
            assert_eq!(
                run(&plain.m, inputs),
                run(&k.m, inputs),
                "inputs {inputs:08b}"
            );
        }
        k.m.write();
        (k.m, made)
    }

    fn stored(m: &Module, b: usize) -> Vec<Stored> {
        let wide = |v: V| {
            let v = match v {
                V::Inst(i) => match m.insts[i as usize].op {
                    Op::Cast(Cast::ZExt, x) => x,
                    _ => v,
                },
                _ => v,
            };
            match m.int_k(v) {
                Some((_, k)) => Stored::K(k),
                None => Stored::V(v),
            }
        };
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name.contains("Store") => {
                    Some(wide(args[1]))
                }
                _ => None,
            })
            .collect()
    }

    #[derive(Debug, PartialEq)]
    enum Stored {
        K(u64),
        V(V),
    }

    #[test]
    fn exec_chains_below_branches_on_their_terms() {
        let (m, (inner, flag)) = same(|k| {
            let entry = k.m.new_block();
            let (body, early, inner) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
            let t = k.m.bool(true);
            let (a, b) = (k.bit(entry, 0), k.bit(entry, 1));
            let not_b = k.not(entry, b);
            let leave = k.m.select(entry, a, not_b, t);
            k.m.terminate(entry, Term::CondBr(leave, early, body));
            k.m.terminate(early, Term::Ret);
            let (p, q) = (k.bit(body, 2), k.bit(body, 3));
            let not_q = k.not(body, q);
            let f = k.m.bool(false);
            let neither = k.m.select(body, p, f, not_q);
            k.m.terminate(body, Term::CondBr(neither, early, inner));
            let flag = k.bit(inner, 4);
            let q_flag = k.m.bin(inner, Bin::And, q, flag);
            let either = k.m.select(inner, p, flag, q_flag);
            let exec = k.m.bin(inner, Bin::And, b, either);
            let exec = k.m.bin(inner, Bin::And, a, exec);
            k.store(inner, exec);
            k.m.terminate(inner, Term::Ret);
            (inner, flag)
        });
        assert_eq!(stored(&m, inner), vec![Stored::V(flag)]);
    }

    #[test]
    fn an_or_that_held_and_selects_of_its_terms() {
        let (m, (yes, no, end, t)) = same(|k| {
            let entry = k.m.new_block();
            let (yes, no, end) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
            let (a, b, t, u) = (
                k.bit(entry, 0),
                k.bit(entry, 1),
                k.bit(entry, 2),
                k.bit(entry, 3),
            );
            let (c, d) = (k.bit(entry, 4), k.bit(entry, 5));
            let ab = k.m.bin(entry, Bin::Or, a, b);
            let one = k.m.bool(true);
            let cd = k.m.select(entry, c, one, d);
            let held = k.m.bin(entry, Bin::And, ab, cd);
            k.m.terminate(entry, Term::CondBr(held, yes, no));
            for blk in [yes, no] {
                let dc = k.m.bin(blk, Bin::Or, d, c);
                k.store(blk, dc);
                let tb = k.m.bin(blk, Bin::And, b, t);
                let s = k.m.select(blk, a, t, tb);
                k.store(blk, s);
                let au = k.m.select(blk, a, t, u);
                let s = k.m.select(blk, b, t, au);
                k.store(blk, s);
                k.m.terminate(blk, Term::Br(end));
            }
            let dc = k.m.bin(end, Bin::Or, d, c);
            k.store(end, dc);
            k.m.terminate(end, Term::Ret);
            (yes, no, end, t)
        });
        assert_eq!(
            stored(&m, yes),
            vec![Stored::K(1), Stored::V(t), Stored::V(t)]
        );
        assert!(
            stored(&m, no)
                .iter()
                .all(|v| *v != Stored::K(1) && *v != Stored::V(t))
        );
        assert_ne!(stored(&m, end), vec![Stored::K(1)]);
    }

    #[test]
    fn an_or_that_did_not_hold_says_neither_term_holds() {
        let (m, (yes, no)) = same(|k| {
            let entry = k.m.new_block();
            let (yes, no, end) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
            let (a, b, t, u) = (
                k.bit(entry, 0),
                k.bit(entry, 1),
                k.bit(entry, 2),
                k.bit(entry, 3),
            );
            let ab = k.m.bin(entry, Bin::Or, a, b);
            k.m.terminate(entry, Term::CondBr(ab, yes, no));
            for blk in [yes, no] {
                let ba = k.m.bin(blk, Bin::Or, b, a);
                k.store(blk, ba);
                let tb = k.m.bin(blk, Bin::And, b, t);
                let s = k.m.select(blk, a, t, tb);
                k.store(blk, s);
                let au = k.m.select(blk, a, t, u);
                let s = k.m.select(blk, b, t, au);
                k.store(blk, s);
                k.m.terminate(blk, Term::Br(end));
            }
            k.m.terminate(end, Term::Ret);
            (yes, no)
        });
        assert_eq!(stored(&m, yes)[0], Stored::K(1));
        assert_eq!(stored(&m, no)[0], Stored::K(0));
        assert!(stored(&m, no).iter().all(|v| *v != Stored::K(1)));
    }

    #[test]
    fn selects_of_bits_with_a_constant_side() {
        let (m, below) = same(|k| {
            let mut below = Vec::new();
            let (t, f) = (k.m.bool(true), k.m.bool(false));
            let mut at = k.m.new_block();
            for (n, (side, whole)) in [(t, true), (t, false), (f, true), (f, false)]
                .into_iter()
                .enumerate()
            {
                let (c, x) = (k.bit(at, 2 * n as u32), k.bit(at, 2 * n as u32 + 1));
                let s = if side == t {
                    k.m.select(at, c, x, side)
                } else {
                    k.m.select(at, c, side, x)
                };
                let (next, other) = (k.m.new_block(), k.m.new_block());
                let (on, off) = if whole { (next, other) } else { (other, next) };
                k.m.terminate(at, Term::CondBr(s, on, off));
                k.m.terminate(other, Term::Ret);
                k.store(next, c);
                k.store(next, x);
                below.push(next);
                at = next;
            }
            k.m.terminate(at, Term::Ret);
            below
        });
        let unknown = |b: usize| stored(&m, b).iter().all(|v| matches!(v, Stored::V(_)));
        assert!(unknown(below[0]));
        assert_eq!(stored(&m, below[1]), vec![Stored::K(1), Stored::K(0)]);
        assert_eq!(stored(&m, below[2]), vec![Stored::K(0), Stored::K(1)]);
        assert!(unknown(below[3]));
    }

    /// A `rawBufferLoad` marked in `Module::pure_reads` (e.g. `SLOT_MEMORY`
    /// page-directory lookup) is treated as `Effect::Pure` and reused past
    /// intervening stores on branches (revictory `da098dc`), whereas an
    /// unmarked read is never reused past a store.
    #[test]
    fn pure_read_reuses_past_store_on_branch_and_unmarked_does_not() {
        for marked in [true, false] {
            let mut m = Module::default();
            let i32t = m.int(32);
            let void = m.void();
            let fty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(fty);
            let reads = m.function("dx.op.rawBufferLoad.i32", fty, Some(Attr::ReadOnly), false);
            let writes = m.function("dx.op.rawBufferStore.i32", fty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let entry = m.new_block();
            let branch = m.new_block();
            let join = m.new_block();
            let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
            let first = m.call(entry, reads, vec![k0, k1]);
            let cond = m.cmp(entry, pred::NE, first, k0);
            m.terminate(entry, Term::CondBr(cond, branch, join));
            m.call(branch, writes, vec![k0, k1]);
            m.terminate(branch, Term::Br(join));
            let second = m.call(join, reads, vec![k0, k1]);
            let other = m.call(join, reads, vec![k0, k2]);
            if marked {
                for v in [first, second, other] {
                    m.mark_pure(v);
                }
            }
            m.call(join, writes, vec![first, second]);
            m.call(join, writes, vec![first, other]);
            m.terminate(join, Term::Ret);

            m.optimise(REUSE | LOADS | DEAD);
            let store_args: Vec<(V, V)> = m.blocks[join]
                .body
                .iter()
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, args) if m.funcs[*f as usize].name.contains("Store") => {
                        Some((args[0], args[1]))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                store_args,
                vec![(first, if marked { first } else { second }), (first, other)],
                "marked={marked}"
            );
            m.write();
        }
    }

    #[test]
    fn v93_opt_folds_bitcast_select_and_finite_is_nan_while_guarding_snan_and_unknown() {
        use crate::emit::with_v93_opt;

        // 1. Bitcast(Select(c, Bitcast(f), i32_const)) -> Select(c, f, f32_const);
        //    sNaN arm must NOT fold; LARP_V93_OPT=0 leaves Bitcast intact.
        let build_bc_select = |arm_const: u32| -> (Module, V) {
            let mut m = Module::default();
            let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
            let fty = m.func_ty(i32t, vec![i32t]);
            m.ptr(fty);
            let load_i = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
            let st_ty = m.func_ty(void, vec![f32t]);
            m.ptr(st_ty);
            let sink = m.function("dx.op.storeOutput.f32", st_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b = m.new_block();
            let k0 = m.i32(0);
            let k1 = m.i32(1);
            let raw = m.call(b, load_i, vec![k0]);
            let cond = m.cmp(b, pred::NE, raw, k0);
            let raw1 = m.call(b, load_i, vec![k1]);
            let f_in = m.cast(b, Cast::SiToFp, raw1, f32t);
            let f_bits = m.cast(b, Cast::Bitcast, f_in, i32t);
            let k_bits = m.i32(arm_const);
            let sel = m.select(b, cond, f_bits, k_bits);
            let out = m.cast(b, Cast::Bitcast, sel, f32t);
            m.call(b, sink, vec![out]);
            m.terminate(b, Term::Ret);
            (m, out)
        };
        let count_bitcasts = |m: &Module| -> usize {
            m.blocks[0]
                .body
                .iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cast(Cast::Bitcast, _)))
                .count()
        };

        let (mut m_on, _) = build_bc_select(1.0f32.to_bits());
        with_v93_opt(true, || m_on.optimise(FOLD | DEAD));
        assert_eq!(count_bitcasts(&m_on), 0, "Bitcast(Select(c, Bitcast(f), 1.0_bits)) must eliminate all bitcasts");
        m_on.verify_ssa().expect("ssa");

        let (mut m_off, _) = build_bc_select(1.0f32.to_bits());
        with_v93_opt(false, || m_off.optimise(FOLD | DEAD));
        assert_eq!(count_bitcasts(&m_off), 2, "LARP_V93_OPT=0 must keep both bitcasts");

        let (mut m_snan, _) = build_bc_select(0x7F80_0001);
        with_v93_opt(true, || m_snan.optimise(FOLD | DEAD));
        assert_eq!(count_bitcasts(&m_snan), 2, "sNaN constant arm MUST NOT fold via try_bitcast_value");
        assert!(is_f16_snan(0x7C01) && !is_f16_snan(0x7E00) && !is_f16_snan(0x7C00));

        // Multi-use Select must NOT be duplicated by Bitcast(Select) rewrite.
        {
            let mut m = Module::default();
            let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
            let fty = m.func_ty(i32t, vec![i32t]);
            m.ptr(fty);
            let load_i = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
            let st_i = m.func_ty(void, vec![i32t]);
            m.ptr(st_i);
            let sink_i = m.function("dx.op.storeOutput.i32", st_i, Some(Attr::NoUnwind), false);
            let st_f = m.func_ty(void, vec![f32t]);
            m.ptr(st_f);
            let sink_f = m.function("dx.op.storeOutput.f32", st_f, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let b = m.new_block();
            let (k0, k1) = (m.i32(0), m.i32(1));
            let raw0 = m.call(b, load_i, vec![k0]);
            let cond = m.cmp(b, pred::NE, raw0, k0);
            let raw1 = m.call(b, load_i, vec![k1]);
            let f_in = m.cast(b, Cast::SiToFp, raw1, f32t);
            let f_bits = m.cast(b, Cast::Bitcast, f_in, i32t);
            let k_one = m.i32(1.0f32.to_bits());
            let sel = m.select(b, cond, f_bits, k_one);
            let out_f = m.cast(b, Cast::Bitcast, sel, f32t);
            m.call(b, sink_i, vec![sel]);
            m.call(b, sink_f, vec![out_f]);
            m.terminate(b, Term::Ret);
            with_v93_opt(true, || m.optimise(FOLD | DEAD));
            let selects = m.blocks[0]
                .body
                .iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
                .count();
            assert_eq!(selects, 1, "multi-use Select MUST NOT be duplicated");
        }

        // 2. Proven-finite is_nan bit pattern `(bitcast(f) & 0x7FFF_FFFF) >u/<=u 0x7F80_0000`
        //    folds for SiToFp/Saturate, and MUST NOT fold for arbitrary unknown float load.
        let run_is_nan = |proven_finite: bool, p: u8, swapped: bool, on: bool| -> Option<u64> {
            let mut m = Module::default();
            let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
            let fty = m.func_ty(i32t, vec![i32t]);
            m.ptr(fty);
            let load_i = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
            let st_ty = m.func_ty(void, vec![i32t]);
            m.ptr(st_ty);
            let sink = m.function("dx.op.storeOutput.i32", st_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b = m.new_block();
            let k0 = m.i32(0);
            let raw = m.call(b, load_i, vec![k0]);
            let f_val = if proven_finite {
                m.cast(b, Cast::SiToFp, raw, f32t)
            } else {
                m.cast(b, Cast::Bitcast, raw, f32t)
            };
            let bits = m.cast(b, Cast::Bitcast, f_val, i32t);
            let abs_mask = m.i32(0x7FFF_FFFF);
            let exp_mask = m.i32(0x7F80_0000);
            let abs_bits = m.bin(b, Bin::And, bits, abs_mask);
            let cmp = if swapped {
                m.cmp(b, p, exp_mask, abs_bits)
            } else {
                m.cmp(b, p, abs_bits, exp_mask)
            };
            let res = m.cast(b, Cast::ZExt, cmp, i32t);
            m.call(b, sink, vec![res]);
            m.terminate(b, Term::Ret);

            with_v93_opt(on, || m.optimise(FOLD | DEAD));
            let stored = m.blocks[0].body.iter().find_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.storeOutput.i32" => Some(args[0]),
                _ => None,
            })?;
            m.int_k(stored).map(|k| k.1)
        };

        assert_eq!(run_is_nan(true, pred::IUGT, false, true), Some(0));
        assert_eq!(run_is_nan(true, pred::IULE, false, true), Some(1));
        assert_eq!(run_is_nan(true, pred::IULT, true, true), Some(0));
        assert_eq!(run_is_nan(true, pred::IUGE, true, true), Some(1));
        assert_eq!(run_is_nan(true, pred::IUGT, false, false), None, "OFF must not fold");
        assert_eq!(run_is_nan(false, pred::IUGT, false, true), None, "unknown float must NOT fold");
        assert_eq!(run_is_nan(false, pred::IULE, false, true), None, "unknown float must NOT fold");
    }

    #[test]
    fn v94_load_opt_umin_prefix_cse_and_host_table_licm() {
        use crate::emit::with_v94_load_opt;

        // 1. `UMin(UMin(x, A), B) -> UMin(x, min(A, B))` and redundant `UMin(bounded, k) -> bounded`.
        let run_umin = |v94: bool| -> (usize, Option<u64>) {
            let mut m = Module::default();
            let (void, i32t) = (m.void(), m.int(32));
            let in_ty = m.func_ty(i32t, vec![i32t]);
            m.ptr(in_ty);
            let load_in = m.function("dx.op.loadInput.i32", in_ty, Some(Attr::ReadNone), false);
            let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(bin_ty);
            let bin_i32 = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
            let st_ty = m.func_ty(void, vec![i32t]);
            m.ptr(st_ty);
            let sink = m.function("dx.op.storeOutput.i32", st_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b = m.new_block();
            let (k0, k40, k_2m, k_1m, k_255) = (m.i32(0), m.i32(40), m.i32(2_097_151), m.i32(999_999), m.i32(255));
            let x = m.call(b, load_in, vec![k0]);
            let a = m.call(b, bin_i32, vec![k40, x, k_2m]);
            let c = m.call(b, bin_i32, vec![k40, a, k_1m]);
            let masked = m.bin(b, Bin::And, x, k_255);
            let red = m.call(b, bin_i32, vec![k40, masked, k_1m]);
            let sum = m.bin(b, Bin::Add, c, red);
            m.call(b, sink, vec![sum]);
            m.terminate(b, Term::Ret);

            with_v94_load_opt(v94, || m.optimise(FOLD | DEAD));
            let umins: Vec<u64> = m.blocks[0]
                .body
                .iter()
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, args)
                        if m.funcs[*f as usize].name == "dx.op.binary.i32"
                            && m.int_k(args[0]).map(|k| k.1) == Some(40) =>
                    {
                        m.int_k(args[2]).map(|k| k.1)
                    }
                    _ => None,
                })
                .collect();
            (umins.len(), umins.first().copied())
        };
        assert_eq!(run_umin(true), (1, Some(999_999)), "nested UMin + bounded UMin must collapse to 1 UMin(999999)");
        assert_eq!(run_umin(false).0, 3, "LARP_V94_LOAD_OPT=0 must keep all 3 UMin calls");

        // 2. Store-free-prefix dominator-tree `rawBufferLoad` CSE:
        //    - Positive: `b0 (L1) -> b1 (L2) -> b2 (rawBufferStore)` CSEs `L2 -> L1`.
        //    - Negative (loop back-edge store): `b0 -> h (L1) -> body (L2, rawBufferStore) -> h` MUST NOT CSE.
        //    - Negative (barrier between L1 and L2): `b0 (L1, barrier) -> b1 (L2)` MUST NOT CSE.
        let count_rbl = |m: &Module| -> usize {
            m.blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| {
                    matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32")
                })
                .count()
        };
        let setup_buf_mod = || {
            let mut m = Module::default();
            let (void, i8t, i32t, f32t) = (m.void(), m.int(8), m.int(32), m.float());
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let rbl_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            m.ptr(rbl_ty);
            let rbl = m.function("dx.op.rawBufferLoad.f32", rbl_ty, Some(Attr::ReadOnly), false);
            let st_ty = m.func_ty(void, vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
            m.ptr(st_ty);
            let rst = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
            let bar_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(bar_ty);
            let bar = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
            let in_ty = m.func_ty(i32t, vec![i32t]);
            m.ptr(in_ty);
            let load_in = m.function("dx.op.loadInput.i32", in_ty, Some(Attr::ReadNone), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            (m, i32t, handle, rbl, rst, bar, load_in)
        };

        // 2a. Positive prefix CSE before final store:
        let run_prefix_pos = |v94: bool| -> usize {
            let (mut m, i32t, handle, rbl, rst, _, _) = setup_buf_mod();
            let (b0, b1, b2) = (m.new_block(), m.new_block(), m.new_block());
            let (k0, k4, k139, k140, mask1, u, h) = (
                m.i32(0), m.i32(4), m.i32(139), m.i32(140), m.i8(1), m.undef(i32t), m.undef(handle),
            );
            let l1 = m.call(b0, rbl, vec![k139, h, k0, u, mask1, k4]);
            let f1 = m.extract(b0, l1, 0);
            m.terminate(b0, Term::Br(b1));
            let l2 = m.call(b1, rbl, vec![k139, h, k0, u, mask1, k4]);
            let f2 = m.extract(b1, l2, 0);
            let sum = m.bin(b1, Bin::Add, f1, f2);
            let bits = m.cast(b1, Cast::Bitcast, sum, i32t);
            m.terminate(b1, Term::Br(b2));
            m.call(b2, rst, vec![k140, h, k0, u, bits, bits, bits, bits, mask1, k4]);
            m.terminate(b2, Term::Ret);
            with_v94_load_opt(v94, || m.optimise(FIXED | REUSE | DEAD));
            count_rbl(&m)
        };
        assert_eq!(run_prefix_pos(true), 1, "store-free prefix must CSE cross-block rawBufferLoad");
        assert_eq!(run_prefix_pos(false), 2, "LARP_V94_LOAD_OPT=0 must keep both loads when shader stores");

        // 2b. Negative: loop back-edge from store MUST block CSE in header/body.
        {
            let (mut m, i32t, handle, rbl, rst, _, load_in) = setup_buf_mod();
            let (entry, hdr, body, exit) = (m.new_block(), m.new_block(), m.new_block(), m.new_block());
            let (k0, k1, k4, k139, k140, mask1, u, h) = (
                m.i32(0), m.i32(1), m.i32(4), m.i32(139), m.i32(140), m.i8(1), m.undef(i32t), m.undef(handle),
            );
            let n = m.call(entry, load_in, vec![k0]);
            m.terminate(entry, Term::Br(hdr));
            let iv = m.phi(hdr, i32t);
            let l1 = m.call(hdr, rbl, vec![k139, h, k0, u, mask1, k4]);
            let f1 = m.extract(hdr, l1, 0);
            let cmp = m.cmp(hdr, pred::IULT, iv, n);
            m.terminate(hdr, Term::CondBr(cmp, body, exit));
            let l2 = m.call(body, rbl, vec![k139, h, k0, u, mask1, k4]);
            let f2 = m.extract(body, l2, 0);
            let sum = m.bin(body, Bin::Add, f1, f2);
            let bits = m.cast(body, Cast::Bitcast, sum, i32t);
            m.call(body, rst, vec![k140, h, k0, u, bits, bits, bits, bits, mask1, k4]);
            let next = m.bin(body, Bin::Add, iv, k1);
            m.terminate(body, Term::Br(hdr));
            m.set_phi(iv, vec![(k0, entry), (next, body)]);
            m.terminate(exit, Term::Ret);
            with_v94_load_opt(true, || m.optimise(FIXED | REUSE | DEAD));
            assert_eq!(count_rbl(&m), 2, "loop back-edge store MUST block prefix CSE between hdr and body");
        }

        // 2c. Negative: barrier between L1 and L2 MUST block prefix CSE.
        {
            let (mut m, i32t, handle, rbl, rst, bar, _) = setup_buf_mod();
            let (b0, b1) = (m.new_block(), m.new_block());
            let (k0, k4, k5, k80, k139, k140, mask1, u, h) = (
                m.i32(0), m.i32(4), m.i32(5), m.i32(80), m.i32(139), m.i32(140), m.i8(1), m.undef(i32t), m.undef(handle),
            );
            let l1 = m.call(b0, rbl, vec![k139, h, k0, u, mask1, k4]);
            let f1 = m.extract(b0, l1, 0);
            m.call(b0, bar, vec![k80, k5]);
            m.terminate(b0, Term::Br(b1));
            let l2 = m.call(b1, rbl, vec![k139, h, k0, u, mask1, k4]);
            let f2 = m.extract(b1, l2, 0);
            let sum = m.bin(b1, Bin::Add, f1, f2);
            let bits = m.cast(b1, Cast::Bitcast, sum, i32t);
            m.call(b1, rst, vec![k140, h, k0, u, bits, bits, bits, bits, mask1, k4]);
            m.terminate(b1, Term::Ret);
            with_v94_load_opt(true, || m.optimise(FIXED | REUSE | DEAD));
            assert_eq!(count_rbl(&m), 2, "barrier MUST end store-free prefix and block CSE");
        }

        // 3. Guaranteed header LICM for immutable host root tables (`SLOT_TABLES` t252) inside
        //    a storing loop, while refusing non-host SRV reads in the same storing loop.
        let run_host_table_licm = |v94: bool, slot: u32| -> usize {
            let mut m = Module::default();
            let (void, i8t, i32t, f32t, i1t) = (m.void(), m.int(8), m.int(32), m.float(), m.int(1));
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let cf_ty = m.func_ty(handle, vec![i32t, bind_ty, i32t, i1t]);
            m.ptr(cf_ty);
            let cf = m.function("dx.op.createHandleFromBinding", cf_ty, Some(Attr::ReadNone), false);
            let ann_ty = m.func_ty(handle, vec![i32t, handle, props_ty]);
            m.ptr(ann_ty);
            let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let rbl_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            m.ptr(rbl_ty);
            let rbl = m.function("dx.op.rawBufferLoad.f32", rbl_ty, Some(Attr::ReadOnly), false);
            let st_ty = m.func_ty(void, vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
            m.ptr(st_ty);
            let rst = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
            let in_ty = m.func_ty(i32t, vec![i32t]);
            m.ptr(in_ty);
            let load_in = m.function("dx.op.loadInput.i32", in_ty, Some(Attr::ReadNone), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let (entry, hdr, exit) = (m.new_block(), m.new_block(), m.new_block());
            let (k0, k1, k4, k11, k139, k140, k216, k217) = (
                m.i32(0), m.i32(1), m.i32(4), m.i32(11), m.i32(139), m.i32(140), m.i32(216), m.i32(217),
            );
            let (kslot, kspace, srv_cls, no_b, mask1, u) = (
                m.i32(slot), m.i32(ROOT_CBV_SPACE), m.i8(0), m.bool(false), m.i8(1), m.undef(i32t),
            );
            let n = m.call(entry, load_in, vec![k0]);
            let bind = m.aggregate(bind_ty, &[kslot, kslot, kspace, srv_cls]);
            let raw_h = m.call(entry, cf, vec![k217, bind, kslot, no_b]);
            let props = m.aggregate(props_ty, &[k11, k0]);
            let h = m.call(entry, ann, vec![k216, raw_h, props]);
            let uav = m.undef(handle);
            m.terminate(entry, Term::Br(hdr));

            let iv = m.phi(hdr, i32t);
            let ld = m.call(hdr, rbl, vec![k139, h, k0, u, mask1, k4]);
            let f = m.extract(hdr, ld, 0);
            let bits = m.cast(hdr, Cast::Bitcast, f, i32t);
            m.call(hdr, rst, vec![k140, uav, iv, u, bits, bits, bits, bits, mask1, k4]);
            let next = m.bin(hdr, Bin::Add, iv, k1);
            let cmp = m.cmp(hdr, pred::IULT, next, n);
            m.terminate(hdr, Term::CondBr(cmp, hdr, exit));
            m.set_phi(iv, vec![(k0, entry), (next, hdr)]);
            m.terminate(exit, Term::Ret);

            with_v94_load_opt(v94, || m.optimise(LICM));
            m.blocks[entry]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32")
                })
                .count()
        };
        assert_eq!(run_host_table_licm(true, u32::from(SLOT_TABLES)), 1, "immutable SLOT_TABLES read must hoist out of storing loop");
        assert_eq!(run_host_table_licm(false, u32::from(SLOT_TABLES)), 0, "LARP_V94_LOAD_OPT=0 must not hoist");
        assert_eq!(run_host_table_licm(true, 0), 0, "non-host-table SRV read MUST NOT hoist out of storing loop");
    }

    #[test]
    fn v94_mleg_deep_fabs_fmin_and_multihop_zsign() {
        use crate::emit::{TEST_MLEG_FOLD, with_v94_mleg_deep};
        let with_mleg_fold_opt = |on: bool, f: &mut dyn FnMut()| {
            struct Reset(Option<bool>);
            impl Drop for Reset {
                fn drop(&mut self) {
                    TEST_MLEG_FOLD.set(self.0);
                }
            }
            let _reset = Reset(TEST_MLEG_FOLD.replace(Some(on)));
            f();
        };

        // 1. `FAbs(const)` + `fcmp oeq(FMin(FAbs(k), FAbs(x)), +0.0) -> fcmp oeq x, +0.0`
        //    with strict subnormal & NaN guards.
        let run_fabs_fmin = |k_bits: u32, deep: bool| -> (usize, usize) {
            let mut m = Module::default();
            let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
            let in_ty = m.func_ty(f32t, vec![i32t]);
            m.ptr(in_ty);
            let load_f = m.function("dx.op.loadInput.f32", in_ty, Some(Attr::ReadNone), false);
            let un_ty = m.func_ty(f32t, vec![i32t, f32t]);
            m.ptr(un_ty);
            let unary_f = m.function("dx.op.unary.f32", un_ty, Some(Attr::ReadNone), false);
            let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
            m.ptr(bin_ty);
            let binary_f = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
            let st_ty = m.func_ty(void, vec![f32t]);
            m.ptr(st_ty);
            let sink = m.function("dx.op.storeOutput.f32", st_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b = m.new_block();
            let (k0, k6, k36, f0) = (m.i32(0), m.i32(6), m.i32(36), m.f32(0));
            let x = m.call(b, load_f, vec![k0]);
            let k = m.f32(k_bits);
            let fk = m.call(b, unary_f, vec![k6, k]);
            let fx = m.call(b, unary_f, vec![k6, x]);
            let fmin = m.call(b, binary_f, vec![k36, fk, fx]);
            let z = m.cmp(b, pred::OEQ, fmin, f0);
            let prod = m.bin(b, Bin::Mul, k, x);
            let sel = m.select(b, z, f0, prod);
            m.call(b, sink, vec![sel]);
            m.terminate(b, Term::Ret);

            with_mleg_fold_opt(true, &mut || {
                with_v94_mleg_deep(deep, || m.optimise(FOLD | DEAD));
            });
            let fabs_n = m.blocks[0]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(&m.insts[id as usize].op, Op::Call(f, args)
                        if m.funcs[*f as usize].name == "dx.op.unary.f32"
                            && m.int_k(args[0]).map(|k| k.1) == Some(6))
                })
                .count();
            let fmin_n = m.blocks[0]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(&m.insts[id as usize].op, Op::Call(f, args)
                        if m.funcs[*f as usize].name == "dx.op.binary.f32"
                            && m.int_k(args[0]).map(|k| k.1) == Some(36))
                })
                .count();
            (fabs_n, fmin_n)
        };
        assert_eq!(run_fabs_fmin((-2.5f32).to_bits(), true), (0, 0), "normal negative const must drop FAbs+FMin");
        assert_eq!(run_fabs_fmin((-2.5f32).to_bits(), false), (2, 1), "LARP_V94_MLEG_DEEP=0 must keep FAbs+FMin");
        // Subnormals and NaNs MUST NOT fold FAbs or simplify FMin!
        assert_eq!(run_fabs_fmin(0x0000_0001, true), (2, 1), "pos subnormal MUST NOT fold FAbs/FMin");
        assert_eq!(run_fabs_fmin(0x8000_0001, true), (2, 1), "neg subnormal MUST NOT fold FAbs/FMin");
        assert_eq!(run_fabs_fmin(0x7fc0_0000, true), (2, 1), "qNaN MUST NOT fold FAbs/FMin");
        assert_eq!(run_fabs_fmin(0x7f80_0001, true), (2, 1), "sNaN MUST NOT fold FAbs/FMin");

        // 2. Multi-hop backward `zsign_sensitive` fixed-point (positive & negative chains).
        #[derive(Clone, Copy)]
        enum SinkCase {
            // Positive: must fold select -> fmul under v94_mleg_deep=true
            AddSelectMadLog2,
            PhiLoopSampleLevel,
            FDivNumeratorToSaturate,
            SqrtFpTruncToSaturate,
            AddOneAbsorbsBeforeFDivDenom,
            // Negative: MUST NOT fold even under v94_mleg_deep=true
            AddToFDivDenom,
            SelectToRsqrt,
            NegToBitcast,
            AddToStoreOutput,
            PhiCycleToStoreOutput,
        }

        let run_chain = |case: SinkCase, deep: bool| -> usize {
            let mut m = Module::default();
            let (void, i8t, i32t, f32t, f16t) = (m.void(), m.int(8), m.int(32), m.float(), m.half());
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let in_f_ty = m.func_ty(f32t, vec![i32t]);
            m.ptr(in_f_ty);
            let load_f = m.function("dx.op.loadInput.f32", in_f_ty, Some(Attr::ReadNone), false);
            let in_i_ty = m.func_ty(i32t, vec![i32t]);
            m.ptr(in_i_ty);
            let load_i = m.function("dx.op.loadInput.i32", in_i_ty, Some(Attr::ReadNone), false);
            let un_f32_ty = m.func_ty(f32t, vec![i32t, f32t]);
            m.ptr(un_f32_ty);
            let unary_f32 = m.function("dx.op.unary.f32", un_f32_ty, Some(Attr::ReadNone), false);
            let un_f16_ty = m.func_ty(f16t, vec![i32t, f16t]);
            m.ptr(un_f16_ty);
            let unary_f16 = m.function("dx.op.unary.f16", un_f16_ty, Some(Attr::ReadNone), false);
            let tert_f32_ty = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
            m.ptr(tert_f32_ty);
            let tertiary_f32 = m.function("dx.op.tertiary.f32", tert_f32_ty, Some(Attr::ReadNone), false);
            let samp_ty = m.func_ty(res_ret, vec![i32t, handle, handle, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t]);
            m.ptr(samp_ty);
            let sample_lvl = m.function("dx.op.sampleLevel.f32", samp_ty, Some(Attr::ReadOnly), false);
            let st_f_ty = m.func_ty(void, vec![f32t]);
            m.ptr(st_f_ty);
            let sink_f = m.function("dx.op.storeOutput.f32", st_f_ty, Some(Attr::NoUnwind), false);
            let st_i_ty = m.func_ty(void, vec![i32t]);
            m.ptr(st_i_ty);
            let sink_i = m.function("dx.op.storeOutput.i32", st_i_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b0 = m.new_block();
            let (k0, k1, k2, k7, k23, k24, k25, k46, k62) = (
                m.i32(0), m.i32(1), m.i32(2), m.i32(7), m.i32(23), m.i32(24), m.i32(25), m.i32(46), m.i32(62),
            );
            let (f0, f_neg0, f1, k_neg2) = (
                m.f32(0), m.f32(0x8000_0000), m.f32(1.0f32.to_bits()), m.f32((-2.0f32).to_bits()),
            );
            let x = m.call(b0, load_f, vec![k0]);
            let y = m.call(b0, load_f, vec![k1]);
            let flag_i = m.call(b0, load_i, vec![k2]);
            let cond = m.cmp(b0, pred::NE, flag_i, k0);
            // Constant-factor legacy mul select (`zsign_only == true` via `-2.0f32`):
            let prod = m.bin(b0, Bin::Mul, x, k_neg2);
            let is_z = m.cmp(b0, pred::OEQ, x, f0);
            let mleg = m.select(b0, is_z, f0, prod);

            match case {
                SinkCase::AddSelectMadLog2 => {
                    let s1 = m.bin(b0, Bin::Add, mleg, y);
                    let s2 = m.select(b0, cond, s1, y);
                    let s3 = m.call(b0, tertiary_f32, vec![k46, s2, y, y]);
                    let lg = m.call(b0, unary_f32, vec![k23, s3]);
                    m.call(b0, sink_f, vec![lg]);
                    m.terminate(b0, Term::Ret);
                }
                SinkCase::PhiLoopSampleLevel => {
                    let (hdr, exit) = (m.new_block(), m.new_block());
                    m.terminate(b0, Term::Br(hdr));
                    let p = m.phi(hdr, f32t);
                    let next = m.bin(hdr, Bin::Add, p, y);
                    m.terminate(hdr, Term::CondBr(cond, hdr, exit));
                    m.set_phi(p, vec![(mleg, b0), (next, hdr)]);
                    let h = m.undef(handle);
                    let u = m.undef(i32t);
                    let r = m.call(exit, sample_lvl, vec![k62, h, h, p, f0, f0, f0, u, u, u, f0]);
                    let e = m.extract(exit, r, 0);
                    m.call(exit, sink_f, vec![e]);
                    m.terminate(exit, Term::Ret);
                }
                SinkCase::FDivNumeratorToSaturate => {
                    let q = m.bin(b0, Bin::SDiv, mleg, y);
                    let sat = m.call(b0, unary_f32, vec![k7, q]);
                    m.call(b0, sink_f, vec![sat]);
                    m.terminate(b0, Term::Ret);
                }
                SinkCase::SqrtFpTruncToSaturate => {
                    let sq = m.call(b0, unary_f32, vec![k24, mleg]);
                    let h16 = m.cast(b0, Cast::FpTrunc, sq, f16t);
                    let sat16 = m.call(b0, unary_f16, vec![k7, h16]);
                    let back = m.cast(b0, Cast::FpExt, sat16, f32t);
                    m.call(b0, sink_f, vec![back]);
                    m.terminate(b0, Term::Ret);
                }
                SinkCase::AddOneAbsorbsBeforeFDivDenom => {
                    let sum = m.bin(b0, Bin::Add, mleg, f1);
                    let inv = m.bin(b0, Bin::SDiv, f1, sum);
                    m.call(b0, sink_f, vec![inv]);
                    m.terminate(b0, Term::Ret);
                }
                SinkCase::AddToFDivDenom => {
                    let sum = m.bin(b0, Bin::Add, mleg, y);
                    let inv = m.bin(b0, Bin::SDiv, f1, sum);
                    let sat = m.call(b0, unary_f32, vec![k7, inv]);
                    m.call(b0, sink_f, vec![sat]);
                    m.terminate(b0, Term::Ret);
                }
                SinkCase::SelectToRsqrt => {
                    let s = m.select(b0, cond, mleg, y);
                    let rsq = m.call(b0, unary_f32, vec![k25, s]);
                    let sat = m.call(b0, unary_f32, vec![k7, rsq]);
                    m.call(b0, sink_f, vec![sat]);
                    m.terminate(b0, Term::Ret);
                }
                SinkCase::NegToBitcast => {
                    let neg = m.bin(b0, Bin::Sub, f_neg0, mleg);
                    let bits = m.cast(b0, Cast::Bitcast, neg, i32t);
                    m.call(b0, sink_i, vec![bits]);
                    m.terminate(b0, Term::Ret);
                }
                SinkCase::AddToStoreOutput => {
                    let sum = m.bin(b0, Bin::Add, mleg, y);
                    m.call(b0, sink_f, vec![sum]);
                    m.terminate(b0, Term::Ret);
                }
                SinkCase::PhiCycleToStoreOutput => {
                    let (hdr, exit) = (m.new_block(), m.new_block());
                    m.terminate(b0, Term::Br(hdr));
                    let p = m.phi(hdr, f32t);
                    let next = m.bin(hdr, Bin::Add, p, y);
                    m.terminate(hdr, Term::CondBr(cond, hdr, exit));
                    m.set_phi(p, vec![(mleg, b0), (next, hdr)]);
                    m.call(exit, sink_f, vec![p]);
                    m.terminate(exit, Term::Ret);
                }
            }

            with_mleg_fold_opt(true, &mut || {
                with_v94_mleg_deep(deep, || m.optimise(FOLD | DEAD));
            });
            m.blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| {
                    matches!(m.insts[id as usize].op, Op::Select(c, t, f)
                        if m.match_legacy_mul_select(c, t, f).is_some())
                })
                .count()
        };

        // Positive cases fold under v94_mleg_deep=true (0 mleg selects left):
        assert_eq!(run_chain(SinkCase::AddSelectMadLog2, true), 0);
        assert_eq!(run_chain(SinkCase::AddSelectMadLog2, false), 1, "OFF must keep single-hop behavior");
        assert_eq!(run_chain(SinkCase::PhiLoopSampleLevel, true), 0);
        assert_eq!(run_chain(SinkCase::PhiLoopSampleLevel, false), 1);
        assert_eq!(run_chain(SinkCase::FDivNumeratorToSaturate, true), 0);
        assert_eq!(run_chain(SinkCase::SqrtFpTruncToSaturate, true), 0);
        assert_eq!(run_chain(SinkCase::AddOneAbsorbsBeforeFDivDenom, true), 0);

        // Negative cases MUST keep the mleg select (1 left) even under v94_mleg_deep=true:
        assert_eq!(run_chain(SinkCase::AddToFDivDenom, true), 1, "fdiv denominator MUST block");
        assert_eq!(run_chain(SinkCase::SelectToRsqrt, true), 1, "Rsqrt MUST block");
        assert_eq!(run_chain(SinkCase::NegToBitcast, true), 1, "Bitcast MUST block");
        assert_eq!(run_chain(SinkCase::AddToStoreOutput, true), 1, "storeOutput MUST block");
        assert_eq!(run_chain(SinkCase::PhiCycleToStoreOutput, true), 1, "phi cycle -> storeOutput MUST block");
    }

    #[test]
    fn v96_paired_high_live_in_skips_v94_mleg_deep_and_preserves_others() {
        use crate::emit::{TEST_MLEG_FOLD, with_v94_mleg_deep};

        let with_mleg_fold_opt = |on: bool, f: &mut dyn FnMut()| {
            struct Reset(Option<bool>);
            impl Drop for Reset {
                fn drop(&mut self) {
                    TEST_MLEG_FOLD.set(self.0);
                }
            }
            let _reset = Reset(TEST_MLEG_FOLD.replace(Some(on)));
            f();
        };

        let run = |paired: bool, live_cnt: usize| -> (usize, usize) {
            let mut m = Module::default();
            let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
            let in_ty = m.func_ty(f32t, vec![i32t]);
            m.ptr(in_ty);
            let src_f = m.function("dx.op.loadInput.f32", in_ty, Some(Attr::ReadNone), false);
            let un_ty = m.func_ty(f32t, vec![i32t, f32t]);
            m.ptr(un_ty);
            let unary_f32 = m.function("dx.op.unary.f32", un_ty, Some(Attr::ReadNone), false);
            let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
            m.ptr(bin_ty);
            let binary_f32 = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
            let st_ty = m.func_ty(void, vec![f32t]);
            m.ptr(st_ty);
            let sink_f = m.function("dx.op.storeOutput.f32", st_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let k6 = m.i32(6);
            let k23 = m.i32(23);
            let k36 = m.i32(36);
            let f0 = m.f32(0.0f32.to_bits());
            let f2 = m.f32(2.0f32.to_bits());

            let b0 = m.new_block();
            let b1 = m.new_block();
            let mut live_vals = Vec::with_capacity(live_cnt);
            for k in 0..live_cnt {
                let idx = m.i32(k as u32);
                live_vals.push(m.call(b0, src_f, vec![idx]));
            }
            let k1000 = m.i32(1000);
            let k1001 = m.i32(1001);
            let x = m.call(b0, src_f, vec![k1000]);
            let y = m.call(b0, src_f, vec![k1001]);
            let prod = m.bin(b0, Bin::Mul, f2, x);
            let abs_k = m.call(b0, unary_f32, vec![k6, f2]);
            let abs_x = m.call(b0, unary_f32, vec![k6, x]);
            let mn = m.call(b0, binary_f32, vec![k36, abs_k, abs_x]);
            let is_z = m.cmp(b0, pred::OEQ, mn, f0);
            let mleg = m.select(b0, is_z, f0, prod);
            // Multi-hop chain: mleg -> fadd(_, y) -> Log2(23) (requires v94_mleg_deep).
            let sum = m.bin(b0, Bin::Add, mleg, y);
            let lg = m.call(b0, unary_f32, vec![k23, sum]);
            m.call(b0, sink_f, vec![lg]);
            m.terminate(b0, Term::Br(b1));
            for v in live_vals {
                m.call(b1, sink_f, vec![v]);
            }
            m.terminate(b1, Term::Ret);
            m.paired = paired;

            with_mleg_fold_opt(true, &mut || {
                with_v94_mleg_deep(true, || m.optimise(FOLD | DEAD));
            });
            let mleg_selects = m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| {
                    matches!(m.insts[id as usize].op, Op::Select(c, t, f)
                        if m.match_legacy_mul_select(c, t, f).is_some())
                })
                .count();
            let fmin_calls = m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| {
                    matches!(m.insts[id as usize].op, Op::Call(f, _)
                        if m.funcs[f as usize].name == "dx.op.binary.f32")
                })
                .count();
            (mleg_selects, fmin_calls)
        };

        // Paired + live_in >= 220 skips BOTH simplify's FMin(FAbs) fold and deep multi-hop mleg:
        assert_eq!(run(true, 225), (1, 1), "paired + live_in>=220 must skip v94_mleg_deep");
        // Paired + live_in < 220 still runs v94_mleg_deep:
        assert_eq!(run(true, 100), (0, 0), "paired + live_in<220 must keep v94_mleg_deep");
        // Non-paired + live_in >= 220 still runs v94_mleg_deep:
        assert_eq!(run(false, 225), (0, 0), "non-paired + live_in>=220 must keep v94_mleg_deep");
    }

    #[test]
    fn v96_cmp_cross_block_cse_guard_preserves_intrablock_and_non_cmp() {
        let run = |paired: bool, live_cnt: usize| -> (usize, usize, usize) {
            let mut m = Module::default();
            let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
            let in_ty = m.func_ty(f32t, vec![i32t]);
            m.ptr(in_ty);
            let src_f = m.function("dx.op.loadInput.f32", in_ty, Some(Attr::ReadNone), false);
            let st_ty = m.func_ty(void, vec![f32t]);
            m.ptr(st_ty);
            let sink_f = m.function("dx.op.storeOutput.f32", st_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let f0 = m.f32(0.0f32.to_bits());
            let f1 = m.f32(1.0f32.to_bits());

            let b0 = m.new_block();
            let b1 = m.new_block();
            let mut live_vals = Vec::with_capacity(live_cnt);
            for k in 0..live_cnt {
                let idx = m.i32(k as u32);
                live_vals.push(m.call(b0, src_f, vec![idx]));
            }
            let k900 = m.i32(900);
            let k901 = m.i32(901);
            let x = m.call(b0, src_f, vec![k900]);
            let y = m.call(b0, src_f, vec![k901]);
            // Two identical `fcmp oeq x, 0.0` in b0 (must ALWAYS CSE intra-block to 1):
            let c0a = m.cmp(b0, pred::OEQ, x, f0);
            let c0b = m.cmp(b0, pred::OEQ, x, f0);
            // Non-zero compare `fcmp ogt x, y` (must ALWAYS still CSE across blocks):
            let g0 = m.cmp(b0, pred::OGT, x, y);
            let s0a = m.select(b0, c0a, f0, x);
            let s0b = m.select(b0, c0b, f1, y);
            let sg0 = m.select(b0, g0, x, y);
            let a0 = m.bin(b0, Bin::Add, x, y);
            m.call(b0, sink_f, vec![s0a]);
            m.call(b0, sink_f, vec![s0b]);
            m.call(b0, sink_f, vec![sg0]);
            m.call(b0, sink_f, vec![a0]);
            m.terminate(b0, Term::Br(b1));

            // Identical `fcmp oeq x, 0.0`, `fcmp ogt x, y`, and `fadd` in b1:
            let c1 = m.cmp(b1, pred::OEQ, x, f0);
            let g1 = m.cmp(b1, pred::OGT, x, y);
            let s1 = m.select(b1, c1, f0, y);
            let sg1 = m.select(b1, g1, y, x);
            let a1 = m.bin(b1, Bin::Add, x, y);
            m.call(b1, sink_f, vec![s1]);
            m.call(b1, sink_f, vec![sg1]);
            m.call(b1, sink_f, vec![a1]);
            for v in live_vals {
                m.call(b1, sink_f, vec![v]);
            }
            m.terminate(b1, Term::Ret);
            m.paired = paired;

            m.optimise(REUSE | DEAD);
            let zero_cmps = m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cmp(pred::OEQ, ..)))
                .count();
            let other_cmps = m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cmp(pred::OGT, ..)))
                .count();
            let adds = m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::Add, ..)))
                .count();
            (zero_cmps, other_cmps, adds)
        };

        // Low pressure, non-paired: all three CSE across blocks -> (1, 1, 1).
        assert_eq!(run(false, 4), (1, 1, 1));
        // Paired: intra-block `fcmp oeq 0.0` CSEs (2->1 in b0), cross-block blocked (1 in b1 -> 2),
        // while non-zero `fcmp ogt` and `fadd` still CSE across blocks -> (2, 1, 1).
        assert_eq!(run(true, 4), (2, 1, 1));
        // Non-paired + live_in >= 140: same protection -> (2, 1, 1).
        assert_eq!(run(false, 145), (2, 1, 1));
    }

    #[test]
    fn v96_const_u32_eval_32bit_guard_and_calculate_lod_f32_sink() {
        use crate::emit::{TEST_MLEG_FOLD, with_v94_mleg_deep};

        let with_mleg_fold_opt = |on: bool, f: &mut dyn FnMut()| {
            struct Reset(Option<bool>);
            impl Drop for Reset {
                fn drop(&mut self) {
                    TEST_MLEG_FOLD.set(self.0);
                }
            }
            let _reset = Reset(TEST_MLEG_FOLD.replace(Some(on)));
            f();
        };

        let mut m = Module::default();
        let (void, i16t, i32t, i64t, f32t) = (m.void(), m.int(16), m.int(32), m.int(64), m.float());
        let b0 = m.new_block();

        let k16 = m.int_const(i16t, 7);
        let k32 = m.i32(7);
        let k64 = m.int_const(i64t, 7);
        assert_eq!(m.const_u32_eval(k16, 3), None, "i16 constant must be rejected");
        assert_eq!(m.const_u32_eval(k64, 3), None, "i64 constant must be rejected");
        assert_eq!(m.const_u32_eval(k32, 3), Some(7), "i32 constant must evaluate");
        let add16 = m.bin(b0, Bin::Add, k16, k16);
        assert_eq!(m.const_u32_eval(add16, 3), None, "i16 binop must be rejected");

        // Verify `dx.op.calculateLOD.f32` absorbs ±0.0 in v94_mleg_deep.
        let in_ty = m.func_ty(f32t, vec![i32t]);
        m.ptr(in_ty);
        let src_f = m.function("dx.op.loadInput.f32", in_ty, Some(Attr::ReadNone), false);
        let lod_ty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(lod_ty);
        let calc_lod = m.function("dx.op.calculateLOD.f32", lod_ty, Some(Attr::ReadOnly), false);
        let st_ty = m.func_ty(void, vec![f32t]);
        m.ptr(st_ty);
        let sink_f = m.function("dx.op.storeOutput.f32", st_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let f0 = m.f32(0.0f32.to_bits());
        let f2 = m.f32(2.0f32.to_bits());
        let k1 = m.i32(1);
        let k2 = m.i32(2);
        let k81 = m.i32(81);
        let x = m.call(b0, src_f, vec![k1]);
        let y = m.call(b0, src_f, vec![k2]);
        let prod = m.bin(b0, Bin::Mul, f2, x);
        let is_z = m.cmp(b0, pred::OEQ, x, f0);
        let mleg = m.select(b0, is_z, f0, prod);
        let sum = m.bin(b0, Bin::Add, mleg, y);
        let lod = m.call(b0, calc_lod, vec![k81, sum]);
        m.call(b0, sink_f, vec![lod]);
        m.terminate(b0, Term::Ret);

        with_mleg_fold_opt(true, &mut || {
            with_v94_mleg_deep(true, || m.optimise(FOLD | DEAD));
        });
        let remaining = m
            .blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&id| {
                matches!(m.insts[id as usize].op, Op::Select(c, t, f)
                    if m.match_legacy_mul_select(c, t, f).is_some())
            })
            .count();
        assert_eq!(remaining, 0, "calculateLOD.f32 must absorb zero-sign under v94_mleg_deep");
    }

    #[test]
    fn v97_med3_const_clamp_and_non_nan_fmin_fold() {
        let mut m = Module::default();
        let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
        let in_ty = m.func_ty(f32t, vec![i32t]);
        m.ptr(in_ty);
        let src_f = m.function("dx.op.loadInput.f32", in_ty, Some(Attr::ReadNone), false);
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        m.ptr(bin_ty);
        let fbin = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let st_ty = m.func_ty(void, vec![f32t]);
        m.ptr(st_ty);
        let sink_f = m.function("dx.op.storeOutput.f32", st_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let b0 = m.new_block();
        let k0 = m.i32(0);
        let k35 = m.i32(35);
        let k36 = m.i32(36);
        let k_abs = m.i32(0x7FFF_FFFF);
        let k_inf = m.i32(0x7F80_0000);
        let neg65504 = m.f32((-65504.0f32).to_bits());
        let pos65504 = m.f32(65504.0f32.to_bits());
        let neg_zero = m.f32(0x8000_0000);

        // Verify `const_f32_bits` unwraps Bitcast(i32) and fsub(-0.0, Bitcast(i32)).
        let raw_k = m.i32(65504.0f32.to_bits());
        let bc_k = m.cast(b0, Cast::Bitcast, raw_k, f32t);
        let neg_k = m.bin(b0, Bin::Sub, neg_zero, bc_k);
        assert_eq!(m.const_f32_bits(bc_k, 4), Some(65504.0f32.to_bits()));
        assert_eq!(m.const_f32_bits(neg_k, 4), Some((-65504.0f32).to_bits()));

        // Post-fold 9-op med3(x, -65504.0, +65504.0) must collapse to FMin(FMax(x, -65504), +65504)
        // with 0 remaining Select/Cmp/And/Bitcast.
        let x = m.call(b0, src_f, vec![k0]);
        let lo = m.call(b0, fbin, vec![k36, x, neg65504]);
        let hi = m.call(b0, fbin, vec![k35, x, neg65504]);
        let t = m.call(b0, fbin, vec![k36, hi, pos65504]);
        let median = m.call(b0, fbin, vec![k35, lo, t]);
        let least = m.call(b0, fbin, vec![k36, lo, pos65504]);
        let xb = m.cast(b0, Cast::Bitcast, x, i32t);
        let xmag = m.bin(b0, Bin::And, xb, k_abs);
        let is_nan = m.cmp(b0, pred::IUGT, xmag, k_inf);
        let res = m.select(b0, is_nan, least, median);
        m.call(b0, sink_f, vec![res]);

        // Also check `is_non_nan_f32_bits` proves `FMin(65000.0, x)` non-NaN even when x is unbounded.
        let k65000 = m.f32(65000.0f32.to_bits());
        let bounded_hi = m.call(b0, fbin, vec![k36, k65000, x]);
        let bb = m.cast(b0, Cast::Bitcast, bounded_hi, i32t);
        let bmag = m.bin(b0, Bin::And, bb, k_abs);
        let b_nan = m.cmp(b0, pred::IUGT, bmag, k_inf);
        let b_sel = m.select(b0, b_nan, neg65504, bounded_hi);
        m.call(b0, sink_f, vec![b_sel]);
        m.terminate(b0, Term::Ret);

        crate::emit::lower::with_host_nvidia(true, || m.optimise(FOLD | DEAD));
        let selects = m.blocks[b0]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 0, "both post-fold med3 clamp and FMin(const, x) NaN check must fold");
        let fbins = m.blocks[b0]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.binary.f32"))
            .count();
        assert_eq!(fbins, 3, "only FMax(x,-65504), FMin(hi,+65504), and FMin(65000,x) should survive");
    }

    #[test]
    fn v97_select_bool_lattice_and_facts_implies() {
        let mut m = Module::default();
        let (void, i1t, i32t) = (m.void(), m.int(1), m.int(32));
        let in_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(in_ty);
        let src_f = m.function("dx.op.loadInput.i32", in_ty, Some(Attr::ReadNone), false);
        let st_ty = m.func_ty(void, vec![i1t, i32t, i1t, i1t]);
        m.ptr(st_ty);
        let sink_f = m.function("dx.op.storeOutput.i32", st_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let b0 = m.new_block();
        let b_true = m.new_block();
        let b_false = m.new_block();
        let z = m.i32(0);
        let k1 = m.i32(1);
        let k2 = m.i32(2);
        let k3 = m.i32(3);
        let x0 = m.call(b0, src_f, vec![z]);
        let x1 = m.call(b0, src_f, vec![k1]);
        let x2 = m.call(b0, src_f, vec![k2]);
        let x3 = m.call(b0, src_f, vec![k3]);
        let c0 = m.cmp(b0, pred::NE, x0, z);
        let c1 = m.cmp(b0, pred::NE, x1, z);
        let c2 = m.cmp(b0, pred::NE, x2, z);
        let c3 = m.cmp(b0, pred::NE, x3, z);

        // `select(c0, c1 | c2, c2) == false` must teach `FACTS` that `c2 == false` in `b_false`.
        let or_12 = m.bin(b0, Bin::Or, c1, c2);
        let sel_br = m.select(b0, c0, or_12, c2);
        // Keep a second use on `or_12` so `fold_nested_selects` Case 3 doesn't hide `learn`'s test.
        let use_or = m.select(b0, or_12, k1, k2);
        m.terminate(b0, Term::CondBr(sel_br, b_true, b_false));

        m.call(b_true, sink_f, vec![c2, use_or, c0, c1]);
        m.terminate(b_true, Term::Ret);

        // Inside `b_false`:
        // 1) `c2` must fold to `false` via `FACTS::learn` (`bool_implies(c2, c1 | c2)`).
        // 2) `select(c0, select(c1, x0, x3), x3)` must collapse to 1 `select(c0 & c1, x0, x3)`.
        let inner = m.select(b_false, c1, x0, x3);
        let nested = m.select(b_false, c0, inner, x3);
        // 3) `select(c3, false, c3 & c1)` must fold to `false`; `select(c3, c3 | c1, true)` -> `true`.
        let (b_f, b_t) = (m.bool(false), m.bool(true));
        let and_31 = m.bin(b_false, Bin::And, c3, c1);
        let abs_false = m.select(b_false, c3, b_f, and_31);
        let or_31 = m.bin(b_false, Bin::Or, c3, c1);
        let abs_true = m.select(b_false, c3, or_31, b_t);
        m.call(b_false, sink_f, vec![c2, nested, abs_false, abs_true]);
        m.terminate(b_false, Term::Ret);

        m.optimise(FOLD | FACTS | REUSE | DEAD);
        let sink_call = m.blocks[b_false]
            .body
            .iter()
            .copied()
            .find(|&id| matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.storeOutput.i32"))
            .expect("sink in b_false");
        let Op::Call(_, args) = &m.insts[sink_call as usize].op else {
            unreachable!()
        };
        assert_eq!(m.int_k(args[0]).map(|k| k.1), Some(0), "c2 must be proven false in b_false");
        assert_eq!(m.int_k(args[2]).map(|k| k.1), Some(0), "select(c3, false, c3 & c1) must fold to false");
        assert_eq!(m.int_k(args[3]).map(|k| k.1), Some(1), "select(c3, c3 | c1, true) must fold to true");
        let b_false_selects = m.blocks[b_false]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(b_false_selects, 1, "nested select(c0, select(c1, x0, x3), x3) must collapse to 1 select");
    }

    #[test]
    fn v97_mleg_fmax_zero_and_nonzero_select_fold() {
        let mut m = Module::default();
        let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
        let in_ty = m.func_ty(f32t, vec![i32t]);
        m.ptr(in_ty);
        let src_f = m.function("dx.op.loadInput.f32", in_ty, Some(Attr::ReadNone), false);
        let un_ty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(un_ty);
        let unary_f32 = m.function("dx.op.unary.f32", un_ty, Some(Attr::ReadNone), false);
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        m.ptr(bin_ty);
        let binary_f32 = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let st_ty = m.func_ty(void, vec![f32t, f32t, f32t, f32t, f32t]);
        m.ptr(st_ty);
        let sink_f = m.function("dx.op.storeOutput.f32", st_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let b0 = m.new_block();
        let (k0, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
        let (op_fabs, op_rsq, op_fmax, op_fmin) = (m.i32(6), m.i32(25), m.i32(35), m.i32(36));
        let x = m.call(b0, src_f, vec![k0]);
        let y = m.call(b0, src_f, vec![k1]);
        let z = m.call(b0, src_f, vec![k2]);
        let w = m.call(b0, src_f, vec![k3]);
        let f0 = m.f32(0.0f32.to_bits());
        let f1 = m.f32(1.0f32.to_bits());
        let fm1 = m.f32((-1.0f32).to_bits());
        let c = m.cmp(b0, pred::OGT, z, f0);

        let mk_mleg = |m: &mut Module, a: V, b: V| {
            let mul = m.bin(b0, Bin::Mul, a, b);
            let aa = m.call(b0, unary_f32, vec![op_fabs, a]);
            let ab = m.call(b0, unary_f32, vec![op_fabs, b]);
            let mn = m.call(b0, binary_f32, vec![op_fmin, aa, ab]);
            let is_z = m.cmp(b0, pred::OEQ, mn, f0);
            m.select(b0, is_z, f0, mul)
        };

        // (a) `FMax(mleg(x, y), +0.0) + 1.0`: NaN -> +0.0 and `+ 1.0` absorbs zero-sign -> MUST fold!
        let mleg_a = mk_mleg(&mut m, x, y);
        let clamp_a = m.call(b0, binary_f32, vec![op_fmax, mleg_a, f0]);
        let out_a = m.bin(b0, Bin::Add, clamp_a, f1);

        // (b) `Rsqrt(FMax(mleg(x, w), +0.0))`: Rsqrt is zero-sign sensitive -> MUST NOT fold!
        let mleg_b = mk_mleg(&mut m, x, w);
        let clamp_b = m.call(b0, binary_f32, vec![op_fmax, mleg_b, f0]);
        let out_b = m.call(b0, unary_f32, vec![op_rsq, clamp_b]);

        // (c) `mleg(y, select(c, 1.0, -1.0)) + 1.0`: `select(c, 1.0, -1.0)` is nonzero normal -> MUST fold!
        let sgn = m.select(b0, c, f1, fm1);
        let mleg_c = mk_mleg(&mut m, y, sgn);
        let out_c = m.bin(b0, Bin::Add, mleg_c, f1);

        // (d) `mleg(w, select(c, 1.0, 0.0)) + 1.0`: `select` can be 0.0 (0 * Inf = NaN) -> MUST NOT fold!
        let maybe_z = m.select(b0, c, f1, f0);
        let mleg_d = mk_mleg(&mut m, w, maybe_z);
        let out_d = m.bin(b0, Bin::Add, mleg_d, f1);

        // (e) single-factor `select(sgn == 0.0, +0.0, sgn * x)` directly to store: `sgn` is never 0 -> MUST fold (Tier-1)!
        let mul_e = m.bin(b0, Bin::Mul, sgn, x);
        let is_z_e = m.cmp(b0, pred::OEQ, sgn, f0);
        let out_e = m.select(b0, is_z_e, f0, mul_e);

        m.call(b0, sink_f, vec![out_a, out_b, out_c, out_d, out_e]);
        m.terminate(b0, Term::Ret);

        m.optimise(FOLD | DEAD);
        // Count surviving legacy-mul selects (`select(_, +0.0, fmul(..))`) in `b0`:
        // only (b) and (d) may remain; (a), (c), and (e) must have folded.
        let remaining_mleg = m.blocks[b0]
            .body
            .iter()
            .filter(|&&id| {
                matches!(m.insts[id as usize].op, Op::Select(cond, t, f) if m.match_legacy_mul_select(cond, t, f).is_some())
            })
            .count();
        assert_eq!(remaining_mleg, 2, "expected only (b) Rsqrt-sensitive and (d) maybe-zero mleg selects to survive");
    }

    #[test]
    fn v98_select_i1_xor_and_nested_lattice_fold() {
        let mut m = Module::default();
        let (void, i1t, i32t) = (m.void(), m.int(1), m.int(32));
        let in_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(in_ty);
        let src_f = m.function("dx.op.loadInput.i32", in_ty, Some(Attr::ReadNone), false);
        let st_ty = m.func_ty(void, vec![i1t, i1t, i1t]);
        m.ptr(st_ty);
        let sink_f = m.function("dx.op.storeOutput.i1", st_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let b0 = m.new_block();
        let b_true = m.new_block();
        let b_false = m.new_block();
        let (z, k1, k2, k3, k4) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4));
        let x0 = m.call(b0, src_f, vec![z]);
        let x1 = m.call(b0, src_f, vec![k1]);
        let x2 = m.call(b0, src_f, vec![k2]);
        let x3 = m.call(b0, src_f, vec![k3]);
        let x4 = m.call(b0, src_f, vec![k4]);
        let c = m.cmp(b0, pred::NE, x0, z);
        let a = m.cmp(b0, pred::NE, x1, z);
        let b = m.cmp(b0, pred::NE, x2, z);
        let y = m.cmp(b0, pred::NE, x3, z);
        let d = m.cmp(b0, pred::NE, x4, z);
        let (b_f, b_t) = (m.bool(false), m.bool(true));

        // 1. `CondBr` edge ordering is preserved (never flipped, so dxil-spirv CFG stays intact).
        let not_c = m.bin(b0, Bin::Xor, c, b_t);
        m.terminate(b0, Term::CondBr(not_c, b_true, b_false));

        // 2. Inside `b_false`:
        //    - `select(a, !b, b)` -> `a ^ b`
        //    - `select(d, select(a, false, b), a & b)` -> `(d ^ a) & b`
        let not_b = m.bin(b_false, Bin::Xor, b, b_t);
        let sel_xor = m.select(b_false, a, not_b, b);
        let not_a_and_b = m.select(b_false, a, b_f, b);
        let a_and_b = m.bin(b_false, Bin::And, a, b);
        let sel_xor_and = m.select(b_false, d, not_a_and_b, a_and_b);
        m.call(b_false, sink_f, vec![sel_xor, sel_xor_and, y]);
        m.terminate(b_false, Term::Ret);

        // 3. Inside `b_true`:
        //    - `select(a, !a | b, b)` -> `b`
        //    - `select(a, !a, b)` -> `select(a, false, b)` (folded to `!a & b`? stays select(a, false, b) without !a)
        let not_a = m.bin(b_true, Bin::Xor, a, b_t);
        let not_a_or_b = m.bin(b_true, Bin::Or, not_a, b);
        let sel_id = m.select(b_true, a, not_a_or_b, b);
        let not_a_and_y = m.bin(b_true, Bin::And, not_a, y);
        let sel_zero_arm = m.select(b_true, a, not_a_and_y, b_f); // -> false!
        m.call(b_true, sink_f, vec![sel_id, sel_zero_arm, b]);
        m.terminate(b_true, Term::Ret);

        m.optimise(FOLD | FACTS | REUSE | DEAD);
        assert!(
            matches!(m.blocks[b0].term, Some(Term::CondBr(v, t, f)) if v == not_c && t == b_true && f == b_false),
            "CondBr edges must remain unflipped"
        );
        let total_selects: usize = m
            .blocks
            .iter()
            .flat_map(|blk| blk.body.iter())
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(total_selects, 0, "all i1 selects in test must fold cleanly");
    }

    #[test]
    fn v99_fp_exact_fabs_frc_sitofp_and_bounded_mleg() {
        use crate::emit::{TEST_MLEG_FOLD, with_v94_mleg_deep};
        use crate::emit::shader::Shader;

        struct ResetMleg(Option<bool>);
        impl Drop for ResetMleg {
            fn drop(&mut self) {
                TEST_MLEG_FOLD.with(|c| c.set(self.0));
            }
        }
        let _guard = ResetMleg(TEST_MLEG_FOLD.with(|c| c.replace(Some(true))));

        // 1. IEEE-754 oracle for `Frc(x) < 1.0` on non-negative (and `-0.0`/`+Inf`/`NaN`)
        //    vs tiny negative `-1e-8` (which rounds to `1.0`!).
        let frc_ge1 = |x: f32| -> bool {
            let r = x - x.floor();
            r >= 1.0
        };
        for bits in [
            0x0000_0000u32, // +0.0
            0x8000_0000,    // -0.0
            0x0000_0001,    // min pos subnormal
            0x007f_ffff,    // max pos subnormal
            0x0080_0000,    // f32::MIN_POSITIVE
            0x3f7f_ffff,    // 1.0 - 2^-24
            0x3f80_0000,    // 1.0
            0x3fff_ffff,    // 2.0 - 2^-23
            0x4aff_ffff,    // 2^23 - 0.5
            0x4b00_0000,    // 2^23
            0x7f7f_ffff,    // f32::MAX
            0x7f80_0000,    // +Inf -> Frc = NaN -> oge = false
            0x7fc0_0000,    // qNaN -> oge = false
        ] {
            assert!(!frc_ge1(f32::from_bits(bits)), "bits={bits:#010x} must never satisfy Frc >= 1.0");
        }
        assert!(frc_ge1(-1e-8f32), "tiny negative input DOES round Frc to 1.0 and must keep guard");

        // 2. IEEE-754 oracle for single-factor `sitofp(i32) * b` (`b >= +0.0` finite) under FTZ=0/1.
        let flush = |x: f32, ftz: bool| -> f32 {
            if ftz && x.is_subnormal() {
                if x.to_bits() >> 31 != 0 { -0.0 } else { 0.0 }
            } else {
                x
            }
        };
        for &ftz in &[false, true] {
            for &n in &[i32::MIN, -16_777_216, -2, -1, 0, 1, 2, 16_777_216, i32::MAX] {
                let a = n as f32;
                for &b in &[0.0f32, f32::from_bits(1), f32::MIN_POSITIVE, 0.25, 1.0, 2.0, 1e30] {
                    let fa = flush(a, ftz);
                    let fb = flush(b, ftz);
                    let sel = if fa == 0.0 { 0.0f32 } else { flush(fa * fb, ftz) };
                    let raw = flush(fa * fb, ftz);
                    assert_eq!(sel.to_bits(), raw.to_bits(), "ftz={ftz} n={n} b={b}");
                }
            }
        }

        // 3. IR-level positive + negative tests across FAbs, Frc, SiToFp, and signed bounded mleg.
        let run_case = |kind: u8| -> (usize, usize) {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let (i32t, f32t) = (s.t.i32, s.t.f32);
            let h = s.user_data_handle();
            s.user_data = 8;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let r0 = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, k0]);
            let xi = s.m.extract(b, r0, 0);
            let yi = s.m.extract(b, r0, 1);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let cond = s.m.cmp(b, pred::NE, xi, k0);
            let zero = s.m.f32(0);
            let one = s.m.f32(1.0f32.to_bits());
            let neg_one = s.m.f32((-1.0f32).to_bits());
            let quarter = s.m.f32(0.25f32.to_bits());
            let near_one = s.m.f32(0x3f7f_ffff);

            let emit_frc_clamped = |s: &mut Shader, x: V| -> V {
                let r = s.op(b, "unary.f32", Attr::ReadNone, f32t, 22, &[x]);
                let ge = s.m.cmp(b, pred::OGE, r, one);
                s.m.select(b, ge, near_one, r)
            };
            let emit_mleg2 = |s: &mut Shader, u: V, v: V| -> V {
                let p = s.m.bin(b, Bin::Mul, u, v);
                let au = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[u]);
                let av = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[v]);
                let mn = s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[au, av]);
                let z = s.m.cmp(b, pred::OEQ, mn, zero);
                s.m.select(b, z, zero, p)
            };

            let out = match kind {
                // Positive 0: Frc(FMax(0.0, xf)) drops >= 1.0 clamp (0 selects).
                0 => {
                    let fm = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[zero, xf]);
                    emit_frc_clamped(&mut s, fm)
                }
                // Positive 1: FAbs(select(c, 0.0, 1.0)) drops FAbs (1 select, 0 FAbs).
                1 => {
                    let sel = s.m.select(b, cond, zero, one);
                    s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[sel])
                }
                // Positive 2: FAbs(select(c, 1.0, -1.0)) folds to constant 1.0 (0 selects, 0 FAbs).
                2 => {
                    let sel = s.m.select(b, cond, one, neg_one);
                    s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[sel])
                }
                // Positive 3: signed finite `sin(sat) * select(c, 1.0, -1.0)` feeding FCmp folds mleg (1 select for sign only).
                3 => {
                    let sat = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
                    let sn = s.op(b, "unary.f32", Attr::ReadNone, f32t, 13, &[sat]);
                    let sgn = s.m.select(b, cond, one, neg_one);
                    let ml = emit_mleg2(&mut s, sn, sgn);
                    let gt = s.m.cmp(b, pred::OGT, ml, quarter);
                    let zi = s.m.cast(b, Cast::ZExt, gt, i32t);
                    s.m.cast(b, Cast::Bitcast, zi, f32t)
                }
                // Positive 4: single-factor `sitofp(i32) * 0.25` folds mleg (0 selects).
                4 => {
                    let s2f = s.m.cast(b, Cast::SiToFp, xi, f32t);
                    let p = s.m.bin(b, Bin::Mul, s2f, quarter);
                    let z = s.m.cmp(b, pred::OEQ, s2f, zero);
                    s.m.select(b, z, zero, p)
                }
                // Negative 10: Frc(unknown xf) MUST keep >= 1.0 clamp (1 select).
                10 => emit_frc_clamped(&mut s, xf),
                // Negative 11: Frc(FMax(Frc(unknown), yf)) MUST keep clamp because Frc(Inf)=NaN -> FMax(NaN, -1e-8) = -1e-8!
                11 => {
                    let inner_frc = s.op(b, "unary.f32", Attr::ReadNone, f32t, 22, &[xf]);
                    let fm = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[inner_frc, yf]);
                    emit_frc_clamped(&mut s, fm)
                }
                // Negative 12: FAbs(select(c, +subnormal, -subnormal)) MUST keep FAbs (FTZ-sensitive!).
                12 => {
                    let sub_p = s.m.f32(0x0000_0001);
                    let sub_n = s.m.f32(0x8000_0001);
                    let sel = s.m.select(b, cond, sub_p, sub_n);
                    s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[sel])
                }
                // Negative 13: FAbs(FMax(xf, +0.0)) MUST keep FAbs (maxNum(-0.0, +0.0) can be -0.0).
                _ => {
                    let fm = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[xf, zero]);
                    s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[fm])
                }
            };

            let u = s.root_uav_handle(0);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, out, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);
            with_v94_mleg_deep(true, || s.m.optimise(FOLD | DEAD));
            let selects = s
                .m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count();
            let fabs = s
                .m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| {
                    matches!(
                        &s.m.insts[id as usize].op,
                        Op::Call(f, args)
                            if s.m.funcs[*f as usize].name == "dx.op.unary.f32"
                                && args.first().and_then(|&a| s.m.int_k(a)).map(|k| k.1) == Some(6)
                    )
                })
                .count();
            (selects, fabs)
        };

        assert_eq!(run_case(0), (0, 0), "Frc(FMax(0, x)) must drop >= 1.0 clamp");
        assert_eq!(run_case(1), (1, 0), "FAbs(select(c, 0.0, 1.0)) must drop FAbs");
        assert_eq!(run_case(2), (0, 0), "FAbs(select(c, 1.0, -1.0)) must fold to 1.0");
        assert_eq!(run_case(3), (1, 0), "signed bounded sin*sgn into FCmp must drop mleg select");
        assert_eq!(run_case(4), (0, 0), "single-factor sitofp(i32)*0.25 must fold mleg");
        assert_eq!(run_case(10), (1, 0), "Frc(unknown) must keep >= 1.0 clamp");
        assert_eq!(run_case(11), (1, 0), "Frc(FMax(possibly_NaN_Frc, y)) must keep >= 1.0 clamp");
        assert_eq!(run_case(12), (1, 1), "FAbs(select(±subnormal)) must keep FAbs");
        assert_eq!(run_case(13), (0, 1), "FAbs(FMax(x, +0.0)) must keep FAbs");
    }

    #[test]
    fn v10_elide_masked_selects_and_strict_purity_guards() {
        use crate::emit::shader::Shader;

        // Helper: build a shader with `exec` mask `c` (and optional sub-cond `c2 = c & p`)
        // and return the surviving `Op::Select` count after `optimise(FOLD | DEAD)`.
        let run_case = |case: u8| -> usize {
            let mut s = Shader::new(true);
            // Exercise the `Rule::LanePairs` (`paired == true`) path where
            // cross-block `simplify_guarded_uses` is intentionally skipped.
            s.m.paired = true;
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k1 = s.m.i32(1);
            let k2 = s.m.i32(2);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let h_in = s.root_srv_handle(0);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let m15 = s.m.i8(15);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let x = s.m.extract(b, r, 0);
            let y = s.m.extract(b, r, 1);
            let old1 = s.m.extract(b, r, 2);
            let old2 = s.m.extract(b, r, 3);
            let xi = s.m.cast(b, Cast::Bitcast, x, i32t);
            let yi = s.m.cast(b, Cast::Bitcast, y, i32t);
            let old1i = s.m.cast(b, Cast::Bitcast, old1, i32t);
            let c = s.m.cmp(b, pred::NE, xi, k0);
            let p = s.m.cmp(b, pred::NE, yi, k1);
            let c2 = s.m.bin(b, Bin::And, c, p);
            let u = s.root_uav_handle(0);

            if case == 4 {
                // Negative 4: Phi consuming `s1` across blocks MUST NOT elide `s1`.
                let s1 = s.m.select(b, c, x, old1);
                let b_then = s.m.new_block();
                let b_else = s.m.new_block();
                let b_join = s.m.new_block();
                s.m.terminate(b, Term::CondBr(p, b_then, b_else));
                s.m.terminate(b_then, Term::Br(b_join));
                s.m.terminate(b_else, Term::Br(b_join));
                let ph = s.m.phi(b_join, f32t);
                s.m.set_phi(ph, vec![(s1, b_then), (y, b_else)]);
                let out = s.m.select(b_join, c, ph, old2);
                let _ = s.op(
                    b_join,
                    "rawBufferStore.f32",
                    Attr::NoUnwind,
                    s.t.void,
                    140,
                    &[u, k0, iu, out, fu, fu, fu, m1, k4],
                );
                s.m.terminate(b_join, Term::Ret);
                s.m.optimise(FOLD | DEAD | CFG_GUARD);
                return s
                    .m
                    .blocks
                    .iter()
                    .flat_map(|blk| &blk.body)
                    .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                    .count();
            }

            let out = match case {
                // Positive 0: LanePairs 3-step chain `s1 -> fadd -> s2 -> fmad -> s3`:
                // `s1` and `s2` are dead when `c == false`; only final `s3` survives!
                0 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, y);
                    let s2 = s.m.select(b, c, sum, old2);
                    let mad = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[s2, s1, x]);
                    s.m.select(b, c, mad, old1)
                }
                // Positive 1: Sub-condition `c2 = c & p` absorbs `s1 = select(c, ...)`.
                1 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, x);
                    s.m.select(b, c2, sum, old2)
                }
                // Positive 2: Boolean `and(c, fcmp(s1, y))` absorbs `s1 = select(c, ...)`.
                2 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let cmp = s.m.cmp(b, pred::OGT, s1, y);
                    let masked_cmp = s.m.bin(b, Bin::And, c, cmp);
                    s.m.select(b, masked_cmp, x, old2)
                }
                // Negative 3: Quad derivative `DerivCoarseX` (opcode 83) reads neighbor lanes ->
                // MUST keep `s1`!
                3 => {
                    let s1 = s.m.select(b, c, x, old1);
                    let ddx = s.op(b, "unary.f32", Attr::ReadNone, f32t, 83, &[s1]);
                    s.m.select(b, c, ddx, old2)
                }
                // Negative 5: `WaveReadLaneFirst` (opcode 118) reads cross-lane -> MUST keep `s1`!
                5 => {
                    let s1 = s.m.select(b, c, xi, old1i);
                    let w1 = s.op(b, "waveReadLaneFirst.i32", Attr::ReadNone, i32t, 118, &[s1]);
                    let wf = s.m.cast(b, Cast::Bitcast, w1, f32t);
                    s.m.select(b, c, wf, old2)
                }
                // Negative 6: Memory load using `s1` as offset -> MUST keep `s1`!
                6 => {
                    let s1 = s.m.select(b, c, xi, old1i);
                    let ld = s.op(
                        b,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        s.t.res_ret,
                        139,
                        &[h_in, s1, iu, m1, k4],
                    );
                    let lv = s.m.extract(b, ld, 0);
                    s.m.select(b, c, lv, old2)
                }
                // Negative 7: `s1` used in false arm of unrelated select `select(p, sum, s1)`
                // (observed when `c == false && p == false`) -> MUST keep `s1`!
                7 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, y);
                    s.m.select(b, p, sum, s1)
                }
                // Negative 8: Integer `UDiv` (div-by-0 UB hazard) -> MUST keep `s1`!
                _ => {
                    let nz = s.m.bin(b, Bin::Or, old1i, k2);
                    let s1 = s.m.select(b, c, xi, nz);
                    let q = s.m.bin(b, Bin::UDiv, yi, s1);
                    let qf = s.m.cast(b, Cast::Bitcast, q, f32t);
                    s.m.select(b, c, qf, old2)
                }
            };
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, out, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD | CFG_GUARD);
            s.m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count()
        };

        assert_eq!(run_case(0), 1, "LanePairs 3-step chain must drop 2 inner masked selects");
        assert_eq!(run_case(1), 1, "conjunction sub-condition c2 = c & p must drop inner select");
        assert_eq!(run_case(2), 1, "boolean and(c, cmp(s1)) must drop inner select");
        assert_eq!(run_case(3), 2, "DerivCoarseX (quad cross-lane) MUST preserve inner select");
        assert_eq!(run_case(4), 2, "Phi across blocks MUST preserve inner select");
        assert_eq!(run_case(5), 2, "WaveReadLaneFirst MUST preserve inner select");
        assert_eq!(run_case(6), 2, "rawBufferLoad address MUST preserve inner select");
        assert_eq!(run_case(7), 2, "false-arm escape MUST preserve inner select");
        assert_eq!(run_case(8), 2, "integer UDiv MUST preserve inner select");
    }

    #[test]
    fn v10_split_i64_pair_eq_and_non_pair_guards() {
        use crate::emit::with_int_bit_opt;

        let run = |on: bool, case: u8| -> (usize, usize) {
            with_int_bit_opt(on, || {
                let mut m = Module::default();
                let (void, i32t, i64t) = (m.void(), m.int(32), m.int(64));
                let in_ty = m.func_ty(i32t, vec![i32t]);
                m.ptr(in_ty);
                let src = m.function("dx.op.loadInput.i32", in_ty, Some(Attr::ReadNone), false);
                let sink_ty = m.func_ty(void, vec![i32t]);
                m.ptr(sink_ty);
                let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
                let main_ty = m.func_ty(void, vec![]);
                m.ptr(main_ty);
                m.function("main", main_ty, None, true);

                let b = m.new_block();
                let (k0, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
                let sh32 = m.int_const(i64t, 32);
                let lo1 = m.call(b, src, vec![k0]);
                let hi1 = m.call(b, src, vec![k1]);
                let lo2 = m.call(b, src, vec![k2]);
                let hi2 = m.call(b, src, vec![k3]);

                let pack = |m: &mut Module, lo: V, hi: V, op: Bin, flip: bool| -> V {
                    let zhi = m.cast(b, Cast::ZExt, hi, i64t);
                    let shi = m.bin(b, Bin::Shl, zhi, sh32);
                    let zlo = m.cast(b, Cast::ZExt, lo, i64t);
                    if flip {
                        m.bin(b, op, shi, zlo)
                    } else {
                        m.bin(b, op, zlo, shi)
                    }
                };

                let cmp = match case {
                    // Positive 0: waterfall `icmp eq i64 (or (zext lo1) (shl (zext hi1) 32)), (or ...)`
                    0 => {
                        let p1 = pack(&mut m, lo1, hi1, Bin::Or, false);
                        let p2 = pack(&mut m, lo2, hi2, Bin::Or, true);
                        m.cmp(b, pred::EQ, p1, p2)
                    }
                    // Positive 1: `icmp ne i64 (add ...)`, 64-bit constant
                    1 => {
                        let p1 = pack(&mut m, lo1, hi1, Bin::Add, false);
                        let k64 = m.int_const(i64t, 0x1234_5678_9abc_def0u64 as i64);
                        m.cmp(b, pred::NE, p1, k64)
                    }
                    // Positive 2: `icmp eq i64 (zext lo1), (zext lo2)` (matching high=0 -> 1 i32 cmp)
                    2 => {
                        let z1 = m.cast(b, Cast::ZExt, lo1, i64t);
                        let z2 = m.cast(b, Cast::ZExt, lo2, i64t);
                        m.cmp(b, pred::EQ, z1, z2)
                    }
                    // Negative 3: relational `icmp ult i64` -> MUST keep i64!
                    3 => {
                        let p1 = pack(&mut m, lo1, hi1, Bin::Or, false);
                        let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                        m.cmp(b, pred::IULT, p1, p2)
                    }
                    // Negative 4: true 64-bit `mul i64` -> MUST keep i64!
                    _ => {
                        let z1 = m.cast(b, Cast::ZExt, lo1, i64t);
                        let z2 = m.cast(b, Cast::ZExt, hi1, i64t);
                        let prod = m.bin(b, Bin::Mul, z1, z2);
                        let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                        m.cmp(b, pred::EQ, prod, p2)
                    }
                };
                let out = m.select(b, cmp, k1, k0);
                m.call(b, sink, vec![out]);
                m.terminate(b, Term::Ret);
                m.optimise(FOLD | DEAD);

                let i64_insts = m.blocks[b]
                    .body
                    .iter()
                    .filter(|&&id| {
                        let inst = &m.insts[id as usize];
                        m.int_bits(inst.ty) == Some(64)
                            || matches!(inst.op, Op::Cmp(_, a, _) if m.int_bits(m.type_of(a)) == Some(64))
                    })
                    .count();
                let i32_cmps = m.blocks[b]
                    .body
                    .iter()
                    .filter(|&&id| {
                        matches!(m.insts[id as usize].op, Op::Cmp(_, a, _) if m.int_bits(m.type_of(a)) == Some(32))
                    })
                    .count();
                (i64_insts, i32_cmps)
            })
        };

        assert_eq!(run(true, 0), (0, 2), "packed i64 eq must split into 2 i32 cmps + 0 i64 ops");
        assert_eq!(run(true, 1), (0, 2), "packed i64 ne const must split into 2 i32 cmps + 0 i64 ops");
        assert_eq!(run(true, 2), (0, 1), "zext-only i64 eq must collapse to 1 i32 cmp + 0 i64 ops");
        assert!(run(true, 3).0 > 0, "relational icmp ult i64 MUST stay i64");
        assert!(run(true, 4).0 > 0, "true i64 mul comparison MUST stay i64");
        assert!(run(false, 0).0 > 0, "LARP_INT_BIT_OPT=0 MUST leave i64 eq untouched");
    }

    #[test]
    fn v10_mleg_wrapper_abs_select_2hop_and_oracle() {
        use crate::emit::{TEST_MLEG_FOLD, with_v94_mleg_deep};

        // Exhaustive boundary oracle for `same_zero_f32` under both FTZ=0 and FTZ=1.
        let vals: [u32; 14] = [
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // +min_subnormal
            0x8000_0001, // -min_subnormal
            0x007f_ffff, // +max_subnormal
            0x807f_ffff, // -max_subnormal
            0x0080_0000, // +MIN_POSITIVE
            0x8080_0000, // -MIN_POSITIVE
            0x3f00_0000, // +0.5
            0xbf00_0000, // -0.5
            0x4000_0000, // +2.0
            0x7f80_0000, // +Inf
            0xff80_0000, // -Inf
            0x7fc0_0000, // qNaN
        ];
        let flush = |x: f32, ftz: bool| -> f32 {
            if ftz && x.is_subnormal() {
                if x.is_sign_negative() { -0.0 } else { 0.0 }
            } else {
                x
            }
        };
        let dx_fmin = |a: f32, b: f32| if a.is_nan() { b } else if b.is_nan() { a } else { a.min(b) };
        let dx_fmax = |a: f32, b: f32| if a.is_nan() { b } else if b.is_nan() { a } else { a.max(b) };
        for ftz in [false, true] {
            for &bits in &vals {
                let x = flush(f32::from_bits(bits), ftz);
                let z = x == 0.0;
                assert_eq!(flush(-x, ftz) == 0.0, z, "fneg zero-equiv failed ftz={ftz} bits={bits:#x}");
                assert_eq!(flush(x.abs(), ftz) == 0.0, z, "fabs zero-equiv failed ftz={ftz} bits={bits:#x}");
                assert_eq!(
                    flush(dx_fmin(x, 1.0), ftz) == 0.0,
                    z,
                    "FMin(x, +1.0) zero-equiv failed ftz={ftz} bits={bits:#x}"
                );
                assert_eq!(
                    flush(dx_fmax(x, -1.0), ftz) == 0.0,
                    z,
                    "FMax(x, -1.0) zero-equiv failed ftz={ftz} bits={bits:#x}"
                );
                assert_eq!(
                    flush(dx_fmin(dx_fmax(x, -1.0), 1.0), ftz) == 0.0,
                    z,
                    "clamp(x, -1, 1) zero-equiv failed ftz={ftz} bits={bits:#x}"
                );
            }
        }

        let with_mleg = |f: &mut dyn FnMut()| {
            struct Reset(Option<bool>);
            impl Drop for Reset {
                fn drop(&mut self) {
                    TEST_MLEG_FOLD.set(self.0);
                }
            }
            let _r = Reset(TEST_MLEG_FOLD.replace(Some(true)));
            f();
        };

        let run = |deep: bool, case: u8| -> usize {
            let mut m = Module::default();
            let (void, i1t, i32t, f32t) = (m.void(), m.int(1), m.int(32), m.float());
            let in_ty = m.func_ty(f32t, vec![i32t]);
            m.ptr(in_ty);
            let src_f = m.function("dx.op.loadInput.f32", in_ty, Some(Attr::ReadNone), false);
            let un_ty = m.func_ty(f32t, vec![i32t, f32t]);
            m.ptr(un_ty);
            let unary_f32 = m.function("dx.op.unary.f32", un_ty, Some(Attr::ReadNone), false);
            let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
            m.ptr(bin_ty);
            let binary_f32 = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
            let samp_ty = m.func_ty(f32t, vec![i32t, f32t]);
            m.ptr(samp_ty);
            let sample_l = m.function("dx.op.sampleLevel.f32", samp_ty, Some(Attr::ReadOnly), false);
            let st_f_ty = m.func_ty(void, vec![f32t]);
            m.ptr(st_f_ty);
            let sink_f = m.function("dx.op.storeOutput.f32", st_f_ty, Some(Attr::NoUnwind), false);
            let st_i_ty = m.func_ty(void, vec![i32t]);
            m.ptr(st_i_ty);
            let sink_i = m.function("dx.op.storeOutput.i32", st_i_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b = m.new_block();
            let (k0, k1, k2, k3, k6, k7, k35, k36, k62) = (
                m.i32(0),
                m.i32(1),
                m.i32(2),
                m.i32(3),
                m.i32(6),
                m.i32(7),
                m.i32(35),
                m.i32(36),
                m.i32(62),
            );
            let (f0, f001, f1, fm1, f63, f255) = (
                m.f32(0.0f32.to_bits()),
                m.f32(0.01f32.to_bits()),
                m.f32(1.0f32.to_bits()),
                m.f32((-1.0f32).to_bits()),
                m.f32(63.0f32.to_bits()),
                m.f32(255.0f32.to_bits()),
            );
            let x = m.call(b, src_f, vec![k0]);
            let y = m.call(b, src_f, vec![k1]);
            let o1 = m.call(b, src_f, vec![k2]);
            let o2 = m.call(b, src_f, vec![k3]);
            let c1 = m.undef(i1t);
            let c2 = m.undef(i1t);

            match case {
                // Positive 0: FAbs non-over-peel (`v_mul_legacy_f32(|x|, |y|)` -> `Saturate`).
                0 => {
                    let ax = m.call(b, unary_f32, vec![k6, x]);
                    let ay = m.call(b, unary_f32, vec![k6, y]);
                    let prod = m.bin(b, Bin::Mul, ax, ay);
                    let mn = m.call(b, binary_f32, vec![k36, ax, ay]);
                    let is_z = m.cmp(b, pred::OEQ, mn, f0);
                    let mleg = m.select(b, is_z, f0, prod);
                    let sat = m.call(b, unary_f32, vec![k7, mleg]);
                    m.call(b, sink_f, vec![sat]);
                }
                // Positive 1: octahedral normal `63 * clamp(x, -1, 1)` with guard on `FMax(x, -1) == 0` -> `fptosi`.
                1 => {
                    let lo = m.call(b, binary_f32, vec![k35, x, fm1]);
                    let cl = m.call(b, binary_f32, vec![k36, lo, f1]);
                    let prod = m.bin(b, Bin::Mul, f63, cl);
                    let is_z = m.cmp(b, pred::OEQ, lo, f0);
                    let mleg = m.select(b, is_z, f0, prod);
                    let iv = m.cast(b, Cast::FpToSi, mleg, i32t);
                    m.call(b, sink_i, vec![iv]);
                }
                // Positive 2: clamped nonzero normal range `FMin(FMax(x, 0.01), 1.0)` * y -> `fadd(_, 1.0)`.
                2 => {
                    let lo = m.call(b, binary_f32, vec![k35, x, f001]);
                    let nz = m.call(b, binary_f32, vec![k36, lo, f1]);
                    let prod = m.bin(b, Bin::Mul, nz, y);
                    let ay = m.call(b, unary_f32, vec![k6, y]);
                    let mn = m.call(b, binary_f32, vec![k36, nz, ay]);
                    let is_z = m.cmp(b, pred::OEQ, mn, f0);
                    let mleg = m.select(b, is_z, f0, prod);
                    let sum = m.bin(b, Bin::Add, mleg, f1);
                    m.call(b, sink_f, vec![sum]);
                }
                // Positive 3: 2-hop `Select` pass-through in `!v94_deep` -> `fptoui`.
                3 => {
                    let prod = m.bin(b, Bin::Mul, f255, x);
                    let is_z = m.cmp(b, pred::OEQ, x, f0);
                    let mleg = m.select(b, is_z, f0, prod);
                    let s1 = m.select(b, c1, mleg, o1);
                    let s2 = m.select(b, c2, s1, o2);
                    let iv = m.cast(b, Cast::FpToUi, s2, i32t);
                    m.call(b, sink_i, vec![iv]);
                }
                // Positive 4: Tier-2 NaN-safe 1-hop `Select` -> `Saturate` (unbounded `x * y`) in `v94_deep`.
                4 => {
                    let prod = m.bin(b, Bin::Mul, x, y);
                    let ax = m.call(b, unary_f32, vec![k6, x]);
                    let ay = m.call(b, unary_f32, vec![k6, y]);
                    let mn = m.call(b, binary_f32, vec![k36, ax, ay]);
                    let is_z = m.cmp(b, pred::OEQ, mn, f0);
                    let mleg = m.select(b, is_z, f0, prod);
                    let s1 = m.select(b, c1, mleg, o1);
                    let sat = m.call(b, unary_f32, vec![k7, s1]);
                    m.call(b, sink_f, vec![sat]);
                }
                // Positive 5: `!v94_deep` direct `sampleLevel` sink.
                5 => {
                    let prod = m.bin(b, Bin::Mul, f63, x);
                    let is_z = m.cmp(b, pred::OEQ, x, f0);
                    let mleg = m.select(b, is_z, f0, prod);
                    let smp = m.call(b, sample_l, vec![k62, mleg]);
                    m.call(b, sink_f, vec![smp]);
                }
                // Negative 6: `Saturate(x)` is NOT zero-equivalent to `x` -> MUST NOT match/fold!
                6 => {
                    let satx = m.call(b, unary_f32, vec![k7, x]);
                    let prod = m.bin(b, Bin::Mul, f63, satx);
                    let is_z = m.cmp(b, pred::OEQ, x, f0);
                    let sel = m.select(b, is_z, f0, prod);
                    let iv = m.cast(b, Cast::FpToSi, sel, i32t);
                    m.call(b, sink_i, vec![iv]);
                }
                // Negative 7: clamped `[-1, 1]` CAN be `0`, so `clamp(x, -1, 1) * unbounded_y`
                // can produce `0 * Inf = NaN` -> MUST NOT fold into `fadd(_, 1.0)`!
                7 => {
                    let lo = m.call(b, binary_f32, vec![k35, x, fm1]);
                    let cl = m.call(b, binary_f32, vec![k36, lo, f1]);
                    let prod = m.bin(b, Bin::Mul, cl, y);
                    let acl = m.call(b, unary_f32, vec![k6, cl]);
                    let ay = m.call(b, unary_f32, vec![k6, y]);
                    let mn = m.call(b, binary_f32, vec![k36, acl, ay]);
                    let is_z = m.cmp(b, pred::OEQ, mn, f0);
                    let mleg = m.select(b, is_z, f0, prod);
                    let sum = m.bin(b, Bin::Add, mleg, f1);
                    m.call(b, sink_f, vec![sum]);
                }
                // Negative 8: 2-hop `Select` into unsafe `Bitcast` -> MUST NOT fold!
                _ => {
                    let prod = m.bin(b, Bin::Mul, f255, x);
                    let is_z = m.cmp(b, pred::OEQ, x, f0);
                    let mleg = m.select(b, is_z, f0, prod);
                    let s1 = m.select(b, c1, mleg, o1);
                    let bits = m.cast(b, Cast::Bitcast, s1, i32t);
                    m.call(b, sink_i, vec![bits]);
                }
            }
            m.terminate(b, Term::Ret);
            with_mleg(&mut || {
                with_v94_mleg_deep(deep, || m.optimise(FOLD | DEAD));
            });
            m.blocks[b]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(m.insts[id as usize].op, Op::Select(c, t, f)
                        if m.is_pos_zero_f32_const(t)
                            && matches!(f, V::Inst(mid) if matches!(m.insts[mid as usize].op, Op::Bin(Bin::Mul, _, _)))
                            && matches!(c, V::Inst(cid) if matches!(m.insts[cid as usize].op, Op::Cmp(pred::OEQ, _, _))))
                })
                .count()
        };

        assert_eq!(run(true, 0), 0, "FAbs non-over-peel must fold |x|*|y| -> Saturate");
        assert_eq!(run(true, 1), 0, "same_zero_f32 must fold clamp(x,-1,1)*63 -> fptosi");
        assert_eq!(run(true, 2), 0, "clamped nonzero range [0.01,1] must fold -> fadd(_,1)");
        assert_eq!(run(false, 3), 0, "!v94_deep 2-hop Select -> fptoui must fold");
        assert_eq!(run(true, 4), 0, "v94_deep Tier-2 Select -> Saturate must fold");
        assert_eq!(run(false, 5), 0, "!v94_deep direct sampleLevel must fold");
        assert_eq!(run(true, 6), 1, "Saturate(x) is NOT zero-equiv to x -> MUST NOT fold");
        assert_eq!(run(true, 7), 1, "clamp(x,-1,1) includes 0 (0*Inf=NaN) -> MUST NOT fold");
        assert_eq!(run(false, 8), 1, "Select -> Bitcast observes -0.0 -> MUST NOT fold");
    }
}
