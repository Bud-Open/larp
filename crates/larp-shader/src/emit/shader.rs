//! A DXIL vertex, pixel, compute or mesh shader under construction: the module,
//! the `dx.op` declarations it calls, its signatures and bound resources,
//! and the metadata and container that wrap it up (SM 6.6, validator 1.6).

use std::collections::HashSet;

use super::bitcode::{Attr, Bin, Md, Module, Ty, V};
use super::container::{self, Binding, Psv, SigElement};

/// Where the shader reads its user data: `b0` in this space.
pub const USER_DATA_SPACE: u32 = 0;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;

/// The root SRV `t<SLOT_STRIDES>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads buffers through descriptors it picks from the view heap at an
/// index it computes (SM 6.6 dynamic resources): a raw buffer of
/// [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the bytes per
/// element of the buffer view at heap slot `i` (0: none or not a buffer).
/// The console's descriptor holds that stride and its hardware multiplies
/// the element index by it; the program's code does not say it, and the
/// used-resource list only names what tables hold. A shader that has this
/// root SRV also tells the host that the buffer views of the whole heap
/// must be ready when it runs, not only those its tables name. The dword's
/// top bits say more of a typed buffer view ([`VIEW_INTEGER`],
/// [`VIEW_SIGNED`]): a reader of the stride takes [`VIEW_STRIDE_BITS`].
pub const SLOT_STRIDES: u8 = 255;
/// Dwords of the [`SLOT_STRIDES`] buffer: heap indices are clamped to it.
pub const SLOT_STRIDES_COUNT: u32 = 1 << 21;
/// The bits of a [`SLOT_STRIDES`] dword that hold the stride.
pub const VIEW_STRIDE_BITS: u32 = (1 << 30) - 1;
/// In a [`SLOT_STRIDES`] dword: a typed buffer view of an integer format
/// (`UINT` or `SINT`), whose 16-bit typed accesses (`_d16`) move the
/// channels' low 16 bits, not halves converted to and from floats (the
/// face network keeps its tensors in `R16G16B16A16_UINT` and `R16_UINT`
/// views). After VIctory 4243a96a (by cool_fox 9a6c829d6).
pub const VIEW_INTEGER: u32 = 1 << 31;
/// With [`VIEW_INTEGER`]: a signed (`SINT`) format.
pub const VIEW_SIGNED: u32 = 1 << 30;

/// The root SRV `t<SLOT_SHIFTS>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads a buffer through a descriptor from a table or the view heap: a raw
/// buffer of [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the
/// bytes (0, 4, 8 or 12) by which the raw view at host view heap slot `i`
/// begins before the console's view it was made from (0 for any other
/// kind of view). D3D12 requires a raw view to begin on 16 bytes; the
/// console's untyped views (structured and raw) begin on any dword (the
/// instance culling's index lists), so the host makes each from
/// the 16 bytes at or below its start. The shader adds the dword to every
/// byte offset through such a view, except where the sum passes 2^32 (an
/// offset the console finds outside the view stays outside it), and takes
/// it from the bytes a size query reports. Root views have their own
/// dword for it ([`USER_VIEW_BIAS`]).
///
/// A slot that shows a host ray-tracing structure has [`SHIFT_STRUCTURE`]
/// there instead.
pub const SLOT_SHIFTS: u8 = 253;

/// The [`SLOT_SHIFTS`] dword of a host view heap slot that shows a host
/// ray-tracing structure (`larp_gpu::rt::show`), and of no other slot. A
/// replacement that picks a structure from the view heap by a slot it reads
/// from memory (a light record's) traces only a slot with it
/// (`shaders/replace/trace_shadow_rays.hlsli` `shows_structure`): any other
/// descriptor read as a structure is undefined, and on AMD RDNA 2 the walk
/// took its bytes as a node address, page-faulted in the descriptor range
/// and removed the device, or never ended and hung the GPU, at the world's
/// first frames. No raw read goes through such a slot, so no offset takes it.
pub const SHIFT_STRUCTURE: u32 = 0x80;

/// `t<SLOT_TABLES>` in [`ROOT_CBV_SPACE`] is a raw buffer of host view
/// slots the host binds for the stage: a view table's user-data dword is
/// the byte offset of the table's list there times 8, and the descriptor at
/// byte `b` of the table (its address as the console code computes it) is
/// the view at the heap slot in dword `b / 32` of the list. A stage that
/// reads a view table's descriptor lists the slot in
/// [`super::HostShader::root_srvs`]. Sampler tables are not read through
/// lists.
///
/// The dword of a constant view says where its constants lie, and the
/// shader reads them as raw bytes: with [`CONSTANTS_IN_HEAP`] set, at the
/// offset in its low 28 bits, in units of 16 bytes, of the raw view at
/// heap slot [`heap_view_slot`]; otherwise at byte 0 of the raw view at the
/// heap slot the dword names.
///
/// The dword of a buffer view may say the same of the view's bytes
/// ([`BYTES_IN_HEAP`]), except where the shader takes the dword as a slot
/// alone ([`super::HostShader::slot_views`]): the host then makes no view
/// of them.
pub const SLOT_TABLES: u8 = 252;

/// The program's constant table ([`super::HostShader::code_table`]) when it is
/// read from a read-only device-local root SRV ([`super::code_table_root`])
/// instead of an in-shader internal constant array (`@code`): a raw root SRV in
/// [`ROOT_CBV_SPACE`] that the host uploads once per distinct table (#394).
/// Keeping `@code` in the shader turns into a SPIR-V `Private` per-thread array
/// under vkd3d-proton, which NVIDIA's Linux driver places in per-thread local
/// scratch memory (hurting frame rate and risking Xid 13/109 on large tables).
/// Non-pixel stages bind [`SLOT_CODE_TABLE`] (`t247`); pixel shaders bind
/// [`SLOT_CODE_TABLE_PS`] (`t246`), strictly below [`super::sites::SLOT_RTAS`]
/// (`t248..=t251`) so both stages of a pipeline can carry a table without
/// colliding with ray-tracing structure views.
pub const SLOT_CODE_TABLE: u8 = 247;
/// The pixel stage's [`SLOT_CODE_TABLE`].
pub const SLOT_CODE_TABLE_PS: u8 = 246;

/// Whether `slot` is one of the host-owned constant-table root SRV slots.
pub const fn is_code_table_slot(slot: u8) -> bool {
    matches!(slot, SLOT_CODE_TABLE | SLOT_CODE_TABLE_PS)
}

const _: () = assert!(SLOT_CODE_TABLE_PS < SLOT_CODE_TABLE && SLOT_CODE_TABLE < super::sites::SLOT_RTAS);

/// The bit of a constant view's dword in a table's list ([`SLOT_TABLES`])
/// that says its constants lie in title memory the card reads in place.
pub const CONSTANTS_IN_HEAP: u32 = 1 << 31;

/// The bit of a buffer view's dword in a table's list ([`SLOT_TABLES`])
/// that says its bytes lie in title memory the card reads in place, in the
/// form of [`CONSTANTS_IN_HEAP`]: the view's first byte is at the offset in
/// the dword's low 28 bits, in units of 16 bytes, of the raw view at heap
/// slot [`heap_view_slot`]. The view has no end there: a read past its
/// bytes reads what lies after them in the title's memory. At no entry of
/// [`super::HostShader::slot_views`].
pub const BYTES_IN_HEAP: u32 = CONSTANTS_IN_HEAP;

/// The most bytes the view at [`heap_view_slot`] may show: a list's dword
/// names an offset in 28 bits of 16 bytes ([`CONSTANTS_IN_HEAP`]), and the
/// translation keeps the byte offset of every raw load below 2^31 - 64.
pub const CONSTANTS_REACH: u64 = 0x7fff_0000;

/// The view-heap slot of the raw view of the title memory the card reads
/// in place (the title's graphics heap), which a table's constants are
/// read through by offset ([`CONSTANTS_IN_HEAP`]): the first slot past the
/// null slot that ends the title's slots ([`view_title_limit`]), the same
/// in every shader translated under one limit. The host makes the view
/// there once and never again.
pub fn heap_view_slot() -> u32 {
    view_title_limit() + 1
}

/// Entries of the loop report's buffer ([`loop_report_slot`]), a power of
/// two; an entry is four dwords.
pub const LOOP_REPORT_ENTRIES: u32 = 1 << 16;

/// The view-heap slot of the loop report's buffer ([`super::loop_report`]):
/// the slot after [`heap_view_slot`], the same in every shader translated
/// under one limit. The host shows the buffer there, writable; where it
/// does not, the slot is null and the stores do nothing.
pub fn loop_report_slot() -> u32 {
    heap_view_slot() + 1
}

/// What the loop at console offset `offset` of program `hash` stores when a
/// lane of it is stopped by the iteration limit: the entry it stores to,
/// and the entry's dwords (the hash's halves, the offset, and the three
/// exclusive-ored with a mark, by which [`loop_report_read`] tells an entry
/// two programs wrote at once from a whole one).
pub fn loop_report_entry(hash: u64, offset: u32) -> (u32, [u32; 4]) {
    let (hi, lo) = ((hash >> 32) as u32, hash as u32);
    let entry = (lo ^ offset.wrapping_mul(0x9e37_79b1)) & (LOOP_REPORT_ENTRIES - 1);
    (entry, [hi, lo, offset, hi ^ lo ^ offset ^ LOOP_REPORT_MARK])
}

const LOOP_REPORT_MARK: u32 = 0x4c4f_4f50;

/// The program and loop offset of a loop report entry, if it is whole
/// ([`loop_report_entry`]).
pub fn loop_report_read(d: [u32; 4]) -> Option<(u64, u32)> {
    (d[3] == d[0] ^ d[1] ^ d[2] ^ LOOP_REPORT_MARK).then(|| (u64::from(d[0]) << 32 | u64::from(d[1]), d[2]))
}

/// Title memory by address (`resource::MEMORY`): console code reads and
/// writes through raw 40-bit addresses it takes from root constants,
/// descriptors and other memory (the ray-tracing structure builder and the
/// programs that walk its structures). The host keeps copies of the title
/// memory shaders use; a shader with such an access finds the copy by the
/// address:
///
/// - the root SRV `t<SLOT_MEMORY>` in [`ROOT_CBV_SPACE`] is a directory of
///   [`MEMORY_PAGES`] entries of two dwords, one per 64 KiB of title
///   address space: the number of the host copy holding that page (0: none
///   yet) and the page's byte offset in that copy;
/// - copy `n` is the raw buffer view at view-heap slot `base + n`, `base`
///   the user-data dword of kind [`USER_MEMORY_BASE`]; slot `base` itself
///   reads zeros and drops writes;
/// - the root UAV `u<SLOT_FAULTS>` takes the page numbers of accesses that
///   found no copy ([`MEMORY_FAULTS`] dwords, dword 0 a sink), which the
///   host reads afterwards to make those copies for the frames to come.
pub const SLOT_MEMORY: u8 = 254;
/// See [`SLOT_MEMORY`].
pub const SLOT_FAULTS: u8 = 253;
/// Entries of the [`SLOT_MEMORY`] directory: title addresses below 128 GiB.
pub const MEMORY_PAGES: u32 = 1 << 21;
/// Dwords of the [`SLOT_FAULTS`] buffer.
pub const MEMORY_FAULTS: u32 = 4096;
/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the memory copies' views ([`SLOT_MEMORY`]).
pub const USER_MEMORY_BASE: u32 = 0x100;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address of the buffer view at dword `dword` of the
/// descriptor table of root parameter `slot`; [`USER_VIEW_ADDRESS`] + 1:
/// its bits from 32 up. (Console code reads the address out of a buffer
/// descriptor and uses it as a pointer.)
pub const USER_VIEW_ADDRESS: u32 = 0x101;
/// `RootType::Other` code of a user-data dword the host computes: the
/// bytes (0 to 15) by which the raw view the host binds for the root view
/// of root parameter `slot` begins before the title's address. A raw view
/// begins on 16 bytes of its host buffer; the console's root views begin
/// anywhere (the structure builder's counters sit at addresses ending in
/// 4 and c). The shader adds the dword to every byte offset through that
/// view. Asked for every root UAV, and for the root SRVs of programs with
/// a spilled user-data table.
pub const USER_VIEW_BIAS: u32 = 0x103;
/// `RootType::Other` code of a user-data dword the host sets: the number of
/// the first thread group in x. The console dispatches any number of groups
/// in one dimension; the host at most 65,535, so a larger dispatch runs in
/// parts, each with the groups before it here. Asked for by compute programs
/// that are told the x number alone (the one-dimensional ones).
pub const USER_GROUP_BASE: u32 = 0x104;
/// `RootType::Other` code of a user-data dword the host sets: the pixels of
/// a 2 x 2 quad the draw enables (the title's quad sample mask), bit
/// `(x & 1) | (y & 1) << 1` for the pixel at window position (x, y). Asked
/// for by the quad mask variant of a pixel program
/// (`super::translate_quad_masked`) and by the pixel stage a pipeline
/// without one gets in its variant (`super::quad_mask_ps`).
/// (`sites::USER_RTAS` takes 0x105 to 0x108.)
pub const USER_QUAD_MASK: u32 = 0x109;

/// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
pub(crate) mod flags {
    pub const RAW_BUFFERS: u64 = 1 << 4;
    pub const MIN_PRECISION: u64 = 1 << 5;
    pub const DOUBLES: u64 = 1 << 2;
    /// ForceEarlyDepthStencil (no `SFI0` bit).
    pub const EARLY_DEPTH: u64 = 1 << 3;
    pub const STENCIL_REF: u64 = 1 << 11;
    pub const TYPED_UAV_LOADS: u64 = 1 << 13;
    pub const WAVE_OPS: u64 = 1 << 19;
    pub const BARYCENTRICS: u64 = 1 << 22;
    pub const NATIVE_16BIT: u64 = 1 << 23;
    pub const INT64: u64 = 1 << 20;
    pub const ATOMIC_TYPED64: u64 = 1 << 27;
    pub const ATOMIC_HEAP64: u64 = 1 << 32;
    /// Inline ray queries (`crate::emit::sites`).
    pub const RAYTRACING_TIER_1_1: u64 = 1 << 25;
    /// Rasterizer-ordered views (`Shader::ordered_views`).
    pub const ROVS: u64 = 1 << 18;
    pub const RESOURCE_HEAP: u64 = 1 << 30;
    pub const SAMPLER_HEAP: u64 = 1 << 31;
}

pub(crate) struct Types {
    pub void: Ty,
    pub i1: Ty,
    pub i32: Ty,
    pub f32: Ty,
    pub handle: Ty,
    pub props: Ty,
    pub bind: Ty,
    pub cbuf_ret: Ty,
    pub res_ret: Ty,
}

/// What a mesh shader declares beyond its thread-group size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mesh {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

/// What a geometry shader declares: triangles in, triangle strips out on
/// stream 0, one instance.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry {
    pub max_vertices: u32,
}

/// The null slot every host view heap keeps at its end (0: no limit). Shaders translated while
/// it is set read that slot for any view index at or past it. A read past a heap's end is
/// undefined: a host that caps its heap (NVIDIA at 1 000 000 views; a retail game's heap is
/// larger) hung its GPU (GPU-based validation: "descriptor heap index out of bounds"), and AMD
/// RDNA3 took a page fault and removed the device.
static VIEW_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// See [`VIEW_LIMIT`]: `null_slot` is the last slot of the host's view heap, kept null.
pub fn set_view_heap_limit(null_slot: u32) {
    VIEW_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`VIEW_LIMIT`]: the null slot shaders translated now clamp view indices to (0: none).
pub fn view_heap_limit() -> u32 {
    VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// The end of the title's slots in the host's view heap, itself a null
/// slot (0: none). The host's own regions lie past it,
/// so an index a program computes into the heap (root type `ResourceHeap`)
/// is clamped to it; indices read from a table's list are not.
static TITLE_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// See [`TITLE_LIMIT`].
pub fn set_view_title_limit(null_slot: u32) {
    TITLE_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`TITLE_LIMIT`].
pub fn view_title_limit() -> u32 {
    TITLE_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) struct Shader {
    pub m: Module,
    pub t: Types,
    pub pixel: bool,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// A mesh shader's per-primitive outputs.
    pub prims: Vec<SigElement>,
    /// A mesh shader (`threads` is its thread-group size).
    pub mesh: Option<Mesh>,
    /// A geometry shader (the rectangle stage, `rect.rs`); `pixel` is false.
    pub geometry: Option<Geometry>,
    /// Dwords of user data the shader reads (0: no user-data buffer).
    pub user_data: u32,
    /// Immediate samplers, bound as `s0..` in [`SAMPLER_SPACE`].
    pub samplers: u32,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    /// Cached immediate sampler handles emitted once in the entry block: `(slot, is_cmp, handle)`.
    sampler_handles: Vec<(u32, bool, V)>,
    /// Root CBVs read, by root parameter index, with their handles.
    pub root_cbvs: Vec<(u8, V)>,
    /// Root SRVs (raw buffers) read, likewise.
    pub root_srvs: Vec<(u8, V)>,
    /// Root UAVs (raw buffers) read or written, likewise.
    pub root_uavs: Vec<(u8, V)>,
    pub flags: u64,
    /// Every UAV heap handle is rasterizer ordered (`by_hash::ORDERED_VIEWS`).
    pub ordered_views: bool,
    /// A compute shader with this thread-group size.
    pub threads: Option<[u32; 3]>,
    /// The wave size a compute shader requires (`WaveSize`).
    pub wave_size: Option<u32>,
    /// Thread-group shared memory, in dwords.
    pub lds_dwords: u32,
    lds: Option<V>,
    main: V,
    pub entry: usize,
    /// `i32` byte offsets the host keeps below [`CONSTANTS_REACH`], so
    /// [`Shader::op`] can share one `UMin` across accesses at small constant
    /// offsets from them (homie #1396).
    pub bounded: HashSet<V>,
    /// `i32` view shifts the host keeps below [`CONSTANTS_REACH`] (`SLOT_SHIFTS`
    /// values `0..=12`, or `BYTES_IN_HEAP` offsets), so constant offsets below
    /// `2^16` cannot wrap `u32` (homie #1396).
    pub shifts: HashSet<V>,
}

#[cfg(test)]
thread_local! {
    /// `(sampler, nonuniform)` pairs recorded by [`Shader::heap_handle`] on this thread.
    pub(super) static HEAP_HANDLES: std::cell::RefCell<Vec<(bool, bool)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

impl Shader {
    /// Whether a compute shader's thread group is declared as one row (see
    /// [`Shader::host_threads`]).
    pub fn flat_group(&self) -> bool {
        match (self.threads, self.wave_size, self.mesh) {
            (Some(t), Some(wave), None) => {
                wave != 0 && t[0] % wave != 0 && t.iter().product::<u32>() % wave == 0
            }
            _ => false,
        }
    }

    /// The thread group the DXIL declares: the console's, except that a
    /// compute shader requiring a wave size its group's width is not a
    /// multiple of (8x4 threads in waves of 32) declares the same threads
    /// in one row, and takes each thread's place in the console's group
    /// from its flat index.
    ///
    /// Such a shader takes a host wave to hold a wave-aligned run of the
    /// group's flat thread indices (`Lower::thread_id`). D3D12 drivers form
    /// waves that way. Vulkan promises full subgroups only to a compute
    /// shader whose group width is a multiple of the subgroup size, and
    /// vkd3d-proton asks for them only then (`state.c`: `cs_workgroup_size[0]
    /// % subgroup_size_alignment`); otherwise the lanes of a wave are the
    /// driver's choice, two threads can take the same place in the group,
    /// and the title's ray-tracing programs, which keep a stack per thread
    /// in shared memory, never finish (seen
    /// under Proton on an NVIDIA GPU: the submission stood on
    /// the card until the title's watchdog ended the run).
    pub fn host_threads(&self) -> Option<[u32; 3]> {
        let t = self.threads?;
        Some(if self.flat_group() { [t.iter().product(), 1, 1] } else { t })
    }

    pub fn new(pixel: bool) -> Self {
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8 = m.int(8);
        let i32 = m.int(32);
        let f32 = m.float();
        let i8p = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32, i32, i32, i8]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let main = m.function("main", main_ty, None, true);
        let entry = m.new_block();
        Shader {
            m,
            t: Types {
                void,
                i1,
                i32,
                f32,
                handle,
                props,
                bind,
                cbuf_ret,
                res_ret,
            },
            pixel,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh: None,
            geometry: None,
            user_data: 0,
            samplers: 0,
            cmp_samplers: 0,
            sampler_handles: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            flags: 0,
            ordered_views: false,
            threads: None,
            wave_size: None,
            lds_dwords: 0,
            lds: None,
            main,
            entry,
            bounded: HashSet::new(),
            shifts: HashSet::new(),
        }
    }

    /// A compute shader written for waves of 64 lanes, rewritten for host waves of 32 whose
    /// threads each carry console lanes `n` and `n + 32` ([`super::bitcode`]'s lane pairs): it
    /// then requires waves of 32 and declares half the console's threads, in one row (a
    /// width that is a multiple of the wave size, so the host fills its waves). A group of
    /// several console waves gets one dword of group memory, from which its host waves take
    /// their console wave's number behind a group barrier of `mode` in the entry block.
    pub fn pair_lanes(&mut self, mode: u32) -> Result<(), &'static str> {
        let threads = self.threads.map(|t| t.iter().product::<u32>());
        let group = match (threads, self.wave_size, self.mesh) {
            (Some(g), Some(64), None) if g % 64 == 0 && self.lds_dwords == 0 && self.lds.is_none() => g,
            _ => return Err("lane pairs: not a compute program of whole 64-lane waves without group memory"),
        };
        let counter = if group > 64 {
            self.lds_dwords = 1;
            Some((self.lds(), 0, mode))
        } else {
            None
        };
        self.m.pair_lanes(counter)?;
        self.threads = Some([group / 2, 1, 1]);
        self.wave_size = Some(32);
        self.flags |= flags::WAVE_OPS;
        Ok(())
    }

    /// The thread-group shared memory: `[lds_dwords x i32]` in address
    /// space 3.
    pub fn lds(&mut self) -> V {
        if let Some(g) = self.lds {
            return g;
        }
        let arr = self.m.array(self.lds_dwords, self.t.i32);
        let g = self.m.global("lds", arr, 3);
        self.lds = Some(g);
        g
    }

    /// Calls `dx.op.<name>` (class and overload) with `opcode` and `args`.
    pub fn op(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        #[cfg(test)]
        record(|| name.to_owned());
        // A buffer offset or element index stays below 2 GiB of bytes.
        // Offsets the title computes from data wrap to near 2^32 (a record
        // before the first, `(x - 1) * stride`); the console reads zeros
        // there and so does a host that bounds the access, but NVIDIA's
        // card under vkd3d-proton adds such an offset to the buffer's
        // address without bounding it: an MMU fault on memory that is no
        // buffer's, a submission that never ends, and the title's watchdog
        // (its breadcrumbs named a different program every run; the base
        // project's pull requests 526 and 542 measured the same on an RTX
        // 5090). Clamped, the access is still past every host buffer, which
        // is bounded as before.
        let mut bounded_stack = [V::Const(0); 16];
        let bounded_heap: Vec<V>;
        let args = match opcode {
            // cbufferLoadLegacy: row (4096 vectors max). rawBufferLoad, rawBufferStore:
            // bytes. bufferLoad, bufferStore: elements of at most 16 bytes.
            // atomicCompareExchange, atomicBinOp: the first coordinate.
            59 | 139 | 140 | 68 | 69 | 79 | 78 => {
                let at = if opcode == 78 { 2 } else { 1 };
                let most = match opcode {
                    59 => 0x0FFF,
                    68 | 69 => 0x07ff_ffff,
                    _ => 0x7fff_ffc0,
                };
                let i32t = self.t.i32;
                if args.len() > at && self.m.type_of(args[at]) == i32t {
                    let v = if super::raw_load_opt() && matches!(opcode, 139 | 140) {
                        let is_raw = args.get(2).is_some_and(|&e| self.m.is_undef(e));
                        self.bound(block, args[at], most, is_raw)
                    } else if let Some((_, k)) = self.m.int_k(args[at]) {
                        self.m.i32(k.min(u64::from(most)) as u32)
                    } else {
                        let last = self.m.i32(most);
                        self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[args[at], last])
                    };
                    if args.len() <= bounded_stack.len() {
                        bounded_stack[..args.len()].copy_from_slice(args);
                        bounded_stack[at] = v;
                        &bounded_stack[..args.len()]
                    } else {
                        let mut all = args.to_vec();
                        all[at] = v;
                        bounded_heap = all;
                        &bounded_heap[..]
                    }
                } else {
                    args
                }
            }
            _ => args,
        };
        let f = if let Some(f) = self.m.existing_dx_op(name, ret, self.t.i32, args) {
            f
        } else {
            let mut params = Vec::with_capacity(1 + args.len());
            params.push(self.t.i32);
            params.extend(args.iter().map(|&a| self.m.type_of(a)));
            let fty = self.m.func_ty(ret, params);
            self.m.ptr(fty);
            self.m
                .function(&format!("dx.op.{name}"), fty, Some(attr), false)
        };
        let mut all = Vec::with_capacity(1 + args.len());
        all.push(self.m.i32(opcode));
        all.extend_from_slice(args);
        self.m.call(block, f, all)
    }

    /// `x` clamped to `most` (`2^31 - 64` for raw buffer byte offsets).
    ///
    /// For raw buffer offsets (`is_raw`, where `args[2]` is `undef`), when `x`
    /// is `base + k` with a small constant `k` and `base` is proven not to wrap
    /// `u32` on `+ k`, clamps `base` instead of `base + k` so consecutive loads
    /// at `base + 0`, `base + 16`, `base + 32`, ... share one `UMin` after
    /// `REUSE` (homie #1396, hardened against negative-base wrap corruption and
    /// structured-buffer element indices).
    /// Matches `Add(base, shift)` (or `Add(shift, base)`) where `shift` is a host
    /// view shift (`self.shifts`) and `base` is statically proven `<= reach - 12`,
    /// guaranteeing `base + shift <= reach` on every non-heap raw view (`shift <= 12`)
    /// and zero `u32` wrap with `UMin(shift, reach)`.
    fn bounded_shifted_base(&self, v: V, reach: u32) -> Option<(V, V)> {
        let (a, b) = self.m.add_operands(v)?;
        // Leave `shift + const` (`int_sum.is_some()`) to the `UMin(shift, reach) + k`
        // constant-offset sharing path below rather than emitting a redundant outer `UMin`.
        let limit = reach.checked_sub(12)?;
        if self.shifts.contains(&b)
            && self.m.int_sum(a).is_none()
            && self.m.u32_max_bound(a, 8).is_some_and(|hi| hi <= limit)
        {
            Some((a, b))
        } else if self.shifts.contains(&a)
            && self.m.int_sum(b).is_none()
            && self.m.u32_max_bound(b, 8).is_some_and(|hi| hi <= limit)
        {
            Some((b, a))
        } else {
            None
        }
    }

    fn bound(&mut self, block: usize, x: V, most: u32, is_raw: bool) -> V {
        if let Some(k) = self.m.int_sum(x) {
            return self.m.i32(k.min(most));
        }
        if self.m.u32_max_bound(x, 8).is_some_and(|hi| hi <= most) {
            return x;
        }
        let i32t = self.t.i32;
        let reach = CONSTANTS_REACH as u32;
        if is_raw {
            // Row 0 / offset 0 on a `bounded` or `shifts` base clamps to `CONSTANTS_REACH`
            // so it shares the exact same `UMin(base, CONSTANTS_REACH)` node as `base + k`.
            if reach <= most && (self.bounded.contains(&x) || self.shifts.contains(&x)) {
                let last = self.m.i32(reach);
                return self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[x, last]);
            }
            if super::v94_load_opt() && reach <= most && most.checked_add(reach).is_some() {
                // 1. Arbitrary `UMin(shifted(off, shift), most)` -> `UMin(UMin(off, most) + UMin(shift, reach), most)`.
                //    Bit-exact for all `off: u32` and `shift <= reach` (`most + reach = 0xfffe_ffc0 < 2^32`,
                //    zero wrap), eliminating `icmp ult + select` per load and sharing one `UMin(shift, reach)`.
                if let Some((off, shift)) = self.m.shifted_select_parts(x)
                    && self.shifts.contains(&shift)
                {
                    let s_last = self.m.i32(reach);
                    let s_cap = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[shift, s_last]);
                    let m_last = self.m.i32(most);
                    let off_cap = if self.m.u32_max_bound(off, 8).is_some_and(|hi| hi <= most) {
                        off
                    } else {
                        self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[off, m_last])
                    };
                    let sum = self.m.bin(block, Bin::Add, off_cap, s_cap);
                    return self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[sum, m_last]);
                }
                // 2. Bounded dynamic `base + shift` (offset 0): share the exact same
                //    `UMin(base + UMin(shift, reach), reach)` node as `(base + shift) + k`.
                if let Some((base, shift)) = self.bounded_shifted_base(x, reach) {
                    let s_last = self.m.i32(reach);
                    let s_cap = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[shift, s_last]);
                    let bs = self.m.bin(block, Bin::Add, base, s_cap);
                    return self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[bs, s_last]);
                }
            }
            if let Some((a, b)) = self.m.add_operands(x) {
                let split = self
                    .m
                    .int_sum(b)
                    .map(|k| (a, k))
                    .or_else(|| self.m.int_sum(a).map(|k| (b, k)));
                if let Some((base, k)) = split {
                    if reach <= most
                        && k <= most - reach
                        && (self.bounded.contains(&base) || self.shifts.contains(&base))
                    {
                        // Host caps heap-view offsets at `CONSTANTS_REACH` (`0x7fff_0000`) and
                        // view shifts at `{0, 4, 8, 12}`, so `base + k` never wraps `u32` and
                        // `UMin(base, reach) + k <= most` stays strictly below 2 GiB - 64.
                        let last = self.m.i32(reach);
                        let cap =
                            self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[base, last]);
                        if k == 0 {
                            return cap;
                        }
                        let off = self.m.i32(k);
                        return self.m.bin(block, Bin::Add, cap, off);
                    }
                    // 3. Bounded dynamic `(base + shift) + k` (`k <= most - reach`, `base <= reach - 12`):
                    //    shares ONE `UMin(base + UMin(shift, reach), reach)` across all struct fields
                    //    and exposes `cap + k` (`u32_max_bound(cap) = reach`) for raw SRV load coalescing.
                    if super::v94_load_opt()
                        && reach <= most
                        && k <= most - reach
                        && let Some((orig_base, shift)) = self.bounded_shifted_base(base, reach)
                    {
                        let s_last = self.m.i32(reach);
                        let s_cap =
                            self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[shift, s_last]);
                        let bs = self.m.bin(block, Bin::Add, orig_base, s_cap);
                        let cap = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[bs, s_last]);
                        if k == 0 {
                            return cap;
                        }
                        let off = self.m.i32(k);
                        return self.m.bin(block, Bin::Add, cap, off);
                    }
                    // For arbitrary `base + k` (`k <= 63`), only hoist `UMin` out of `+ k`
                    // when `base` is statically proven unable to wrap `u32` on `+ 63`.
                    // Without this guard, a negative base like `base = (p - 16)` wrapping to
                    // `0` at `base + 16` would be clamped to `most - 64 + 16` (silent OOB zero).
                    if k <= 63
                        && most >= 64
                        && self
                            .m
                            .u32_max_bound(base, 8)
                            .is_some_and(|hi| hi <= u32::MAX - 64)
                    {
                        let last = self.m.i32(most - 64);
                        let cap =
                            self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[base, last]);
                        if k == 0 {
                            return cap;
                        }
                        let off = self.m.i32(k);
                        return self.m.bin(block, Bin::Add, cap, off);
                    }
                }
            }
        }
        let last = self.m.i32(most);
        self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[x, last])
    }

    /// The handle of the user-data constant buffer, made in the entry block.
    pub fn user_data_handle(&mut self) -> V {
        let bind = [
            self.m.i32(0),
            self.m.i32(0),
            self.m.i32(USER_DATA_SPACE),
            self.m.i8(2), // CBV
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let block = self.entry;
        let (i, f) = (self.m.i32(0), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        // The size is known in `finish`, which fixes this placeholder.
        self.annotate(block, h, 13, u32::MAX)
    }

    /// The handle of the root CBV of root parameter `slot`, made in the
    /// entry block.
    pub fn root_cbv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_cbvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(2)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 13, 65536);
        self.root_cbvs.push((slot, h));
        h
    }

    /// The handle of the root SRV (a raw buffer) of root parameter `slot`.
    pub fn root_srv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_srvs.push((slot, h));
        h
    }

    /// The handle of the host ray-tracing structure `t<slot>` in [`ROOT_CBV_SPACE`]
    /// (`crate::emit::sites::SLOT_RTAS`), made in the entry block.
    pub fn rtas_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        // (shape 16: a ray-tracing structure)
        let h = self.annotate(block, h, 16, 0);
        self.flags |= flags::RAW_BUFFERS | flags::RAYTRACING_TIER_1_1;
        self.root_srvs.push((slot, h));
        h
    }

    /// The handle of the root UAV (a raw buffer) of root parameter `slot`:
    /// `u<slot>` in [`ROOT_CBV_SPACE`].
    pub fn root_uav_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_uavs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_uavs.push((slot, h));
        h
    }

    /// The handle of immediate sampler `n` (a comparison sampler when its
    /// bit in `cmp_samplers` is set), emitted once in the entry block and
    /// reused across blocks.
    pub fn sampler_handle(&mut self, _block: usize, n: u32) -> V {
        let is_cmp = n < u64::BITS && self.cmp_samplers >> n & 1 != 0;
        if let Some(&(_, _, h)) = self
            .sampler_handles
            .iter()
            .find(|&&(slot, c, _)| slot == n && c == is_cmp)
        {
            return h;
        }
        let bind = [
            self.m.i32(n),
            self.m.i32(n),
            self.m.i32(SAMPLER_SPACE),
            self.m.i8(3), // sampler
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let (i, f) = (self.m.i32(n), self.m.bool(false));
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        let cmp = if is_cmp { 0x8000 } else { 0 };
        let h = self.annotate(block, h, 14 | cmp, 0);
        self.sampler_handles.push((n, is_cmp, h));
        h
    }

    pub fn annotate(&mut self, block: usize, h: V, props0: u32, props1: u32) -> V {
        #[cfg(test)]
        record(|| format!("handle {props0:#x} {props1:#x}"));
        let p = [self.m.i32(props0), self.m.i32(props1)];
        let p = self.m.aggregate(self.t.props, &p);
        self.op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            self.t.handle,
            216,
            &[h, p],
        )
    }

    /// A descriptor heap handle, annotated with `props`; `nonuniform` when
    /// the index may differ between lanes (`NonUniformResourceIndex`).
    pub fn heap_handle(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        // a view index past the host heap (`set_view_heap_limit`) reads its null slot instead
        let limit = VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed);
        // (as `dx.op.binary` UMin: a compare and select emitted here made the bitcode invalid)
        let index = if !sampler && limit != 0 {
            let null = self.m.i32(limit);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, null]);
            v
        } else if sampler {
            // A sampler heap has at most 2,048 samplers on any host: an
            // index past that (a number read from memory the host has not
            // got yet) stays inside the largest heap there is.
            // shortcut: not the bound heap's own count, which a title
            // heap smaller than 2,048 would need.
            let last = self.m.i32(2047);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
            v
        } else {
            index
        };
        self.flags |= if sampler {
            flags::SAMPLER_HEAP
        } else {
            flags::RESOURCE_HEAP
        };
        #[cfg(test)]
        HEAP_HANDLES.with(|h| h.borrow_mut().push((sampler, nonuniform)));
        let (s, n) = (self.m.bool(sampler), self.m.bool(nonuniform));
        let h = self.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[index, s, n],
        );
        // a UAV (bit 12) of a program of ordered views: rasterizer ordered (bit 13)
        let props0 = if self.ordered_views && props.0 & 0x1000 != 0 {
            self.flags |= flags::ROVS;
            props.0 | 0x2000
        } else {
            props.0
        };
        self.annotate(block, h, props0, props.1)
    }

    /// Stores, in `block`, the loop report's entry of the loop at console
    /// offset `offset` of program `hash` ([`loop_report_entry`]) through the
    /// view at [`loop_report_slot`]. Every lane that gets here stores the
    /// same dwords.
    pub fn report_loop(&mut self, block: usize, hash: u64, offset: u32) {
        let (entry, d) = loop_report_entry(hash, offset);
        let slot = self.m.i32(loop_report_slot());
        let (s, n) = (self.m.bool(false), self.m.bool(false));
        let h = self.op(block, "createHandleFromHeap", Attr::ReadNone, self.t.handle, 218, &[slot, s, n]);
        // (a raw buffer, writable)
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RESOURCE_HEAP | flags::RAW_BUFFERS;
        let at = self.m.i32(entry * 16);
        let undef = self.m.undef(self.t.i32);
        let [d0, d1, d2, d3] = d.map(|x| self.m.i32(x));
        let (all, align) = (self.m.i8(15), self.m.i32(4));
        let void = self.t.void;
        self.op(block, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[h, at, undef, d0, d1, d2, d3, all, align]);
    }

    /// Kills the pixel in `block` when its bit of `mask` (a [`USER_QUAD_MASK`]
    /// dword) is clear: bit `(x & 1) | (y & 1) << 1` of its window position,
    /// read from input element `position` (`SV_Position`, the pixel's
    /// centre). A killed pixel goes on as a helper of its quad: it writes no
    /// target, no depth or stencil and stores nothing.
    pub fn kill_by_quad_mask(&mut self, block: usize, position: usize, mask: V) {
        use super::bitcode::{Bin, Cast, pred};
        self.inputs[position].usage |= 0b11;
        let one = self.m.i32(1);
        let parity = |s: &mut Self, col: u8| {
            let args = [s.m.i32(position as u32), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
            let f = s.op(block, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
            let i = s.m.cast(block, Cast::FpToUi, f, s.t.i32);
            s.m.bin(block, Bin::And, i, one)
        };
        let x = parity(self, 0);
        let y = parity(self, 1);
        let y = self.m.bin(block, Bin::Shl, y, one);
        let bit = self.m.bin(block, Bin::Or, x, y);
        let shifted = self.m.bin(block, Bin::LShr, mask, bit);
        let keep = self.m.bin(block, Bin::And, shifted, one);
        let zero = self.m.i32(0);
        let kill = self.m.cmp(block, pred::EQ, keep, zero);
        self.op(block, "discard", Attr::NoUnwind, self.t.void, 82, &[kill]);
    }

    /// Maximum mesh output storage (bytes) eligible for default adaptive `LARP_MESH_LS32=1`
    /// (`MeshLs32::Auto`): compact depth/shadow/lightweight geometry meshes (`<= 8 KiB`) fold
    /// cleanly to 1 warp (`[32, 1, 1]`) for higher SM occupancy, whereas heavy high-attribute
    /// G-Buffer / foliage meshes (`10..28 KiB`, e.g. `adc5c689`, `89a62261`) remain at
    /// `[128, 1, 1]` so output-buffer-capped SMs keep 4 active warps per workgroup.
    const MESH_LS32_AUTO_MAX_OUTPUT_BYTES: u64 = 8192;

    /// Attempts to fold a proven-safe 1D mesh shader (`threads = 32 * passes`, `passes in 2..=4`)
    /// to single-warp `[32, 1, 1]` execution on 32-lane hosts (`LARP_MESH_LS32`).
    pub(crate) fn try_fold_mesh_wave32(&mut self) -> bool {
        if !super::host_uses_wave32() {
            return false;
        }
        let mode = super::mesh_ls32();
        if mode == super::MeshLs32::Off {
            return false;
        }
        let Some(mesh) = self.mesh else {
            return false;
        };
        if mesh.topology != 2 || self.lds_dwords != 0 || self.lds.is_some() {
            return false;
        }
        if self.wave_size.is_some_and(|w| w != 32) {
            return false;
        }
        let Some([threads, 1, 1]) = self.threads else {
            return false;
        };
        if threads <= 32 || threads % 32 != 0 || threads > 128 {
            return false;
        }
        if mode == super::MeshLs32::Auto {
            let out_bytes = container::mesh_output_bytes(
                &self.outputs,
                &self.prims,
                mesh.max_vertices,
                mesh.max_primitives,
            );
            if out_bytes > Self::MESH_LS32_AUTO_MAX_OUTPUT_BYTES {
                return false;
            }
        }
        let passes = threads / 32;
        if self.m.fold_mesh_wave32(passes, self.t.i32) {
            self.threads = Some([32, 1, 1]);
            true
        } else {
            false
        }
    }

    /// The finished container.
    pub fn finish(mut self) -> Vec<u8> {
        let ud_size = (self.user_data * 4).next_multiple_of(16);
        self.fix_user_data_size(ud_size);
        // The clean-up, before anything is declared about the code: a
        // feature whose last use it removed must not be declared (the
        // validator compares the flags with what the code uses).
        let mut passes = super::shader_opt() & super::bitcode::opt::MODULE;
        if passes != 0 {
            if super::w32_barrier_opt() {
                passes |= super::bitcode::opt::BARRIERS;
            }
            if super::float_web_opt() {
                passes |= super::bitcode::opt::FLOAT_WEB;
            }
            if super::sink_opt() {
                passes |= super::bitcode::opt::SINK;
            }
            if super::cfg_guard_opt() {
                passes |= super::bitcode::opt::CFG_GUARD;
            }
            if super::licm_opt() {
                passes |= super::bitcode::opt::LICM;
            }
            if super::cross_block_reuse() {
                passes |= super::bitcode::opt::CROSS_REUSE;
            }
            self.m.optimise(passes);
            let used = self.m.usage();
            for (flag, used) in [
                (flags::WAVE_OPS, used.wave_ops),
                (flags::INT64, used.int64),
                (flags::MIN_PRECISION | flags::NATIVE_16BIT, used.native_16bit),
                (flags::TYPED_UAV_LOADS, used.typed_uav_loads),
                (flags::RESOURCE_HEAP, used.heap_views),
                (flags::SAMPLER_HEAP, used.heap_samplers),
                (flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64, used.atomic64),
            ] {
                if !used {
                    self.flags &= !flag;
                }
            }
            if used.native_16bit {
                self.flags |= flags::MIN_PRECISION | flags::NATIVE_16BIT;
            }
        } else if self.m.usage().native_16bit {
            self.flags |= flags::MIN_PRECISION | flags::NATIVE_16BIT;
        } else {
            self.flags &= !(flags::MIN_PRECISION | flags::NATIVE_16BIT);
        }
        // Path-sensitive read sinking (`LARP_SHADER_SINK`, PR #783 `8d28db6`),
        // before adaptive Mesh LocalSize=32 loop wrapping so sunk loads land
        // cleanly inside their consuming branch blocks.
        let sink = super::shader_sink();
        let pixel = self.pixel && self.threads.is_none() && self.geometry.is_none();
        if sink == 2 || (sink != 0 && self.mesh.is_some()) || (sink == 3 && pixel) {
            self.m.sink();
        }
        // Adaptive Blackwell Mesh LocalSize=32 folding (must run after optimise() and before
        // metadata/PSV0 emission so declared threads match the folded module).
        self.try_fold_mesh_wave32();
        let mut resources = None;
        let mut bindings = Vec::new();
        let i32c = |s: &mut Self, v: u32| {
            let c = s.m.i32(v);
            s.m.md_value(c)
        };
        if self.user_data > 0
            || self.samplers > 0
            || !self.root_cbvs.is_empty()
            || !self.root_srvs.is_empty()
            || !self.root_uavs.is_empty()
        {
            let empty = self.m.md_str("");
            let mut cbvs = None;
            let mut cbv_list = Vec::new();
            if self.user_data > 0 {
                let arr = self.m.array(self.user_data.next_multiple_of(4), self.t.i32);
                let ty = self.m.named_struct("UserData", vec![arr]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, 0)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, USER_DATA_SPACE)),
                    Some(i32c(&mut self, 0)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, ud_size)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: USER_DATA_SPACE,
                    register: 0,
                    dxil_kind: 13,
                });
            }
            let blob = self.m.array(16384, self.t.i32);
            let ty = self.m.named_struct("RootCbv", vec![blob]);
            let p = self.m.ptr(ty);
            let u = self.m.undef(p);
            for (slot, _) in self.root_cbvs.clone() {
                let ops = vec![
                    Some(i32c(&mut self, cbv_list.len() as u32)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, ROOT_CBV_SPACE)),
                    Some(i32c(&mut self, u32::from(slot))),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, 65536)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: ROOT_CBV_SPACE,
                    register: u32::from(slot),
                    dxil_kind: 13,
                });
            }
            if !cbv_list.is_empty() {
                cbvs = Some(self.m.md_node(cbv_list));
            }
            let mut srvs = None;
            if !self.root_srvs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.ByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_srvs.clone().into_iter().enumerate() {
                    // A host ray-tracing structure (`crate::emit::sites`): shape 16, its element
                    // type (tag 0) i32 (4), as the HLSL compiler declares one.
                    let rtas = super::sites::is_rtas_slot(slot);
                    let (u, shape, extra) = if rtas {
                        let ty = self.m.named_struct("struct.RaytracingAccelerationStructure", vec![self.t.i32]);
                        let p = self.m.ptr(ty);
                        let extra = vec![Some(i32c(&mut self, 0)), Some(i32c(&mut self, 4))];
                        (self.m.undef(p), 16, Some(self.m.md_node(extra)))
                    } else {
                        (u, 11, None)
                    };
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, shape)),
                        Some(i32c(&mut self, 0)),
                        extra,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: shape,
                    });
                }
                srvs = Some(self.m.md_node(list));
            }
            let mut uavs = None;
            if !self.root_uavs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.RWByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let no = self.m.bool(false);
                let no = self.m.md_value(no);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_uavs.clone().into_iter().enumerate() {
                    // Id, variable, name, space, lower bound, range size,
                    // shape (11: raw buffer), globally coherent, counter,
                    // rasterizer ordered, no extra properties.
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(no),
                        Some(no),
                        Some(no),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 7,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                uavs = Some(self.m.md_node(list));
            }
            let mut samplers = None;
            if self.samplers > 0 {
                let ty = self.m.named_struct("struct.SamplerState", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for n in 0..self.samplers {
                    let kind = (self.cmp_samplers >> n & 1) as u32;
                    let ops = vec![
                        Some(i32c(&mut self, n)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, SAMPLER_SPACE)),
                        Some(i32c(&mut self, n)),
                        Some(i32c(&mut self, 1)),
                        // Sampler kind: 1 comparison.
                        Some(i32c(&mut self, kind)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 1,
                        space: SAMPLER_SPACE,
                        register: n,
                        dxil_kind: 14,
                    });
                }
                samplers = Some(self.m.md_node(list));
            }
            resources = Some(self.m.md_node(vec![srvs, uavs, cbvs, samplers]));
            // PSV0 lists them as the module does: CBVs, samplers, SRVs, UAVs.
            bindings.sort_by_key(|b| match b.kind {
                2 => 0,
                1 => 1,
                7 => 3,
                _ => 2,
            });
        }
        if let Some(r) = resources {
            self.m.named_md("dx.resources", vec![r]);
        }

        let graphics = self.threads.is_none() || self.mesh.is_some();
        if graphics {
            // shortcut: every output is declared to depend on every input; the
            // exact sets need a dependence pass. Drivers read this state.
            let scalars = |els: &[SigElement]| {
                els.iter()
                    .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                    .max()
                    .unwrap_or(0)
            };
            let (ni, no) = (scalars(&self.inputs), scalars(&self.outputs));
            let mut view = vec![ni, no];
            // Mesh shaders have no inputs: then the primitive outputs' count.
            if self.mesh.is_some() {
                view.push(scalars(&self.prims));
            }
            for _ in 0..ni {
                for k in 0..no.div_ceil(32) {
                    let bits = (no - 32 * k).min(32);
                    view.push(if bits == 32 {
                        u32::MAX
                    } else {
                        (1 << bits) - 1
                    });
                }
            }
            // A geometry shader lists four streams: the other three have
            // no outputs.
            if self.geometry.is_some() {
                view.extend([0, 0, 0]);
            }
            let arr = self.m.array(view.len() as u32, self.t.i32);
            let elems: Vec<V> = view.iter().map(|&v| self.m.i32(v)).collect();
            let arr = self.m.aggregate(arr, &elems);
            let arr = self.m.md_value(arr);
            let view_node = self.m.md_node(vec![Some(arr)]);
            self.m.named_md("dx.viewIdState", vec![view_node]);
        }

        let sigs = if graphics {
            let ins = self.signature_md(self.inputs.clone());
            let outs = self.signature_md(self.outputs.clone());
            let prims = self.signature_md(self.prims.clone());
            Some(self.m.md_node(vec![ins, outs, prims]))
        } else {
            None
        };
        // A pixel shader with an SV_StencilRef output (as DXC collects it).
        if self.pixel && self.outputs.iter().any(|o| o.kind == 20) {
            self.flags |= flags::STENCIL_REF;
        }
        // Entry properties: shader flags (tag 0), geometry state (1),
        // thread-group size (4), wave size (11).
        let mut props = Vec::new();
        if self.flags != 0 {
            props.push(i32c(&mut self, 0));
            let i64t = self.m.int(64);
            let f = self.m.int_const(i64t, self.flags as i64);
            props.push(self.m.md_value(f));
        }
        if let Some(g) = self.geometry {
            // Input primitive (3: triangles), maximum vertices, stream
            // mask, output topology (5: triangle strips), instances.
            props.push(i32c(&mut self, 1));
            let state = [3, g.max_vertices, 1, 5, 1].map(|n| Some(i32c(&mut self, n)));
            props.push(self.m.md_node(state.to_vec()));
        }
        if let Some(threads) = self.host_threads() {
            let t = threads.map(|n| Some(i32c(&mut self, n)));
            let t = self.m.md_node(t.to_vec());
            match self.mesh {
                // Mesh state (tag 9): threads, maximum vertices and
                // primitives, topology, payload bytes.
                Some(mesh) => {
                    props.push(i32c(&mut self, 9));
                    let state = [
                        mesh.max_vertices,
                        mesh.max_primitives,
                        mesh.topology.into(),
                        0,
                    ]
                    .map(|n| Some(i32c(&mut self, n)));
                    let mut node = vec![Some(t)];
                    node.extend(state);
                    props.push(self.m.md_node(node));
                }
                None => {
                    props.push(i32c(&mut self, 4));
                    props.push(t);
                }
            }
        }
        if let Some(n) = self.wave_size {
            props.push(i32c(&mut self, 11));
            let n = Some(i32c(&mut self, n));
            props.push(self.m.md_node(vec![n]));
        }
        let props =
            (!props.is_empty()).then(|| self.m.md_node(props.into_iter().map(Some).collect()));
        let main = self.m.md_value(self.main);
        let name = self.m.md_str("main");
        let entry = self
            .m
            .md_node(vec![Some(main), Some(name), sigs, resources, props]);

        let ident = self.m.md_str("larp");
        let ident = self.m.md_node(vec![Some(ident)]);
        self.m.named_md("llvm.ident", vec![ident]);
        let one = i32c(&mut self, 1);
        let six = i32c(&mut self, 6);
        let version = self.m.md_node(vec![Some(one), Some(six)]);
        self.m.named_md("dx.version", vec![version]);
        self.m.named_md("dx.valver", vec![version]);
        // Program kinds: 0 pixel, 1 vertex, 2 geometry, 5 compute, 13 mesh.
        let (name, kind) = match (self.threads, self.pixel) {
            _ if self.mesh.is_some() => ("ms", 13u32),
            _ if self.geometry.is_some() => ("gs", 2),
            (Some(_), _) => ("cs", 5u32),
            (None, true) => ("ps", 0),
            (None, false) => ("vs", 1),
        };
        let name = self.m.md_str(name);
        let sm = self.m.md_node(vec![Some(name), Some(six), Some(six)]);
        self.m.named_md("dx.shaderModel", vec![sm]);
        self.m.named_md("dx.entryPoints", vec![entry]);

        // (`LARP_JOIN_EDGES`: one exit block for a loop whose exits all lead
        // to one join, as DXC writes them; before the latches are made one)
        if super::join_edges() {
            self.m.skip_empty_edges();
        }
        // dxil-spirv's structurizer (vkd3d-proton v3.1-83 and later) takes
        // the module as the lowering made it, once every loop has one latch.
        self.m.single_latches();
        let emit_fast_fp = match super::fast_fp_math() {
            super::FastFpMath::Off => false,
            super::FastFpMath::All => true,
            super::FastFpMath::PsCs => matches!(kind, 0 | 5),
        };
        self.m.set_fast_fp_math(emit_fast_fp);
        let bitcode = self.m.write();
        let mut dxil = Vec::with_capacity(24 + bitcode.len());
        dxil.extend((kind << 16 | 0x66).to_le_bytes());
        dxil.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
        dxil.extend(b"DXIL");
        dxil.extend(0x106u32.to_le_bytes());
        dxil.extend(16u32.to_le_bytes());
        dxil.extend((bitcode.len() as u32).to_le_bytes());
        dxil.extend(&bitcode);

        let mut features = 0u64;
        if self.flags & flags::DOUBLES != 0 {
            features |= 0x1;
        }
        if self.flags & flags::STENCIL_REF != 0 {
            features |= 0x200;
        }
        if self.flags & flags::TYPED_UAV_LOADS != 0 {
            features |= 0x800;
        }
        if self.flags & flags::ROVS != 0 {
            features |= 0x1000;
        }
        if self.flags & flags::WAVE_OPS != 0 {
            features |= 0x4000;
        }
        if self.flags & flags::INT64 != 0 {
            features |= 0x8000;
        }
        if self.flags & flags::BARYCENTRICS != 0 {
            features |= 0x2_0000;
        }
        if self.flags & flags::NATIVE_16BIT != 0 {
            features |= 0x4_0000;
        }
        if self.flags & flags::RESOURCE_HEAP != 0 {
            features |= 0x200_0000;
        }
        if self.flags & flags::SAMPLER_HEAP != 0 {
            features |= 0x400_0000;
        }
        if self.flags & flags::ATOMIC_TYPED64 != 0 {
            features |= 0x40_0000;
        }
        if self.flags & flags::ATOMIC_HEAP64 != 0 {
            features |= 0x1000_0000;
        }
        if self.flags & flags::RAYTRACING_TIER_1_1 != 0 {
            features |= 0x10_0000;
        }
        let sfi0 = features.to_le_bytes();
        let isg1 = container::signature(&self.inputs, true);
        let osg1 = container::signature(&self.outputs, false);
        let flag = if self.pixel {
            self.outputs.iter().any(|o| (17..=19).contains(&o.kind))
        } else {
            self.outputs.iter().any(|o| o.kind == 3)
        };
        let psv0 = container::psv(&Psv {
            stage: kind as u8,
            flag: flag && self.threads.is_none(),
            inputs: &self.inputs,
            outputs: &self.outputs,
            prims: &self.prims,
            mesh: self.mesh.map(|m| (m, self.lds_dwords * 4)),
            geometry: self.geometry.map(|g| g.max_vertices),
            bindings: &bindings,
            threads: self.host_threads().unwrap_or_default(),
            wave_size: self.wave_size,
        });
        let hash = [0u8; 20];
        let psg1 = container::signature(&self.prims, false);
        let mut parts: Vec<(&[u8; 4], &[u8])> =
            vec![(b"SFI0", &sfi0), (b"ISG1", &isg1), (b"OSG1", &osg1)];
        if self.mesh.is_some() {
            parts.push((b"PSG1", &psg1));
        }
        parts.extend([(b"PSV0", &psv0[..]), (b"HASH", &hash), (b"DXIL", &dxil)]);
        container::build(&parts)
    }

    /// The user-data buffer's annotation carries its size, known only now.
    fn fix_user_data_size(&mut self, size: u32) {
        let old = [self.m.i32(13), self.m.i32(u32::MAX)];
        let old = self.m.aggregate(self.t.props, &old);
        let new = [self.m.i32(13), self.m.i32(size)];
        let new = self.m.aggregate(self.t.props, &new);
        self.m.replace_const(old, new);
    }

    fn signature_md(&mut self, elements: Vec<SigElement>) -> Option<Md> {
        if elements.is_empty() {
            return None;
        }
        let mut list = Vec::new();
        for (id, e) in elements.iter().enumerate() {
            let c32 = |s: &mut Self, v: u32| {
                let c = s.m.i32(v);
                Some(s.m.md_value(c))
            };
            let c8 = |s: &mut Self, v: u8| {
                let c = s.m.i8(v);
                Some(s.m.md_value(c))
            };
            let idx = c32(self, e.index);
            let indices = Some(self.m.md_node(vec![idx]));
            let usage = if e.usage != 0 {
                let (tag, mask) = (c32(self, 3), c32(self, u32::from(e.usage)));
                Some(self.m.md_node(vec![tag, mask]))
            } else {
                None
            };
            let ops = vec![
                c32(self, id as u32),
                Some(self.m.md_str(&e.name)),
                c8(self, e.comp),
                c8(self, e.kind),
                indices,
                c8(self, e.interp),
                c32(self, 1),
                c8(self, e.cols),
                c32(self, e.row.unwrap_or(u32::MAX)),
                c8(self, if e.row.is_some() { e.col } else { u8::MAX }),
                usage,
            ];
            list.push(Some(self.m.md_node(ops)));
        }
        Some(self.m.md_node(list))
    }
}

#[cfg(test)]
thread_local! {
    static RECORDED: std::cell::RefCell<Option<Vec<String>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn record(what: impl FnOnce() -> String) {
    RECORDED.with(|r| {
        if let Some(all) = r.borrow_mut().as_mut() {
            all.push(what());
        }
    });
}

#[cfg(test)]
pub(crate) fn recording<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
    RECORDED.with(|r| *r.borrow_mut() = Some(Vec::new()));
    let out = f();
    let all = RECORDED.with(|r| r.borrow_mut().take()).unwrap_or_default();
    (out, all)
}

#[cfg(test)]
mod tests {
    use super::super::bitcode::opt::{self, Effect};
    use super::super::bitcode::{Attr, Term, V};
    use super::*;

    #[test]
    fn cbuffer_load_legacy_clamps_rows_and_preserves_constant_pure_vs_dynamic_reads() {
        let mut s = Shader::new(false);
        let block = s.entry;
        let cbv = s.root_cbv_handle(0);

        let c_in = s.m.i32(7);
        let r_in = s.op(block, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[cbv, c_in]);

        let c_oob = s.m.i32(5000);
        let r_oob = s.op(block, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[cbv, c_oob]);

        let zero = s.m.i32(0);
        let dyn_row = s.op(block, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let r_dyn = s.op(block, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[cbv, dyn_row]);

        let effects = s.m.effects();
        assert_eq!(s.m.inst_effect(&effects, r_in), Effect::Pure);
        assert_eq!(s.m.inst_effect(&effects, r_oob), Effect::Pure);
        assert_eq!(s.m.inst_effect(&effects, r_dyn), Effect::Reads);

        // Constant rows are clamped directly to 0x0FFF without emitting a binary.i32 clamp.
        let (_, in_args) = s.m.call_info(r_in).expect("r_in is a call");
        assert_eq!(s.m.int_k_val(in_args[2]), Some(7));
        let (_, oob_args) = s.m.call_info(r_oob).expect("r_oob is a call");
        assert_eq!(s.m.int_k_val(oob_args[2]), Some(4095));

        // Dynamic row must be clamped via dx.op.binary.i32 (opcode 40, bound 4095).
        let (_, dyn_args) = s.m.call_info(r_dyn).expect("r_dyn is a call");
        let (clamp_name, clamp_args) = s.m.call_info(dyn_args[2]).expect("dynamic row is clamped by call");
        assert_eq!(clamp_name, "dx.op.binary.i32");
        assert_eq!(s.m.int_k_val(clamp_args[0]), Some(40));
        assert_eq!(clamp_args[1], dyn_row);
        assert_eq!(s.m.int_k_val(clamp_args[2]), Some(4095));
        assert_eq!(
            s.m.block_call_names(block)
                .into_iter()
                .filter(|n| n == "dx.op.binary.i32")
                .count(),
            1
        );

        // Verify optimizer behavior: constant loads remain Pure and merge across a write,
        // whereas dynamic loads are Reads and are NOT merged across the intervening write.
        let mut opt_shader = Shader::new(false);
        let b = opt_shader.entry;
        let cbv = opt_shader.root_cbv_handle(0);
        let uav = opt_shader.root_uav_handle(1);
        let zero = opt_shader.m.i32(0);
        let dyn_idx = opt_shader.op(b, "threadId.i32", Attr::ReadNone, opt_shader.t.i32, 93, &[zero]);

        let emit_sink = |sh: &mut Shader, cbuf_ret: V| {
            let x = sh.m.extract(b, cbuf_ret, 0);
            let y = sh.m.extract(b, cbuf_ret, 1);
            let z = sh.m.extract(b, cbuf_ret, 2);
            let w = sh.m.extract(b, cbuf_ret, 3);
            let at = sh.m.i32(0);
            let undef = sh.m.undef(sh.t.i32);
            let mask = sh.m.i8(15);
            let align = sh.m.i32(4);
            let void = sh.t.void;
            sh.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, at, undef, x, y, z, w, mask, align]);
        };

        let seven = opt_shader.m.i32(7);
        let c1 = opt_shader.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, opt_shader.t.cbuf_ret, 59, &[cbv, seven]);
        emit_sink(&mut opt_shader, c1);
        let c2 = opt_shader.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, opt_shader.t.cbuf_ret, 59, &[cbv, seven]);
        emit_sink(&mut opt_shader, c2);

        let d1 = opt_shader.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, opt_shader.t.cbuf_ret, 59, &[cbv, dyn_idx]);
        emit_sink(&mut opt_shader, d1);
        let d2 = opt_shader.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, opt_shader.t.cbuf_ret, 59, &[cbv, dyn_idx]);
        emit_sink(&mut opt_shader, d2);
        opt_shader.m.terminate(b, Term::Ret);

        opt_shader.m.optimise(opt::MODULE);
        let calls: Vec<_> = opt_shader
            .m
            .cbuffer_load_rows(b);
        assert_eq!(calls.len(), 3, "constant pair merges to 1 while both dynamic loads survive across writes: {calls:?}");
        assert_eq!(calls[0], Some(7));
        assert_eq!(calls[1], None);
        assert_eq!(calls[2], None);
    }

    #[test]
    fn mesh_ls32_adaptive_folding_and_safety_guards() {
        use super::super::{MeshLs32, TEST_MESH_LS32, set_host_max_wave};
        set_host_max_wave(32);

        struct ResetMode(Option<MeshLs32>);
        impl Drop for ResetMode {
            fn drop(&mut self) {
                TEST_MESH_LS32.set(self.0);
            }
        }
        let _guard = ResetMode(TEST_MESH_LS32.get());

        let make_mesh = |out_rows: u32, with_lds: bool, with_barrier: bool, with_quad: bool, with_uav_store: bool| {
            let mut s = Shader::new(false);
            s.threads = Some([128, 1, 1]);
            s.mesh = Some(Mesh {
                max_vertices: 128,
                max_primitives: 128,
                topology: 2,
            });
            for row in 0..out_rows {
                s.outputs.push(SigElement {
                    name: if row == 0 { "SV_Position".into() } else { "TEXCOORD".into() },
                    index: if row == 0 { 0 } else { row - 1 },
                    kind: if row == 0 { 3 } else { 0 },
                    comp: 9,
                    interp: 0,
                    row: Some(row),
                    col: 0,
                    cols: 4,
                    usage: 0xF,
                    half: false,
                });
            }
            if with_lds {
                s.lds_dwords = 16;
                let _ = s.lds();
            }
            let b = s.entry;
            let void = s.t.void;
            let i32t = s.t.i32;
            let c128 = s.m.i32(128);
            s.op(b, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[c128, c128]);
            let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            if with_barrier {
                let m9 = s.m.i32(9);
                s.op(b, "barrier", Attr::NoDuplicate, void, 80, &[m9]);
            }
            if with_quad {
                let lane0 = s.m.i32(0);
                let _ = s.op(b, "quadReadLaneAt.i32", Attr::NoUnwind, i32t, 122, &[tid, lane0]);
            }
            if with_uav_store {
                let uav = s.root_uav_handle(0);
                let zero = s.m.i32(0);
                let undef = s.m.undef(i32t);
                let mask = s.m.i8(1);
                let align = s.m.i32(4);
                s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, undef, tid, undef, undef, undef, mask, align]);
            }
            let z = s.m.i32(0);
            s.op(b, "emitIndices", Attr::NoUnwind, void, 169, &[tid, z, z, z]);
            s.m.terminate(b, Term::Ret);
            s
        };

        // 1. Compact mesh (1 output row = 2048 B <= 8192 B): folds under Auto, keeps [128,1,1] under Off.
        TEST_MESH_LS32.set(Some(MeshLs32::Off));
        let mut s_off = make_mesh(1, false, false, false, false);
        assert!(!s_off.try_fold_mesh_wave32());
        assert_eq!(s_off.threads, Some([128, 1, 1]));

        TEST_MESH_LS32.set(Some(MeshLs32::Auto));
        let mut s_auto = make_mesh(1, false, false, false, false);
        assert!(s_auto.try_fold_mesh_wave32(), "compact safe mesh must fold under Auto");
        assert_eq!(s_auto.threads, Some([32, 1, 1]));
        let (counts_b0, counts_all, flat_calls, reached) = s_auto.m.mesh_fold_summary();
        assert_eq!((counts_b0, counts_all), (1, 1), "setMeshOutputCounts must execute once in block 0");
        assert_eq!(flat_calls, 1, "flattenedThreadIdInGroup must execute once in block 0");
        assert!(reached >= 4, "folded loop must contain outer_entry, loop_header, body, latch, exit");
        let dxil = s_auto.finish();
        assert!(!dxil.is_empty());

        // 2. Heavy foliage/G-Buffer mesh (9 output rows = 18432 B > 8192 B):
        //    Auto keeps [128,1,1] to protect SM warp occupancy; All folds to [32,1,1].
        TEST_MESH_LS32.set(Some(MeshLs32::Auto));
        let mut s_heavy_auto = make_mesh(9, false, false, false, false);
        assert!(!s_heavy_auto.try_fold_mesh_wave32(), "heavy mesh >8KiB must stay [128,1,1] under Auto");
        assert_eq!(s_heavy_auto.threads, Some([128, 1, 1]));

        TEST_MESH_LS32.set(Some(MeshLs32::All));
        let mut s_heavy_all = make_mesh(9, false, false, false, false);
        assert!(s_heavy_all.try_fold_mesh_wave32(), "heavy safe mesh folds under All");
        assert_eq!(s_heavy_all.threads, Some([32, 1, 1]));

        // 3. Safety negatives (even under All): LDS, barrier, quad ops, UAV stores,
        //    stateful RayQuery intrinsics, and WaveSize(64) declarations must ALL be rejected.
        let mut bad_rayquery = make_mesh(1, false, false, false, false);
        {
            let b = bad_rayquery.entry;
            let i32t = bad_rayquery.t.i32;
            let zero = bad_rayquery.m.i32(0);
            // Insert allocateRayQuery (178, Effect::Writes) before Ret.
            let _ = bad_rayquery.op(b, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[zero]);
        }
        let mut bad_wave64 = make_mesh(1, false, false, false, false);
        bad_wave64.wave_size = Some(64);

        for (label, mut bad) in [
            ("lds", make_mesh(1, true, false, false, false)),
            ("barrier", make_mesh(1, false, true, false, false)),
            ("quad", make_mesh(1, false, false, true, false)),
            ("uav_store", make_mesh(1, false, false, false, true)),
            ("allocateRayQuery", bad_rayquery),
            ("wave_size_64", bad_wave64),
        ] {
            assert!(!bad.try_fold_mesh_wave32(), "{label} mesh must NEVER fold to LS=32");
            assert_eq!(bad.threads, Some([128, 1, 1]), "{label} must preserve threads=[128,1,1]");
        }
    }

    #[test]
    fn shader_op_fast_path_matches_slow_path_bit_exact() {
        use super::super::bitcode::Bin;

        fn slow_op(
            s: &mut Shader,
            block: usize,
            name: &str,
            attr: Attr,
            ret: Ty,
            opcode: u32,
            args: &[V],
        ) -> V {
            let mut params = vec![s.t.i32];
            params.extend(args.iter().map(|&a| s.m.type_of(a)));
            let fty = s.m.func_ty(ret, params);
            s.m.ptr(fty);
            let f = s.m.function(&format!("dx.op.{name}"), fty, Some(attr), false);
            let mut all = vec![s.m.i32(opcode)];
            all.extend(args);
            s.m.call(block, f, all)
        }

        let build = |use_fast: bool| -> Vec<u8> {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let zero = s.m.i32(0);
            let one = s.m.i32(1);
            let undef = s.m.undef(s.t.i32);
            let four = s.m.i32(4);
            let mask = s.m.i8(15);
            let i32t = s.t.i32;
            let res_ret = s.t.res_ret;
            let voidt = s.t.void;
            let tid = if use_fast {
                s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[])
            } else {
                slow_op(&mut s, b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[])
            };
            let mut acc = zero;
            for step in 0..8u32 {
                let off_const = s.m.i32(step * 4);
                let off_dyn = s.m.bin(b, Bin::Add, tid, off_const);
                let loaded = if use_fast {
                    let r1 = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_ret, 139, &[h_srv, off_const, undef, mask, four]);
                    let r2 = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_ret, 139, &[h_srv, off_dyn, undef, mask, four]);
                    let x1 = s.m.extract(b, r1, 0);
                    let x2 = s.m.extract(b, r2, 0);
                    s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[x1, x2])
                } else {
                    let r1 = slow_op(&mut s, b, "rawBufferLoad.i32", Attr::ReadOnly, res_ret, 139, &[h_srv, off_const, undef, mask, four]);
                    let last = s.m.i32(0x7fff_ffc0);
                    let cl_dyn = slow_op(&mut s, b, "binary.i32", Attr::ReadNone, i32t, 40, &[off_dyn, last]);
                    let r2 = slow_op(&mut s, b, "rawBufferLoad.i32", Attr::ReadOnly, res_ret, 139, &[h_srv, cl_dyn, undef, mask, four]);
                    let x1 = s.m.extract(b, r1, 0);
                    let x2 = s.m.extract(b, r2, 0);
                    slow_op(&mut s, b, "binary.i32", Attr::ReadNone, i32t, 40, &[x1, x2])
                };
                acc = s.m.bin(b, Bin::Add, acc, loaded);
                acc = s.m.bin(b, Bin::Add, acc, one);
            }
            let store_off = s.m.i32(64);
            if use_fast {
                s.op(b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h_uav, store_off, undef, acc, acc, acc, acc, mask, four]);
            } else {
                slow_op(&mut s, b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h_uav, store_off, undef, acc, acc, acc, acc, mask, four]);
            }
            s.m.terminate(b, Term::Ret);
            s.finish()
        };

        super::super::with_raw_load_opt(false, || {
            assert_eq!(build(true), build(false));
        });
    }

    #[test]
    fn raw_load_opt_bound_sharing_elision_and_hardening() {
        use super::super::bitcode::{Bin, Cast, opt};

        let umin_consts = |m: &Module| -> Vec<u32> {
            m.call_args("dx.op.binary.i32")
                .filter(|args| {
                    args.len() == 3 && m.int_k(args[0]).is_some_and(|(_, op)| op == 40)
                })
                .filter_map(|args| m.int_k(args[2]).map(|(_, k)| k as u32))
                .collect()
        };

        // 1. `bounded` base shares ONE `UMin(base, CONSTANTS_REACH)` across row 0, +0, +16, +32,
        //    +48, +0xffc0 after REUSE, while +0x1_0000 falls back to `UMin(_, 0x7fff_ffc0)`.
        let run_bounded = |on: bool| -> Vec<u32> {
            super::super::with_raw_load_opt(on, || {
                let mut s = Shader::new(false);
                s.threads = Some([64, 1, 1]);
                let b = s.entry;
                let h = s.root_srv_handle(0);
                let h_uav = s.root_uav_handle(1);
                let undef = s.m.undef(s.t.i32);
                let mask = s.m.i8(1);
                let align = s.m.i32(4);
                let zero = s.m.i32(0);
                let res_ret = s.t.res_ret;
                let voidt = s.t.void;
                let raw_base = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, zero, undef, mask, align]);
                let base_f = s.m.extract(b, raw_base, 0);
                let base = s.m.cast(b, Cast::Bitcast, base_f, s.t.i32);
                s.bounded.insert(base);

                let k0 = s.m.i32(0);
                let k16 = s.m.i32(16);
                let k32 = s.m.i32(32);
                let k48 = s.m.i32(48);
                let kffc0 = s.m.i32(0xffc0);
                let k10000 = s.m.i32(0x1_0000);
                let offs = [
                    base,
                    s.m.bin(b, Bin::Add, base, k0),
                    s.m.bin(b, Bin::Add, base, k16),
                    s.m.bin(b, Bin::Add, base, k32),
                    s.m.bin(b, Bin::Add, base, k48),
                    s.m.bin(b, Bin::Add, base, kffc0),
                    s.m.bin(b, Bin::Add, base, k10000),
                ];
                let mut acc = zero;
                for off in offs {
                    let r = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, off, undef, mask, align]);
                    let f = s.m.extract(b, r, 0);
                    let x = s.m.cast(b, Cast::Bitcast, f, s.t.i32);
                    acc = s.m.bin(b, Bin::Add, acc, x);
                }
                s.op(b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h_uav, zero, undef, acc, acc, acc, acc, mask, align]);
                s.m.terminate(b, Term::Ret);
                s.m.optimise(opt::REUSE | opt::DEAD);
                s.m.verify_ssa().expect("bounded SSA");
                umin_consts(&s.m)
            })
        };
        let on_bounds = run_bounded(true);
        let off_bounds = run_bounded(false);
        assert_eq!(
            on_bounds.iter().filter(|&&k| k == CONSTANTS_REACH as u32).count(),
            1,
            "all 6 in-range offsets on `bounded` base must share 1 UMin(CONSTANTS_REACH): {on_bounds:?}"
        );
        assert_eq!(
            on_bounds.iter().filter(|&&k| k == 0x7fff_ffc0).count(),
            1,
            "only the +0x1_0000 out-of-reach offset should emit UMin(0x7fff_ffc0): {on_bounds:?}"
        );
        assert!(
            off_bounds.iter().filter(|&&k| k == 0x7fff_ffc0).count() >= 6,
            "LARP_RAW_LOAD_OPT=0 must keep legacy per-load UMin(0x7fff_ffc0): {off_bounds:?}"
        );

        // 2. `u32_max_bound <= most` elides UMin completely; `int_sum` folds constant sums.
        super::super::with_raw_load_opt(true, || {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(1);
            let align = s.m.i32(4);
            let i32t = s.t.i32;
            let res_ret = s.t.res_ret;
            let voidt = s.t.void;
            let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            let k2 = s.m.i32(2);
            let k4 = s.m.i32(4);
            let k12 = s.m.i32(12);
            let k16 = s.m.i32(16);
            let sh = s.m.bin(b, Bin::Shl, tid, k2);
            let small_dyn = s.m.bin(b, Bin::Add, sh, k16);
            let const_sum = s.m.bin(b, Bin::Add, k4, k12);
            let r1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, small_dyn, undef, mask, align]);
            let r2 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, const_sum, undef, mask, align]);
            let f1 = s.m.extract(b, r1, 0);
            let f2 = s.m.extract(b, r2, 0);
            let x1 = s.m.cast(b, Cast::Bitcast, f1, i32t);
            let x2 = s.m.cast(b, Cast::Bitcast, f2, i32t);
            let sum = s.m.bin(b, Bin::Add, x1, x2);
            let zero = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h_uav, zero, undef, sum, sum, sum, sum, mask, align]);
            s.m.terminate(b, Term::Ret);
            s.m.verify_ssa().expect("u32_max_bound elision SSA");
            assert!(
                umin_consts(&s.m).is_empty(),
                "bounded small dynamic offset and constant sum must emit 0 UMin: {:?}",
                umin_consts(&s.m)
            );
        });

        // 3. Hardening #1b (negative-base wrap trap) & Hardening #2 (StructuredBuffer args[2] != undef).
        super::super::with_raw_load_opt(true, || {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let zero = s.m.i32(0);
            let k4 = s.m.i32(4);
            let k16 = s.m.i32(16);
            let k32 = s.m.i32(32);
            let mask31 = s.m.i32(0x7fff_ffff);
            let mask = s.m.i8(1);
            let align = s.m.i32(4);
            let i32t = s.t.i32;
            let res_ret = s.t.res_ret;
            let voidt = s.t.void;
            let raw_dyn = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, zero, undef, mask, align]);
            let dyn_f = s.m.extract(b, raw_dyn, 0);
            let dyn_base = s.m.cast(b, Cast::Bitcast, dyn_f, i32t);

            // Unbounded `dyn_base + 16`: may wrap `0xffff_fff0 + 16 -> 0`, MUST NOT rewrite to UMin(most - 64).
            let neg_wrap = s.m.bin(b, Bin::Add, dyn_base, k16);
            let r_neg = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, neg_wrap, undef, mask, align]);

            // Proven non-wrapping `safe_base = dyn_base & 0x7fff_ffff` (`hi = 0x7fff_ffff <= u32::MAX - 64`):
            // `+ 16` and `+ 32` share ONE `UMin(safe_base, 0x7fff_ff80)` after REUSE.
            let safe_base = s.m.bin(b, Bin::And, dyn_base, mask31);
            let safe16 = s.m.bin(b, Bin::Add, safe_base, k16);
            let safe32 = s.m.bin(b, Bin::Add, safe_base, k32);
            let r_s1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, safe16, undef, mask, align]);
            let r_s2 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, safe32, undef, mask, align]);

            // StructuredBuffer (`args[2] = zero != undef`): even if base is in `s.bounded`, must NOT
            // split element index `Add(base, 16)` using byte offset `CONSTANTS_REACH`.
            let raw_sb = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, k4, undef, mask, align]);
            let sb_f = s.m.extract(b, raw_sb, 0);
            let sb_base = s.m.cast(b, Cast::Bitcast, sb_f, i32t);
            s.bounded.insert(sb_base);
            let sb_idx = s.m.bin(b, Bin::Add, sb_base, k16);
            let r_sb = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, sb_idx, zero, mask, align]);

            let mut acc = zero;
            for r in [r_neg, r_s1, r_s2, r_sb] {
                let f = s.m.extract(b, r, 0);
                let x = s.m.cast(b, Cast::Bitcast, f, i32t);
                acc = s.m.bin(b, Bin::Add, acc, x);
            }
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h_uav, zero, undef, acc, acc, acc, acc, mask, align]);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(opt::REUSE | opt::DEAD);
            s.m.verify_ssa().expect("hardening SSA");

            let bounds = umin_consts(&s.m);
            assert_eq!(
                bounds.iter().filter(|&&k| k == CONSTANTS_REACH as u32).count(),
                0,
                "structured buffer access must NEVER clamp element index to CONSTANTS_REACH: {bounds:?}"
            );
            assert_eq!(
                bounds.iter().filter(|&&k| k == 0x7fff_ff80).count(),
                1,
                "only proven non-wrapping safe_base (+16/+32) should emit 1 shared UMin(0x7fff_ff80): {bounds:?}"
            );
            assert_eq!(
                bounds.iter().filter(|&&k| k == 0x7fff_ffc0).count(),
                2,
                "unbounded neg_wrap and structured sb_idx must each keep UMin(0x7fff_ffc0): {bounds:?}"
            );
        });

        // 4. Arithmetic equivalence oracle (inspired by homie #1396 6b707471, strictly stronger):
        //    - For `bounded`/`shifts` (`base <= CONSTANTS_REACH`, `k <= 0xffc0`): bit-exact everywhere.
        //    - For hardened non-wrapping `base <= u32::MAX - 64`, `k <= 63`: identical on every
        //      in-view byte (`< CONSTANTS_REACH`), and past `CONSTANTS_REACH` whenever old was.
        //      Zero negative-base wrap divergence because bases > u32::MAX - 64 are refused above.
        let reach = CONSTANTS_REACH as u32;
        let most = 0x7fff_ffc0u32;
        for k in [0u32, 4, 16, 0x5d0, 0xffc0] {
            for base in [0u32, 1, 0x1000, reach - 0x40, reach - 1, reach] {
                let old = base.wrapping_add(k).min(most);
                let new = base.min(reach).wrapping_add(k);
                assert_eq!(new, old, "bounded oracle mismatch at base={base:#x}, k={k:#x}");
            }
        }
        let mut safe_bases = vec![0u32, 1, 0x1000, reach - 1, reach, 0x8000_0000, u32::MAX - 64];
        safe_bases.extend((most - 70)..=(most + 70));
        for k in [0u32, 4, 12, 60, 63] {
            for &base in &safe_bases {
                let old = base.wrapping_add(k).min(most);
                let new = base.min(most - 64).wrapping_add(k);
                assert!(
                    new == old || (new >= reach && old >= reach),
                    "hardened non-wrapping oracle mismatch at base={base:#x}, k={k}: old={old:#x}, new={new:#x}"
                );
            }
        }
    }

    #[test]
    fn v94_load_opt_shifted_bound_fusion_and_oracle() {
        use super::super::bitcode::{Bin, Cast, opt, pred};

        // 1. Bounded dynamic `(base + shift) + k` shares ONE `UMin(base + UMin(shift, reach), reach)`
        //    across struct fields and exposes contiguous offsets for zero-overread coalescing.
        let run_bounded_dynamic = |v94: bool| -> (usize, Vec<u64>) {
            super::super::with_raw_load_opt(true, || {
                super::super::with_v94_load_opt(v94, || {
                    let mut s = Shader::new(false);
                    s.threads = Some([64, 1, 1]);
                    let b = s.entry;
                    let h = s.root_srv_handle(0);
                    let h_shift = s.root_srv_handle(SLOT_SHIFTS);
                    let h_uav = s.root_uav_handle(1);
                    let undef = s.m.undef(s.t.i32);
                    let mask1 = s.m.i8(1);
                    let align = s.m.i32(4);
                    let zero = s.m.i32(0);
                    let res_ret = s.t.res_ret;
                    let i32t = s.t.i32;
                    let voidt = s.t.void;

                    // Load dynamic `idx` and `shift` (registered in `s.shifts`).
                    let r_idx = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, zero, undef, mask1, align]);
                    let f_idx = s.m.extract(b, r_idx, 0);
                    let idx_raw = s.m.cast(b, Cast::Bitcast, f_idx, i32t);
                    let k_u16 = s.m.i32(0xffff);
                    let idx = s.m.bin(b, Bin::And, idx_raw, k_u16);
                    let k_stride = s.m.i32(1580);
                    let base = s.m.bin(b, Bin::Mul, idx, k_stride);

                    let r_sh = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_shift, zero, undef, mask1, align]);
                    let f_sh = s.m.extract(b, r_sh, 0);
                    let shift = s.m.cast(b, Cast::Bitcast, f_sh, i32t);
                    s.shifts.insert(shift);

                    let bs = s.m.bin(b, Bin::Add, base, shift);
                    let mut acc = zero;
                    for &k in &[0u32, 12, 16, 20, 1568] {
                        let off = if k == 0 {
                            bs
                        } else {
                            let kv = s.m.i32(k);
                            s.m.bin(b, Bin::Add, bs, kv)
                        };
                        let r = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, off, undef, mask1, align]);
                        let fv = s.m.extract(b, r, 0);
                        let iv = s.m.cast(b, Cast::Bitcast, fv, i32t);
                        acc = s.m.bin(b, Bin::Add, acc, iv);
                    }
                    s.op(b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h_uav, zero, undef, acc, acc, acc, acc, mask1, align]);
                    s.m.terminate(b, Term::Ret);
                    s.m.optimise(opt::ALL | opt::CROSS_REUSE);

                    let reach_umins = s
                        .m
                        .call_args("dx.op.binary.i32")
                        .filter(|args| {
                            args.len() == 3
                                && s.m.int_k(args[0]).is_some_and(|(_, op)| op == 40)
                                && s.m.int_k(args[2]).is_some_and(|(_, k)| k == CONSTANTS_REACH)
                        })
                        .count();
                    let masks: Vec<u64> = s
                        .m
                        .call_args("dx.op.rawBufferLoad.f32")
                        .filter(|args| args.len() == 6 && args[1] == h)
                        .filter_map(|args| s.m.int_k(args[4]).map(|(_, m)| m))
                        .collect();
                    (reach_umins, masks)
                })
            })
        };

        let (on_reach, on_masks) = run_bounded_dynamic(true);
        let (off_reach, off_masks) = run_bounded_dynamic(false);
        // 2 shared `CONSTANTS_REACH` UMin nodes: one for `shift`, one for `base + s_cap`.
        assert_eq!(on_reach, 2, "bounded dynamic struct must share UMin(shift, reach) + UMin(base+s_cap, reach): {on_reach}");
        assert!(on_masks.contains(&7), "adjacent +12/+16/+20 must coalesce into vec3 (mask=7): {on_masks:?}");
        assert_eq!(off_reach, 0, "LARP_V94_LOAD_OPT=0 must not emit CONSTANTS_REACH dynamic clamps");
        assert!(!off_masks.contains(&7), "LARP_V94_LOAD_OPT=0 must keep legacy scalar loads: {off_masks:?}");

        // 2. Arbitrary unbounded `shifted(off, shift)` select fuses into `UMin(UMin(off, most) + UMin(shift, reach), most)`.
        let run_arbitrary_shifted = |v94: bool| -> usize {
            super::super::with_raw_load_opt(true, || {
                super::super::with_v94_load_opt(v94, || {
                    let mut s = Shader::new(false);
                    s.threads = Some([64, 1, 1]);
                    let b = s.entry;
                    let h = s.root_srv_handle(0);
                    let h_shift = s.root_srv_handle(SLOT_SHIFTS);
                    let h_uav = s.root_uav_handle(1);
                    let undef = s.m.undef(s.t.i32);
                    let mask1 = s.m.i8(1);
                    let align = s.m.i32(4);
                    let zero = s.m.i32(0);
                    let res_ret = s.t.res_ret;
                    let i32t = s.t.i32;
                    let voidt = s.t.void;

                    let r_off = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, zero, undef, mask1, align]);
                    let f_off = s.m.extract(b, r_off, 0);
                    let off = s.m.cast(b, Cast::Bitcast, f_off, i32t);
                    let r_sh = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_shift, zero, undef, mask1, align]);
                    let f_sh = s.m.extract(b, r_sh, 0);
                    let shift = s.m.cast(b, Cast::Bitcast, f_sh, i32t);
                    s.shifts.insert(shift);

                    let biased = s.m.bin(b, Bin::Add, off, shift);
                    let wrapped = s.m.cmp(b, pred::IULT, biased, shift);
                    let sh = s.m.select(b, wrapped, off, biased);
                    let r = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, sh, undef, mask1, align]);
                    let fr = s.m.extract(b, r, 0);
                    let iv = s.m.cast(b, Cast::Bitcast, fr, i32t);
                    s.op(b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h_uav, zero, undef, iv, iv, iv, iv, mask1, align]);
                    s.m.terminate(b, Term::Ret);
                    s.m.optimise(opt::ALL);
                    s.m.select_count()
                })
            })
        };
        assert_eq!(run_arbitrary_shifted(true), 0, "arbitrary shifted() wrap select must fuse away under LARP_V94_LOAD_OPT=1");
        assert_eq!(run_arbitrary_shifted(false), 1, "LARP_V94_LOAD_OPT=0 must keep shifted() wrap select");

        // 2b. Constant offsets on a `shifts` base (`shift + 40`, `shift + 68`) must NOT be
        //     intercepted by `bounded_shifted_base` into double `UMin(k + UMin(shift, reach), reach)`.
        super::super::with_raw_load_opt(true, || {
            super::super::with_v94_load_opt(true, || {
                let mut s = Shader::new(false);
                s.threads = Some([64, 1, 1]);
                let b = s.entry;
                let h = s.root_srv_handle(0);
                let h_shift = s.root_srv_handle(SLOT_SHIFTS);
                let h_uav = s.root_uav_handle(1);
                let (undef, mask1, align, zero) = (s.m.undef(s.t.i32), s.m.i8(1), s.m.i32(4), s.m.i32(0));
                let (res_ret, i32t, voidt) = (s.t.res_ret, s.t.i32, s.t.void);
                let r_sh = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_shift, zero, undef, mask1, align]);
                let f_sh = s.m.extract(b, r_sh, 0);
                let shift = s.m.cast(b, Cast::Bitcast, f_sh, i32t);
                s.shifts.insert(shift);
                let mut acc = zero;
                for &k in &[16u32, 40, 68] {
                    let kv = s.m.i32(k);
                    let off = s.m.bin(b, Bin::Add, shift, kv);
                    let r = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, off, undef, mask1, align]);
                    let fr = s.m.extract(b, r, 0);
                    let iv = s.m.cast(b, Cast::Bitcast, fr, i32t);
                    acc = s.m.bin(b, Bin::Add, acc, iv);
                }
                s.op(b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h_uav, zero, undef, acc, acc, acc, acc, mask1, align]);
                s.m.terminate(b, Term::Ret);
                s.m.optimise(opt::ALL | opt::CROSS_REUSE);
                let reach_umins = s
                    .m
                    .call_args("dx.op.binary.i32")
                    .filter(|args| {
                        args.len() == 3
                            && s.m.int_k(args[0]).is_some_and(|(_, op)| op == 40)
                            && s.m.int_k(args[2]).is_some_and(|(_, k)| k == CONSTANTS_REACH)
                    })
                    .count();
                assert_eq!(reach_umins, 1, "shift + [16, 40, 68] must share exactly 1 UMin(shift, CONSTANTS_REACH): {reach_umins}");
            });
        });

        // 3. Exhaustive arithmetic oracle for both rules across boundary u32 values.
        let reach = CONSTANTS_REACH as u32;
        let most = 0x7fff_ffc0u32;
        let shifts = [0u32, 4, 8, 12, 0x1000, reach - 16, reach];
        let offs = [
            0u32, 1, 4, 0x1000, reach - 12, reach, most - 1, most, most + 1,
            0x8000_0000, 0x8001_0000, u32::MAX - 16, u32::MAX - 4, u32::MAX,
        ];
        for &shift in &shifts {
            for &off in &offs {
                let biased = off.wrapping_add(shift);
                let shifted = if biased < shift { off } else { biased };
                let old = shifted.min(most);
                let new = off.min(most).wrapping_add(shift.min(reach)).min(most);
                assert_eq!(new, old, "shifted-bound oracle mismatch at off={off:#x}, shift={shift:#x}");
            }
        }
        // Bounded dynamic `(base + shift) + k`:
        // - non-heap (`shift <= 12`): bit-exact for ALL `base <= reach - 12`, `k <= most - reach`;
        // - heap (`shift <= reach`): bit-exact below `reach`, OOB (`>= reach`) whenever old is OOB.
        for &shift in &shifts {
            for &base in &[0u32, 4, 1580 * 65535, reach - 0x100, reach - 12] {
                for &k in &[0u32, 4, 12, 1568, most - reach] {
                    let old = base.wrapping_add(k).wrapping_add(shift).min(most);
                    let new = base.wrapping_add(shift.min(reach)).min(reach).wrapping_add(k);
                    assert!(new <= most, "new offset must stay <= most: {new:#x}");
                    if shift <= 12 {
                        assert_eq!(new, old, "non-heap bounded dynamic mismatch at base={base:#x} shift={shift:#x} k={k:#x}");
                    } else {
                        assert!(
                            new == old || (new >= reach && old >= reach),
                            "heap bounded dynamic mismatch at base={base:#x} shift={shift:#x} k={k:#x}: old={old:#x} new={new:#x}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fast_fp_math_switch_and_stage_gating() {
        use crate::emit::{FastFpMath, parse_fast_fp_math, with_fast_fp_math};

        assert_eq!(parse_fast_fp_math(None), FastFpMath::All);
        assert_eq!(parse_fast_fp_math(Some("1")), FastFpMath::All);
        assert_eq!(parse_fast_fp_math(Some("all")), FastFpMath::All);
        assert_eq!(parse_fast_fp_math(Some("pscs")), FastFpMath::PsCs);
        assert_eq!(parse_fast_fp_math(Some("PS_CS")), FastFpMath::PsCs);
        assert_eq!(parse_fast_fp_math(Some("0")), FastFpMath::Off);
        assert_eq!(parse_fast_fp_math(Some("off")), FastFpMath::Off);
        assert!(crate::SWITCHES.contains(&"LARP_FAST_FP_MATH"));

        let build = |mode: FastFpMath, threads: Option<[u32; 3]>, pixel: bool| -> Vec<u8> {
            with_fast_fp_math(mode, || {
                let mut s = Shader::new(pixel);
                s.threads = threads;
                let b = s.entry;
                let (i32t, f32t) = (s.m.int(32), s.m.float());
                let k0 = s.m.i32(0);
                let k1 = s.m.i32(1);
                let x = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &[k0]);
                let y = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &[k1]);
                let p = s.m.bin(b, Bin::Mul, x, y);
                let sum = s.m.bin(b, Bin::Add, p, y);
                let void = s.m.void();
                s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[k0, k0, sum]);
                s.m.terminate(b, Term::Ret);
                let _ = i32t;
                s.finish()
            })
        };

        // Compute & Pixel: `All` == `PsCs` != `Off`.
        let cs_off = build(FastFpMath::Off, Some([32, 1, 1]), false);
        let cs_all = build(FastFpMath::All, Some([32, 1, 1]), false);
        let cs_pscs = build(FastFpMath::PsCs, Some([32, 1, 1]), false);
        assert_ne!(cs_off, cs_all, "CS fast_fp_math All must differ from Off");
        assert_eq!(cs_all, cs_pscs, "CS fast_fp_math PsCs must enable fast on CS");

        let ps_off = build(FastFpMath::Off, None, true);
        let ps_all = build(FastFpMath::All, None, true);
        let ps_pscs = build(FastFpMath::PsCs, None, true);
        assert_ne!(ps_off, ps_all, "PS fast_fp_math All must differ from Off");
        assert_eq!(ps_all, ps_pscs, "PS fast_fp_math PsCs must enable fast on PS");

        // Vertex: `All` != `Off`, while `PsCs` == `Off`.
        let vs_off = build(FastFpMath::Off, None, false);
        let vs_all = build(FastFpMath::All, None, false);
        let vs_pscs = build(FastFpMath::PsCs, None, false);
        assert_ne!(vs_off, vs_all, "VS fast_fp_math All must differ from Off");
        assert_eq!(vs_off, vs_pscs, "VS fast_fp_math PsCs must keep VS non-fast");
    }

    #[test]
    fn sampler_handle_is_cached_in_entry_block() {
        let mut s = Shader::new(true);
        let b1 = s.m.new_block();
        let b2 = s.m.new_block();
        let h1 = s.sampler_handle(b1, 2);
        let h2 = s.sampler_handle(b2, 2);
        assert_eq!(h1, h2);
        assert_eq!(s.sampler_handles.len(), 1);
        // Comparison flag distinguishes handles for the same slot.
        s.cmp_samplers = 1 << 2;
        let h_cmp = s.sampler_handle(b1, 2);
        assert_ne!(h_cmp, h1);
        assert_eq!(s.sampler_handles.len(), 2);
    }
}
