//! The title's barrier groups and the layer's own waits on host lists.
//!
//! The title records its orderings as barrier groups only (`BarrierX`,
//! `crate::list` `barrier_groups`): PC `D3D12_BARRIER_GROUP`s of buffer and
//! texture barriers, the values PC sync, access and layout constants.
//! Each call goes to the host as one `Barrier` call: its buffer
//! entries as global barriers, one per entry with its four values
//! unchanged (those that order nothing on the host, SyncBefore or
//! SyncAfter NONE, are dropped), and its texture entries as texture
//! barriers on the host textures ([`Read::texture`]). A buffer barrier's
//! resource has no host counterpart: a title buffer's bytes are served by
//! whichever host buffer holds their address (its host copy,
//! `crate::shadow`; the graphics heap's one buffer, `crate::heapfeed`; a
//! piece's buffer, `crate::pieces`), so no one host
//! resource stands for it. The layer's own waits become global barriers
//! that name what follows them ([`Wait`]).
//!
//! # Textures
//!
//! A title texture's host texture is in the layout the title's records
//! state, subresource by subresource, at every point of the order in which
//! the lists are submitted. The title makes that true by itself: it creates
//! the texture with its initial layout (the host texture is made in it,
//! `crate::resource` `hosted`, at its first use or at the first barrier
//! that names it, so that none is recorded without it), records a barrier
//! wherever a use needs another layout, and states a list's first use of a
//! texture in a list of its own that it submits ahead.
//! The layer changes no title texture's
//! layout for a use that mirrors a title command (a draw's targets, a
//! table's views, a copy, a clear, a resolve): the title recorded the
//! layout each needs. A host texture named by enhanced barriers is named by
//! no legacy `ResourceBarrier` (the specification allows the two on one
//! texture only through the common state): a legacy transition of the
//! title's is recorded as the texture barrier it stands for
//! ([`title_transition`]), its other legacy barriers of a texture name no
//! resource (`crate::list` `host_barrier`). The layer's own textures (a
//! depth texture's twins, an object at a loaded handle,
//! `crate::resource::HostTexture::rest`) keep legacy states, and an entry
//! of the title's that names one is not passed.
//!
//! An entry is translated by itself, so the layout before one entry is the
//! layout after the entry before it without the layer keeping any
//! ([`side`]):
//! - SHADER_RESOURCE becomes GENERIC_READ, and an access SHADER_RESOURCE
//!   in a read layout also has COPY_SOURCE, its sync COPY: a texture the
//!   title's shaders read is one the layer's copies read too (frame
//!   generation's copies of the upscaler's inputs, a cast view's copy),
//!   with no barrier of the layer's. A list cannot bracket such a read: it
//!   does not know the layout a texture has at its start.
//! - Layout 31, the back buffer handed to the display (state 22), becomes
//!   the common layout with any access: the layer reads the frame from it
//!   there (`crate::host` `present`).
//! - UNORDERED_ACCESS on a depth texture becomes the common layout with
//!   any access. The host gives a depth texture no unordered access: the
//!   shaders write its colour twin (`crate::resource::Twin`), and the
//!   common layout holds the reads and writes of the copies between the
//!   two, which stand at these entries: behind one that enters the layout
//!   the depth texture is copied to the twin, ahead of one that leaves it
//!   the twin to the depth texture ([`Read::twins`]). The entry's sync
//!   and access are also passed as a global barrier, which orders the
//!   twin's writes and reads: the texture barrier does not name the twin.
//! - Everything else, the subresource range and the flags, is the title's.
//!
//! What the layer records of its own on a title texture outside these: at
//! a submission, ahead of or behind its lists (uploads, the copy back of
//! written textures, the capture, the present), bracketed from and to the
//! layout each subresource has there ([`bracket`]), which each list's
//! entries are applied to when the list is submitted
//! (`crate::host::HostList::layouts_submitted`).
//!
//! An indirect record is ordered before its fetch by the title's barriers
//! alone, passed through, wherever they stand on the one host queue, and by
//! its waits for memory values, which need no barrier: the write a queue
//! waits for ends its `ExecuteCommandLists` call
//! (`crate::host::Host::send_groups`), the waiter's list is sent after it,
//! and D3D12 finishes and flushes a call's work at its completion
//! (DirectX-Specs `D3D12EnhancedBarriers.md`). The layer orders only what it
//! writes itself, the clamp's scratch ([`Wait::ClampAfter`]).
//!
//! With diagnostics each call and each wait of the layer's own is a line of
//! the frame dump's ops file, and the diagnostics report counts them.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_TYPE_GLOBAL, D3D12_BARRIER_TYPE_TEXTURE,
    D3D12_GLOBAL_BARRIER, D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
    D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_BARRIER_TYPE_UAV,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_DEPTH_READ, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
    D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATES, D3D12_RESOURCE_TRANSITION_BARRIER, D3D12_TEXTURE_BARRIER,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
};
use windows::core::Interface;

use crate::host::HostList;

// D3D12_BARRIER_SYNC bits.
pub(crate) const SYNC_NONE: u32 = 0;
pub(crate) const SYNC_ALL: u32 = 0x1;
const SYNC_DRAW: u32 = 0x2;
pub(crate) const SYNC_INDEX_INPUT: u32 = 0x4;
pub(crate) const SYNC_VERTEX_SHADING: u32 = 0x8;
const SYNC_PIXEL_SHADING: u32 = 0x10;
const SYNC_DEPTH_STENCIL: u32 = 0x20;
const SYNC_RENDER_TARGET: u32 = 0x40;
pub(crate) const SYNC_COMPUTE_SHADING: u32 = 0x80;
pub(crate) const SYNC_RAYTRACING: u32 = 0x100;
pub(crate) const SYNC_COPY: u32 = 0x200;
const SYNC_RESOLVE: u32 = 0x400;
pub(crate) const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
pub(crate) const SYNC_ALL_SHADING: u32 = 0x1000;
const SYNC_CLEAR_UAV: u32 = 0x8000;
pub(crate) const SYNC_BUILD_RTAS: u32 = 0x80_0000;
pub(crate) const SYNC_COPY_RTAS: u32 = 0x100_0000;
// D3D12_BARRIER_ACCESS bits.
pub(crate) const ACCESS_COMMON: u32 = 0;
pub(crate) const ACCESS_VERTEX_BUFFER: u32 = 0x1;
pub(crate) const ACCESS_CONSTANT_BUFFER: u32 = 0x2;
pub(crate) const ACCESS_INDEX_BUFFER: u32 = 0x4;
const ACCESS_RENDER_TARGET: u32 = 0x8;
pub(crate) const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
const ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
pub(crate) const ACCESS_SHADER_RESOURCE: u32 = 0x80;
pub(crate) const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
pub(crate) const ACCESS_COPY_DEST: u32 = 0x400;
pub(crate) const ACCESS_COPY_SOURCE: u32 = 0x800;
const ACCESS_RESOLVE_DEST: u32 = 0x1000;
const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
pub(crate) const ACCESS_RTAS_READ: u32 = 0x4000;
pub(crate) const ACCESS_RTAS_WRITE: u32 = 0x8000;
const ACCESS_SHADING_RATE_SOURCE: u32 = 0x10000;
const ACCESS_NO_ACCESS: u32 = 0x8000_0000;

/// Pure read-only `D3D12_BARRIER_ACCESS` bits (never write memory).
/// Note `ACCESS_COMMON` (0) represents any read or write, so read-only checks
/// require a non-zero bitmask strictly within this set.
const ACCESS_READ_ONLY: u32 = ACCESS_VERTEX_BUFFER
    | ACCESS_CONSTANT_BUFFER
    | ACCESS_INDEX_BUFFER
    | ACCESS_DEPTH_STENCIL_READ
    | ACCESS_SHADER_RESOURCE
    | ACCESS_INDIRECT_ARGUMENT
    | ACCESS_COPY_SOURCE
    | ACCESS_RESOLVE_SOURCE
    | ACCESS_RTAS_READ
    | ACCESS_SHADING_RATE_SOURCE;

/// Texture-only `D3D12_BARRIER_ACCESS` bits that are incompatible with
/// `LAYOUT_COMMON` (`LAYOUTS[0]`) and can never apply to a buffer or a colour
/// UAV twin (`RENDER_TARGET`, `DEPTH_STENCIL_*`, `RESOLVE_*`,
/// `SHADING_RATE_SOURCE`).
const NON_COMMON_TEX_ACCESS: u32 = ACCESS_RENDER_TARGET
    | ACCESS_DEPTH_STENCIL_WRITE
    | ACCESS_DEPTH_STENCIL_READ
    | ACCESS_RESOLVE_DEST
    | ACCESS_RESOLVE_SOURCE
    | ACCESS_SHADING_RATE_SOURCE;

#[inline]
fn is_read_only_access(access: u32) -> bool {
    access != ACCESS_COMMON && access != ACCESS_NO_ACCESS && (access & !ACCESS_READ_ONLY) == 0
}

/// Whether `sync` names exactly one non-aggregate hardware pipeline stage.
/// Multi-stage masks (e.g. `COMPUTE | PIXEL`) and aggregate constants
/// (`SYNC_ALL`, `SYNC_DRAW`, `SYNC_ALL_SHADING`, `SYNC_NON_PIXEL_SHADING`)
/// are excluded because a self-barrier on `{A, B}` also orders `A -> B` and
/// `B -> A` and can complete a transitive wait chain.
#[inline]
fn is_single_atomic_sync(sync: u32) -> bool {
    matches!(
        sync,
        SYNC_VERTEX_SHADING
            | SYNC_PIXEL_SHADING
            | SYNC_COMPUTE_SHADING
            | SYNC_RAYTRACING
            | SYNC_COPY
            | SYNC_DEPTH_STENCIL
            | SYNC_RENDER_TARGET
            | SYNC_INDEX_INPUT
            | SYNC_EXECUTE_INDIRECT
            | SYNC_BUILD_RTAS
            | SYNC_COPY_RTAS
    )
}

/// Whether a global/buffer barrier is a provably redundant same-stage
/// read-after-read barrier:
/// - `AccessBefore` and `AccessAfter` are both strictly read-only (never
///   `ACCESS_COMMON` and never `ACCESS_NO_ACCESS`, preserving D3D12 WAR
///   execution barriers such as `Read -> NO_ACCESS`),
/// - `AccessAfter` is a subset of `AccessBefore` (no new read cache domain to
///   invalidate),
/// - `SyncBefore == SyncAfter` and `is_single_atomic_sync(SyncBefore)` (strict
///   equality on a single non-aggregate pipeline stage, preserving cross-stage
///   Vulkan L1 visibility chains such as `COMPUTE -> PIXEL`, multi-bit masks
///   such as `(COMPUTE | PIXEL) -> (COMPUTE | PIXEL)`, aggregate masks such as
///   `SYNC_ALL_SHADING`, and transitive waits),
/// - and it does not order `ExecuteIndirect` (`!g.orders_indirect()`), leaving
///   vkd3d-proton's `observes_indirect_argument_barrier` tracking intact.
#[inline]
fn is_redundant_rar(g: Global) -> bool {
    if g.orders_indirect()
        || !is_read_only_access(g.access[0])
        || !is_read_only_access(g.access[1])
    {
        return false;
    }
    (g.access[1] & !g.access[0]) == 0 && g.sync[0] == g.sync[1] && is_single_atomic_sync(g.sync[0])
}

/// Picks a stage-native, pure read-only access bit to substitute for
/// `ACCESS_NO_ACCESS` in a `D3D12_GLOBAL_BARRIER` (which native D3D12 rejects
/// with `NO_ACCESS`), avoiding both `ACCESS_COMMON` write flushes and stage
/// widening in vkd3d-proton's `vk_sanitize_stage_flags_for_access`.
#[inline]
fn no_access_substitute(sync: u32) -> Option<u32> {
    if sync == SYNC_NONE || sync & SYNC_ALL != 0 {
        return None;
    }
    if sync
        & (SYNC_ALL_SHADING
            | SYNC_COMPUTE_SHADING
            | SYNC_VERTEX_SHADING
            | SYNC_PIXEL_SHADING
            | SYNC_RAYTRACING)
        != 0
    {
        Some(ACCESS_SHADER_RESOURCE)
    } else if sync & SYNC_COPY != 0 {
        Some(ACCESS_COPY_SOURCE)
    } else if sync & SYNC_EXECUTE_INDIRECT != 0 {
        Some(ACCESS_INDIRECT_ARGUMENT)
    } else if sync & SYNC_INDEX_INPUT != 0 {
        Some(ACCESS_INDEX_BUFFER)
    } else if sync & (SYNC_BUILD_RTAS | SYNC_COPY_RTAS) != 0 {
        Some(ACCESS_RTAS_READ)
    } else if sync & SYNC_DEPTH_STENCIL != 0 {
        Some(ACCESS_DEPTH_STENCIL_READ)
    } else if sync & SYNC_RESOLVE != 0 {
        Some(ACCESS_RESOLVE_SOURCE)
    } else {
        None
    }
}

/// Narrows a `Global` barrier that failed [`Global::global_takes`] without
/// inflating it to `[ACCESS_COMMON, ACCESS_COMMON]` whenever a strictly legal
/// D3D12 global access pair exists:
/// 1. Replaces `ACCESS_NO_ACCESS` with a stage-native read-only bit
///    ([`no_access_substitute`]).
/// 2. Strips texture-only bits ([`NON_COMMON_TEX_ACCESS`]) that cannot apply to
///    buffers or colour UAV twins (e.g. `UAV -> GENERIC_READ` carrying
///    `DEPTH_STENCIL_READ`) if both non-`COMMON` sides retain valid access bits.
///
/// Always verifies the narrowed result satisfies [`Global::global_takes`].
fn narrow_global_access(g: Global) -> Option<[u32; 2]> {
    let [mut before, mut after] = g.access;
    if before == ACCESS_NO_ACCESS {
        before = no_access_substitute(g.sync[0])?;
    }
    if after == ACCESS_NO_ACCESS {
        after = no_access_substitute(g.sync[1])?;
    }
    let candidate = Global { sync: g.sync, access: [before, after] };
    if candidate.global_takes() {
        return Some([before, after]);
    }
    if before != ACCESS_COMMON && after != ACCESS_COMMON {
        let b = before & !NON_COMMON_TEX_ACCESS;
        let a = after & !NON_COMMON_TEX_ACCESS;
        if b != 0 && a != 0 {
            let stripped = Global { sync: g.sync, access: [b, a] };
            if stripped.global_takes() {
                return Some([b, a]);
            }
        }
    }
    None
}

/// Computes the optional global barrier for a depth texture's colour UAV twin
/// (`Read::texture`), parameterized by `v2` (`LARP_SCOPED_BARRIERS_V2`).
///
/// When `v2` is false, preserves the exact legacy behavior of passing
/// `(sync, access)` unconditionally. When `v2` is true:
/// - Unknown sync/access values still pass through untouched so `Read::take`
///   promotes them to `FULL` and records diagnostics identically.
/// - Transitions that neither enter, leave, nor stay in `UNORDERED_ACCESS` or
///   `COMMON` do not touch the colour twin at all (the host depth texture's own
///   `D3D12_TEXTURE_BARRIER` orders depth/SRV/copy uses), so no global barrier
///   is emitted.
/// - Transitions touching `UNORDERED_ACCESS`/`COMMON` pass the raw `(sync, access)`
///   pair through unmodified so `Read::host_access_for` handles any depth-only
///   access bits cleanly without fabricating `SYNC_DEPTH_STENCIL | SYNC_COPY`
///   plus `ACCESS_COPY_*` pairs that native D3D12 rejects at `Close()`.
fn twin_global_for(layout: [u32; 2], sync: [u32; 2], access: [u32; 2], v2: bool) -> Option<Global> {
    let raw = Global { sync, access };
    if !v2 || !raw.known() {
        return Some(raw);
    }
    let touches_twin = |l: u32| is_uav_layout(l) || matches!(l, LAYOUT_COMMON | 18);
    if !touches_twin(layout[0]) && !touches_twin(layout[1]) {
        return None;
    }
    Some(raw)
}

const _: () = {
    use windows::Win32::Graphics::Direct3D12::*;
    assert!(SYNC_DRAW == D3D12_BARRIER_SYNC_DRAW.0 as u32);
    assert!(SYNC_INDEX_INPUT == D3D12_BARRIER_SYNC_INDEX_INPUT.0 as u32);
    assert!(SYNC_VERTEX_SHADING == D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32);
    assert!(SYNC_PIXEL_SHADING == D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32);
    assert!(SYNC_DEPTH_STENCIL == D3D12_BARRIER_SYNC_DEPTH_STENCIL.0 as u32);
    assert!(SYNC_RENDER_TARGET == D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32);
    assert!(SYNC_COMPUTE_SHADING == D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32);
    assert!(SYNC_RAYTRACING == D3D12_BARRIER_SYNC_RAYTRACING.0 as u32);
    assert!(SYNC_COPY == D3D12_BARRIER_SYNC_COPY.0 as u32);
    assert!(SYNC_RESOLVE == D3D12_BARRIER_SYNC_RESOLVE.0 as u32);
    assert!(SYNC_EXECUTE_INDIRECT == D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32);
    assert!(SYNC_ALL_SHADING == D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32);
    assert!(SYNC_CLEAR_UAV == D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32);
    assert!(SYNC_BUILD_RTAS == D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32);
    assert!(SYNC_COPY_RTAS == D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32);
    assert!(ACCESS_VERTEX_BUFFER == D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32);
    assert!(ACCESS_CONSTANT_BUFFER == D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0 as u32);
    assert!(ACCESS_INDEX_BUFFER == D3D12_BARRIER_ACCESS_INDEX_BUFFER.0 as u32);
    assert!(ACCESS_RENDER_TARGET == D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32);
    assert!(ACCESS_UNORDERED_ACCESS == D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32);
    assert!(ACCESS_DEPTH_STENCIL_WRITE == D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32);
    assert!(ACCESS_DEPTH_STENCIL_READ == D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 as u32);
    assert!(ACCESS_SHADER_RESOURCE == D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32);
    assert!(ACCESS_INDIRECT_ARGUMENT == D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32);
    assert!(ACCESS_COPY_DEST == D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32);
    assert!(ACCESS_COPY_SOURCE == D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32);
    assert!(ACCESS_RESOLVE_DEST == D3D12_BARRIER_ACCESS_RESOLVE_DEST.0 as u32);
    assert!(ACCESS_RESOLVE_SOURCE == D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0 as u32);
    assert!(ACCESS_RTAS_READ == D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32);
    assert!(ACCESS_RTAS_WRITE == D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32);
    assert!(ACCESS_SHADING_RATE_SOURCE == D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0 as u32);
};
// D3D12_BARRIER_LAYOUT values; 31 is the console's for a back buffer handed
// to the display.
pub(crate) const LAYOUT_UNDEFINED: u32 = u32::MAX;
pub(crate) const LAYOUT_COMMON: u32 = 0;
const LAYOUT_GENERIC_READ: u32 = 1;
const LAYOUT_RENDER_TARGET: u32 = 2;
pub(crate) const LAYOUT_UNORDERED_ACCESS: u32 = 3;
const LAYOUT_DEPTH_STENCIL_WRITE: u32 = 4;
const LAYOUT_DEPTH_STENCIL_READ: u32 = 5;
const LAYOUT_SHADER_RESOURCE: u32 = 6;
pub(crate) const LAYOUT_COPY_SOURCE: u32 = 7;
pub(crate) const LAYOUT_COPY_DEST: u32 = 8;
const LAYOUT_RESOLVE_SOURCE: u32 = 9;
const LAYOUT_RESOLVE_DEST: u32 = 10;
const LAYOUT_SHADING_RATE_SOURCE: u32 = 11;
const LAYOUT_DIRECT_GENERIC_READ: u32 = 19;
const LAYOUT_DIRECT_UNORDERED_ACCESS: u32 = 20;
const LAYOUT_DISPLAYED: u32 = 31;

/// Whether `layout` is an unordered-access texture layout (common `3` or
/// direct-queue `20`), so `side()`, `twin_global_for()`, and `Read::texture()`
/// treat both identically for depth-UAV twin synchronization.
#[inline]
fn is_uav_layout(layout: u32) -> bool {
    matches!(layout, LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS)
}

/// The sync bits the title's sync mapping gives (`gctx_state_code_to_barrier_sync`
/// 0x144E3A780; the title's global barrier ORs pending ones): ALL,
/// INDEX_INPUT, VERTEX_SHADING, PIXEL_SHADING, DEPTH_STENCIL, RENDER_TARGET,
/// COMPUTE_SHADING, COPY, RESOLVE, EXECUTE_INDIRECT, ALL_SHADING.
const SYNC_IMAGE: u32 = 0x1 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000;
/// The access bits its access mapping gives (`gctx_state_code_to_barrier_access`
/// 0x144E3A820); NO_ACCESS only alone.
const ACCESS_IMAGE: u32 =
    0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x10000;

/// The accesses each texture layout allows, for the layouts no other
/// contains (the specification's "Layout Access Compatibility", a direct
/// queue's): COMMON (SHADER_RESOURCE, COPY_DEST, COPY_SOURCE,
/// UNORDERED_ACCESS), GENERIC_READ (SHADER_RESOURCE, COPY_SOURCE,
/// DEPTH_STENCIL_READ, RESOLVE_SOURCE, SHADING_RATE_SOURCE), RENDER_TARGET,
/// DEPTH_STENCIL_WRITE (with DEPTH_STENCIL_READ), RESOLVE_DEST. The other
/// access bits are a buffer's, which has no layout.
const LAYOUTS: [u32; 5] = [0x80 | 0x400 | 0x800 | 0x10, 0x80 | 0x800 | 0x40 | 0x2000 | 0x10000, 0x8, 0x20 | 0x40, 0x1000];

/// The most groups a title call has (its batch holds 256), and records of
/// one kind (1,024).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

const GROUP_TEXTURE: u32 = 1;
const GROUP_BUFFER: u32 = 2;

/// `D3D12_BARRIER_GROUP` as the title builds it.
#[repr(C)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}

/// `D3D12_BUFFER_BARRIER`.
#[repr(C)]
struct BufferRecord {
    sync: [u32; 2],
    access: [u32; 2],
    resource: usize,
    offset: u64,
    size: u64,
}

/// `D3D12_TEXTURE_BARRIER`, with its `D3D12_BARRIER_SUBRESOURCE_RANGE`
/// (first mip, mips, first slice, slices, first plane, planes).
#[repr(C)]
struct TextureRecord {
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
    resource: usize,
    sub: [u32; 6],
    flags: u32,
    _pad: u32,
}
/// A texture barrier's first mip level when it names every subresource.
const ALL_SUBRESOURCES: u32 = u32::MAX;
const _: () = assert!(size_of::<Group>() == 16);
const _: () = assert!(size_of::<BufferRecord>() == 40);
const _: () = assert!(size_of::<TextureRecord>() == 64);
const _: () = assert!(size_of::<Global>() == size_of::<D3D12_GLOBAL_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<D3D12_TEXTURE_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<TextureRecord>());

/// A texture barrier on a host texture (`D3D12_TEXTURE_BARRIER`'s layout):
/// sync, access and layout before and after, the texture (borrowed: whoever
/// records the barrier holds it), the subresource range (an index with no
/// mip count, all of them for `u32::MAX`; or first mip, mips, first slice,
/// slices, first plane, planes) and the flags (1: discard).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Texture {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    pub(crate) layout: [u32; 2],
    resource: *mut core::ffi::c_void,
    pub(crate) sub: [u32; 6],
    flags: u32,
}

/// Every subresource of a texture, as a barrier's range.
pub(crate) const WHOLE: [u32; 6] = [ALL_SUBRESOURCES, 0, 0, 0, 0, 0];

/// The title layouts in which the title writes a texture (target,
/// unordered access, depth write, copy and resolve destination, the direct
/// queue's of these): a list whose entry takes a texture to one names it
/// as written for the order between the host queues
/// (`crate::host::HostList::stated`).
fn written_layout(layout: u32) -> bool {
    matches!(layout, 2 | 3 | 4 | 8 | 10 | 20 | 23)
}

/// One side of a title texture entry on the host: the layout, access and
/// sync of the title's `(layout, access, sync)` (the module's notes say why
/// each). `depth_unordered`: the texture is a depth texture the title also
/// asks unordered access for.
fn side(layout: u32, access: u32, sync: u32, depth_unordered: bool) -> (u32, u32, u32) {
    // (ALL names every stage: no other bit goes with it. NONE goes with no
    // access.)
    let with_copy = |sync: u32| if sync & SYNC_ALL != 0 || sync == SYNC_NONE { sync } else { sync | SYNC_COPY };
    let (layout, access, sync) = match layout {
        LAYOUT_DISPLAYED => (LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL),
        l if is_uav_layout(l) && depth_unordered => {
            if access == ACCESS_NO_ACCESS {
                (LAYOUT_COMMON, access, sync)
            } else {
                (LAYOUT_COMMON, ACCESS_COMMON, with_copy(sync))
            }
        }
        LAYOUT_SHADER_RESOURCE | LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => {
            let layout = if layout == LAYOUT_SHADER_RESOURCE { LAYOUT_GENERIC_READ } else { layout };
            if access != ACCESS_NO_ACCESS && access & ACCESS_SHADER_RESOURCE != 0 {
                (layout, access | ACCESS_COPY_SOURCE, with_copy(sync))
            } else {
                (layout, access, sync)
            }
        }
        _ => (layout, access, sync),
    };
    // The enhanced-barrier spec requires NONE to pair with NO_ACCESS and
    // ALL to stand alone. Widen malformed title scopes conservatively.
    let sync = if sync & SYNC_ALL != 0 {
        SYNC_ALL
    } else if sync == SYNC_NONE && access != ACCESS_NO_ACCESS {
        SYNC_ALL
    } else {
        sync
    };
    (layout, access, sync)
}

/// The layout a title texture's host texture is made in for the layout the
/// title creates it with ([`side`]'s; a texture the title creates in no
/// layout, a member of its alias pool, in the common one: the first
/// barrier that names it leaves UNDEFINED, which any layout may be left
/// as).
pub(crate) fn made_in(layout: u32, depth_unordered: bool) -> u32 {
    match side(layout, ACCESS_COMMON, SYNC_ALL, depth_unordered).0 {
        LAYOUT_UNDEFINED => LAYOUT_COMMON,
        layout => layout,
    }
}

/// A legacy resource state the title creates a texture in, as the layout
/// the enhanced barriers specification gives a texture created in it.
pub(crate) fn state_layout(state: u32) -> u32 {
    match crate::host::texture_state(state) {
        0 => LAYOUT_COMMON,
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        0x20 => LAYOUT_DEPTH_STENCIL_READ,
        0x40 | 0x80 | 0xc0 => LAYOUT_SHADER_RESOURCE,
        0x400 => LAYOUT_COPY_DEST,
        0x800 => LAYOUT_COPY_SOURCE,
        0x1000 => LAYOUT_RESOLVE_DEST,
        0x2000 => LAYOUT_RESOLVE_SOURCE,
        0x100_0000 => LAYOUT_SHADING_RATE_SOURCE,
        // Several read states together: with the depth read, the direct
        // queue's (every host queue is one), which holds it.
        state if state & 0x20 != 0 => LAYOUT_DIRECT_GENERIC_READ,
        _ => LAYOUT_GENERIC_READ,
    }
}

/// Whether a texture in host layout `layout` may be used with `access`
/// (one of COPY_SOURCE, COPY_DEST, SHADER_RESOURCE) with no change of
/// layout, by the specification's table of the accesses each layout is
/// compatible with.
fn holds(layout: u32, access: u32) -> bool {
    match access {
        ACCESS_SHADER_RESOURCE => matches!(layout, 0 | 1 | 6 | 18 | 19 | 21),
        ACCESS_COPY_SOURCE => matches!(layout, 0 | 1 | 7 | 18 | 19 | 22),
        ACCESS_COPY_DEST => matches!(layout, 0 | 8 | 18 | 23),
        _ => false,
    }
}

/// The texture barriers that take host texture `texture` of a title
/// texture, at a submission (ahead of or behind its lists: the layouts it
/// has are those of the lists submitted, `HostTexture::layouts`), to a
/// layout in which a list of the layer's may use it with `access`
/// ([`ACCESS_COPY_SOURCE`], [`ACCESS_COPY_DEST`] or, for a shader of the
/// layer's that reads it, [`ACCESS_SHADER_RESOURCE`]), and those that take
/// it back: none for a subresource whose layout holds the access. One in
/// no layout (the title's last barrier left it UNDEFINED) is taken from
/// and back to UNDEFINED with no access, as the specification asks.
pub(crate) fn bracket(texture: &crate::resource::HostTexture, access: u32) -> (Vec<Texture>, Vec<Texture>) {
    let mut there = Vec::new();
    let mut back = Vec::new();
    for (sub, layout) in texture.layouts() {
        if holds(layout, access) {
            continue;
        }
        let [to, from] = around(&texture.texture, sub, layout, access);
        there.push(to);
        back.push(from);
    }
    #[cfg(feature = "diagnostics")]
    stats::add(stats::BRACKETS, there.len() as u64);
    (there, back)
}

/// Maps a D3D12 enhanced texture layout to the exact `(sync, access)` pair
/// compatible with it (when `LARP_SCOPED_BARRIERS_V2=1`), avoiding
/// `SYNC_ALL / ACCESS_COMMON` full-pipeline drains on known layouts such as
/// `RENDER_TARGET`, `UNORDERED_ACCESS`, `DEPTH_STENCIL_WRITE`, and
/// `SHADER_RESOURCE`. Only `LAYOUT_COMMON` / `DIRECT_QUEUE_COMMON` /
/// `LAYOUT_DISPLAYED` / unknown layouts conservatively retain `SYNC_ALL`.
fn layout_sync_access(layout: u32) -> (u32, u32) {
    match layout {
        LAYOUT_UNDEFINED => (SYNC_NONE, ACCESS_NO_ACCESS),
        LAYOUT_RENDER_TARGET => (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET),
        l if is_uav_layout(l) => (SYNC_ALL_SHADING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS),
        LAYOUT_DEPTH_STENCIL_WRITE => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ),
        LAYOUT_DEPTH_STENCIL_READ => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ),
        LAYOUT_SHADER_RESOURCE | 21 => (SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE),
        LAYOUT_COPY_SOURCE | 22 => (SYNC_COPY, ACCESS_COPY_SOURCE),
        LAYOUT_COPY_DEST | 23 => (SYNC_COPY, ACCESS_COPY_DEST),
        LAYOUT_RESOLVE_SOURCE => (SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE),
        LAYOUT_RESOLVE_DEST => (SYNC_RESOLVE, ACCESS_RESOLVE_DEST),
        LAYOUT_SHADING_RATE_SOURCE => (SYNC_PIXEL_SHADING, ACCESS_SHADING_RATE_SOURCE),
        LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => {
            (SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL | SYNC_COPY | SYNC_RESOLVE, ACCESS_COMMON)
        }
        _ => (SYNC_ALL, ACCESS_COMMON),
    }
}

/// Pure helper for [`around`], parameterized by `v2` (`LARP_SCOPED_BARRIERS_V2`)
/// so unit tests can assert every layout's narrowed and legacy barrier fields.
fn around_for(resource: *mut core::ffi::c_void, sub: [u32; 6], layout: u32, access: u32, v2: bool) -> [Texture; 2] {
    let (to, used) = match access {
        ACCESS_COPY_DEST => (LAYOUT_COPY_DEST, SYNC_COPY),
        ACCESS_SHADER_RESOURCE => (LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING),
        _ => (LAYOUT_COPY_SOURCE, SYNC_COPY),
    };
    // (UNDEFINED holds no access, and is left and entered with no sync.)
    let (sync, held) = if v2 {
        layout_sync_access(layout)
    } else if layout == LAYOUT_UNDEFINED {
        (SYNC_NONE, ACCESS_NO_ACCESS)
    } else {
        (SYNC_ALL, ACCESS_COMMON)
    };
    [
        Texture { sync: [sync, used], access: [held, access], layout: [layout, to], resource, sub, flags: 0 },
        Texture { sync: [used, sync], access: [access, held], layout: [to, layout], resource, sub, flags: 0 },
    ]
}

/// The two barriers that take the subresources `sub` of `texture` from
/// `layout` to the layout of `access` ([`ACCESS_COPY_SOURCE`],
/// [`ACCESS_COPY_DEST`] or [`ACCESS_SHADER_RESOURCE`]) and back.
pub(crate) fn around(texture: &ID3D12Resource, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    use windows::core::Interface;
    around_for(texture.as_raw(), sub, layout, access, scoped_barriers_v2())
}

/// Diagnostics (the pass recorder's and the capture's copies inside a
/// title list): the two barriers around a copy out of the first
/// subresource of title texture `texture` where a command of the title's
/// in the list just used it with legacy state `last`
/// (`crate::host::HostList::last_use`), by the layout that use needs: a
/// target's, an unordered access view's, a written depth plane's. None
/// where the layout holds the copy's read: any use that reads the texture
/// through a shader's view ([`side`]), and unordered access to a depth
/// texture, which is its twin's. (Not told apart: a depth view that
/// writes the stencil plane alone, which has the depth plane in a read
/// layout; a depth view that writes no plane and is not sampled, whose
/// layout, DEPTH_STENCIL_READ, does not hold the copy's read.)
#[cfg(feature = "diagnostics")]
pub(crate) fn read_first(texture: &ID3D12Resource, last: u32, depth: bool) -> Option<[Texture; 2]> {
    let layout = match last {
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 if !depth => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        _ => return None,
    };
    Some(around(texture, [0, 0, 0, 0, 0, 0], layout, ACCESS_COPY_SOURCE))
}

fn is_common_layout(layout: u32) -> bool {
    matches!(layout, LAYOUT_UNDEFINED | LAYOUT_COMMON | 18 | LAYOUT_DISPLAYED)
}

fn legacy_layout_state(layout: u32) -> D3D12_RESOURCE_STATES {
    match layout {
        LAYOUT_UNDEFINED | LAYOUT_COMMON | 18 | LAYOUT_DISPLAYED => D3D12_RESOURCE_STATE_COMMON,
        LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => D3D12_RESOURCE_STATE_GENERIC_READ,
        LAYOUT_RENDER_TARGET => D3D12_RESOURCE_STATE_RENDER_TARGET,
        l if is_uav_layout(l) => D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        LAYOUT_DEPTH_STENCIL_WRITE => D3D12_RESOURCE_STATE_DEPTH_WRITE,
        LAYOUT_DEPTH_STENCIL_READ => D3D12_RESOURCE_STATE_DEPTH_READ,
        LAYOUT_SHADER_RESOURCE | 21 => D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
        LAYOUT_COPY_SOURCE | 22 => D3D12_RESOURCE_STATE_COPY_SOURCE,
        LAYOUT_COPY_DEST | 23 => D3D12_RESOURCE_STATE_COPY_DEST,
        LAYOUT_RESOLVE_SOURCE => D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
        LAYOUT_RESOLVE_DEST => D3D12_RESOURCE_STATE_RESOLVE_DEST,
        LAYOUT_SHADING_RATE_SOURCE => D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE,
        _ => D3D12_RESOURCE_STATE_COMMON,
    }
}

/// Converts enhanced [`Texture`] barriers whose source layout is already
/// `COMMON` (the only source layout D3D12 allows into a legacy `ResourceBarrier`)
/// when `list` does not implement `ID3D12GraphicsCommandList7`. Any barrier
/// starting from a non-`COMMON` enhanced layout cannot be legally expressed as a
/// legacy transition and is counted in `skipped_non_common`.
fn legacy_texture_transitions(
    barriers: &[Texture],
) -> (Vec<(*mut core::ffi::c_void, u32, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>, usize) {
    let mut out = Vec::with_capacity(barriers.len());
    let mut skipped_non_common = 0usize;
    for b in barriers {
        if !is_common_layout(b.layout[0]) {
            skipped_non_common += 1;
            continue;
        }
        let before = D3D12_RESOURCE_STATE_COMMON;
        let after = legacy_layout_state(b.layout[1]);
        if before == after {
            continue;
        }
        let subresource = if b.sub[0] == ALL_SUBRESOURCES {
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES
        } else {
            b.sub[0]
        };
        out.push((b.resource, subresource, before, after));
    }
    (out, skipped_non_common)
}

/// Returns whether all `barriers` can be legally encoded as legacy
/// `ResourceBarrier` transitions when `ID3D12GraphicsCommandList7` is missing
/// (i.e. none originate from a non-`COMMON` enhanced layout).
pub(crate) fn can_record_legacy_textures(barriers: &[Texture]) -> bool {
    legacy_texture_transitions(barriers).1 == 0
}

/// One `Barrier` call of the texture barriers `barriers` into `list`, a
/// list of the layer's own (nothing for none). Falls back to legacy
/// `ResourceBarrier` transitions only when all barriers start from `COMMON` if
/// `list` has no `ID3D12GraphicsCommandList7`; returns `false` without emitting
/// invalid D3D12 barriers if any non-`COMMON` enhanced layout cannot be converted.
#[must_use]
pub(crate) fn record_textures(list: &ID3D12GraphicsCommandList, barriers: &[Texture]) -> bool {
    if barriers.is_empty() {
        return true;
    }
    if let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() {
        record(&list7, &[], barriers);
        return true;
    }
    let (transitions, skipped_non_common) = legacy_texture_transitions(barriers);
    if skipped_non_common > 0 {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::error!(
                skipped_non_common,
                "barriers: command list has no ID3D12GraphicsCommandList7; cannot convert non-COMMON enhanced texture transitions"
            );
        }
        return false;
    }
    if transitions.is_empty() {
        return true;
    }
    let legacy: Vec<D3D12_RESOURCE_BARRIER> = transitions
        .into_iter()
        .map(|(resource, subresource, before, after)| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: borrowed `ID3D12Resource` pointer kept live by caller;
                    // `ManuallyDrop` ensures the barrier never calls `Release`.
                    pResource: unsafe { std::mem::transmute_copy(&resource) },
                    Subresource: subresource,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        })
        .collect();
    // SAFETY: `list` is an open host command list and all borrowed resources stay alive.
    unsafe { list.ResourceBarrier(&legacy) };
    true
}

/// Pure helper for [`depth_written`], parameterized by `v2`
/// (`LARP_SCOPED_BARRIERS_V2`). When `v2` is true, narrows the entry side from
/// `SYNC_ALL` to `SYNC_COPY | SYNC_DEPTH_STENCIL | SYNC_ALL_SHADING` (covering
/// the immediately preceding twin copy plus any earlier depth/shader access
/// without draining unrelated RT/RTAS pipelines), while keeping the exit side
/// conservatively `SYNC_ALL`.
fn depth_written_for(resource: *mut core::ffi::c_void, v2: bool) -> [Texture; 2] {
    let (common, write) = (LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE);
    let entry_sync = if v2 { SYNC_COPY | SYNC_DEPTH_STENCIL | SYNC_ALL_SHADING } else { SYNC_ALL };
    [
        Texture {
            sync: [entry_sync, SYNC_DEPTH_STENCIL],
            access: [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [common, write],
            resource,
            sub: WHOLE,
            flags: 0,
        },
        Texture {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
            layout: [write, common],
            resource,
            sub: WHOLE,
            flags: 0,
        },
    ]
}

/// The barriers that take the whole of a depth texture from the common
/// layout to DEPTH_STENCIL_WRITE and back: around the pass that draws a
/// depth plane's twin into the plane (`crate::host::HostList::twin_out`),
/// where an entry takes the whole texture out of UNORDERED_ACCESS.
pub(crate) fn depth_written(texture: &crate::resource::HostTexture) -> [Texture; 2] {
    use windows::core::Interface;
    depth_written_for(texture.texture.as_raw(), scoped_barriers_v2())
}

/// A global barrier: sync before and after, access before and after
/// (`D3D12_GLOBAL_BARRIER`'s layout).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Global {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
}

/// What a group of an unknown type or an entry with a value outside the
/// title's mappings becomes: everything before, everything after.
pub(crate) const FULL: Global = Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] };

impl Global {
    /// Whether what follows it reads indirect arguments behind it: SyncAfter
    /// covers execute-indirect and AccessAfter names indirect arguments or
    /// any access (the test vkd3d-proton makes,
    /// `d3d12_barrier_invalidates_indirect_arguments`).
    pub(crate) fn orders_indirect(&self) -> bool {
        self.sync[1] & (SYNC_ALL | SYNC_EXECUTE_INDIRECT) != 0
            && (self.access[1] == ACCESS_COMMON || self.access[1] & ACCESS_INDIRECT_ARGUMENT != 0)
    }

    /// Whether D3D12 takes its access pair in a global barrier. A global
    /// barrier changes no texture's layout, so it "may not be used in
    /// transitions that otherwise would require a layout change"
    /// (Microsoft's D3D12EnhancedBarriers.md, "Global Barriers"; the debug
    /// layer's id 1331, and the list does not close): the accesses a
    /// texture can be given, before and after together, must be ones a
    /// single layout allows ([`LAYOUTS`]; that this is the runtime's test
    /// is read from its two refusals, DEPTH_STENCIL_WRITE to
    /// SHADER_RESOURCE and the rule for COMMON, not from the
    /// specification). Any access before (COMMON) goes with any after
    /// alone, and NO_ACCESS is no global barrier's.
    fn global_takes(&self) -> bool {
        let [before, after] = self.access;
        if before == ACCESS_COMMON || after == ACCESS_COMMON {
            return after == ACCESS_COMMON && before != ACCESS_NO_ACCESS;
        }
        if before == ACCESS_NO_ACCESS || after == ACCESS_NO_ACCESS {
            return false;
        }
        let textures = (before | after) & LAYOUTS.iter().fold(0, |all, l| all | l);
        LAYOUTS.iter().any(|layout| textures & !layout == 0)
    }

    /// Whether its values are in the image of the title's mappings.
    fn known(&self) -> bool {
        let access = |a: u32| a == ACCESS_NO_ACCESS || a & !ACCESS_IMAGE == 0;
        self.sync.iter().all(|&s| s & !SYNC_IMAGE == 0) && self.access.iter().all(|&a| access(a))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn text(&self) -> String {
        format!(
            "sync {}>{} access {}>{}",
            sync_name(self.sync[0]),
            sync_name(self.sync[1]),
            access_name(self.access[0]),
            access_name(self.access[1])
        )
    }
}

#[cfg(feature = "diagnostics")]
const SYNC_NAMES: [(u32, &str); 19] = [
    (0x1, "ALL"),
    (0x2, "DRAW"),
    (0x4, "INDEX_INPUT"),
    (0x8, "VERTEX_SHADING"),
    (0x10, "PIXEL_SHADING"),
    (0x20, "DEPTH_STENCIL"),
    (0x40, "RENDER_TARGET"),
    (0x80, "COMPUTE_SHADING"),
    (0x100, "RAYTRACING"),
    (0x200, "COPY"),
    (0x400, "RESOLVE"),
    (0x800, "EXECUTE_INDIRECT"),
    (0x1000, "ALL_SHADING"),
    (0x2000, "NON_PIXEL_SHADING"),
    (0x4000, "EMIT_RTAS_POSTBUILD_INFO"),
    (0x8000, "CLEAR_UAV"),
    (0x80_0000, "BUILD_RTAS"),
    (0x100_0000, "COPY_RTAS"),
    (0x8000_0000, "SPLIT"),
];

#[cfg(feature = "diagnostics")]
const ACCESS_NAMES: [(u32, &str); 18] = [
    (0x1, "VERTEX_BUFFER"),
    (0x2, "CONSTANT_BUFFER"),
    (0x4, "INDEX_BUFFER"),
    (0x8, "RENDER_TARGET"),
    (0x10, "UNORDERED_ACCESS"),
    (0x20, "DEPTH_STENCIL_WRITE"),
    (0x40, "DEPTH_STENCIL_READ"),
    (0x80, "SHADER_RESOURCE"),
    (0x100, "STREAM_OUTPUT"),
    (0x200, "INDIRECT_ARGUMENT"),
    (0x400, "COPY_DEST"),
    (0x800, "COPY_SOURCE"),
    (0x1000, "RESOLVE_DEST"),
    (0x2000, "RESOLVE_SOURCE"),
    (0x4000, "RTAS_READ"),
    (0x8000, "RTAS_WRITE"),
    (0x1_0000, "SHADING_RATE_SOURCE"),
    (0x8000_0000, "NO_ACCESS"),
];

/// The names of the bits of `value`, joined by `|`; bits without a name in
/// hex; `zero` for none.
#[cfg(feature = "diagnostics")]
fn bit_names(value: u32, names: &[(u32, &str)], zero: &str) -> String {
    if value == 0 {
        return zero.to_owned();
    }
    let mut text = String::new();
    let mut left = value;
    for &(bit, name) in names {
        if value & bit != 0 {
            if !text.is_empty() {
                text.push('|');
            }
            text.push_str(name);
            left &= !bit;
        }
    }
    if left != 0 {
        if !text.is_empty() {
            text.push('|');
        }
        text.push_str(&format!("{left:#x}"));
    }
    text
}

#[cfg(feature = "diagnostics")]
fn sync_name(sync: u32) -> String {
    bit_names(sync, &SYNC_NAMES, "NONE")
}

#[cfg(feature = "diagnostics")]
fn access_name(access: u32) -> String {
    bit_names(access, &ACCESS_NAMES, "COMMON")
}

#[cfg(feature = "diagnostics")]
fn layout_name(layout: u32) -> String {
    if layout == u32::MAX { "UNDEFINED".to_owned() } else { layout.to_string() }
}

/// What a title call states, read.
#[derive(Default)]
pub(crate) struct Read {
    /// Entries kept, as global barriers, in the title's order.
    pub(crate) kept: Vec<Global>,
    /// Entries dropped: SyncBefore NONE; SyncAfter NONE (SyncBefore not).
    pub(crate) dropped: [u32; 2],
    /// Whether a kept entry orders execute-indirect after it
    /// ([`Global::orders_indirect`]).
    pub(crate) orders_indirect: bool,
    /// Kept entries given the clamp's read ([`Read::widen`]).
    widened: u32,
    /// Kept entries given any access ([`Read::host_access`]).
    any_access: u32,
    /// The call's texture entries as barriers on the host textures, in the
    /// title's order ([`Read::texture`]), and the host textures they
    /// borrow.
    textures: Vec<Texture>,
    copies: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    /// What each of `textures` says of its texture to the list
    /// (`crate::host::HostList::stated`): its place in `copies`, and
    /// whether the entry goes to a layout the title writes it in.
    says: Vec<(usize, bool)>,
    /// The entries that take a depth texture with a colour twin into
    /// UNORDERED_ACCESS (true) or out of it: the texture's place in
    /// `copies`, its twin and the entry's subresource range. The twin is
    /// given what the depth texture holds behind the first kind, the depth
    /// texture what the twin holds ahead of the second (not where the
    /// other layout is UNDEFINED: nothing is held).
    twins: Vec<(bool, usize, std::sync::Arc<crate::resource::Twin>, [u32; 6])>,
    /// Texture entries whose texture has no host texture (the host refused
    /// it): not passed.
    refused: u32,
    /// Single-entry cache of the last resolved texture in this call so
    /// consecutive subresource/mip barriers on the same texture skip repeated
    /// `host_side` / `copies` / `depth_and_unordered` lookups.
    last_tex: Option<(usize, usize, *mut std::ffi::c_void, bool, Option<std::sync::Arc<crate::resource::Twin>>)>,
    /// Diagnostics: what the call's texture entries that name a whole
    /// texture state of its layout, one entry a texture in the title's
    /// order: the resource and the layout its last entry goes to; and the
    /// textures of the entries that name a range ([`stated`]).
    #[cfg(feature = "diagnostics")]
    told: Vec<(usize, u32)>,
    #[cfg(feature = "diagnostics")]
    ranged_named: Vec<usize>,
}

/// The groups of a title call `(count, groups)`, read into `read` (emptied
/// first). A group of an unknown type or with a record count outside
/// 1..=1024, a call of more than 256 groups, and an entry with a value
/// outside the title's mappings, become [`FULL`] (counted).
pub(crate) fn read(count: u32, groups: *const u8, read: &mut Read) {
    read.kept.clear();
    read.dropped = [0; 2];
    read.orders_indirect = false;
    read.widened = 0;
    read.any_access = 0;
    read.textures.clear();
    read.copies.clear();
    read.says.clear();
    read.twins.clear();
    read.refused = 0;
    read.last_tex = None;
    #[cfg(feature = "diagnostics")]
    {
        read.told.clear();
        read.ranged_named.clear();
    }
    if groups.is_null() || count > MOST_GROUPS {
        #[cfg(feature = "diagnostics")]
        stats::add(stats::UNKNOWN_GROUPS, 1);
        read.keep(FULL);
    } else {
        // SAFETY: the title passes `count` groups.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        #[cfg(feature = "diagnostics")]
        let mut pairs = stats::PAIRS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let pairs = pairs.get_or_insert_with(Default::default);
        #[cfg(feature = "diagnostics")]
        let mut objects = stats::OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let objects = objects.get_or_insert_with(Default::default);
        for group in groups {
            if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
                #[cfg(feature = "diagnostics")]
                stats::add(stats::UNKNOWN_GROUPS, 1);
                read.keep(FULL);
                continue;
            }
            match group.kind {
                GROUP_BUFFER => {
                    // SAFETY: the group holds `count` buffer barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::BUFFER_ENTRIES, u64::from(group.count));
                    for r in records {
                        let g = Global { sync: r.sync, access: r.access };
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(g).or_insert(0) += 1;
                            *objects.entry(r.resource).or_insert(0) += 1;
                        }
                        read.take(g);
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: the group holds `count` texture barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::TEXTURE_ENTRIES, u64::from(group.count));
                    for r in records {
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(Global { sync: r.sync, access: r.access }).or_insert(0) += 1;
                            if r.sub[1] != 0 || r.sub[0] != ALL_SUBRESOURCES {
                                read.ranged_named.push(r.resource);
                            } else if let Some(t) = read.told.iter_mut().find(|t| t.0 == r.resource) {
                                t.1 = r.layout[1];
                            } else {
                                read.told.push((r.resource, r.layout[1]));
                            }
                        }
                        read.texture(r);
                    }
                }
                _ => {
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::UNKNOWN_GROUPS, 1);
                    read.keep(FULL);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        stats::add(stats::PASSED, read.kept.len() as u64);
        stats::add(stats::DROPPED_BEFORE, u64::from(read.dropped[0]));
        stats::add(stats::DROPPED_AFTER, u64::from(read.dropped[1]));
        stats::add(stats::CALLS, 1);
        stats::add(stats::TEXTURES_PASSED, read.textures.len() as u64);
        stats::add(stats::TEXTURES_REFUSED, u64::from(read.refused));
        if read.kept.is_empty() && read.textures.is_empty() {
            stats::add(stats::EMPTY_CALLS, 1);
        }
        if read.orders_indirect {
            stats::add(stats::CALLS_ORDERING_INDIRECT, 1);
        }
    }
}

impl Read {
    /// The kept entries that order execute-indirect after them also order
    /// the clamp's read of the record, a compute shader's (`crate::indirect`)
    /// that stands between them and the fetch: SyncAfter EXECUTE_INDIRECT gets
    /// COMPUTE_SHADING, AccessAfter INDIRECT_ARGUMENT gets SHADER_RESOURCE.
    /// (vkd3d-proton's mapping of the two has both already; D3D12 does not
    /// promise it.)
    fn widen(&mut self) {
        for g in &mut self.kept {
            let before = *g;
            if g.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
                g.sync[1] |= SYNC_COMPUTE_SHADING;
            }
            if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                g.access[1] |= ACCESS_SHADER_RESOURCE;
            }
            self.widened += u32::from(*g != before);
        }
    }

    /// The kept entries whose access pair D3D12 refuses in a global barrier
    /// ([`Global::global_takes`]: the title states them of one buffer)
    /// keep their syncs, which order, and either narrow cleanly when `v2` is
    /// enabled ([`narrow_global_access`]) or name any access before and after.
    fn host_access_for(&mut self, v2: bool) {
        for g in &mut self.kept {
            if !g.global_takes() {
                if v2 && let Some(narrowed) = narrow_global_access(*g) {
                    g.access = narrowed;
                } else {
                    g.access = [ACCESS_COMMON, ACCESS_COMMON];
                    self.any_access += 1;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        stats::add(stats::ANY_ACCESS, u64::from(self.any_access));
    }

    fn host_access(&mut self) {
        self.host_access_for(scoped_barriers_v2());
    }

    /// Removes duplicate and strictly subsumed global barriers in place before
    /// passing `self.kept` to `ID3D12GraphicsCommandList7::Barrier`. Never
    /// widens or merges distinct non-subsumed barriers.
    fn dedup_kept(&mut self) {
        if self.kept.len() <= 1 {
            return;
        }
        #[inline]
        fn sync_covers(wider: u32, narrower: u32) -> bool {
            wider & SYNC_ALL != 0 || (narrower & SYNC_ALL == 0 && (narrower & !wider) == 0)
        }
        #[inline]
        fn access_covers(wider: u32, narrower: u32) -> bool {
            narrower == ACCESS_NO_ACCESS
                || wider == ACCESS_COMMON
                || (wider != ACCESS_NO_ACCESS && narrower != ACCESS_COMMON && (narrower & !wider) == 0)
        }
        #[inline]
        fn subsumes(wider: Global, narrower: Global) -> bool {
            sync_covers(wider.sync[0], narrower.sync[0])
                && sync_covers(wider.sync[1], narrower.sync[1])
                && access_covers(wider.access[0], narrower.access[0])
                && access_covers(wider.access[1], narrower.access[1])
        }
        if self.kept.contains(&FULL) {
            self.kept.clear();
            self.kept.push(FULL);
            return;
        }
        let mut out = 0usize;
        for i in 0..self.kept.len() {
            let g = self.kept[i];
            if self.kept[..out].iter().any(|&k| subsumes(k, g)) {
                continue;
            }
            let mut w = 0usize;
            for r in 0..out {
                if !subsumes(g, self.kept[r]) {
                    self.kept[w] = self.kept[r];
                    w += 1;
                }
            }
            self.kept[w] = g;
            out = w + 1;
        }
        self.kept.truncate(out);
    }

    /// One texture entry of a group, as a barrier on the texture's host
    /// texture (made now if it is not: the module's notes), with what it
    /// says to the list and to the texture's twin.
    fn texture(&mut self, r: &TextureRecord) {
        use windows::core::Interface;
        let (at, raw, depth_unordered, twin) = if let Some((cached, at, raw, du, ref twin)) = self.last_tex
            && cached == r.resource
        {
            (at, raw, du, twin.clone())
        } else {
            let resource = r.resource as crate::object::This;
            let Some((copy, twin)) = (!resource.is_null()).then(|| crate::resource::host_side(resource)).flatten()
            else {
                self.refused += 1;
                return;
            };
            // A texture of the layer's own (an object at a loaded handle,
            // `crate::resource::HostTexture::rest`): its uses move it.
            if copy.rest().is_some() {
                return;
            }
            let depth_unordered = crate::resource::depth_and_unordered(resource);
            let raw = copy.texture.as_raw();
            let at = match self.copies.iter().position(|c| std::sync::Arc::ptr_eq(c, &copy)) {
                Some(at) => at,
                None => {
                    self.copies.push(copy);
                    self.copies.len() - 1
                }
            };
            self.last_tex = Some((r.resource, at, raw, depth_unordered, twin.clone()));
            (at, raw, depth_unordered, twin)
        };
        let [before, after] = [0, 1].map(|i| side(r.layout[i], r.access[i], r.sync[i], depth_unordered));
        if let Some(twin) = twin {
            // The shaders' unordered access is the twin's, a texture the
            // entry does not name: its sync and access also as a global
            // barrier, which orders the twin's writes and reads as the
            // entry orders the depth texture's.
            if let Some(g) = twin_global_for(r.layout, r.sync, r.access, scoped_barriers_v2()) {
                self.take(g);
            }
            let [from, to] = r.layout;
            if is_uav_layout(to) && !is_uav_layout(from) && from != LAYOUT_UNDEFINED {
                self.twins.push((true, at, twin, r.sub));
            } else if is_uav_layout(from) && !is_uav_layout(to) && to != LAYOUT_UNDEFINED {
                self.twins.push((false, at, twin, r.sub));
            }
        }
        self.textures.push(Texture {
            sync: [before.2, after.2],
            access: [before.1, after.1],
            layout: [before.0, after.0],
            resource: raw,
            sub: r.sub,
            flags: r.flags,
        });
        self.says.push((at, written_layout(r.layout[1])));
    }

    fn keep(&mut self, g: Global) {
        self.orders_indirect |= g.orders_indirect();
        self.kept.push(g);
    }

    /// One entry of a group: kept, dropped, or made [`FULL`], parameterized by
    /// `v2` (`LARP_SCOPED_BARRIERS_V2`).
    fn take_for(&mut self, g: Global, v2: bool) {
        if !g.known() {
            #[cfg(feature = "diagnostics")]
            stats::add(stats::UNKNOWN_VALUES, 1);
            self.keep(FULL);
        } else if g.sync[0] == SYNC_NONE {
            self.dropped[0] += 1;
        } else if g.sync[1] == SYNC_NONE {
            self.dropped[1] += 1;
        } else if v2 && is_redundant_rar(g) {
            self.dropped[1] += 1;
        } else {
            self.keep(g);
        }
    }

    /// One entry of a group: kept, dropped, or made [`FULL`].
    fn take(&mut self, g: Global) {
        self.take_for(g, scoped_barriers_v2());
    }
}

/// The ops line of a title call `(count, groups)` that [`read`] read into
/// `read`: each entry in the title's order, then what was kept, and what the
/// host was given (`recorded`).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(count: u32, groups: *const u8, read: &Read, recorded: &str) -> String {
    let mut text = String::from("title barriers:");
    if groups.is_null() || count > MOST_GROUPS {
        text.push_str(&format!(" {count} groups at {groups:?}: not read"));
    } else {
        // SAFETY: as in `read`.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        let mut first = true;
        for group in groups {
            let mut entry = |s: String| {
                text.push_str(if first { " " } else { "; " });
                text.push_str(&s);
                first = false;
            };
            match group.kind {
                _ if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS => {
                    entry(format!("group of type {} with {} records: not read", group.kind, group.count))
                }
                GROUP_BUFFER => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    for r in records {
                        let range = if (r.offset, r.size) == (0, u64::MAX) {
                            String::new()
                        } else {
                            format!(" range {:#x}+{:#x}", r.offset, r.size)
                        };
                        entry(format!(
                            "buffer {:#x}{range} {}",
                            r.resource,
                            Global { sync: r.sync, access: r.access }.text()
                        ));
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    for r in records {
                        let s = r.sub;
                        entry(format!(
                            "texture {:#x} sub {}+{} {}+{} plane {}+{} {} layout {}>{} flags {:#x}",
                            r.resource,
                            s[0],
                            s[1],
                            s[2],
                            s[3],
                            s[4],
                            s[5],
                            Global { sync: r.sync, access: r.access }.text(),
                            layout_name(r.layout[0]),
                            layout_name(r.layout[1]),
                            r.flags
                        ));
                    }
                }
                kind => entry(format!("group of unknown type {kind} with {} records", group.count)),
            }
        }
    }
    let widened = if read.widened > 0 {
        format!(" ({} given COMPUTE_SHADING / SHADER_RESOURCE for the clamp's read)", read.widened)
    } else {
        String::new()
    };
    let widened = if read.any_access > 0 {
        format!("{widened} ({} given any access: pairs no global barrier takes)", read.any_access)
    } else {
        widened
    };
    text.push_str(&format!(
        " -> {} global{widened}, {} dropped (SyncBefore NONE {}, SyncAfter NONE {}){}; {recorded}",
        read.kept.len(),
        read.dropped[0] + read.dropped[1],
        read.dropped[0],
        read.dropped[1],
        if read.orders_indirect { ", orders execute-indirect" } else { "" },
    ));
    text
}

/// A wait of the layer's own: what follows it, and why.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// After the clamp's dispatch, before the executions read its scratch
    /// (`crate::indirect`).
    ClampAfter,
    /// Before a buffer-only copy on the card (`crate::list` `copy_owned` and
    /// `owned_footprint_source`): may use a scoped barrier that does not drain
    /// `RENDER_TARGET` or `DEPTH_STENCIL` pipelines (`LARP_SCOPED_COPY_BARRIER`).
    BufferCopyBefore,
    /// Between the two copies through a list buffer of `copy_owned`.
    CopyBetween,
    /// After a buffer-only copy on the card (`crate::list` `copy_owned` and
    /// `crate::passrec` constant copies).
    BufferCopyAfter,
    /// Before a texture-involved copy on the card (`crate::list` `read_back`
    /// `CopyTextureRegion`): always keeps full `SYNC_ALL` because the source
    /// texture may have just been written by `RENDER_TARGET`/`DEPTH_STENCIL`.
    TextureCopyBefore,
    /// After a texture-involved copy on the card (`crate::list` `read_back`
    /// `CopyTextureRegion`): always keeps full `SYNC_ALL` to guard both buffer
    /// consumers and subsequent RT/DS writes to the source texture (WAR).
    TextureCopyAfter,
    /// Before the byte dump's copies (`LARP_DUMP_DRAW_BYTES`).
    #[cfg(feature = "diagnostics")]
    Dump,
}

/// Whether buffer-only copy waits (`Wait::BufferCopyBefore` / `Wait::BufferCopyAfter`)
/// narrow `SYNC_ALL` to buffer/shader/copy/RT stages so active `RENDER_TARGET` and
/// `DEPTH_STENCIL` work is not drained (`LARP_SCOPED_COPY_BARRIER`, default on).
/// Setting `LARP_SCOPED_COPY_BARRIER=0` restores legacy full `SYNC_ALL` waits for A/B testing.
pub(crate) fn scoped_copy_barriers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_SCOPED_COPY_BARRIER")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"));
        if !on {
            tracing::info!("barriers: LARP_SCOPED_COPY_BARRIER=0, falling back to full SYNC_ALL buffer copy waits");
        }
        on
    })
}

/// Whether the v7.3 barrier narrowing & batching optimizations are enabled
/// (`LARP_SCOPED_BARRIERS_V2`, default on). Setting `LARP_SCOPED_BARRIERS_V2=0`
/// restores the exact pre-v7.3 barrier behavior for instant A/B comparison.
pub(crate) fn scoped_barriers_v2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_SCOPED_BARRIERS_V2")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"));
        if !on {
            tracing::info!("barriers: LARP_SCOPED_BARRIERS_V2=0, falling back to pre-v7.3 barrier behavior");
        }
        on
    })
}

impl Wait {
    /// Pure helper for [`Wait::global`], parameterized by `scoped` and
    /// `raytracing` so unit tests can assert every mask bit deterministically.
    fn global_for(self, scoped: bool, raytracing: bool) -> Global {
        let buffer_sync = || {
            let mut sync = SYNC_ALL_SHADING
                | SYNC_COMPUTE_SHADING
                | SYNC_COPY
                | SYNC_INDEX_INPUT
                | SYNC_EXECUTE_INDIRECT
                | SYNC_CLEAR_UAV;
            if raytracing {
                sync |= SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS;
            }
            sync
        };
        let buffer_access = || {
            let mut access = ACCESS_VERTEX_BUFFER
                | ACCESS_CONSTANT_BUFFER
                | ACCESS_INDEX_BUFFER
                | ACCESS_UNORDERED_ACCESS
                | ACCESS_SHADER_RESOURCE
                | ACCESS_INDIRECT_ARGUMENT
                | ACCESS_COPY_DEST
                | ACCESS_COPY_SOURCE;
            if raytracing {
                access |= ACCESS_RTAS_READ | ACCESS_RTAS_WRITE;
            }
            access
        };
        match self {
            Wait::ClampAfter => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
            },
            Wait::BufferCopyBefore if scoped => Global {
                sync: [buffer_sync(), SYNC_COPY],
                access: [buffer_access(), ACCESS_COPY_SOURCE | ACCESS_COPY_DEST],
            },
            Wait::BufferCopyBefore | Wait::TextureCopyBefore => {
                Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] }
            }
            Wait::CopyBetween => Global { sync: [SYNC_COPY, SYNC_COPY], access: [ACCESS_COPY_SOURCE, ACCESS_COPY_DEST] },
            Wait::BufferCopyAfter if scoped => Global {
                sync: [SYNC_COPY, buffer_sync()],
                access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, buffer_access()],
            },
            Wait::BufferCopyAfter | Wait::TextureCopyAfter => {
                Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] }
            }
            #[cfg(feature = "diagnostics")]
            Wait::Dump => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
        }
    }

    /// The global barrier it is: from the accesses that may have written
    /// what follows reads, to the access that follows.
    /// - After the clamp: its compute writes before; the fetch after.
    /// - Before a buffer copy: buffer-producing stages (never draining
    ///   `RENDER_TARGET`/`DEPTH_STENCIL` when `LARP_SCOPED_COPY_BARRIER=1`);
    ///   the copy after.
    /// - Before a texture copy: full `SYNC_ALL` before; the copy after.
    /// - Between the two copies through a list buffer: the first copy's
    ///   read of a range the second writes.
    /// - After a buffer copy: copy reads and writes before (preserving WAR);
    ///   buffer-consuming/producing stages after.
    /// - After a texture copy: copy reads and writes before; anything after.
    /// - Before the dump's copies: anything before; the copies after.
    ///
    /// A global barrier whose access before is any (COMMON) has any after:
    /// D3D12 refuses another (the list does not close; vkd3d-proton takes
    /// it), so such a wait names what follows by its sync.
    fn global(self) -> Global {
        self.global_for(scoped_copy_barriers(), crate::rt::active())
    }

    #[cfg(feature = "diagnostics")]
    fn name(self) -> &'static str {
        match self {
            Wait::ClampAfter => "after a clamp",
            Wait::BufferCopyBefore => "before a buffer copy on the card",
            Wait::CopyBetween => "between the copies through a list buffer",
            Wait::BufferCopyAfter => "after a buffer copy on the card",
            Wait::TextureCopyBefore => "before a texture copy on the card",
            Wait::TextureCopyAfter => "after a texture copy on the card",
            Wait::Dump => "before the dump's copies of the draw above",
        }
    }

    #[cfg(feature = "diagnostics")]
    fn site(self) -> usize {
        match self {
            Wait::ClampAfter => stats::SITE_CLAMP_AFTER,
            Wait::BufferCopyBefore | Wait::TextureCopyBefore => stats::SITE_COPY_BEFORE,
            Wait::CopyBetween => stats::SITE_COPY_BETWEEN,
            Wait::BufferCopyAfter | Wait::TextureCopyAfter => stats::SITE_COPY_AFTER,
            Wait::Dump => stats::SITE_DUMP,
        }
    }
}

/// Records the wait `wait` of the layer's own into `list`: its global
/// barrier ([`Wait::global`]).
pub(crate) fn wait(list: &HostList, wait: Wait) {
    #[cfg(feature = "diagnostics")]
    {
        let line = || format!("wait (ours, {}): global {}", wait.name(), wait.global().text());
        if wait == Wait::Dump {
            // (Not the dump's draw's number for what follows.)
            crate::capture::keep_last_op(|| list.note_op(line));
        } else {
            list.note_op(line);
        }
        recorded(list, wait.site());
    }
    #[cfg(feature = "diagnostics")]
    crate::passes::by(wait.site());
    list.mark_gpu_commands();
    record(&list.list7, &[wait.global()], &[]);
}

/// Whether `rt.rs` uses narrowed Enhanced `ID3D12GraphicsCommandList7::Barrier`
/// calls and dead-barrier elimination (`LARP_RT_ENHANCED_BARRIERS`, default on).
/// Setting `LARP_RT_ENHANCED_BARRIERS=0` restores the exact legacy `uav_barrier()`
/// path for instant A/B comparison.
pub(crate) fn rt_enhanced_barriers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_RT_ENHANCED_BARRIERS")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"));
        if !on {
            tracing::info!("barriers: LARP_RT_ENHANCED_BARRIERS=0, falling back to legacy RT UAV barriers");
        }
        on
    })
}

/// Whether `host.rs` and `copyback/readbacks.rs` narrow internal null-resource
/// UAV barriers to Enhanced `D3D12_GLOBAL_BARRIER` (`LARP_HOST_ENHANCED_BARRIERS`).
/// Defaults to [`rt_enhanced_barriers`] when unset so `LARP_RT_ENHANCED_BARRIERS=0`
/// toggles both paths together unless explicitly overridden.
pub(crate) fn host_enhanced_barriers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("LARP_HOST_ENHANCED_BARRIERS") {
        Ok(v) => {
            let on = !matches!(v.trim(), "0" | "off" | "false" | "no");
            if !on {
                tracing::info!("barriers: LARP_HOST_ENHANCED_BARRIERS=0, falling back to legacy host UAV barriers");
            }
            on
        }
        Err(_) => rt_enhanced_barriers(),
    })
}

/// Records a single Enhanced `D3D12_BUFFER_BARRIER` spanning the whole buffer
/// (`Offset = 0, Size = u64::MAX`) on `list7`.
pub(crate) fn record_buffer(
    list7: &ID3D12GraphicsCommandList7,
    resource: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    sync: [u32; 2],
    access: [u32; 2],
) {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_ACCESS, D3D12_BARRIER_SYNC, D3D12_BARRIER_TYPE_BUFFER, D3D12_BUFFER_BARRIER,
    };
    let barrier = D3D12_BUFFER_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(sync[0] as i32),
        SyncAfter: D3D12_BARRIER_SYNC(sync[1] as i32),
        AccessBefore: D3D12_BARRIER_ACCESS(access[0] as i32),
        AccessAfter: D3D12_BARRIER_ACCESS(access[1] as i32),
        pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
        Offset: 0,
        Size: u64::MAX,
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &barrier },
    };
    // SAFETY: open list7 and live `barrier` referencing `resource`.
    unsafe { list7.Barrier(std::slice::from_ref(&group)) };
    // Release the cloned COM reference after `Barrier` finishes reading it.
    let _ = std::mem::ManuallyDrop::into_inner(barrier.pResource);
}

/// Records a single narrowed Enhanced `D3D12_GLOBAL_BARRIER` on `list7`.
#[inline]
pub(crate) fn record_global(
    list7: &ID3D12GraphicsCommandList7,
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
) {
    let g = Global { sync: [sync_before, sync_after], access: [access_before, access_after] };
    record(list7, std::slice::from_ref(&g), &[]);
}

/// Records a narrowed Enhanced `D3D12_GLOBAL_BARRIER` on `list.list7` when
/// `enabled` is true, or falls back to a legacy null-resource UAV barrier.
#[inline]
pub(crate) fn host_list_global_or_uav(
    list: &HostList,
    enabled: bool,
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
) {
    list.mark_gpu_commands();
    if enabled {
        record_global(&list.list7, sync_before, sync_after, access_before, access_after);
    } else {
        // SAFETY: an open command list; null-resource legacy UAV barrier.
        unsafe {
            list.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                ..Default::default()
            }]);
        }
    }
}

/// Records a narrowed Enhanced `D3D12_GLOBAL_BARRIER` on `list` when `enabled`
/// is true and `list` supports `ID3D12GraphicsCommandList7`, otherwise falls
/// back to a legacy null-resource UAV barrier.
#[inline]
pub(crate) fn global_or_legacy_uav(
    list: &ID3D12GraphicsCommandList,
    enabled: bool,
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
) {
    if enabled && let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() {
        record_global(&list7, sync_before, sync_after, access_before, access_after);
    } else {
        // SAFETY: an open command list; null-resource legacy UAV barrier.
        unsafe {
            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                ..Default::default()
            }]);
        }
    }
}

/// One `Barrier` call of the global barriers `globals` and the texture
/// barriers `textures` (not both empty), a group of each kind there is.
fn record(list7: &ID3D12GraphicsCommandList7, globals: &[Global], textures: &[Texture]) {
    let mut groups = [D3D12_BARRIER_GROUP::default(), D3D12_BARRIER_GROUP::default()];
    let mut count = 0;
    if !globals.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: globals.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr().cast() },
        };
        count += 1;
    }
    if !textures.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
        };
        count += 1;
    }
    // SAFETY: an open list; `Global` has `D3D12_GLOBAL_BARRIER`'s layout
    // and `Texture` `D3D12_TEXTURE_BARRIER`'s, the barriers outlive the
    // call, and the textures they borrow are held by the caller.
    unsafe { list7.Barrier(&groups[..count]) };
}

/// A title call `(count, groups)` on `list`: read, and recorded as one
/// `Barrier` call of its buffer entries as global barriers (those
/// ordering execute-indirect widened for the clamp's read,
/// [`Read::widen`]) and its texture entries as texture barriers (nothing
/// when no entry is left), with the copies of depth textures' twins ahead
/// of and behind it ([`Read::twins`]). The list is told what the entries
/// say of each texture (`HostList::stated`). Whether an entry orders
/// execute-indirect after it.
pub(crate) fn title_groups(list: &HostList, count: u32, groups: *const u8) -> bool {
    thread_local! {
        static READ: std::cell::RefCell<Read> = Default::default();
    }
    READ.with_borrow_mut(|read| {
        self::read(count, groups, read);
        read.widen();
        read.host_access();
        read.dedup_kept();
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            let recorded = if read.kept.is_empty() && read.textures.is_empty() {
                "nothing recorded".to_owned()
            } else {
                format!(
                    "one Barrier call of {} global and {} texture barriers ({} twins given their depth textures, {} depth textures their twins)",
                    read.kept.len(),
                    read.textures.len(),
                    read.twins.iter().filter(|t| t.0).count(),
                    read.twins.iter().filter(|t| !t.0).count(),
                )
            };
            describe(count, groups, read, &recorded)
        });
        #[cfg(feature = "diagnostics")]
        stated(list, read);
        for (texture, &(at, says)) in read.textures.iter().zip(&read.says) {
            list.stated(&read.copies[at], texture.sub, texture.layout[1], says);
        }
        let v2 = scoped_barriers_v2();
        if !read.twins.is_empty() {
            if v2 {
                let twins_out: Vec<_> = read
                    .twins
                    .iter()
                    .filter(|t| !t.0)
                    .map(|(_, at, twin, sub)| (&read.copies[*at], twin, *sub))
                    .collect();
                if !twins_out.is_empty() {
                    list.twins_out(&twins_out);
                }
            } else {
                for (_, at, twin, sub) in read.twins.iter().filter(|t| !t.0) {
                    list.twin_out(&read.copies[*at], twin, *sub);
                }
            }
        }
        if !(read.kept.is_empty() && read.textures.is_empty()) {
            #[cfg(feature = "diagnostics")]
            crate::passes::by(stats::SITE_TITLE);
            list.mark_gpu_commands();
            record(&list.list7, &read.kept, &read.textures);
            #[cfg(feature = "diagnostics")]
            recorded(list, stats::SITE_TITLE);
        }
        if !read.twins.is_empty() {
            if v2 {
                let twins_in: Vec<_> = read
                    .twins
                    .iter()
                    .filter(|t| t.0)
                    .map(|(_, at, twin, sub)| (&read.copies[*at], twin, *sub))
                    .collect();
                if !twins_in.is_empty() {
                    list.twins_in(&twins_in);
                }
            } else {
                for (_, at, twin, sub) in read.twins.iter().filter(|t| t.0) {
                    list.twin_in(&read.copies[*at], twin, *sub);
                }
            }
        }
        // (The list holds the textures from here: `HostList::stated`.)
        read.textures.clear();
        read.copies.clear();
        read.twins.clear();
        read.last_tex = None;
        read.orders_indirect
    })
}

/// Maps a legacy D3D12 texture state bitmask to a precise `(sync, access)` pair
/// strictly within [`SYNC_IMAGE`] and [`ACCESS_IMAGE`] (for [`title_transitions`]
/// when `LARP_SCOPED_BARRIERS_V2=1`). Falls back conservatively to
/// `(SYNC_ALL, ACCESS_COMMON)` for `COMMON` (0), mixed write states, or any
/// unhandled bit.
fn legacy_texture_sync_access(state: u32) -> (u32, u32) {
    const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;
    let s = crate::host::texture_state(state);
    if s == 0 || ((s & WRITE_STATES) != 0 && s.count_ones() > 1) {
        return (SYNC_ALL, ACCESS_COMMON);
    }
    let mut sync = 0u32;
    let mut access = 0u32;
    let mut left = s;
    if left & 0x4 != 0 {
        sync |= SYNC_RENDER_TARGET;
        access |= ACCESS_RENDER_TARGET;
        left &= !0x4;
    }
    if left & 0x8 != 0 {
        sync |= SYNC_ALL_SHADING;
        access |= ACCESS_UNORDERED_ACCESS;
        left &= !0x8;
    }
    if left & 0x10 != 0 {
        sync |= SYNC_DEPTH_STENCIL;
        access |= ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ;
        left &= !0x10;
    }
    if left & 0x20 != 0 {
        sync |= SYNC_DEPTH_STENCIL;
        access |= ACCESS_DEPTH_STENCIL_READ;
        left &= !0x20;
    }
    if left & 0x40 != 0 {
        sync |= SYNC_ALL_SHADING;
        access |= ACCESS_SHADER_RESOURCE;
        left &= !0x40;
    }
    if left & 0x80 != 0 {
        sync |= SYNC_PIXEL_SHADING;
        access |= ACCESS_SHADER_RESOURCE;
        left &= !0x80;
    }
    if left & 0x400 != 0 {
        sync |= SYNC_COPY;
        access |= ACCESS_COPY_DEST;
        left &= !0x400;
    }
    if left & 0x800 != 0 {
        sync |= SYNC_COPY;
        access |= ACCESS_COPY_SOURCE;
        left &= !0x800;
    }
    if left & 0x1000 != 0 {
        sync |= SYNC_RESOLVE;
        access |= ACCESS_RESOLVE_DEST;
        left &= !0x1000;
    }
    if left & 0x2000 != 0 {
        sync |= SYNC_RESOLVE;
        access |= ACCESS_RESOLVE_SOURCE;
        left &= !0x2000;
    }
    if left & 0x100_0000 != 0 {
        sync |= SYNC_PIXEL_SHADING;
        access |= ACCESS_SHADING_RATE_SOURCE;
        left &= !0x100_0000;
    }
    if left != 0 || sync == 0 {
        return (SYNC_ALL, ACCESS_COMMON);
    }
    (sync, access)
}

/// Builds a [`TextureRecord`] for one legacy texture transition, narrowing
/// `(sync, access)` from `(before, after)` when `v2` is true.
fn title_transition_record(
    resource: usize,
    subresource: u32,
    before: u32,
    after: u32,
    v2: bool,
) -> TextureRecord {
    let ((sb, ab), (sa, aa)) = if v2 {
        (legacy_texture_sync_access(before), legacy_texture_sync_access(after))
    } else {
        ((SYNC_ALL, ACCESS_COMMON), (SYNC_ALL, ACCESS_COMMON))
    };
    TextureRecord {
        sync: [sb, sa],
        access: [ab, aa],
        layout: [state_layout(before), state_layout(after)],
        resource,
        sub: [subresource, 0, 0, 0, 0, 0],
        flags: 0,
        _pad: 0,
    }
}

/// A legacy transition of the title's (`ResourceBarrier`) of title texture
/// `resource` from state `before` to `after`, of one subresource or all
/// (`u32::MAX`): the texture barrier between the layouts the specification
/// gives the two states, recorded as a title entry is ([`title_groups`]).
/// A title texture is driven by enhanced barriers alone.
#[allow(dead_code)]
pub(crate) fn title_transition(list: &HostList, resource: usize, subresource: u32, before: u32, after: u32) {
    title_transitions(list, &[(resource, subresource, before, after)]);
}

/// Returns the exclusive end index of the next conflict-free legacy transition
/// batch starting at `start` (at most `max_chunk` entries). Splits immediately
/// before any repeated host-texture key so dependent transitions on the same
/// texture (e.g. `DEPTH_WRITE -> UAV -> SRV`) never share a single `title_groups`
/// call and reorder `twins_out` ahead of `twins_in`.
fn transition_batch_end(keys: &[usize], start: usize, max_chunk: usize) -> usize {
    let limit = keys.len().min(start.saturating_add(max_chunk.max(1)));
    let mut end = start;
    while end < limit {
        let key = keys[end];
        if keys[start..end].contains(&key) {
            break;
        }
        end += 1;
    }
    end.max(start + 1)
}

/// Batched version of [`title_transition`]: records `(resource, subresource,
/// before, after)` legacy texture transitions in conflict-free batches when
/// `LARP_SCOPED_BARRIERS_V2=1` (splitting on `MOST_RECORDS` or any repeated
/// host texture), or one-by-one with `SYNC_ALL / ACCESS_COMMON` when
/// `LARP_SCOPED_BARRIERS_V2=0`.
pub(crate) fn title_transitions(list: &HostList, transitions: &[(usize, u32, u32, u32)]) {
    if transitions.is_empty() {
        return;
    }
    let v2 = scoped_barriers_v2();
    if !v2 {
        for &(resource, subresource, before, after) in transitions {
            let record = title_transition_record(resource, subresource, before, after, false);
            let group = Group { kind: GROUP_TEXTURE, count: 1, records: std::ptr::from_ref(&record).cast() };
            title_groups(list, 1, std::ptr::from_ref(&group).cast());
        }
        return;
    }
    if transitions.len() == 1 {
        let (resource, subresource, before, after) = transitions[0];
        let record = title_transition_record(resource, subresource, before, after, true);
        let group = Group { kind: GROUP_TEXTURE, count: 1, records: std::ptr::from_ref(&record).cast() };
        title_groups(list, 1, std::ptr::from_ref(&group).cast());
        return;
    }
    let mut records = Vec::with_capacity(transitions.len());
    let mut keys = Vec::with_capacity(transitions.len());
    for &(resource, subresource, before, after) in transitions {
        records.push(title_transition_record(resource, subresource, before, after, true));
        let ptr = resource as crate::object::This;
        let key = (!ptr.is_null())
            .then(|| crate::resource::host_side(ptr))
            .flatten()
            .map_or(resource, |(copy, _)| windows::core::Interface::as_raw(&copy.texture) as usize);
        keys.push(key);
    }
    let mut start = 0usize;
    while start < records.len() {
        let end = transition_batch_end(&keys, start, MOST_RECORDS as usize);
        let chunk = &records[start..end];
        let group = Group { kind: GROUP_TEXTURE, count: chunk.len() as u32, records: chunk.as_ptr().cast() };
        title_groups(list, 1, std::ptr::from_ref(&group).cast());
        start = end;
    }
}

/// Maps a single legacy D3D12 buffer state bitmask (`pc_state`-normalized) to
/// an Enhanced `(sync, access)` pair for [`legacy_buffer_batch_global`].
fn legacy_buffer_sync_access(state: u32, raytracing: bool) -> (u32, u32) {
    let s = crate::host::pc_state(state);
    if s == 0 {
        return (SYNC_ALL, ACCESS_COMMON);
    }
    let mut sync = 0u32;
    let mut access = 0u32;
    let mut left = s;
    if left & 0x1 != 0 {
        // VERTEX_AND_CONSTANT_BUFFER
        sync |= SYNC_ALL_SHADING;
        access |= ACCESS_VERTEX_BUFFER | ACCESS_CONSTANT_BUFFER;
        left &= !0x1;
    }
    if left & 0x2 != 0 {
        // INDEX_BUFFER
        sync |= SYNC_INDEX_INPUT;
        access |= ACCESS_INDEX_BUFFER;
        left &= !0x2;
    }
    if left & 0x8 != 0 {
        // UNORDERED_ACCESS
        sync |= SYNC_ALL_SHADING | SYNC_CLEAR_UAV;
        access |= ACCESS_UNORDERED_ACCESS;
        left &= !0x8;
    }
    if left & 0x40 != 0 {
        // NON_PIXEL_SHADER_RESOURCE
        sync |= SYNC_VERTEX_SHADING | SYNC_COMPUTE_SHADING | if raytracing { SYNC_RAYTRACING } else { 0 };
        access |= ACCESS_SHADER_RESOURCE;
        left &= !0x40;
    }
    if left & 0x80 != 0 {
        // PIXEL_SHADER_RESOURCE
        sync |= SYNC_PIXEL_SHADING;
        access |= ACCESS_SHADER_RESOURCE;
        left &= !0x80;
    }
    if left & 0x200 != 0 {
        // INDIRECT_ARGUMENT (widened with COMPUTE_SHADING / SHADER_RESOURCE for the clamp)
        sync |= SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING;
        access |= ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE;
        left &= !0x200;
    }
    if left & 0x400 != 0 {
        // COPY_DEST
        sync |= SYNC_COPY;
        access |= ACCESS_COPY_DEST;
        left &= !0x400;
    }
    if left & 0x800 != 0 {
        // COPY_SOURCE
        sync |= SYNC_COPY;
        access |= ACCESS_COPY_SOURCE;
        left &= !0x800;
    }
    if left & 0x40_0000 != 0 {
        // RAYTRACING_ACCELERATION_STRUCTURE
        if raytracing {
            sync |= SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_ALL_SHADING;
            access |= ACCESS_RTAS_READ | ACCESS_RTAS_WRITE;
            left &= !0x40_0000;
        }
    }
    // STREAM_OUT (0x100) or any unhandled state bit falls back conservatively.
    if left != 0 || sync == 0 {
        return (SYNC_ALL, ACCESS_COMMON);
    }
    (sync, access)
}

/// Folds a batch of legacy buffer barriers `(kind, flags, before, after)` from
/// `ID3D12GraphicsCommandList::ResourceBarrier` into a single narrowed Enhanced
/// `D3D12_GLOBAL_BARRIER` (when `LARP_SCOPED_BARRIERS_V2=1`), avoiding legacy
/// `UAV(NULL)` (`flush_rtas_batch` + full shader/AS drain).
///
/// Safety guarantees:
/// - Skips split `BEGIN_ONLY` (`flags & 1 != 0`) and aliasing (`kind == 1`) barriers.
/// - Skips provably redundant read-to-same-or-subset-read transitions
///   (never skipping `INDIRECT_ARGUMENT` or any write/COMMON transition such as
///   `COPY_DEST -> SRV/INDIRECT`).
/// - Preserves every `UAV` (`kind == 2`), `COPY_DEST`, `UNORDERED_ACCESS`,
///   `STREAM_OUT`, `COMMON`, and `INDIRECT_ARGUMENT` transition with exact stages.
pub(crate) fn legacy_buffer_batch_global(entries: &[(u32, u32, u32, u32)], raytracing: bool) -> Option<Global> {
    const BEGIN_ONLY: u32 = 1;

    let mut sync = [0u32; 2];
    let mut access = [0u32; 2];
    let mut common = [false; 2];
    let mut any = false;

    for &(kind, flags, before_raw, after_raw) in entries {
        if flags & BEGIN_ONLY != 0 || kind == 1 {
            continue;
        }
        let ((sb, ab), (sa, aa)) = match kind {
            2 => (
                (SYNC_ALL_SHADING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS),
                (SYNC_ALL_SHADING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS),
            ),
            0 => {
                let before = crate::host::pc_state(before_raw);
                let after = crate::host::pc_state(after_raw);
                let (sb, ab) = legacy_buffer_sync_access(before, raytracing);
                let (sa, aa) = legacy_buffer_sync_access(after, raytracing);
                if is_redundant_rar(Global { sync: [sb, sa], access: [ab, aa] }) {
                    continue;
                }
                ((sb, ab), (sa, aa))
            }
            _ => continue,
        };
        any = true;
        sync[0] |= sb;
        sync[1] |= sa;
        if ab == ACCESS_COMMON {
            common[0] = true;
        } else {
            access[0] |= ab;
        }
        if aa == ACCESS_COMMON {
            common[1] = true;
        } else {
            access[1] |= aa;
        }
    }

    if !any {
        return None;
    }
    for s in &mut sync {
        if *s & SYNC_ALL != 0 {
            *s = SYNC_ALL;
        }
    }
    if common[0] {
        access = [ACCESS_COMMON, ACCESS_COMMON];
    } else if common[1] {
        access[1] = ACCESS_COMMON;
    }
    let mut g = Global { sync, access };
    if !g.global_takes() {
        g.access = [ACCESS_COMMON, ACCESS_COMMON];
    }
    Some(g)
}

/// The title's wait for earlier work (pipeline sync 0x420) on `list`: a
/// global barrier ALL / COMMON to ALL / COMMON.
pub(crate) fn sync_wait(list: &HostList) {
    #[cfg(feature = "diagnostics")]
    crate::passes::by(stats::SITE_SYNC);
    list.mark_gpu_commands();
    record(&list.list7, &[FULL], &[]);
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_SYNC);
}

/// The title's wait for earlier work as [`sync_wait`] records it, into
/// `list`, a list of ours; the error of its cast to
/// `ID3D12GraphicsCommandList7` if that fails (the host device's lists
/// have the interface, `crate::host` `enhanced_barriers`).
pub(crate) fn sync_on(list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
    record(&list.cast()?, &[FULL], &[]);
    Ok(())
}

/// What `crate::barriers` keeps of a host list's draws and barrier calls
/// (`crate::host::HostList::barrier_marks`), for the list numbered `id`
/// ([`HostList::id`]): taken anew when the number is not the list's now.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Marks {
    id: u64,
    /// A key of the target set of the list's last draw, and the barrier
    /// calls recorded since ([`drawn`]).
    targets: u64,
    since_draw: u32,
    /// Barrier calls of any kind recorded into the list ([`recorded`],
    /// [`other_barrier`]).
    calls: u64,
    /// The title's barrier calls ordering execute-indirect after them, and
    /// its syncs 0x420 ([`title_ordered_indirect`]).
    ordering: u64,
    /// The layout the title's barriers in this list last stated of each
    /// texture they named ([`stated`]): of the whole texture, or none where
    /// its last entry named a range of subresources.
    stated: std::collections::HashMap<usize, Option<u32>>,
    /// The uses in this list of textures no barrier of the list had named,
    /// each its texture, the host state the use needs and the use's place
    /// in the code: counted when the list is submitted ([`submitted`]).
    pending: Vec<(usize, u32, (&'static str, u32))>,
}

#[cfg(feature = "diagnostics")]
fn marks(list: &HostList) -> std::sync::MutexGuard<'_, Marks> {
    let mut marks = list.barrier_marks();
    let id = list.id();
    if marks.id != id {
        *marks = Marks { id, ..Default::default() };
    }
    marks
}

/// Diagnostics: the layouts a title call states of its textures are kept
/// for the list ([`Marks::stated`]), for [`used`] and
/// [`submitted`]. (A texture a call names both whole and by a range counts
/// as named by the range: the call's order between the two is not kept.)
#[cfg(feature = "diagnostics")]
fn stated(list: &HostList, read: &Read) {
    if read.told.is_empty() && read.ranged_named.is_empty() {
        return;
    }
    let mut marks = marks(list);
    for &(resource, after) in &read.told {
        marks.stated.insert(resource, Some(after));
    }
    for &resource in &read.ranged_named {
        marks.stated.insert(resource, None);
    }
}

/// The host states a texture in layout `layout` (a `D3D12_BARRIER_LAYOUT`)
/// may be used in, by the enhanced barriers specification's table of the
/// accesses each layout is compatible with: shader reads 0x40 | 0x80, depth
/// read 0x20 and write 0x10, render target 0x4, unordered access 0x8, copy
/// destination 0x400 and source 0x800, resolve destination 0x1000 and
/// source 0x2000; as the host has the title's layout ([`side`]). A layout
/// not in the table holds none.
#[cfg(feature = "diagnostics")]
fn layout_holds(layout: u32) -> u32 {
    const SHADER: u32 = 0x40 | 0x80;
    match layout {
        // COMMON; GENERIC_READ.
        0 => SHADER | 0x400 | 0x800,
        1 => SHADER | 0x800,
        // RENDER_TARGET, UNORDERED_ACCESS, DEPTH_STENCIL_WRITE and _READ,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST, RESOLVE_SOURCE and _DEST.
        2 => 0x4,
        3 => 0x8,
        4 => 0x10 | 0x20,
        5 => 0x20,
        // (GENERIC_READ on the host, [`side`].)
        6 => SHADER | 0x800,
        7 => 0x800,
        8 => 0x400,
        9 => 0x2000,
        10 => 0x1000,
        // The back buffer handed to the display: the common layout on the
        // host ([`side`]).
        31 => SHADER | 0x400 | 0x800,
        // The direct queue's COMMON, GENERIC_READ, UNORDERED_ACCESS,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST.
        18 => SHADER | 0x400 | 0x800 | 0x8,
        19 => SHADER | 0x800 | 0x20 | 0x2000,
        20 => 0x8,
        21 => SHADER,
        22 => 0x800,
        23 => 0x400,
        _ => 0,
    }
}

/// Diagnostics: a command of the title's in `list` uses title texture
/// `resource` in a way that needs host state `wanted` (the legacy state of
/// the use: a target, a depth target read or written, a shader's read or
/// unordered access, a copy's or resolve's side), at `at` in the code.
/// Counted by what the title's own barriers said of the texture
/// ([`stats::Moved`]): the layer records no layout change for the use, so
/// the layout the title states must hold it. With a barrier of the texture
/// in the list already, by that; else when the list is submitted
/// ([`submitted`]), by the barriers of the lists submitted before it: the
/// title states a list's first use of a texture in a list of its own,
/// recorded when the lists are submitted and submitted ahead of them
/// (`gctx_barrier_record_transition`'s first uses).
#[cfg(feature = "diagnostics")]
pub(crate) fn used(list: &HostList, resource: usize, wanted: u32, at: &'static std::panic::Location<'static>) {
    use stats::Moved;
    let site = (at.file(), at.line());
    let said = {
        let mut marks = marks(list);
        let Some(&said) = marks.stated.get(&resource) else {
            marks.pending.push((resource, wanted, site));
            return;
        };
        said
    };
    count_move(said, wanted, site, [Moved::Stated, Moved::Other, Moved::Ranged]);
}

/// Diagnostics: `list` is submitted, in the title's order. Its uses of
/// textures no barrier of its own had named ([`used`]) are counted
/// by what the lists submitted before it said, and what its own barriers
/// say is kept for the lists after it ([`stats::NAMED`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn submitted(list: &HostList) {
    use stats::Moved;
    let (pending, stated) = {
        let mut marks = marks(list);
        let stated: Vec<(usize, Option<u32>)> = marks.stated.iter().map(|(&r, &s)| (r, s)).collect();
        (std::mem::take(&mut marks.pending), stated)
    };
    if pending.is_empty() && stated.is_empty() {
        return;
    }
    let said: Vec<Option<Option<u32>>> = {
        let mut named = stats::NAMED.lock().unwrap_or_else(|e| e.into_inner());
        let named = named.get_or_insert_with(Default::default);
        let said = pending.iter().map(|p| named.get(&p.0).copied()).collect();
        named.extend(stated);
        said
    };
    for (&(_, wanted, site), said) in pending.iter().zip(said) {
        match said {
            Some(said) => count_move(said, wanted, site, [Moved::EarlierStated, Moved::EarlierOther, Moved::EarlierRanged]),
            None => count_move(None, wanted, site, [Moved::Never; 3]),
        }
    }
}

/// One use counted ([`stats::MOVED`]): `said`, the layout
/// the title's last barrier left the whole texture in (none: it named a
/// range), holds host state `wanted`, does not, or is none, as `classes`.
#[cfg(feature = "diagnostics")]
fn count_move(said: Option<u32>, wanted: u32, site: (&'static str, u32), classes: [stats::Moved; 3]) {
    // (The common state, no bit: held by the common layouts alone.)
    let holds = |layout: u32| {
        if wanted == 0 { matches!(layout, 0 | 18) } else { layout_holds(layout) & wanted == wanted }
    };
    let class = match said {
        Some(layout) if holds(layout) => classes[0],
        Some(layout) => {
            let mut other = stats::MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner());
            *other.get_or_insert_with(Default::default).entry((layout, wanted)).or_insert(0) += 1;
            classes[1]
        }
        None => classes[2],
    };
    let mut moved = stats::MOVED.lock().unwrap_or_else(|e| e.into_inner());
    moved.get_or_insert_with(Default::default).entry(site).or_insert([0; 7])[class as usize] += 1;
}

/// A host barrier call of site `site` was recorded into `list`.
#[cfg(feature = "diagnostics")]
pub(crate) fn recorded(list: &HostList, site: usize) {
    stats::add(site, 1);
    let mut marks = marks(list);
    marks.since_draw += 1;
    marks.calls += 1;
}

/// A barrier call of no site above was recorded into `list` (the title's
/// legacy barriers): for [`epochs`] only.
#[cfg(feature = "diagnostics")]
pub(crate) fn other_barrier(list: &HostList) {
    marks(list).calls += 1;
}

/// A title barrier call with an entry ordering execute-indirect after it,
/// or a sync 0x420, was recorded into `list`: for [`epochs`].
#[cfg(feature = "diagnostics")]
pub(crate) fn title_ordered_indirect(list: &HostList) {
    marks(list).ordering += 1;
}

/// The barrier calls of any kind recorded into `list` so far, and the
/// title's calls ordering execute-indirect ([`Marks`]): what
/// `crate::draw::State`'s count of unordered views compares.
#[cfg(feature = "diagnostics")]
pub(crate) fn epochs(list: &HostList) -> (u64, u64) {
    let marks = marks(list);
    (marks.calls, marks.ordering)
}

/// A draw into the target set `targets` (a key of its handles) is
/// recorded into `list`: the barrier calls recorded since the list's last
/// draw into the same set are counted (each may end a render pass that
/// the draws could have shared).
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn(list: &HostList, targets: u64) {
    let mut marks = marks(list);
    if marks.targets == targets {
        stats::add(stats::BETWEEN_DRAWS, u64::from(marks.since_draw));
    }
    marks.targets = targets;
    marks.since_draw = 0;
}

/// What orders the record of an indirect execution of the title's own
/// record on the host (counted).
#[cfg(feature = "diagnostics")]
pub(crate) enum Execution {
    /// Unclamped, the record in an unordered access range bound earlier in
    /// its host list; whether a title barrier ordering execute-indirect
    /// stands after the last such bind.
    Bound(bool),
    /// Unclamped, the record bound as a UAV nowhere earlier in its host
    /// list (written in another list, or not by a shader).
    Elsewhere,
    /// Clamped (the clamp reads the record in a shader).
    Clamped,
}

/// An indirect execution of the title's record, `first` of its host list.
#[cfg(feature = "diagnostics")]
pub(crate) fn execution(e: Execution, first: bool) {
    stats::add(
        match e {
            Execution::Bound(true) => stats::INDIRECT_BOUND_ORDERED,
            Execution::Bound(false) => stats::INDIRECT_BOUND_OPEN,
            Execution::Elsewhere => stats::INDIRECT_ELSEWHERE,
            Execution::Clamped => stats::INDIRECT_CLAMPED,
        },
        1,
    );
    if first {
        stats::add(stats::INDIRECT_FIRST, 1);
    }
}

/// A command binding an unordered access view that a command which may
/// store bound earlier in its host list, with no barrier call between
/// (`indirect`: an indirect execution), counted.
#[cfg(feature = "diagnostics")]
pub(crate) fn unordered(indirect: bool) {
    stats::add(if indirect { stats::UNORDERED_INDIRECT } else { stats::UNORDERED_OTHER }, 1);
}

/// A pipeline sync of the title's: vt+0x418 (`cache`, a cache write-back
/// or invalidate) or vt+0x420 (a wait for earlier work), counted and noted.
#[cfg(feature = "diagnostics")]
pub(crate) fn sync_seen(list: &HostList, cache: bool, flags: u32, control: u32, recorded: &str) {
    stats::add(if cache { stats::SYNC_418 } else { stats::SYNC_420 }, 1);
    list.note_op(|| {
        format!(
            "pipeline sync {} flags {flags:#x} control {control:#x}: {recorded}",
            if cache { "0x418 (caches)" } else { "0x420 (wait for earlier work)" }
        )
    });
}

#[cfg(feature = "diagnostics")]
pub(crate) mod stats {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::Global;

    pub(crate) const CALLS: usize = 0;
    pub(crate) const BUFFER_ENTRIES: usize = 1;
    pub(crate) const TEXTURE_ENTRIES: usize = 2;
    pub(crate) const PASSED: usize = 3;
    pub(crate) const DROPPED_BEFORE: usize = 4;
    pub(crate) const DROPPED_AFTER: usize = 5;
    pub(crate) const EMPTY_CALLS: usize = 6;
    pub(crate) const UNKNOWN_GROUPS: usize = 7;
    pub(crate) const UNKNOWN_VALUES: usize = 8;
    pub(crate) const CALLS_ORDERING_INDIRECT: usize = 9;
    pub(crate) const INDIRECT_FIRST: usize = 10;
    pub(crate) const INDIRECT_BOUND_ORDERED: usize = 11;
    pub(crate) const INDIRECT_BOUND_OPEN: usize = 12;
    pub(crate) const INDIRECT_ELSEWHERE: usize = 13;
    pub(crate) const INDIRECT_CLAMPED: usize = 14;
    pub(crate) const SITE_TITLE: usize = 15;
    pub(crate) const SITE_COPY_BEFORE: usize = 16;
    pub(crate) const SITE_COPY_BETWEEN: usize = 17;
    pub(crate) const SITE_COPY_AFTER: usize = 18;
    pub(crate) const SITE_DUMP: usize = 19;
    pub(crate) const SITE_SYNC: usize = 20;
    pub(crate) const BETWEEN_DRAWS: usize = 21;
    pub(crate) const SYNC_418: usize = 22;
    pub(crate) const SYNC_420: usize = 23;
    pub(crate) const SITE_CLAMP_AFTER: usize = 24;
    pub(crate) const UNORDERED_INDIRECT: usize = 25;
    pub(crate) const UNORDERED_OTHER: usize = 26;
    pub(crate) const ANY_ACCESS: usize = 27;
    pub(crate) const TEXTURES_PASSED: usize = 28;
    pub(crate) const TEXTURES_REFUSED: usize = 29;
    pub(crate) const BRACKETS: usize = 30;
    pub(crate) const TWINS_IN: usize = 31;
    pub(crate) const TWINS_OUT: usize = 32;
    pub(crate) const TWINS_NOT: usize = 33;
    const COUNTERS: usize = 34;

    static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
    /// Entries by their four values (all read, kept or not).
    pub(crate) static PAIRS: Mutex<Option<HashMap<Global, u64>>> = Mutex::new(None);
    /// Buffer entries by the object they name.
    pub(crate) static OBJECTS: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

    pub(crate) fn add(c: usize, n: u64) {
        COUNT[c].fetch_add(n, Relaxed);
    }

    /// What the title's barriers said of a texture a command of the
    /// title's uses (`super::used`). The last one in the same list: left the
    /// whole texture in a layout that holds the use; in one that does not;
    /// named a range of its subresources. With none in the list yet, the
    /// last one of the lists submitted before it (`super::submitted`), the
    /// same three. Or no barrier of the title's in a list submitted before
    /// named the texture.
    #[derive(Clone, Copy)]
    pub(crate) enum Moved {
        Stated = 0,
        Other = 1,
        Ranged = 2,
        EarlierStated = 3,
        EarlierOther = 4,
        EarlierRanged = 5,
        Never = 6,
    }
    /// The uses by their place in the code and [`Moved`].
    pub(crate) static MOVED: Mutex<Option<HashMap<(&'static str, u32), [u64; 7]>>> = Mutex::new(None);
    /// Those of [`Moved::Other`] and [`Moved::EarlierOther`] by the
    /// title's layout and the host state the use needs.
    pub(crate) static MOVED_OTHER: Mutex<Option<HashMap<(u32, u32), u64>>> = Mutex::new(None);
    /// The textures a title barrier named in a list submitted so far, each
    /// with the layout the last one left the whole of it in (none: it named
    /// a range), in the order of submission. By the resource object's
    /// address: one made again at an address has what was said of the one
    /// before.
    pub(crate) static NAMED: Mutex<Option<HashMap<usize, Option<u32>>>> = Mutex::new(None);

    /// The barrier lines of the diagnostics report, per frame.
    pub(crate) fn report(frames: f64) {
        let c: Vec<f64> = COUNT.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
        let pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let objects = OBJECTS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut objects: Vec<(usize, u64)> = objects.into_iter().collect();
        objects.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let most = objects.first().map_or_else(
            || "none".to_owned(),
            |&(object, n)| {
                let size = crate::resource::buffer_bytes(object as crate::object::This)
                    .map_or_else(|| "not a title buffer now".to_owned(), |(_, size)| format!("{size:#x} bytes"));
                format!("{:.1} name the most-named object {object:#x} ({size})", n as f64 / frames)
            },
        );
        let others: u64 = objects.iter().skip(1).map(|&(_, n)| n).sum();
        tracing::debug!(
            "  title barriers per frame: {:.1} calls ({:.1} with nothing passed to the host, {:.1} with an entry \
             ordering execute-indirect after it); entries {:.1} buffer, {:.1} texture; of the buffer entries {:.1} \
             kept as global barriers ({:.1} of them given any access, their pair being none a global barrier takes), \
             dropped {:.1} with SyncBefore NONE and {:.1} with SyncAfter NONE; of the texture entries {:.1} passed as \
             texture barriers on their host textures and {:.1} not (the host refused the texture; must be 0); {:.1} \
             groups of an unknown type or count and {:.1} entries with a value outside the title's mappings, each \
             made a full barrier; of the buffer entries {most}, {:.1} name {} other objects",
            c[CALLS],
            c[EMPTY_CALLS],
            c[CALLS_ORDERING_INDIRECT],
            c[BUFFER_ENTRIES],
            c[TEXTURE_ENTRIES],
            c[PASSED],
            c[ANY_ACCESS],
            c[DROPPED_BEFORE],
            c[DROPPED_AFTER],
            c[TEXTURES_PASSED],
            c[TEXTURES_REFUSED],
            c[UNKNOWN_GROUPS],
            c[UNKNOWN_VALUES],
            others as f64 / frames,
            objects.len().saturating_sub(1),
        );
        tracing::debug!(
            "  the layer's own on title textures per frame: {:.1} subresource ranges taken to a copy layout and back at \
             a submission (uploads, the copy back, the capture, the present); at the title's barriers of depth \
             textures with a colour twin, {:.1} twins given what the depth texture holds (entering UNORDERED_ACCESS) \
             and {:.1} depth textures what the twin holds (leaving it), {:.1} not given (a range of a depth texture \
             with a stencil plane; must be 0)",
            c[BRACKETS],
            c[TWINS_IN],
            c[TWINS_OUT],
            c[TWINS_NOT],
        );
        {
            let moved = MOVED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let other = MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let mut sites: Vec<((&'static str, u32), [u64; 7])> = moved.into_iter().collect();
            sites.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
            let mut all = [0u64; 7];
            for (_, n) in &sites {
                for (a, n) in all.iter_mut().zip(n) {
                    *a += n;
                }
            }
            let per = |n: u64| n as f64 / frames;
            let row = |n: &[u64; 7]| {
                let n: Vec<String> = n.iter().map(|&n| format!("{:.1}", per(n))).collect();
                n.join(" / ")
            };
            let by_site: Vec<String> = sites
                .iter()
                .take(16)
                .map(|((file, line), n)| format!("{}:{line} {}", file.rsplit(['/', '\\']).next().unwrap_or(file), row(n)))
                .collect();
            let mut other: Vec<((u32, u32), u64)> = other.into_iter().collect();
            other.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
            let other: Vec<String> = other
                .iter()
                .take(8)
                .map(|((layout, wanted), n)| {
                    format!("layout {} for state {wanted:#x} {:.1}", super::layout_name(*layout), per(*n))
                })
                .collect();
            tracing::debug!(
                "  uses of title textures by the title's commands per frame (once a list and texture and kind of use), by \
                 what the title's barriers said of the texture (its last one in the same list left the whole texture \
                 in a layout that holds the use / in one that does not / named a range of it / none in the list yet, \
                 and the last one of the lists submitted before it left it in a layout that holds the use / in one \
                 that does not / named a range of it / no title barrier submitted before named it: a texture the \
                 title does not track, in the common layout): {} in all; by the use's place in the code: {}; those \
                 in a layout that does not hold the use (must be none): {}",
                row(&all),
                by_site.join("; "),
                if other.is_empty() { "none".to_owned() } else { other.join(", ") },
            );
        }
        let mut pairs: Vec<(Global, u64)> = pairs.into_iter().collect();
        pairs.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let all = pairs.len();
        let top: Vec<String> =
            pairs.iter().take(10).map(|(g, n)| format!("{} {:.1}", g.text(), *n as f64 / frames)).collect();
        tracing::debug!(
            "  title barrier entries per frame by their values, the ten most frequent of {all}: {}",
            top.join(", ")
        );
        tracing::debug!(
            "  indirect executions of the title's own record per frame, by what orders the record: {:.1} unclamped \
             with the record in a UAV range bound earlier in its host list, {:.1} of them with a title barrier \
             ordering execute-indirect after the last such bind and {:.1} with none; {:.1} unclamped with the record \
             bound as a UAV nowhere earlier in its host list (written in another list or not by a shader: the dump's \
             scan places them); {:.1} clamped; {:.1} the first of their host list",
            c[INDIRECT_BOUND_ORDERED] + c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_BOUND_ORDERED],
            c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_ELSEWHERE],
            c[INDIRECT_CLAMPED],
            c[INDIRECT_FIRST],
        );
        tracing::debug!(
            "  commands per frame binding an unordered access view that a command which may store bound earlier in \
             the same host list, with no barrier call between: {:.1} indirect executions, {:.1} draws and dispatches \
             (views: textures by resource, buffers by title range, root views by address and set size, a table \
             entry's first view; views a program picks from the heap by index are not seen)",
            c[UNORDERED_INDIRECT],
            c[UNORDERED_OTHER],
        );
        tracing::debug!(
            "  host barrier calls per frame by site: {:.1} for the title's groups, {:.1} before, {:.1} between and \
             {:.1} after copies on the card, {:.1} before the dump's copies, {:.1} for pipeline syncs, {:.1} after a \
             clamp; {:.1} of these between \
             two draws of one target set in a host list (an upper bound on the render passes they end); pipeline \
             syncs seen: {:.1} 0x420, {:.1} 0x418",
            c[SITE_TITLE],
            c[SITE_COPY_BEFORE],
            c[SITE_COPY_BETWEEN],
            c[SITE_COPY_AFTER],
            c[SITE_DUMP],
            c[SITE_SYNC],
            c[SITE_CLAMP_AFTER],
            c[BETWEEN_DRAWS],
            c[SYNC_420],
            c[SYNC_418],
        );
    }
}

#[cfg(test)]
mod dedup_tests {
    use super::*;

    #[test]
    fn dedup_kept_collapses_duplicates_and_subsumed_without_merging_distinct() {
        let mut r = Read::default();
        let cs_uav = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
        };
        let cs_uav_to_srv = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let wider_cs = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };
        let exec_only = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS],
        };

        // Duplicate + narrower + execution-only all collapse into `wider_cs`,
        // while distinct non-subsumed `cs_uav_to_srv` is preserved.
        r.kept = vec![cs_uav, cs_uav, exec_only, cs_uav_to_srv, wider_cs, cs_uav];
        r.dedup_kept();
        assert_eq!(r.kept, vec![cs_uav_to_srv, wider_cs]);

        // `NO_ACCESS` never subsumes a real access barrier.
        r.kept = vec![exec_only, cs_uav];
        r.dedup_kept();
        assert_eq!(r.kept, vec![cs_uav]);

        // `FULL` collapses the whole batch to `[FULL]`.
        r.kept = vec![cs_uav, cs_uav_to_srv, FULL, wider_cs];
        r.dedup_kept();
        assert_eq!(r.kept, vec![FULL]);
    }

    #[test]
    fn enhanced_rtas_and_shading_bits_match_d3d12_spec() {
        assert_eq!(SYNC_COMPUTE_SHADING, 0x80);
        assert_eq!(SYNC_COPY, 0x200);
        assert_eq!(SYNC_ALL_SHADING, 0x1000);
        assert_eq!(SYNC_BUILD_RTAS, 0x80_0000);
        assert_eq!(SYNC_COPY_RTAS, 0x100_0000);
        assert_eq!(ACCESS_UNORDERED_ACCESS, 0x10);
        assert_eq!(ACCESS_SHADER_RESOURCE, 0x80);
        assert_eq!(ACCESS_COPY_DEST, 0x400);
        assert_eq!(ACCESS_COPY_SOURCE, 0x800);
        assert_eq!(ACCESS_RTAS_READ, 0x4000);
        assert_eq!(ACCESS_RTAS_WRITE, 0x8000);
    }

    #[test]
    fn scoped_buffer_copy_barriers_exclude_rt_and_ds_while_texture_copy_stays_full() {
        let forbidden_sync = SYNC_ALL | SYNC_DRAW | SYNC_RENDER_TARGET | SYNC_DEPTH_STENCIL | SYNC_RESOLVE;
        let forbidden_access = ACCESS_RENDER_TARGET
            | ACCESS_DEPTH_STENCIL_WRITE
            | ACCESS_DEPTH_STENCIL_READ
            | ACCESS_RESOLVE_DEST
            | ACCESS_RESOLVE_SOURCE
            | ACCESS_SHADING_RATE_SOURCE;
        let rt_sync = SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS;
        let rt_access = ACCESS_RTAS_READ | ACCESS_RTAS_WRITE;

        for raytracing in [false, true] {
            let before = Wait::BufferCopyBefore.global_for(true, raytracing);
            let after = Wait::BufferCopyAfter.global_for(true, raytracing);

            assert_eq!(before.sync[1], SYNC_COPY);
            assert_eq!(before.access[1], ACCESS_COPY_SOURCE | ACCESS_COPY_DEST);
            assert_eq!(after.sync[0], SYNC_COPY);
            // Preserves both RAW (COPY_DEST) and WAR (COPY_SOURCE) after buffer copies.
            assert_eq!(after.access[0], ACCESS_COPY_SOURCE | ACCESS_COPY_DEST);

            assert_eq!(before.sync[0], after.sync[1]);
            assert_eq!(before.access[0], after.access[1]);
            assert_eq!(before.sync[0] & forbidden_sync, 0);
            assert_eq!(before.access[0] & forbidden_access, 0);
            assert_ne!(before.sync[0] & SYNC_ALL_SHADING, 0);
            assert_ne!(before.sync[0] & SYNC_COMPUTE_SHADING, 0);
            assert_ne!(before.sync[0] & SYNC_COPY, 0);
            assert_ne!(before.sync[0] & SYNC_INDEX_INPUT, 0);
            assert_ne!(before.sync[0] & SYNC_EXECUTE_INDIRECT, 0);
            assert_ne!(before.sync[0] & SYNC_CLEAR_UAV, 0);

            if raytracing {
                assert_eq!(before.sync[0] & rt_sync, rt_sync);
                assert_eq!(before.access[0] & rt_access, rt_access);
            } else {
                assert_eq!(before.sync[0] & rt_sync, 0);
                assert_eq!(before.access[0] & rt_access, 0);
            }

            // Fallback when LARP_SCOPED_COPY_BARRIER=0 matches legacy full SYNC_ALL.
            let fb_before = Wait::BufferCopyBefore.global_for(false, raytracing);
            let fb_after = Wait::BufferCopyAfter.global_for(false, raytracing);
            assert_eq!(fb_before.sync, [SYNC_ALL, SYNC_COPY]);
            assert_eq!(fb_before.access, [ACCESS_COMMON, ACCESS_COMMON]);
            assert_eq!(fb_after.sync, [SYNC_COPY, SYNC_ALL]);
            assert_eq!(fb_after.access, [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON]);

            // Texture-involved copies always preserve full SYNC_ALL regardless of scoped toggle.
            for scoped in [false, true] {
                let tex_before = Wait::TextureCopyBefore.global_for(scoped, raytracing);
                let tex_after = Wait::TextureCopyAfter.global_for(scoped, raytracing);
                assert_eq!(tex_before.sync, [SYNC_ALL, SYNC_COPY]);
                assert_eq!(tex_before.access, [ACCESS_COMMON, ACCESS_COMMON]);
                assert_eq!(tex_after.sync, [SYNC_COPY, SYNC_ALL]);
                assert_eq!(tex_after.access, [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON]);
            }
        }
    }

    #[test]
    fn v2_drops_redundant_buffer_rar_while_preserving_writes_new_read_domains_and_indirect() {
        let same_stage_srv = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
        };
        let same_stage_subset_read = Global {
            sync: [SYNC_VERTEX_SHADING, SYNC_VERTEX_SHADING],
            access: [ACCESS_SHADER_RESOURCE | ACCESS_VERTEX_BUFFER, ACCESS_VERTEX_BUFFER],
        };
        // Narrowing `SyncAfter` to a strict subset of `SyncBefore` (e.g.
        // `(COMPUTE | PIXEL) -> PIXEL`) MUST be preserved so transitive waits
        // from an earlier `COMPUTE UAV` write into `PIXEL` are never broken.
        let transitive_subset_stage = Global {
            sync: [SYNC_COMPUTE_SHADING | SYNC_PIXEL_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
        };
        // Multi-bit and aggregate self-barriers (e.g. `(COMPUTE | PIXEL) -> (COMPUTE | PIXEL)`
        // and `SYNC_ALL_SHADING -> SYNC_ALL_SHADING`) order cross-stage paths `A -> B` and
        // MUST be preserved.
        let multi_stage_self_srv = Global {
            sync: [SYNC_COMPUTE_SHADING | SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING | SYNC_PIXEL_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
        };
        let aggregate_all_shading_srv = Global {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
        };
        let cross_stage_srv = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
        };
        let war_read_to_no_access = Global {
            sync: [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_NO_ACCESS],
        };
        let srv_to_cbv = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_CONSTANT_BUFFER],
        };
        let srv_to_indirect = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_INDIRECT_ARGUMENT],
        };
        let indirect_to_indirect = Global {
            sync: [SYNC_EXECUTE_INDIRECT, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_INDIRECT_ARGUMENT, ACCESS_INDIRECT_ARGUMENT],
        };
        let uav_to_srv = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let common_to_srv = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
        };

        // v2=true drops only single non-aggregate same-stage (`sync[0] == sync[1]`
        // && `is_single_atomic_sync`) subset RAR; preserves multi-stage/aggregate
        // self-barriers, transitive subset-stage barriers, cross-stage RAR, WAR
        // `Read -> NO_ACCESS`, new read domains, indirect ordering, writes, and ACCESS_COMMON.
        let mut r = Read::default();
        for g in [
            same_stage_srv,
            same_stage_subset_read,
            transitive_subset_stage,
            multi_stage_self_srv,
            aggregate_all_shading_srv,
            cross_stage_srv,
            war_read_to_no_access,
            srv_to_cbv,
            srv_to_indirect,
            indirect_to_indirect,
            uav_to_srv,
            common_to_srv,
        ] {
            r.take_for(g, true);
        }
        assert_eq!(r.dropped, [0, 2]);
        assert_eq!(
            r.kept,
            vec![
                transitive_subset_stage,
                multi_stage_self_srv,
                aggregate_all_shading_srv,
                cross_stage_srv,
                war_read_to_no_access,
                srv_to_cbv,
                srv_to_indirect,
                indirect_to_indirect,
                uav_to_srv,
                common_to_srv,
            ]
        );
        assert!(r.orders_indirect);

        // v2=false restores legacy behavior: keeps all 12 entries.
        let mut legacy = Read::default();
        for g in [
            same_stage_srv,
            same_stage_subset_read,
            transitive_subset_stage,
            multi_stage_self_srv,
            aggregate_all_shading_srv,
            cross_stage_srv,
            war_read_to_no_access,
            srv_to_cbv,
            srv_to_indirect,
            indirect_to_indirect,
            uav_to_srv,
            common_to_srv,
        ] {
            legacy.take_for(g, false);
        }
        assert_eq!(legacy.dropped, [0, 0]);
        assert_eq!(legacy.kept.len(), 12);
    }

    #[test]
    fn v2_narrows_no_access_and_buffer_generic_read_without_access_common_inflation() {
        let war_exec = Global {
            sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
        };
        let copy_exec = Global {
            sync: [SYNC_COPY, SYNC_COMPUTE_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
        };
        let uav_to_generic = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY | SYNC_DEPTH_STENCIL],
            access: [
                ACCESS_UNORDERED_ACCESS,
                ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE | ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADING_RATE_SOURCE,
            ],
        };
        let common_to_uav = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_COMMON, ACCESS_UNORDERED_ACCESS],
        };

        let mut r = Read::default();
        r.kept = vec![war_exec, copy_exec, uav_to_generic, common_to_uav];
        r.host_access_for(true);

        assert_eq!(r.kept[0].access, [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS]);
        assert_eq!(r.kept[1].access, [ACCESS_COPY_SOURCE, ACCESS_UNORDERED_ACCESS]);
        assert_eq!(r.kept[2].access, [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE]);
        // `before == ACCESS_COMMON` still falls back conservatively to `[ACCESS_COMMON, ACCESS_COMMON]`.
        assert_eq!(r.kept[3].access, [ACCESS_COMMON, ACCESS_COMMON]);
        assert_eq!(r.any_access, 1);
        for g in &r.kept {
            assert!(g.global_takes(), "narrowed global barrier must satisfy D3D12 global_takes: {g:?}");
        }

        // v2=false inflates all 4 entries to `[ACCESS_COMMON, ACCESS_COMMON]`.
        let mut legacy = Read::default();
        legacy.kept = vec![war_exec, copy_exec, uav_to_generic, common_to_uav];
        legacy.host_access_for(false);
        assert_eq!(legacy.any_access, 4);
        assert!(legacy.kept.iter().all(|g| g.access == [ACCESS_COMMON, ACCESS_COMMON]));
    }

    #[test]
    fn v2_twin_global_skips_non_uav_and_preserves_raw_for_host_access() {
        // Depth texture transitioning DS_WRITE -> SRV does not involve the colour twin at all.
        let ds_to_srv = twin_global_for(
            [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_SHADER_RESOURCE],
            [SYNC_DEPTH_STENCIL, SYNC_PIXEL_SHADING],
            [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_SHADER_RESOURCE],
            true,
        );
        assert_eq!(ds_to_srv, None);
        assert!(
            twin_global_for(
                [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_SHADER_RESOURCE],
                [SYNC_DEPTH_STENCIL, SYNC_PIXEL_SHADING],
                [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_SHADER_RESOURCE],
                false,
            )
            .is_some()
        );

        // Entering UAV from DS_WRITE passes raw through; Read::host_access_for
        // widens the invalid depth+UAV access pair to ACCESS_COMMON while keeping
        // the exact sync stages (legal on native D3D12 without fabricating SYNC_COPY).
        let enter_uav = twin_global_for(
            [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_UNORDERED_ACCESS],
            [SYNC_DEPTH_STENCIL, SYNC_COMPUTE_SHADING],
            [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_UNORDERED_ACCESS],
            true,
        )
        .expect("entering UAV emits raw twin global barrier");
        assert_eq!(enter_uav.sync, [SYNC_DEPTH_STENCIL, SYNC_COMPUTE_SHADING]);
        assert_eq!(enter_uav.access, [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_UNORDERED_ACCESS]);
        assert!(enter_uav.known());
        let mut read = Read::default();
        read.kept.push(enter_uav);
        read.host_access_for(true);
        assert_eq!(read.kept[0].sync, [SYNC_DEPTH_STENCIL, SYNC_COMPUTE_SHADING]);
        assert_eq!(read.kept[0].access, [ACCESS_COMMON, ACCESS_COMMON]);
        assert!(read.kept[0].global_takes());

        // Leaving UAV to DS_READ passes raw through and widens cleanly via host_access_for.
        let leave_uav = twin_global_for(
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_DEPTH_STENCIL_READ],
            [SYNC_COMPUTE_SHADING, SYNC_DEPTH_STENCIL],
            [ACCESS_UNORDERED_ACCESS, ACCESS_DEPTH_STENCIL_READ],
            true,
        )
        .expect("leaving UAV emits raw twin global barrier");
        assert_eq!(leave_uav.sync, [SYNC_COMPUTE_SHADING, SYNC_DEPTH_STENCIL]);
        assert_eq!(leave_uav.access, [ACCESS_UNORDERED_ACCESS, ACCESS_DEPTH_STENCIL_READ]);
        assert!(leave_uav.known());
        let mut read = Read::default();
        read.kept.push(leave_uav);
        read.host_access_for(true);
        assert_eq!(read.kept[0].sync, [SYNC_COMPUTE_SHADING, SYNC_DEPTH_STENCIL]);
        assert_eq!(read.kept[0].access, [ACCESS_COMMON, ACCESS_COMMON]);
        assert!(read.kept[0].global_takes());

        // UAV -> UAV on the colour twin stays exact (including direct-queue layouts 18 and 20).
        let uav_to_uav = twin_global_for(
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
            [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            true,
        )
        .expect("UAV -> UAV twin barrier preserved");
        assert_eq!(uav_to_uav.sync, [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING]);
        assert_eq!(uav_to_uav.access, [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS]);
        assert!(uav_to_uav.global_takes());

        for dq_layout in [18u32, 20u32] {
            let dq_twin = twin_global_for(
                [LAYOUT_DEPTH_STENCIL_WRITE, dq_layout],
                [SYNC_DEPTH_STENCIL, SYNC_COMPUTE_SHADING],
                [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_UNORDERED_ACCESS],
                true,
            )
            .expect("direct-queue COMMON/UAV layout must emit twin global barrier");
            let mut read = Read::default();
            read.kept.push(dq_twin);
            read.host_access_for(true);
            assert!(read.kept[0].global_takes());
        }

        // Unknown sync/access values pass through untouched so Read::take promotes to FULL.
        let unknown = twin_global_for(
            [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_SHADER_RESOURCE],
            [0x4000_0000, SYNC_PIXEL_SHADING],
            [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_SHADER_RESOURCE],
            true,
        )
        .expect("unknown bits must not be silently dropped");
        assert!(!unknown.known());
    }

    #[test]
    fn v2_around_narrows_known_layouts_and_preserves_common_undefined_and_legacy_fallback() {
        let null = std::ptr::null_mut();

        let [rt_to, rt_back] = around_for(null, WHOLE, LAYOUT_RENDER_TARGET, ACCESS_COPY_SOURCE, true);
        assert_eq!(rt_to.sync, [SYNC_RENDER_TARGET, SYNC_COPY]);
        assert_eq!(rt_to.access, [ACCESS_RENDER_TARGET, ACCESS_COPY_SOURCE]);
        assert_eq!(rt_back.sync, [SYNC_COPY, SYNC_RENDER_TARGET]);
        assert_eq!(rt_back.access, [ACCESS_COPY_SOURCE, ACCESS_RENDER_TARGET]);

        let [uav_to, uav_back] = around_for(null, WHOLE, LAYOUT_UNORDERED_ACCESS, ACCESS_COPY_SOURCE, true);
        assert_eq!(uav_to.sync, [SYNC_ALL_SHADING | SYNC_CLEAR_UAV, SYNC_COPY]);
        assert_eq!(uav_to.access, [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE]);
        assert_eq!(uav_back.sync, [SYNC_COPY, SYNC_ALL_SHADING | SYNC_CLEAR_UAV]);
        assert_eq!(uav_back.access, [ACCESS_COPY_SOURCE, ACCESS_UNORDERED_ACCESS]);

        let [ds_to, ds_back] = around_for(null, WHOLE, LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_COPY_SOURCE, true);
        assert_eq!(ds_to.sync, [SYNC_DEPTH_STENCIL, SYNC_COPY]);
        assert_eq!(ds_to.access, [ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ, ACCESS_COPY_SOURCE]);
        assert_eq!(ds_back.sync, [SYNC_COPY, SYNC_DEPTH_STENCIL]);

        let [srv_to, _] = around_for(null, WHOLE, LAYOUT_SHADER_RESOURCE, ACCESS_COPY_DEST, true);
        assert_eq!(srv_to.sync, [SYNC_ALL_SHADING, SYNC_COPY]);
        assert_eq!(srv_to.access, [ACCESS_SHADER_RESOURCE, ACCESS_COPY_DEST]);

        // Both GENERIC_READ and DIRECT_GENERIC_READ include SYNC_DEPTH_STENCIL.
        for gr_layout in [LAYOUT_GENERIC_READ, LAYOUT_DIRECT_GENERIC_READ] {
            let [gr_to, gr_back] = around_for(null, WHOLE, gr_layout, ACCESS_COPY_DEST, true);
            assert_eq!(
                gr_to.sync,
                [SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL | SYNC_COPY | SYNC_RESOLVE, SYNC_COPY]
            );
            assert_eq!(gr_to.access, [ACCESS_COMMON, ACCESS_COPY_DEST]);
            assert_eq!(
                gr_back.sync,
                [SYNC_COPY, SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL | SYNC_COPY | SYNC_RESOLVE]
            );
        }

        // LAYOUT_COMMON and LAYOUT_DISPLAYED conservatively keep SYNC_ALL / ACCESS_COMMON.
        for common_layout in [LAYOUT_COMMON, 18, LAYOUT_DISPLAYED, 999] {
            let [to, back] = around_for(null, WHOLE, common_layout, ACCESS_COPY_SOURCE, true);
            assert_eq!(to.sync, [SYNC_ALL, SYNC_COPY]);
            assert_eq!(to.access, [ACCESS_COMMON, ACCESS_COPY_SOURCE]);
            assert_eq!(back.sync, [SYNC_COPY, SYNC_ALL]);
            assert_eq!(back.access, [ACCESS_COPY_SOURCE, ACCESS_COMMON]);
        }

        // LAYOUT_UNDEFINED keeps SYNC_NONE / ACCESS_NO_ACCESS.
        let [undef_to, undef_back] = around_for(null, WHOLE, LAYOUT_UNDEFINED, ACCESS_COPY_DEST, true);
        assert_eq!(undef_to.sync, [SYNC_NONE, SYNC_COPY]);
        assert_eq!(undef_to.access, [ACCESS_NO_ACCESS, ACCESS_COPY_DEST]);
        assert_eq!(undef_back.sync, [SYNC_COPY, SYNC_NONE]);
        assert_eq!(undef_back.access, [ACCESS_COPY_DEST, ACCESS_NO_ACCESS]);

        // v2=false restores exact legacy SYNC_ALL / ACCESS_COMMON for known layouts.
        let [leg_to, leg_back] = around_for(null, WHOLE, LAYOUT_RENDER_TARGET, ACCESS_COPY_SOURCE, false);
        assert_eq!(leg_to.sync, [SYNC_ALL, SYNC_COPY]);
        assert_eq!(leg_to.access, [ACCESS_COMMON, ACCESS_COPY_SOURCE]);
        assert_eq!(leg_back.sync, [SYNC_COPY, SYNC_ALL]);
        assert_eq!(leg_back.access, [ACCESS_COPY_SOURCE, ACCESS_COMMON]);
    }

    #[test]
    fn v2_depth_written_narrows_entry_side_and_keeps_exit_conservative() {
        let null = std::ptr::null_mut();
        let [enter, exit] = depth_written_for(null, true);
        assert_eq!(enter.sync, [SYNC_COPY | SYNC_DEPTH_STENCIL | SYNC_ALL_SHADING, SYNC_DEPTH_STENCIL]);
        assert_eq!(enter.sync[0] & (SYNC_ALL | SYNC_RENDER_TARGET | SYNC_BUILD_RTAS), 0);
        assert_eq!(enter.access, [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE]);
        assert_eq!(exit.sync, [SYNC_DEPTH_STENCIL, SYNC_ALL]);
        assert_eq!(exit.access, [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON]);

        // v2=false restores legacy SYNC_ALL on both sides.
        let [leg_enter, leg_exit] = depth_written_for(null, false);
        assert_eq!(leg_enter.sync, [SYNC_ALL, SYNC_DEPTH_STENCIL]);
        assert_eq!(leg_exit.sync, [SYNC_DEPTH_STENCIL, SYNC_ALL]);
    }

    #[test]
    fn v2_title_transition_record_narrows_legacy_states_within_known_image() {
        let r = title_transition_record(0x1000, u32::MAX, 0x4, 0x80, true);
        assert_eq!(r.sync, [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING]);
        assert_eq!(r.access, [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE]);
        assert_eq!(r.layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
        assert!(Global { sync: r.sync, access: r.access }.known());

        let uav_to_cs = title_transition_record(0x1000, u32::MAX, 0x8, 0x40, true);
        assert_eq!(uav_to_cs.sync, [SYNC_ALL_SHADING, SYNC_ALL_SHADING]);
        assert_eq!(uav_to_cs.access, [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]);
        assert!(Global { sync: uav_to_cs.sync, access: uav_to_cs.access }.known());

        // Console compression hint bits (bit 25+) are masked out by texture_state.
        let with_xbox_hints = title_transition_record(0x1000, 0, 0x8000_0004, 0x4000_0400, true);
        assert_eq!(with_xbox_hints.sync, [SYNC_RENDER_TARGET, SYNC_COPY]);
        assert_eq!(with_xbox_hints.access, [ACCESS_RENDER_TARGET, ACCESS_COPY_DEST]);

        // COMMON (0) conservatively retains SYNC_ALL / ACCESS_COMMON.
        let from_common = title_transition_record(0x1000, u32::MAX, 0, 0x8, true);
        assert_eq!(from_common.sync, [SYNC_ALL, SYNC_ALL_SHADING]);
        assert_eq!(from_common.access, [ACCESS_COMMON, ACCESS_UNORDERED_ACCESS]);

        // v2=false restores legacy SYNC_ALL / ACCESS_COMMON on both sides.
        let legacy = title_transition_record(0x1000, u32::MAX, 0x4, 0x80, false);
        assert_eq!(legacy.sync, [SYNC_ALL, SYNC_ALL]);
        assert_eq!(legacy.access, [ACCESS_COMMON, ACCESS_COMMON]);
    }

    #[test]
    fn v2_legacy_buffer_batch_preserves_copy_dest_and_indirect_while_skipping_begin_only_and_rar() {
        const BEGIN_ONLY: u32 = 1;
        const GENERIC_READ: u32 = 0x1 | 0x2 | 0x40 | 0x80 | 0x200 | 0x800;

        // BEGIN_ONLY split barriers and aliasing barriers emit nothing.
        assert_eq!(legacy_buffer_batch_global(&[(0, BEGIN_ONLY, 0x8, 0x40), (2, BEGIN_ONLY, 0, 0), (1, 0, 0, 0)], true), None);

        // Single non-aggregate same-stage RAR (PIXEL_SRV -> PIXEL_SRV, COPY_SOURCE -> COPY_SOURCE)
        // emits nothing, while multi-stage NON_PIXEL_SRV (0x40 -> 0x40) and subset-stage
        // GENERIC_READ -> CBV are preserved for cross-stage / transitive waits.
        assert_eq!(legacy_buffer_batch_global(&[(0, 0, 0x80, 0x80), (0, 0, 0x800, 0x800)], true), None);
        assert!(legacy_buffer_batch_global(&[(0, 0, 0x40, 0x40)], true).is_some());
        assert!(legacy_buffer_batch_global(&[(0, 0, GENERIC_READ, 0x1)], true).is_some());

        // COPY_DEST (0x400) -> NON_PIXEL_SRV | INDIRECT_ARGUMENT (0x240) MUST NEVER be swallowed!
        let copy_to_indirect = legacy_buffer_batch_global(&[(0, 0, 0x400, 0x240)], false)
            .expect("COPY_DEST -> SRV|INDIRECT must emit a barrier");
        assert_eq!(copy_to_indirect.sync[0], SYNC_COPY);
        assert_eq!(copy_to_indirect.access[0], ACCESS_COPY_DEST);
        assert_eq!(
            copy_to_indirect.sync[1],
            SYNC_VERTEX_SHADING | SYNC_COMPUTE_SHADING | SYNC_EXECUTE_INDIRECT
        );
        assert_eq!(copy_to_indirect.access[1], ACCESS_SHADER_RESOURCE | ACCESS_INDIRECT_ARGUMENT);
        assert!(copy_to_indirect.orders_indirect());
        assert!(copy_to_indirect.global_takes());
        assert_eq!(copy_to_indirect.sync[0] & (SYNC_ALL | SYNC_BUILD_RTAS | SYNC_RENDER_TARGET), 0);
        assert_eq!(copy_to_indirect.sync[1] & (SYNC_ALL | SYNC_BUILD_RTAS | SYNC_RENDER_TARGET), 0);

        // SRV (0x40) -> INDIRECT_ARGUMENT (0x200) is NOT dropped as RAR because it orders indirect.
        let srv_to_indirect = legacy_buffer_batch_global(&[(0, 0, 0x40, 0x200)], false)
            .expect("SRV -> INDIRECT_ARGUMENT must not be dropped");
        assert!(srv_to_indirect.orders_indirect());
        assert!(srv_to_indirect.global_takes());

        // UAV (kind=2) narrows to SYNC_ALL_SHADING | SYNC_CLEAR_UAV without BUILD_RTAS or RENDER_TARGET.
        let uav = legacy_buffer_batch_global(&[(2, 0, 0, 0)], true).expect("UAV barrier emits narrowed global");
        assert_eq!(uav.sync, [SYNC_ALL_SHADING | SYNC_CLEAR_UAV, SYNC_ALL_SHADING | SYNC_CLEAR_UAV]);
        assert_eq!(uav.access, [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS]);
        assert_eq!(uav.sync[0] & (SYNC_ALL | SYNC_BUILD_RTAS | SYNC_RENDER_TARGET | SYNC_DEPTH_STENCIL), 0);
        assert!(uav.global_takes());

        // Merging COMMON with a specific state collapses SYNC_ALL cleanly (no illegal bit OR with SYNC_ALL)
        // and enforces AccessAfter=COMMON when AccessBefore=COMMON.
        let merged_common = legacy_buffer_batch_global(&[(0, 0, 0, 0x40), (2, 0, 0, 0)], false)
            .expect("COMMON transition emits valid global");
        assert_eq!(merged_common.sync[0], SYNC_ALL);
        assert_eq!(merged_common.access, [ACCESS_COMMON, ACCESS_COMMON]);
        assert!(merged_common.global_takes());
    }

    #[test]
    fn v2_direct_uav_layout_matches_uav_in_side_and_twin_global() {
        assert!(is_uav_layout(LAYOUT_UNORDERED_ACCESS));
        assert!(is_uav_layout(LAYOUT_DIRECT_UNORDERED_ACCESS));
        assert!(!is_uav_layout(LAYOUT_COMMON));

        // `side()` must map DIRECT_QUEUE_UNORDERED_ACCESS (20) identically to
        // UNORDERED_ACCESS (3) for depth-UAV textures (both normal and NO_ACCESS).
        assert_eq!(
            side(LAYOUT_DIRECT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true),
            side(LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true),
        );
        assert_eq!(
            side(LAYOUT_DIRECT_UNORDERED_ACCESS, ACCESS_NO_ACCESS, SYNC_NONE, true),
            side(LAYOUT_UNORDERED_ACCESS, ACCESS_NO_ACCESS, SYNC_NONE, true),
        );
        assert_eq!(
            layout_sync_access(LAYOUT_DIRECT_UNORDERED_ACCESS),
            layout_sync_access(LAYOUT_UNORDERED_ACCESS),
        );
        assert_eq!(
            twin_global_for(
                [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DIRECT_UNORDERED_ACCESS],
                [SYNC_DEPTH_STENCIL, SYNC_COMPUTE_SHADING],
                [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_UNORDERED_ACCESS],
                true,
            ),
            twin_global_for(
                [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_UNORDERED_ACCESS],
                [SYNC_DEPTH_STENCIL, SYNC_COMPUTE_SHADING],
                [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_UNORDERED_ACCESS],
                true,
            ),
        );
    }

    #[test]
    fn v2_transition_batch_splits_on_repeated_resource_and_chunk_limit() {
        let collect_ranges = |keys: &[usize], max_chunk: usize| -> Vec<(usize, usize)> {
            let mut out = Vec::new();
            let mut start = 0;
            while start < keys.len() {
                let end = transition_batch_end(keys, start, max_chunk);
                out.push((start, end));
                start = end;
            }
            out
        };

        // Distinct textures stay in one batch up to max_chunk.
        assert_eq!(collect_ranges(&[10, 20, 30], 256), vec![(0, 3)]);
        assert_eq!(collect_ranges(&[10, 20, 30, 40, 50], 2), vec![(0, 2), (2, 4), (4, 5)]);

        // Same depth texture transitioning DEPTH_WRITE -> UAV -> SRV splits cleanly.
        assert_eq!(collect_ranges(&[10, 10], 256), vec![(0, 1), (1, 2)]);
        assert_eq!(collect_ranges(&[10, 20, 10, 30], 256), vec![(0, 2), (2, 4)]);
        assert_eq!(collect_ranges(&[10, 20, 30, 20, 10], 256), vec![(0, 3), (3, 5)]);
    }

    #[test]
    fn sync_none_is_kept_only_with_no_access() {
        let cases = [
            (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, false),
            (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, true),
            (LAYOUT_COPY_DEST, ACCESS_COPY_DEST, false),
            (LAYOUT_RENDER_TARGET, ACCESS_COMMON, false),
        ];
        for (layout, access, depth_unordered) in cases {
            let (_, actual_access, sync) = side(layout, access, SYNC_NONE, depth_unordered);
            assert_ne!(actual_access, ACCESS_NO_ACCESS);
            assert_eq!(sync, SYNC_ALL);
        }

        assert_eq!(
            side(LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_GENERIC_READ, ACCESS_NO_ACCESS, SYNC_NONE),
        );
        assert_eq!(
            side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE),
        );
    }

    #[test]
    fn sync_all_is_never_combined_with_other_scopes() {
        let (_, _, sync) = side(
            LAYOUT_SHADER_RESOURCE,
            ACCESS_SHADER_RESOURCE,
            SYNC_ALL | SYNC_COPY,
            false,
        );
        assert_eq!(sync, SYNC_ALL);
    }

    #[test]
    fn legacy_texture_barrier_fallback_maps_enhanced_layouts() {
        let dummy = std::ptr::dangling_mut::<core::ffi::c_void>();
        // COMMON -> COPY_DEST is valid for legacy ResourceBarrier fallback.
        let [from_common, _] = around_for(dummy, WHOLE, LAYOUT_COMMON, ACCESS_COPY_DEST, true);
        // Non-COMMON source layouts (e.g. SHADER_RESOURCE -> COPY_DEST) must NOT fabricate illegal legacy barriers.
        let [from_srv, back_to_srv] = around_for(dummy, WHOLE, LAYOUT_SHADER_RESOURCE, ACCESS_COPY_DEST, true);
        let noop = Texture {
            sync: [SYNC_ALL, SYNC_ALL],
            access: [ACCESS_COMMON, ACCESS_COMMON],
            layout: [LAYOUT_COMMON, LAYOUT_UNDEFINED],
            resource: dummy,
            sub: [2, 1, 0, 1, 0, 1],
            flags: 0,
        };
        let (converted, skipped) = legacy_texture_transitions(&[from_common, from_srv, noop, back_to_srv]);
        assert_eq!(skipped, 2, "non-COMMON enhanced source layouts must be skipped");
        assert!(!can_record_legacy_textures(&[from_common, from_srv]));
        assert!(can_record_legacy_textures(&[from_common, noop]));
        assert_eq!(converted.len(), 1);
        assert_eq!(converted[0].1, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES);
        assert_eq!(converted[0].2, D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(converted[0].3, D3D12_RESOURCE_STATE_COPY_DEST);
    }
}
