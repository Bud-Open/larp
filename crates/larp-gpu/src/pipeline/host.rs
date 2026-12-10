//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`larp_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use larp_shader::emit::{HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Foundation::{CloseHandle, E_FAIL, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{Interface, PCSTR};

use super::{Shader, Translated};
use crate::host::host;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
    /// Cached output of [`GraphicsState::describe`], invalidated if `read` mutates state.
    described: OnceLock<String>,
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            described: OnceLock::new(),
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

impl GraphicsState {
    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers). Whether it took anything from it.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) -> bool {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return false;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        self.described.take();
        true
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// its blob on disk and of the key a title pipeline has across runs.
    /// Cached per `GraphicsState` so creation (`key_of`) and host pipeline
    /// building (`blobs::name`) do not format it twice.
    pub(crate) fn describe(&self) -> &str {
        self.described.get_or_init(|| self.format_description())
    }

    fn format_description(&self) -> String {
        use std::fmt::Write;
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        let mut out = String::with_capacity(2048);
        let _ = write!(
            out,
            "{:?} {} {:?} {:?}{bounds} [",
            self.blend, self.sample_mask, self.rasterizer, self.depth,
        );
        let mut elem = String::new();
        for (idx, (e, name)) in self.inputs.iter().zip(&self.names).enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            elem.clear();
            let _ = write!(
                elem,
                "{name:?} {} {} {} {} {} {}",
                e.SemanticIndex,
                e.Format.0,
                e.InputSlot,
                e.AlignedByteOffset,
                e.InputSlotClass.0,
                e.InstanceDataStepRate
            );
            let _ = write!(out, "{elem:?}");
        }
        let _ = write!(
            out,
            "] {} {} {:?} {} {:?}",
            self.strip_cut.0, self.topology.0, self.targets, self.depth_format.0, self.samples
        );
        out
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                next[slot] = offset + bytes;
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables.
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// GPU virtual address of the immutable device-local copy of this stage's
    /// constant table (`SLOT_CODE_TABLE` / `SLOT_CODE_TABLE_PS`), or `0` when
    /// none is bound (#394).
    pub(crate) code_table: u64,
    /// The program walks structures by the sites table
    /// (`larp_shader::emit::sites::listed`) and binds no host structure
    /// view: what `crate::rt::walks_bound` is told of at each bind.
    pub(crate) walks_listed: bool,
    /// Its replacement picks structures from the view heap
    /// (`crate::shader_replace::heap_structures`): each bind keeps what the
    /// heap's structure slots show (`crate::rt::heap_structures`).
    pub(crate) heap_structures: bool,
    /// The stage runs its program's quad mask variant (`Shader::quad_translated`).
    pub(crate) quad: bool,
    /// What a bind reads of the stage's program ([`Plan`]).
    pub(crate) plan: Plan,
}

/// What a bind of a stage reads of its program alone, laid out once when
/// the host pipeline is made (`crate::draw`'s `bind` and `table_lists`).
pub(crate) struct Plan {
    /// It reads its view tables through lists (`t<SLOT_TABLES>`).
    pub(crate) lists: bool,
    /// It reads title memory by address (`t<SLOT_MEMORY>`); it traces a
    /// host structure (a structure view's root SRV).
    pub(crate) memory: bool,
    pub(crate) structures: bool,
    /// The root SRV slots whose raw view's early bytes the shader adds
    /// (`USER_VIEW_BIAS`), one bit per slot.
    pub(crate) biased: [u64; 4],
    /// The user-data entry that holds structure view k's title address:
    /// (root parameter, dword).
    pub(crate) structure_user: [Option<(u8, u32)>; larp_shader::emit::sites::RTAS_VIEWS as usize],
    /// The used-resource entries read through tables.
    pub(crate) table_used: Vec<larp_shader::UsedResource>,
    /// The tables whose user-data dword the stage reads or whose entries it
    /// names, by root parameter in order.
    pub(crate) tables: Vec<TablePlan>,
}

/// One table of a [`Plan`].
pub(crate) struct TablePlan {
    pub(crate) slot: u8,
    /// Its used-resource entries.
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// The kind the stage names entry k as (its first used-resource entry
    /// there), for k up to the highest entry it names.
    pub(crate) named: Vec<Option<larp_shader::ResourceType>>,
    /// The entries it names, a bit each (entry k: bit k % 64 of word
    /// k / 64): what a bind tests a list's owed entries against.
    pub(crate) named_bits: Vec<u64>,
    /// The views it picks by a root constant (`root_indexed_views`).
    pub(crate) indexed: Vec<larp_shader::resource::RootIndexedView>,
    /// The entries the shader moves halves through (`half_views`), in order,
    /// each once; and their dwords as the shader gives them.
    pub(crate) halves: Vec<u32>,
    pub(crate) half_dwords: Vec<u32>,
    /// The entries whose dword the shader takes as a view's slot alone
    /// (`slot_views`), as bits (entry k is bit k % 64 of word k / 64);
    /// `every_slot`: every entry of the table. At the others a buffer
    /// view's bytes may be named by their place.
    pub(crate) slot_bits: Vec<u64>,
    pub(crate) every_slot: bool,
    /// The constant views in the table the shader reads (`constant_reads`):
    /// dword of the view, end of its reads at fixed offsets, reads at
    /// computed ones. Diagnostics builds.
    #[cfg(feature = "diagnostics")]
    pub(crate) constant_reads: Vec<(u32, u32, u32)>,
}

impl Plan {
    fn of(t: &Translated) -> Plan {
        use larp_shader::RootType;
        use larp_shader::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};
        let host = &t.host;
        let mut biased = [0u64; 4];
        for u in host.user_data.iter().filter(|u| u.root == RootType::Other(USER_VIEW_BIAS)) {
            biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
        }
        let mut structure_user = [None; sites::RTAS_VIEWS as usize];
        for (k, user) in structure_user.iter_mut().enumerate() {
            *user = host
                .user_data
                .iter()
                .find(|u| u.root == RootType::Other(sites::USER_RTAS + k as u32))
                .map(|u| (u.slot, u.dword));
        }
        let table_used: Vec<_> = t.used.iter().filter(|u| u.root == RootType::Table).copied().collect();
        let mut slots: Vec<u8> = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(table_used.iter().map(|u| u.slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let tables = slots
            .into_iter()
            .map(|slot| {
                let used: Vec<_> = table_used.iter().filter(|u| u.slot == slot).copied().collect();
                let mut named = Vec::new();
                for u in &used {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(u.kind);
                }
                let mut named_bits = vec![0u64; named.len().div_ceil(64)];
                for (k, _) in named.iter().enumerate().filter(|(_, kind)| kind.is_some()) {
                    named_bits[k / 64] |= 1 << (k % 64);
                }
                let half_dwords: Vec<u32> = host.half_views.iter().filter(|h| h.0 == slot).map(|h| h.1).collect();
                let mut halves: Vec<u32> = half_dwords.iter().map(|d| d / 8).collect();
                halves.sort_unstable();
                halves.dedup();
                TablePlan {
                    slot,
                    used,
                    named,
                    named_bits,
                    indexed: host.root_indexed_views.iter().filter(|v| v.table_slot == slot).copied().collect(),
                    halves,
                    half_dwords,
                    slot_bits: {
                        let mut bits = Vec::new();
                        for v in host.slot_views.iter().filter(|v| v.0 == slot && v.1 != larp_shader::emit::EVERY_ENTRY) {
                            let at = v.1 as usize / 64;
                            if bits.len() <= at {
                                bits.resize(at + 1, 0u64);
                            }
                            bits[at] |= 1 << (v.1 % 64);
                        }
                        bits
                    },
                    every_slot: host.slot_views.contains(&(slot, larp_shader::emit::EVERY_ENTRY)),
                    #[cfg(feature = "diagnostics")]
                    constant_reads: host
                        .constant_reads
                        .iter()
                        .filter(|r| r.0 == slot)
                        .map(|&(_, dword, end, computed)| (dword, end, computed))
                        .collect(),
                }
            })
            .collect();
        Plan {
            lists: host.root_srvs.contains(&SLOT_TABLES),
            memory: host.root_srvs.contains(&SLOT_MEMORY),
            structures: host.root_srvs.iter().any(|&s| sites::is_rtas_slot(s)),
            biased,
            structure_user,
            table_used,
            tables,
        }
    }

    /// Whether the shader adds the early bytes of root SRV `slot`'s raw view.
    pub(crate) fn biased(&self, slot: u8) -> bool {
        self.biased[usize::from(slot / 64)] & 1 << (slot % 64) != 0
    }
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        if self.quad { self.shader.quad_translated() } else { self.shader.translated() }
            .expect("host pipelines are made from translated shaders")
    }
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Pre-cast `IUnknown` handles so `State::bind` skips COM `QueryInterface` per switch.
    pub(crate) pso_unk: Option<windows::core::IUnknown>,
    pub(crate) root_unk: Option<windows::core::IUnknown>,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`larp_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    /// The title's sample count and sample mask for it (1 and all enabled for
    /// compute): what the quad sample mask is compared with
    /// (`crate::draw::State::quad_class`).
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    /// A quad mask variant (`super::quad_pipeline`) of a title pipeline with
    /// no pixel stage, which it was given (`super::quad_mask_stage`).
    pub(crate) quad_stage: bool,
    /// What the card's time spent in it goes under (`crate::cardzones::pipeline`): made at its
    /// first mark and kept for the run.
    pub(crate) card_name: std::sync::OnceLock<&'static str>,
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

/// Exact key for one D3D12 root parameter emitted for a translated shader.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum RootParamKey {
    Constants {
        visibility: i32,
        register: u32,
        space: u32,
        num_values: u32,
    },
    Descriptor {
        kind: i32,
        visibility: i32,
        register: u32,
        space: u32,
        flags: i32,
    },
    SingleRangeTable {
        visibility: i32,
        range_type: i32,
        register: u32,
        space: u32,
        flags: i32,
    },
}

/// Exact key for one static sampler emitted for a translated shader.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct StaticSamplerKey {
    visibility: i32,
    register: u32,
    space: u32,
    filter: i32,
    address: [i32; 3],
    mip_lod_bias: u32,
    max_anisotropy: u32,
    comparison: i32,
    border: i32,
    min_lod: u32,
    max_lod: u32,
}

/// Exact key for a cached D3D12 root signature + serialized blob.
#[derive(Clone, PartialEq, Eq, Hash)]
struct RootSigKey {
    device: usize,
    compute: bool,
    params: Vec<RootParamKey>,
    samplers: Vec<StaticSamplerKey>,
}

struct CachedRootSig {
    root: ID3D12RootSignature,
    blob: Arc<[u8]>,
}

// SAFETY: D3D12 root signatures are immutable and free-threaded COM objects.
unsafe impl Send for CachedRootSig {}
// SAFETY: as above.
unsafe impl Sync for CachedRootSig {}

enum RootBinding {
    UserData(u32),
    Cbv(u8),
    Srv(u8),
    Uav(u8),
}

/// Visits every root parameter and static sampler of `t` in the exact order
/// declared in the host root signature, calling `on_param` and `on_sampler`.
fn visit_stage_root_layout(
    t: &HostShader,
    visibility: D3D12_SHADER_VISIBILITY,
    mut on_param: impl FnMut(RootBinding, RootParamKey),
    mut on_sampler: impl FnMut(StaticSamplerKey),
) {
    let dwords = t.user_data_dwords();
    if dwords > 0 {
        on_param(
            RootBinding::UserData(dwords),
            RootParamKey::Constants {
                visibility: visibility.0,
                register: 0,
                space: USER_DATA_SPACE,
                num_values: dwords,
            },
        );
    }
    for (slots, kind) in [
        (&t.root_cbvs, D3D12_ROOT_PARAMETER_TYPE_CBV),
        (&t.root_srvs, D3D12_ROOT_PARAMETER_TYPE_SRV),
        (&t.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV),
    ] {
        for &slot in slots {
            let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
            // A one-view table: the title's root UAVs, a view of
            // the buffer's host copy whose size bounds the shader's
            // writes, and our table lists (`SLOT_TABLES`), which the
            // view of the scratch chunk bounds. Everything else is a
            // root descriptor: the title's root SRVs and constant
            // views, at their bytes in the host copy
            // (`crate::draw`), and ours (the tables of strides and
            // of raw view shifts, the directory of title memory by
            // address and its fault notes, ray tracing's).
            let tabled = if uav {
                !(slot == larp_shader::emit::SLOT_FAULTS
                    || slot == larp_shader::emit::sites::SLOT_RT_COUNTS
                    || crate::rt::is_positions_slot(slot))
            } else {
                kind == D3D12_ROOT_PARAMETER_TYPE_SRV && slot == larp_shader::emit::SLOT_TABLES
            };
            let binding = match kind {
                D3D12_ROOT_PARAMETER_TYPE_CBV => RootBinding::Cbv(slot),
                D3D12_ROOT_PARAMETER_TYPE_SRV => RootBinding::Srv(slot),
                _ => RootBinding::Uav(slot),
            };
            let key = if tabled {
                RootParamKey::SingleRangeTable {
                    visibility: visibility.0,
                    range_type: if uav {
                        D3D12_DESCRIPTOR_RANGE_TYPE_UAV.0
                    } else {
                        D3D12_DESCRIPTOR_RANGE_TYPE_SRV.0
                    },
                    register: u32::from(slot),
                    space: ROOT_CBV_SPACE,
                    flags: (D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                        | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE)
                        .0,
                }
            } else {
                RootParamKey::Descriptor {
                    kind: kind.0,
                    visibility: visibility.0,
                    register: u32::from(slot),
                    space: ROOT_CBV_SPACE,
                    flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE.0,
                }
            };
            on_param(binding, key);
        }
    }
    for (n, s) in t.static_samplers.iter().enumerate() {
        on_sampler(StaticSamplerKey {
            visibility: visibility.0,
            register: n as u32,
            space: SAMPLER_SPACE,
            filter: s.filter as i32,
            address: [s.address[0] as i32, s.address[1] as i32, s.address[2] as i32],
            mip_lod_bias: s.mip_lod_bias.to_bits(),
            max_anisotropy: s.max_anisotropy,
            comparison: s.comparison as i32,
            border: s.border as i32,
            min_lod: s.min_lod.to_bits(),
            max_lod: s.max_lod.to_bits(),
        });
    }
}

fn cached_root_signature(
    device: &ID3D12Device,
    key: &RootSigKey,
) -> windows::core::Result<(ID3D12RootSignature, Arc<[u8]>)> {
    static CACHE: OnceLock<RwLock<HashMap<RootSigKey, CachedRootSig>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(hit) = cache.read().unwrap_or_else(|e| e.into_inner()).get(key) {
        return Ok((hit.root.clone(), hit.blob.clone()));
    }
    let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::with_capacity(key.params.len());
    let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
    for p in &key.params {
        match *p {
            RootParamKey::Constants { visibility, register, space, num_values } => {
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: register,
                            RegisterSpace: space,
                            Num32BitValues: num_values,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY(visibility),
                });
            }
            RootParamKey::Descriptor { kind, visibility, register, space, flags } => {
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE(kind),
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: register,
                            RegisterSpace: space,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAGS(flags),
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY(visibility),
                });
            }
            RootParamKey::SingleRangeTable { visibility, range_type, register, space, flags } => {
                ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                    RangeType: D3D12_DESCRIPTOR_RANGE_TYPE(range_type),
                    NumDescriptors: 1,
                    BaseShaderRegister: register,
                    RegisterSpace: space,
                    Flags: D3D12_DESCRIPTOR_RANGE_FLAGS(flags),
                    OffsetInDescriptorsFromTableStart: 0,
                }));
                let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last().expect("pushed range");
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                            NumDescriptorRanges: 1,
                            pDescriptorRanges: range,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY(visibility),
                });
            }
        }
    }
    let samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = key
        .samplers
        .iter()
        .map(|s| D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER(s.filter),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0]),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1]),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2]),
            MipLODBias: f32::from_bits(s.mip_lod_bias),
            MaxAnisotropy: s.max_anisotropy,
            ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison),
            BorderColor: D3D12_STATIC_BORDER_COLOR(s.border),
            MinLOD: f32::from_bits(s.min_lod),
            MaxLOD: f32::from_bits(s.max_lod),
            ShaderRegister: s.register,
            RegisterSpace: s.space,
            ShaderVisibility: D3D12_SHADER_VISIBILITY(s.visibility),
        })
        .collect();
    let (root, bytes) = root_signature(device, &params, &samplers, key.compute)?;
    drop(ranges);
    let blob: Arc<[u8]> = Arc::from(bytes);
    let mut guard = cache.write().unwrap_or_else(|e| e.into_inner());
    let entry = guard.entry(key.clone()).or_insert_with(|| CachedRootSig { root, blob });
    Ok((entry.root.clone(), entry.blob.clone()))
}

fn code_table_buffer_desc(bytes: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: bytes.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    }
}

/// Private synchronous COPY-queue uploader for immutable per-table constant
/// buffers (`SLOT_CODE_TABLE` / `SLOT_CODE_TABLE_PS`, #394).
struct CodeTableCopyRig {
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    fence_val: u64,
    event: HANDLE,
    staging: ID3D12Resource,
    staging_ptr: *mut u8,
    staging_cap: u64,
}

// SAFETY: `CodeTableCopyRig` (D3D12 objects, Win32 event handle, and
// persistently mapped upload pointer) is only ever accessed under `POOL` mutex.
unsafe impl Send for CodeTableCopyRig {}

impl Drop for CodeTableCopyRig {
    fn drop(&mut self) {
        // SAFETY: `staging` was persistently mapped at creation; unmap before release.
        unsafe { self.staging.Unmap(0, None) };
        if !self.event.is_invalid() {
            // SAFETY: owned Win32 event handle from `CreateEventW`.
            let _ = unsafe { CloseHandle(self.event) };
        }
    }
}

impl CodeTableCopyRig {
    fn new(device: &ID3D12Device, initial_cap: u64) -> windows::core::Result<Self> {
        let cap = initial_cap.max(64 * 1024).next_multiple_of(256);
        // SAFETY: plain D3D12 object creation on a live device.
        let queue: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?
        };
        let alloc: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)? };
        let list: ID3D12GraphicsCommandList =
            unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None)? };
        // Keep the list closed at rest so `upload` can always reset allocator + list.
        unsafe { list.Close()? };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        let event = unsafe { CreateEventW(None, false, false, None)? };
        let (staging, staging_ptr) = match Self::make_staging(device, cap) {
            Ok(pair) => pair,
            Err(e) => {
                // SAFETY: owned Win32 event handle; avoid leak on early failure.
                let _ = unsafe { CloseHandle(event) };
                return Err(e);
            }
        };
        Ok(Self {
            queue,
            alloc,
            list,
            fence,
            fence_val: 0,
            event,
            staging,
            staging_ptr,
            staging_cap: cap,
        })
    }

    fn make_staging(
        device: &ID3D12Device,
        cap: u64,
    ) -> windows::core::Result<(ID3D12Resource, *mut u8)> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = code_table_buffer_desc(cap);
        let mut buf: Option<ID3D12Resource> = None;
        // SAFETY: plain committed upload buffer creation; out pointer is ours.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut buf,
            )?;
        }
        let buf = buf.ok_or_else(|| windows::core::Error::from(E_FAIL))?;
        let mut ptr = std::ptr::null_mut();
        let no_read = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: subresource 0 of an upload buffer mapped for CPU writes only.
        unsafe { buf.Map(0, Some(&no_read), Some(&mut ptr))? };
        Ok((buf, ptr.cast::<u8>()))
    }

    fn upload(
        &mut self,
        device: &ID3D12Device,
        dst: &ID3D12Resource,
        words: &[u32],
        bytes: u64,
    ) -> windows::core::Result<()> {
        if bytes > self.staging_cap {
            let new_cap = bytes
                .checked_next_multiple_of(64 * 1024)
                .ok_or_else(|| windows::core::Error::from(E_FAIL))?;
            let (new_buf, new_ptr) = Self::make_staging(device, new_cap)?;
            // Previous copy was already waited for on `self.fence`, so old staging is idle.
            unsafe { self.staging.Unmap(0, None) };
            self.staging = new_buf;
            self.staging_ptr = new_ptr;
            self.staging_cap = new_cap;
        }
        let payload_bytes = words.len() * 4;
        // SAFETY: `payload_bytes <= bytes <= self.staging_cap`, `self.staging_ptr`
        // is uniquely accessed under `POOL` mutex and idle from prior uploads.
        unsafe {
            let slice = std::slice::from_raw_parts_mut(self.staging_ptr, bytes as usize);
            for (d, w) in slice[..payload_bytes].chunks_exact_mut(4).zip(words) {
                d.copy_from_slice(&w.to_le_bytes());
            }
            slice[payload_bytes..].fill(0);
            self.alloc.Reset()?;
            self.list.Reset(&self.alloc, None)?;
            self.list.CopyBufferRegion(dst, 0, &self.staging, 0, bytes);
            self.list.Close()?;
            let cmd: ID3D12CommandList = self.list.cast()?;
            self.queue.ExecuteCommandLists(&[Some(cmd)]);
            let target = self.fence_val + 1;
            self.queue.Signal(&self.fence, target)?;
            self.fence_val = target;
            if self.fence.GetCompletedValue() < target {
                self.fence.SetEventOnCompletion(target, self.event)?;
                if WaitForSingleObject(self.event, INFINITE) != WAIT_OBJECT_0 {
                    return Err(windows::core::Error::from(E_FAIL));
                }
            }
            let done = self.fence.GetCompletedValue();
            if done == u64::MAX || done < target {
                return Err(windows::core::Error::from(E_FAIL));
            }
        }
        Ok(())
    }
}

/// Uploads a translated program's constant table (`words`) once per unique
/// payload into its own dedicated immutable `D3D12_HEAP_TYPE_DEFAULT` buffer
/// and returns its 256-byte-aligned GPU virtual address (#394).
///
/// Using one dedicated immutable buffer per unique table (~193 tables total,
/// ~12 MiB VRAM) guarantees the COPY queue never writes to a buffer that a
/// DIRECT/COMPUTE queue is concurrently reading as a root SRV: after the
/// synchronous upload finishes, the buffer decays back to `COMMON` and stays
/// strictly read-only for the life of the process.
fn code_table_address(device: &ID3D12Device, words: &[u32]) -> Option<u64> {
    if words.is_empty() {
        return Some(0);
    }
    struct DevicePool {
        by: HashMap<Vec<u32>, (u64, ID3D12Resource)>,
        rig: Option<CodeTableCopyRig>,
    }
    // SAFETY: only accessed under `POOL` mutex; D3D12 objects are free-threaded.
    unsafe impl Send for DevicePool {}
    static POOL: OnceLock<Mutex<HashMap<usize, DevicePool>>> = OnceLock::new();
    let pool_map = POOL.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = pool_map.lock().unwrap_or_else(|e| e.into_inner());
    let dev_key = device.as_raw() as usize;
    let pool = guard.entry(dev_key).or_insert_with(|| DevicePool {
        by: HashMap::new(),
        rig: None,
    });
    if let Some(&(gpu, _)) = pool.by.get(words) {
        return Some(gpu);
    }
    let raw_bytes = (words.len() as u64).checked_mul(4)?;
    let bytes = raw_bytes.checked_next_multiple_of(256)?;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = code_table_buffer_desc(bytes);
    let mut dst: Option<ID3D12Resource> = None;
    // SAFETY: plain committed default-heap buffer creation; out pointer is ours.
    if let Err(e) = unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut dst,
        )
    } {
        tracing::warn!(error = %e, bytes, "constant tables: failed to create default-heap buffer");
        return None;
    }
    let dst = dst?;
    if pool.rig.is_none() {
        match CodeTableCopyRig::new(device, bytes) {
            Ok(rig) => pool.rig = Some(rig),
            Err(e) => {
                tracing::warn!(error = %e, "constant tables: failed to create private copy rig");
                return None;
            }
        }
    }
    if let Err(e) = pool.rig.as_mut()?.upload(device, &dst, words, bytes) {
        tracing::warn!(error = %e, bytes, "constant tables: copy into device-local memory failed");
        // Drop the rig so a half-open list or wedged queue cannot poison later calls.
        pool.rig = None;
        return None;
    }
    // SAFETY: `dst` is a live committed buffer resource.
    let gpu = unsafe { dst.GetGPUVirtualAddress() };
    if gpu == 0 {
        tracing::warn!(bytes, "constant tables: null GPU virtual address");
        return None;
    }
    pool.by.insert(words.to_vec(), (gpu, dst));
    tracing::debug!(
        tables = pool.by.len(),
        dwords = words.len(),
        bytes,
        "constant tables: uploaded immutable device-local table"
    );
    Some(gpu)
}

fn build_stages(
    device: &ID3D12Device,
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool, &Translated)],
) -> Option<Vec<Stage>> {
    let mut param_index = 0u32;
    let mut bound = Vec::with_capacity(stages.len());
    for &(shader, visibility, quad, translated) in stages {
        let t = &translated.host;
        let code_table = if !t.code_table.is_empty() {
            code_table_address(device, &t.code_table)?
        } else {
            0
        };
        let mut stage = Stage {
            shader: shader.clone(),
            user_data: None,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            code_table,
            walks_listed: !t.root_srvs.iter().any(|&s| larp_shader::emit::sites::is_rtas_slot(s))
                && u64::from_str_radix(&shader.hash, 16).is_ok_and(larp_shader::emit::sites::listed),
            heap_structures: crate::shader_replace::heap_structures(&shader.hash),
            quad,
            plan: Plan::of(translated),
        };
        visit_stage_root_layout(
            t,
            visibility,
            |binding, _| {
                match binding {
                    RootBinding::UserData(dwords) => stage.user_data = Some((param_index, dwords)),
                    RootBinding::Cbv(slot) => stage.root_cbvs.push((slot, param_index)),
                    RootBinding::Srv(slot) => stage.root_srvs.push((slot, param_index)),
                    RootBinding::Uav(slot) => stage.root_uavs.push((slot, param_index)),
                }
                param_index += 1;
            },
            |_| {},
        );
        bound.push(stage);
    }
    Some(bound)
}

fn cached_rect_list_gs(
    vs_shader: &Shader,
    vs_dxil: &[u8],
    ps_shader: Option<&Shader>,
    ps_dxil: Option<&[u8]>,
    quad: bool,
    shaders: &[Arc<Shader>],
) -> Option<Arc<[u8]>> {
    static CACHE: OnceLock<RwLock<HashMap<(String, Option<String>, bool), Option<Arc<[u8]>>>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    let key = (vs_shader.hash.clone(), ps_shader.map(|s| s.hash.clone()), quad);
    if let Some(hit) = cache.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return hit.clone();
    }
    let built = match larp_shader::emit::rect_list_gs(vs_dxil, ps_dxil) {
        Ok(gs) => Some(Arc::<[u8]>::from(gs)),
        Err(e) => {
            tracing::warn!(error = %e, ?shaders, "rectangle geometry stage: not made, the draws fall back");
            None
        }
    };
    let mut guard = cache.write().unwrap_or_else(|e| e.into_inner());
    guard.entry(key).or_insert(built).clone()
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader. With `quad`, the quad mask
    /// variant of the graphics one (`super::quad_pipeline`).
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> Option<HostPipeline> {
        let _zone = larp_tracy::zone!("host pipeline");
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        if quad && compute.is_some() {
            return refuse("a quad mask variant of a compute pipeline", shaders);
        }
        // The variant's pixel stage where the pipeline has none.
        let quad_stage = match (quad, find("pixel"), mesh.or(find("vertex"))) {
            (true, None, Some(first)) => Some(super::quad_mask_stage(first)?),
            _ => None,
        };
        // Each stage, and whether it runs its program's quad mask variant.
        let raw_stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL, false)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH, false),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX, false),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, quad)));
            stages.extend(quad_stage.as_ref().map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, false)));
            stages
        };
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        if compute.is_none() && g.is_none() {
            return refuse("graphics state not kept (plain description)", shaders);
        }
        fn translation(s: &Shader, quad: bool) -> Option<&Translated> {
            if quad { s.quad_translated() } else { s.translated() }
        }
        let mut stages: Vec<(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool, &Translated)> =
            Vec::with_capacity(raw_stages.len());
        for &(s, vis, q) in &raw_stages {
            stages.push((s, vis, q, translation(s, q)?));
        }
        let host = host()?;

        // Build the root signature key in a thread-local scratch buffer so
        // cache hits (~95%+ of pipelines) allocate zero Vecs.
        thread_local! {
            static KEY_SCRATCH: std::cell::RefCell<RootSigKey> = const {
                std::cell::RefCell::new(RootSigKey {
                    device: 0,
                    compute: false,
                    params: Vec::new(),
                    samplers: Vec::new(),
                })
            };
        }
        let root_res = KEY_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let key = &mut *guard;
            key.device = host.device.as_raw() as usize;
            key.compute = compute.is_some();
            key.params.clear();
            key.samplers.clear();
            for &(_, visibility, _, translated) in &stages {
                visit_stage_root_layout(
                    &translated.host,
                    visibility,
                    |_, p| key.params.push(p),
                    |s| key.samplers.push(s),
                );
            }
            cached_root_signature(&host.device, key)
        });
        let (root, root_blob) = match root_res {
            Ok(pair) => pair,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                return None;
            }
        };
        let dxils: Vec<Option<Arc<[u8]>>> = raw_stages.iter().map(|&(s, _, q)| s.dxil_bytes(q)).collect();
        if dxils.iter().any(Option::is_none) {
            tracing::warn!(?shaders, "host pipeline: shader DXIL unavailable");
            return None;
        }
        struct ShedAfter<'a>(&'a [(&'a Arc<Shader>, D3D12_SHADER_VISIBILITY, bool)]);
        impl Drop for ShedAfter<'_> {
            fn drop(&mut self) {
                if super::warmup_shed_active() {
                    for &(s, _, q) in self.0 {
                        let _ = s.shed_dxil_if_safe(q);
                    }
                }
            }
        }
        let _shed_after = ShedAfter(&raw_stages);
        let dxil = |i: usize| -> &[u8] {
            dxils.get(i).and_then(|o| o.as_deref()).unwrap_or(&[])
        };
        let code = |i: usize| -> D3D12_SHADER_BYTECODE {
            let bytes = dxil(i);
            if bytes.is_empty() {
                D3D12_SHADER_BYTECODE::default()
            } else {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                }
            }
        };

        if compute.is_some() {
            let label = format!("{shaders:?}");
            super::blobs::label(label.clone());
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::blobs::name("compute", &root_blob, &[dxil(0)], "");
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let made = super::blobs::pipeline(
                &name,
                "compute",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device.CreateComputePipelineState(&*with_cached(&desc, cached, |d, c| d.CachedPSO = c))
                },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            let Some(bound) = build_stages(&host.device, &stages) else {
                return refuse("no room for a constant table in device-local memory", shaders);
            };
            tracing::trace!(?shaders, "host pipeline: made");
            crate::host::name(&pso, || label.clone());
            let pso_unk = pso.cast::<windows::core::IUnknown>().ok();
            let root_unk = root.cast::<windows::core::IUnknown>().ok();
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                pso,
                root,
                pso_unk,
                root_unk,
                stages: bound,
                name: label,
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                samples: 1,
                sample_mask: u32::MAX,
                quad_stage: false,
                card_name: std::sync::OnceLock::new(),
            });
        }
        let g = g.expect("checked above");
        let state_desc = g.describe();
        let state_suffix = if quad { " quad mask" } else { "" };

        if mesh.is_some() {
            // "triangles": the stream names its topology (`mesh_pipeline`).
            let name_hex = super::blobs::name_hex_with_suffix(
                "mesh triangles",
                &root_blob,
                &[dxil(0), dxil(1)],
                state_desc,
                state_suffix,
            );
            let name = std::str::from_utf8(&name_hex).expect("ascii hex");
            // Warmup fast path: skip building `Plan`s, labels, and D3D12 stream
            // structs when this graphics/mesh blob is already on disk.
            if super::blobs::skip_if_warming_on_disk(name) {
                return None;
            }
            let depth_bounds = resolve_depth_bounds(g, host);
            let sample_mask = if quad { u32::MAX } else { g.sample_mask };
            let label = format!("{shaders:?}");
            super::blobs::label(label.clone());
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let pso = match mesh_pipeline(&host.device, &root, code(0), code(1), g, sample_mask, depth_bounds, name) {
                Ok(pso) => pso,
                // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
                Err(_) if super::blobs::passed_over() => return None,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            let Some(bound) = build_stages(&host.device, &stages) else {
                return refuse("no room for a constant table in device-local memory", shaders);
            };
            tracing::trace!(?shaders, "host mesh pipeline: made");
            crate::host::name(&pso, || label.clone());
            let pso_unk = pso.cast::<windows::core::IUnknown>().ok();
            let root_unk = root.cast::<windows::core::IUnknown>().ok();
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                root,
                pso_unk,
                root_unk,
                stages: bound,
                name: label,
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                samples: g.samples.Count.max(1),
                sample_mask: g.sample_mask,
                quad_stage: quad_stage.is_some(),
                card_name: std::sync::OnceLock::new(),
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = if g.topology.0 == RECTANGLES {
            cached_rect_list_gs(
                stages[0].0,
                dxil(0),
                stages.get(1).map(|s| s.0.as_ref()),
                dxils.get(1).and_then(|o| o.as_deref()),
                quad,
                shaders,
            )
        } else {
            None
        };
        // A pipeline with the geometry stage has a name of its own on
        // disk; the others keep theirs.
        let name_hex = |gs: Option<&Arc<[u8]>>| match gs {
            Some(gs) => super::blobs::name_hex_with_suffix(
                "graphics rectangles",
                &root_blob,
                &[dxil(0), dxil(1), &gs[..]],
                state_desc,
                state_suffix,
            ),
            None => super::blobs::name_hex_with_suffix(
                "graphics",
                &root_blob,
                &[dxil(0), dxil(1)],
                state_desc,
                state_suffix,
            ),
        };
        let initial_hex = name_hex(rect_gs.as_ref());
        let initial_name = std::str::from_utf8(&initial_hex).expect("ascii hex");
        // Warmup fast path: skip building `Plan`s, labels, blend/PSO descs
        // when this graphics blob is already on disk.
        if super::blobs::skip_if_warming_on_disk(initial_name) {
            return None;
        }
        let depth_bounds = resolve_depth_bounds(g, host);
        // The variant's sample mask: all enabled, the quad mask in its place.
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let label = format!("{shaders:?}");
        super::blobs::label(label.clone());
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::blobs::pipeline(
                name,
                "graphics",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device.CreateGraphicsPipelineState(&*with_cached(desc, cached, |d, c| d.CachedPSO = c))
                },
            )
        };
        // Before the host compiles it: a crash in the driver's compiler
        // leaves this line without the "made" line after it.
        tracing::trace!(?shaders, "host pipeline: creating");
        let mut made = make(&desc, initial_name);
        if made.is_err() && super::blobs::passed_over() {
            // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
            return None;
        }
        if made.is_err() && rect_gs.is_some() {
            // The host refused the geometry stage: once more without it.
            tracing::warn!(?shaders, "host pipeline: refused with the rectangle geometry stage, made again without it");
            host.log_messages();
            desc.GS = D3D12_SHADER_BYTECODE::default();
            rect_gs = None;
            let fallback_hex = name_hex(None);
            let fallback_name = std::str::from_utf8(&fallback_hex).expect("ascii hex");
            made = make(&desc, fallback_name);
        }
        let pso = match made {
            Ok(pso) => pso,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                host.log_messages();
                return None;
            }
        };
        let Some(bound) = build_stages(&host.device, &stages) else {
            return refuse("no room for a constant table in device-local memory", shaders);
        };
        tracing::trace!(?shaders, "host pipeline: made");
        crate::host::name(&pso, || label.clone());
        tracing::trace!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host pipeline: graphics state"
        );
        #[cfg(feature = "diagnostics")]
        let state = {
            let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
            let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                format!(
                    "fail {} depth-fail {} pass {} func {}",
                    f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                )
            };
            let bounds = if depth_bounds { " bounds true" } else { "" };
            format!(
                "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                d.DepthEnable.as_bool(),
                d.DepthWriteMask.0,
                d.DepthFunc.0,
                d.StencilEnable.as_bool(),
                d.StencilReadMask,
                d.StencilWriteMask,
                face(&d.FrontFace),
                face(&d.BackFace),
                r.CullMode.0,
                r.FrontCounterClockwise.as_bool(),
                b.BlendEnable.as_bool(),
                b.SrcBlend.0,
                b.DestBlend.0,
                b.BlendOp.0,
                b.RenderTargetWriteMask
            )
        };
        #[cfg(not(feature = "diagnostics"))]
        let state = String::new();
        let pso_unk = pso.cast::<windows::core::IUnknown>().ok();
        let root_unk = root.cast::<windows::core::IUnknown>().ok();
        Some(HostPipeline {
            compute: false,
            mesh: false,
            pso,
            root,
            pso_unk,
            root_unk,
            stages: bound,
            name: label,
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some(),
            samples: g.samples.Count.max(1),
            sample_mask: g.sample_mask,
            quad_stage: quad_stage.is_some(),
            card_name: std::sync::OnceLock::new(),
            state,
        })
    }
}

fn resolve_depth_bounds(g: &GraphicsState, host: &crate::host::Host) -> bool {
    if !g.depth_bounds {
        return false;
    }
    if host.depth_bounds() {
        return true;
    }
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::warn!(
            "depth bounds test: a pipeline enables it and the host GPU does not support it, its draws pass \
             at every depth"
        );
    }
    false
}

/// The host's cached pipeline in `cached` (none: an empty one), as a
/// description or a stream gives it at creation (`pipeline::blobs`).
fn cached_pso(cached: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    cached.map_or(D3D12_CACHED_PIPELINE_STATE::default(), |bytes| D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: bytes.as_ptr().cast(),
        CachedBlobSizeInBytes: bytes.len(),
    })
}

/// A copy of `desc` with `cached` set in it by `set` (`pipeline::blobs`).
/// Bit for bit, and never dropped: the description's root signature is a
/// borrowed pointer that neither copy releases.
fn with_cached<D>(
    desc: &D,
    cached: Option<&[u8]>,
    set: impl FnOnce(&mut D, D3D12_CACHED_PIPELINE_STATE),
) -> std::mem::ManuallyDrop<D> {
    // SAFETY: a plain description; the copy is never dropped (above).
    let mut copy = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(desc) });
    set(&mut copy, cached_pso(cached));
    copy
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
    kind: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    /// The stream with a cached pipeline after its subobjects
    /// (`pipeline::blobs`).
    #[repr(C)]
    struct Cached<S> {
        stream: std::mem::ManuallyDrop<S>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device = device.cast::<ID3D12Device2>()?;
    super::blobs::pipeline(
        name,
        kind,
        |cached| match cached {
            // SAFETY: the stream holds whole subobjects pointing at live data.
            None => unsafe { device.CreatePipelineState(&desc) },
            Some(_) => {
                let mut with = Cached {
                    // SAFETY: subobjects of plain data and borrowed
                    // pointers, copied bit for bit and never dropped.
                    stream: std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*stream) }),
                    cached: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cached_pso(cached)),
                };
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size_of::<Cached<S>>(),
                    pPipelineStateSubobjectStream: std::ptr::from_mut(&mut with).cast(),
                };
                // SAFETY: as above; the cached blob outlives the call.
                unsafe { device.CreatePipelineState(&desc) }
            }
        },
    )
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name, "graphics")
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name, "graphics")
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader but the debug layer wants to agree with the shader (1323).
/// The translation makes triangle mesh shaders only (`mesh_prologue`
/// refuses others).
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    sample_mask: u32,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    };
    if depth_bounds {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<(ID3D12RootSignature, Vec<u8>)> {
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("host root signature: not serialized: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        Ok((device.CreateRootSignature(0, bytes)?, bytes.to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_describe(g: &GraphicsState) -> String {
        let inputs: Vec<String> = g
            .inputs
            .iter()
            .zip(&g.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex,
                    e.Format.0,
                    e.InputSlot,
                    e.AlignedByteOffset,
                    e.InputSlotClass.0,
                    e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if g.depth_bounds { " depth-bounds" } else { "" };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            g.blend,
            g.sample_mask,
            g.rasterizer,
            g.depth,
            g.strip_cut.0,
            g.topology.0,
            g.targets,
            g.depth_format.0,
            g.samples
        )
    }

    #[test]
    fn graphics_state_describe_matches_reference_and_caches() {
        let mut g = GraphicsState::default();
        assert_eq!(g.describe(), reference_describe(&g));
        let first_ptr = g.describe().as_ptr();
        assert_eq!(g.describe().as_ptr(), first_ptr, "second call must hit cache");

        g.depth_bounds = true;
        g.sample_mask = 0x55aa;
        g.names = vec![CString::new("POSITION").unwrap(), CString::new("TEXCOORD").unwrap()];
        g.inputs = vec![
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(g.names[0].as_ptr().cast()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                InputSlot: 0,
                AlignedByteOffset: 0,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(g.names[1].as_ptr().cast()),
                SemanticIndex: 1,
                Format: DXGI_FORMAT_R16G16_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 12,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                InstanceDataStepRate: 1,
            },
        ];
        g.described.take();
        assert_eq!(g.describe(), reference_describe(&g));
    }
}
