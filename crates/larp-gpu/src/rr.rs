//! DLSS Ray Reconstruction (NGX's feature 13, `nvngx_dlssd.dll`) in place of DLSS Super
//! Resolution (`crate::dlss`): `LARP_RR=1` with DLSS answering the title's upscaler. Off by
//! default.
//!
//! Ray Reconstruction is DLSS with a denoiser trained on ray-traced images. It reads more than the
//! title hands its FidelityFX upscaler (colour, depth, motion vectors, exposure): the diffuse
//! albedo, the specular albedo, and the normals with the roughness (NVIDIA's DLSS-RR guide, 4.1).
//! The title's deferred renderer writes those in its G-buffer pass, packed its own way, so this
//! module watches the title's render-target bindings for that pass ([`bound`]), and just before the
//! upscale a compute pass of ours turns the packed targets into the guides NVIDIA takes
//! ([`gather`]). Ray Reconstruction runs only when every guide is there, at the render size, and
//! the colour is HDR; otherwise the frame is upscaled by DLSS SR as before, and the log says once
//! per change which input is missing and why. `crate::dlss` makes and runs the feature.
//!
//! Ported from TrustNo1/Darner PR #431 (`streamline/rr.rs`, `rr/gbuffer.rs`, `rr/convert.rs`,
//! GPL-3.0): its map of GTA VI's G-buffer, read from the title's own G-buffer and lighting
//! shaders, and its conversion shader. Here it goes through larp's NGX calls (`crate::dlss`: the
//! core's exports by function pointer), with the parameter names of NVIDIA/DLSS 310.9.16's
//! `nvsdk_ngx_helpers_dlssd_d3d.h`. The title's own ray-tracing denoisers stay on: Ray
//! Reconstruction runs on top of them. With the reflections' spatial filter left out (tried with
//! byte patches of the retail executable), glossy surfaces indoors came out white and glass pink
//! or flickering, presumably because the reflections are traced sparsely at half resolution and
//! that filter fills the gaps. Not ported: the reflections' hit distance and the title's camera
//! for N·V (a constant 0.5 is used, as Darner does without it).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::object::This;

/// Whether Ray Reconstruction is asked for (`LARP_RR=1`).
pub(crate) fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("LARP_RR").is_some_and(|v| v == "1");
        if on {
            tracing::info!("Ray Reconstruction asked for (LARP_RR=1): DLSS-RR where its guides are found, DLSS SR otherwise");
        }
        on
    })
}

/// GTA VI's G-buffer pass (Darner's `BUILT_IN` map, `pass:29/28/28/28/34/28,albedo:0,
/// specular:2f0sq,normals:1oct24,roughness:1gloss`): six colour targets of these formats in this
/// order, at the render size. Slot 0: the base colour through an sRGB view. Slot 1: the normal as
/// 24 bits of octahedral x and y in green, blue and alpha (12 bits each), the gloss in red (the
/// title's lighting takes `1 - red` as roughness). Slot 2: F0 stored as `sqrt(1 - sqrt(1 - F0))`
/// per channel (the lighting reads `x² (2 - x²)`). Slot 4: the title's motion vectors.
const PASS: [u32; 6] = [29, 28, 28, 28, 34, 28];
const ALBEDO: usize = 0;
const NORMALS: usize = 1;
const SPECULAR: usize = 2;
/// A G-buffer pass seen this many frames ago at most is the frame's.
const FRESH_FRAMES: u64 = 4;
/// Resource states NVIDIA's inputs are read in (`NON_PIXEL_SHADER_RESOURCE | PIXEL_SHADER_RESOURCE`).
const STATE: i32 = 0xc0;

#[derive(Clone, Copy, Debug)]
struct Bound {
    frame: u64,
    slots: [usize; 6],
    size: [u32; 2],
}

static LATEST: Mutex<Option<Bound>> = Mutex::new(None);
/// The render size of the last upscale (`crate::dlss`): the G-buffer pass is at that size.
static RENDER: Mutex<Option<[u32; 2]>> = Mutex::new(None);
/// Since the start: frames Ray Reconstruction took, frames it left to SR.
pub(crate) static FRAMES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The upscale's render size, for [`bound`].
pub(crate) fn note_render(render: [u32; 2]) {
    *RENDER.lock().unwrap_or_else(|e| e.into_inner()) = Some(render);
}

/// The title bound `handles` as its colour targets and `depth` as its depth
/// (`crate::draw::State::set_targets`): noted if it is the G-buffer pass at the render size.
pub(crate) fn bound(handles: &[u64], depth: u64) {
    if !asked() || handles.len() != PASS.len() {
        return;
    }
    let Some(render) = *RENDER.lock().unwrap_or_else(|e| e.into_inner()) else {
        return;
    };
    let at_render = |texture: &ID3D12Resource| {
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        (
            d.Width == u64::from(render[0]) && d.Height == render[1],
            d.Format.0 as u32,
        )
    };
    let mut slots = [0usize; 6];
    for (i, &handle) in handles.iter().enumerate() {
        let Some(record) = crate::descriptor::rtv_record(handle) else {
            return;
        };
        let Some(texture) = crate::resource::host_resource(record.resource) else {
            return;
        };
        let (sized, own) = at_render(texture);
        let view = record.desc().map_or(0, |d| d.Format.0 as u32);
        let format = if view == 0 { own } else { view };
        if format != PASS[i] || !sized {
            return;
        }
        slots[i] = record.resource as usize;
    }
    let Some(record) = crate::descriptor::dsv_record(depth) else {
        return;
    };
    let Some(texture) = crate::resource::host_resource(record.resource) else {
        return;
    };
    if !at_render(texture).0 {
        return;
    }
    let first = LATEST
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .replace(Bound {
            frame: crate::frame::current(),
            slots,
            size: render,
        })
        .is_none();
    if first {
        tracing::info!(
            ?render,
            "Ray Reconstruction: the title's G-buffer pass found (6 targets, 29/28/28/28/34/28)"
        );
    }
}

/// The guides for one upscale, made this frame by [`gather`] in the resting state [`STATE`].
pub(crate) struct Guides {
    pub(crate) albedo: ID3D12Resource,
    pub(crate) specular: ID3D12Resource,
    /// Normals in RGB, roughness in alpha (`DLSS.Roughness.Mode` packed).
    pub(crate) normals: ID3D12Resource,
}

/// Says why Ray Reconstruction does not take a frame, once per change of reason.
pub(crate) fn not_taken(why: &str) {
    static LAST: Mutex<String> = Mutex::new(String::new());
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last != why {
        tracing::warn!("Ray Reconstruction: {why}; DLSS SR takes the frame");
        *last = why.to_owned();
    }
}

fn fallback(why: &str) -> Option<Guides> {
    FRAMES[1].fetch_add(1, Relaxed);
    not_taken(why);
    None
}

/// Ray Reconstruction cannot start or was given up (`crate::dlss`, which said why): its guides
/// are not made from then on.
static GIVEN_UP: AtomicBool = AtomicBool::new(false);

pub(crate) fn give_up() {
    GIVEN_UP.store(true, Relaxed);
}

/// The guides for this upscale at `render`, made on `list` before it (the title's binding is
/// set again after the upscale, `crate::list::upscale_now`); none, said why, where they cannot
/// be. `hdr`: whether the colour is HDR (Ray Reconstruction takes HDR colour only).
pub(crate) fn gather(list: &crate::host::HostList, render: [u32; 2], hdr: bool) -> Option<Guides> {
    if !asked() {
        return None;
    }
    if GIVEN_UP.load(Relaxed) {
        FRAMES[1].fetch_add(1, Relaxed);
        return None;
    }
    if !hdr {
        return fallback(
            "the title's colour is not HDR, and Ray Reconstruction takes HDR colour only",
        );
    }
    let Some(bound) = *LATEST.lock().unwrap_or_else(|e| e.into_inner()) else {
        return fallback(
            "the G-buffer pass (29/28/28/28/34/28) was not seen at the render size yet",
        );
    };
    if crate::frame::current().saturating_sub(bound.frame) > FRESH_FRAMES {
        return fallback(&format!(
            "the G-buffer pass was not bound in the last {FRESH_FRAMES} frames"
        ));
    }
    if bound.size != render {
        return fallback(&format!(
            "the G-buffer pass last bound is {}x{}, not the {}x{} render",
            bound.size[0], bound.size[1], render[0], render[1]
        ));
    }
    const SHADER_READ: u32 = 0x40;
    let mut inputs: Vec<(ID3D12Resource, DXGI_FORMAT)> = Vec::with_capacity(3);
    for (slot, name) in [
        (ALBEDO, "diffuse albedo"),
        (NORMALS, "normals"),
        (SPECULAR, "specular"),
    ] {
        let this = bound.slots[slot] as This;
        // (The binding is up to a few frames old: the title may have released the texture since.)
        if !crate::resource::is_resource(this) {
            return fallback(&format!("{name} (slot {slot}): its texture is gone"));
        }
        let Some(texture) = crate::resource::host_resource(this) else {
            return fallback(&format!(
                "{name} (slot {slot}): its texture has no host copy"
            ));
        };
        let texture = texture.clone();
        crate::list::uses(list, this, SHADER_READ);
        // SAFETY: a live texture.
        let own = unsafe { texture.GetDesc() }.Format;
        // A typeless texture is read in the format the title rendered it in (the albedo through
        // its sRGB view, so the read is linear). A fully typed UNORM albedo cannot be viewed as
        // sRGB: the pass decodes it ([`record`]'s `decode`).
        let format = if typeless(own.0 as u32) {
            DXGI_FORMAT(PASS[slot] as i32)
        } else {
            own
        };
        list.keep(&texture);
        inputs.push((texture, format));
    }
    let decode = inputs[0].1 == DXGI_FORMAT_R8G8B8A8_UNORM;
    match record(list, render, &inputs, decode) {
        Ok([albedo, specular, normals]) => Some(Guides {
            albedo,
            specular,
            normals,
        }),
        Err(why) => fallback(&format!("the pass that makes its guides: {why}")),
    }
}

fn typeless(format: u32) -> bool {
    matches!(
        format,
        1 | 5
            | 9
            | 15
            | 19
            | 22
            | 23
            | 27
            | 33
            | 39
            | 44
            | 48
            | 53
            | 60
            | 70
            | 73
            | 76
            | 79
            | 82
            | 90
            | 92
            | 94
            | 97
    )
}

/// The guides' format.
const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
/// N·V where the title's camera is not known (Darner's `NOV`).
const NOV: f32 = 0.5;
/// The field of view taken as given (radians); else 60 degrees.
const MIN_FOV_RADIANS: f32 = 0.1;
const MAX_FOV_RADIANS: f32 = 3.0;

/// Whether a colour format is HDR (16-bit or 11/10-bit floats, 32-bit floats): what Ray
/// Reconstruction takes.
pub(crate) fn hdr_format(format: i32) -> bool {
    matches!(format, 2 | 10 | 16 | 26 | 67)
}

/// Darner's conversion pass (`rr/convert.rs`), for GTA VI's map: `OCT24 1`, roughness in red as
/// gloss, specular from F0 stored as `x²(2 - x²)`, and a texel no G-buffer shader wrote (the sky)
/// given NVIDIA's values there. `EnvBRDFApprox2` is NVIDIA's (DLSS-RR guide 4.2.1). Without the
/// hit distance and the camera of Darner's (`hit`, `camera` 0).
const SOURCE: &str = r#"
#define OCT24 1
#define ROUGH_CHANNEL 0
#define GLOSS 1
#define SPECULAR 2
#define UNWRITTEN 0.5
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0, numDescriptors=3), UAV(u0, numDescriptors=3))"
cbuffer Constants : register(b0) {
    uint width;
    uint height;
    float nov;
    uint decode_srgb;
};
Texture2D<float4> albedo_in : register(t0);
Texture2D<float4> normals_in : register(t1);
Texture2D<float4> specular_in : register(t2);
RWTexture2D<float4> albedo_out : register(u0);
RWTexture2D<float4> specular_out : register(u1);
RWTexture2D<float4> normals_out : register(u2);

// GTA VI's G-buffer normal: x in the upper and y in the lower 12 bits of g | b << 8 | a << 16,
// each q / 2047.5 - 1, folded as an octahedron (its lighting reads it so).
float3 oct24(float3 gba) {
    uint3 b = (uint3)round(saturate(gba) * 255.0);
    uint p = b.x | (b.y << 8) | (b.z << 16);
    float2 e = float2((float)((p >> 12) & 0xfff), (float)(p & 0xfff)) / 2047.5 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.x -= n.x >= 0.0 ? t : -t;
    n.y -= n.y >= 0.0 ? t : -t;
    return n;
}

float3 EnvBRDFApprox2(float3 SpecularColor, float alpha, float NoV) {
    NoV = abs(NoV);
    float4 X;
    X.x = 1.f;
    X.y = NoV;
    X.z = NoV * NoV;
    X.w = NoV * X.z;
    float4 Y;
    Y.x = 1.f;
    Y.y = alpha;
    Y.z = alpha * alpha;
    Y.w = alpha * Y.z;
    float2x2 M1 = float2x2(0.99044f, -1.28514f, 1.29678f, -0.755907f);
    float3x3 M2 = float3x3(1.f, 2.92338f, 59.4188f, 20.3225f, -27.0302f, 222.592f, 121.563f, 626.13f, 316.627f);
    float2x2 M3 = float2x2(0.0365463f, 3.32707f, 9.0632f, -9.04756f);
    float3x3 M4 = float3x3(1.f, 3.59685f, -1.36772f, 9.04401f, -16.3174f, 9.22949f, 5.56589f, 19.7886f, -20.2123f);
    float bias = dot(mul(M1, X.xy), Y.xy) * rcp(dot(mul(M2, X.xyw), Y.xyw));
    float scale = dot(mul(M3, X.xy), Y.xy) * rcp(dot(mul(M4, X.xzw), Y.xyw));
    bias *= saturate(SpecularColor.g * 50);
    return mad(SpecularColor, max(0, scale), max(0, bias));
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) {
        return;
    }
    float4 normal_texel = normals_in[id.xy];
    float3 albedo = albedo_in[id.xy].rgb;
    if (decode_srgb != 0) {
        albedo = albedo <= 0.04045 ? albedo / 12.92 : pow((albedo + 0.055) / 1.055, 2.4);
    }
    float3 specular = specular_in[id.xy].rgb;
    // A texel no G-buffer shader wrote (the sky; the targets are cleared to zero): the values
    // NVIDIA asks for there, not what zero decodes to.
    if (!any(normal_texel.rgb) && !any(albedo) && !any(specular)) {
        albedo_out[id.xy] = float4(UNWRITTEN, UNWRITTEN, UNWRITTEN, 1.0);
        specular_out[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        normals_out[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
#if OCT24
    float3 n = oct24(normal_texel.gba);
#else
    float3 n = normal_texel.rgb;
#endif
    float length_squared = dot(n, n);
    n = length_squared > 1e-12 ? n * rsqrt(length_squared) : float3(0.0, 0.0, 1.0);
    float roughness = saturate(normal_texel[ROUGH_CHANNEL]);
#if GLOSS
    roughness = 1.0 - roughness;
#endif
#if SPECULAR == 2
    float3 x2 = specular * specular;
    specular = x2 * (2.0 - x2);
#endif
#if SPECULAR != 0
    specular = EnvBRDFApprox2(specular, roughness * roughness, nov);
#endif
    albedo_out[id.xy] = float4(albedo, 1.0);
    specular_out[id.xy] = float4(specular, 1.0);
    normals_out[id.xy] = float4(n, roughness);
}
"#;

struct Made {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: made once, then only handed by reference to lists while recording; immutable.
unsafe impl Send for Made {}
// SAFETY: as above.
unsafe impl Sync for Made {}

fn made(device: &ID3D12Device) -> Result<&'static Made, String> {
    static MADE: OnceLock<Result<Made, String>> = OnceLock::new();
    MADE.get_or_init(|| {
        let made = (|| -> windows::core::Result<Made> {
            let code = crate::host::compile(
                SOURCE,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
            )?;
            // SAFETY: the blob's own bytes; its root signature is inside it.
            unsafe {
                let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
                let pso: ID3D12PipelineState =
                    device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })?;
                Ok(Made { root, pso })
            }
        })()
        .map_err(|e| format!("not compiled or not made: {e}"));
        match &made {
            Ok(_) => tracing::info!(
                "Ray Reconstruction: the pass that makes its guides of the G-buffer is ready"
            ),
            Err(why) => tracing::warn!("Ray Reconstruction: the pass that makes its guides: {why}"),
        }
        made
    })
    .as_ref()
    .map_err(Clone::clone)
}

struct Targets {
    size: [u32; 2],
    textures: [ID3D12Resource; 3],
}

// SAFETY: the textures are only cloned under the mutex and recorded into lists.
unsafe impl Send for Targets {}

static TARGETS: Mutex<Option<Targets>> = Mutex::new(None);

fn targets(device: &ID3D12Device, size: [u32; 2]) -> Result<[ID3D12Resource; 3], String> {
    let mut targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = targets.as_ref()
        && t.size == size
    {
        return Ok(t.textures.clone());
    }
    let texture = || -> windows::core::Result<ID3D12Resource> {
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a texture of ours.
        unsafe {
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(size[0]),
                    Height: size[1],
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: FORMAT,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATES(STATE),
                None,
                &mut texture,
            )?;
        }
        texture.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))
    };
    let made = (|| Ok::<_, windows::core::Error>([texture()?, texture()?, texture()?]))()
        .map_err(|e| format!("its {}x{} textures were not made: {e}", size[0], size[1]))?;
    for (texture, name) in
        made.iter()
            .zip(["diffuse albedo", "specular albedo", "normals and roughness"])
    {
        crate::host::name(texture, || format!("Ray Reconstruction guide: {name}"));
    }
    tracing::info!(
        ?size,
        "Ray Reconstruction: textures for its guides made (3 x RGBA16F)"
    );
    *targets = Some(Targets {
        size,
        textures: made.clone(),
    });
    Ok(made)
}

/// Records the pass on `list`: the three guides of the title's three targets `inputs` (already in
/// a shader-read state), in [`STATE`] after it. `decode`: the albedo is read as UNORM and is
/// decoded from sRGB in the pass.
fn record(
    list: &crate::host::HostList,
    render: [u32; 2],
    inputs: &[(ID3D12Resource, DXGI_FORMAT)],
    decode: bool,
) -> Result<[ID3D12Resource; 3], String> {
    let device = &crate::host::host().ok_or("no host device")?.device;
    let made = made(device)?;
    let outputs = targets(device, render)?;
    let srv = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a heap of ours, written before it is used; live textures; formats a view of them
    // may take; an open list (the upscale records into it), which keeps the heap and textures.
    unsafe {
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 6,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })
            .map_err(|e| format!("its views were not made: {e}"))?;
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let start = heap.GetCPUDescriptorHandleForHeapStart();
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start.ptr + i * step,
        };
        for (i, (texture, format)) in inputs.iter().enumerate() {
            device.CreateShaderResourceView(texture, Some(&srv(*format)), at(i));
        }
        for (i, output) in outputs.iter().enumerate() {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: FORMAT,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV::default(),
                },
            };
            device.CreateUnorderedAccessView(output, None, Some(&desc), at(3 + i));
        }
        let rest = D3D12_RESOURCE_STATES(STATE);
        let to = |from, to| {
            outputs
                .iter()
                .map(|t| crate::host::transition(t, from, to))
                .collect::<Vec<_>>()
        };
        let constants: [u32; 4] = [render[0], render[1], NOV.to_bits(), u32::from(decode)];
        let l = &list.list;
        l.ResourceBarrier(&to(rest, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        l.SetDescriptorHeaps(&[Some(heap.clone())]);
        l.SetComputeRootSignature(&made.root);
        l.SetPipelineState(&made.pso);
        l.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        l.Dispatch(render[0].div_ceil(8), render[1].div_ceil(8), 1);
        l.ResourceBarrier(&to(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, rest));
        list.keep(&heap);
    }
    for texture in &outputs {
        list.keep(texture);
    }
    Ok(outputs)
}

/// The frame line's part: frames Ray Reconstruction took and left to SR since the start.
pub(crate) fn line() -> Option<String> {
    asked().then(|| {
        format!(
            "Ray Reconstruction (LARP_RR): {} frames by RR, {} by SR",
            FRAMES[0].load(Relaxed),
            FRAMES[1].load(Relaxed)
        )
    })
}

/// Says the counts in the log now and then (every 3,600 upscales while Ray Reconstruction is
/// asked for), so a run's log shows how many frames it took.
pub(crate) fn tell_now_and_then() {
    static N: AtomicU64 = AtomicU64::new(0);
    if asked()
        && N.fetch_add(1, Relaxed) % 3600 == 3599
        && let Some(line) = line()
    {
        tracing::info!("{line}");
    }
}

/// The frame's camera, from the title's per-view constants (480 bytes; the reflections' temporal
/// resolve, `sr_denoising:CS_TemporalResolve2_Opaque_FrameStatistics` (shader 71883e40620a567a),
/// reads them at s1+152; Darner's `streamline/rr.rs` `View`). Row vectors as in D3D: the view
/// rotation (world to view, no translation: the title renders camera-relative, and its view looks
/// down -z) and its inverse at word 32. The G-buffer's normals are world-space: Ray
/// Reconstruction reads them through this.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct View {
    pub(crate) world_to_view: [[f32; 4]; 4],
}

/// The reflections' temporal resolve, whose second table holds the per-view constants at 152.
pub(crate) const VIEW_SHADER: &str = "71883e40620a567a";
/// Where in that table (in descriptors).
pub(crate) const VIEW_AT: u64 = 152;

static VIEW: Mutex<Option<View>> = Mutex::new(None);

impl View {
    /// The view in the title's per-view constants, if their first block is a rotation (rows of
    /// unit length at right angles, the fourth row and column those of no translation) and its
    /// inverse (word 32) is its transpose.
    pub(crate) fn of_constants(bytes: &[u8; 480]) -> Option<View> {
        let word = |i: usize| {
            f32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ])
        };
        let block = |at: usize| -> [[f32; 4]; 4] {
            std::array::from_fn(|r| std::array::from_fn(|c| word(at + r * 4 + c)))
        };
        let (rotation, inverse) = (block(0), block(32));
        let dot = |a: &[f32; 4], b: &[f32; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let rotation_rows = (0..3).all(|i| {
            (0..3).all(|j| {
                (dot(&rotation[i], &rotation[j]) - f32::from(u8::from(i == j))).abs() < 1e-3
            }) && rotation[i][3] == 0.0
        });
        let no_translation =
            rotation[3] == [0.0, 0.0, 0.0, 1.0] && inverse[3] == [0.0, 0.0, 0.0, 1.0];
        let transposed =
            (0..3).all(|i| (0..3).all(|j| (rotation[i][j] - inverse[j][i]).abs() < 1e-4));
        (rotation_rows && no_translation && transposed).then_some(View {
            world_to_view: rotation,
        })
    }
}

/// Notes the frame's camera from the title's per-view constants (`crate::draw`, the reflections'
/// temporal resolve); a block that is no rotation keeps the last camera.
pub(crate) fn note_view(bytes: &[u8; 480]) {
    static TOLD: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
    if let Some(view) = View::of_constants(bytes) {
        TOLD[0].call_once(|| tracing::info!(forward = ?view.world_to_view.map(|r| r[2]), "Ray Reconstruction: the title's camera found (the reflections' per-view constants)"));
        VIEW_FRAME.store(crate::frame::current(), Relaxed);
        *VIEW.lock().unwrap_or_else(|e| e.into_inner()) = Some(view);
    } else {
        TOLD[1].call_once(|| tracing::warn!("Ray Reconstruction: the reflections' per-view constants hold no rotation; the camera stays the last one found"));
    }
}

/// The frame a camera was last noted in ([`note_view`], [`try_view`]).
static VIEW_FRAME: AtomicU64 = AtomicU64::new(0);

/// Whether this frame has no camera yet, so that other compute passes of the reflections' layout
/// are asked for one ([`try_view`]): the temporal resolve that names it does not run with the
/// title's reflection filter left out.
pub(crate) fn camera_wanted() -> bool {
    VIEW_FRAME.load(Relaxed) != crate::frame::current()
}

/// The frame's camera from a pass other than the named one, if `bytes` hold one (a rotation and
/// its transpose, [`View::of_constants`]); anything else is passed over silently.
pub(crate) fn try_view(bytes: &[u8; 480], shader: &str) {
    if let Some(view) = View::of_constants(bytes) {
        static TOLD: std::sync::Once = std::sync::Once::new();
        TOLD.call_once(|| tracing::info!(shader, "Ray Reconstruction: the title's camera found in another pass of the reflections' layout"));
        VIEW_FRAME.store(crate::frame::current(), Relaxed);
        *VIEW.lock().unwrap_or_else(|e| e.into_inner()) = Some(view);
    }
}

/// The last camera noted; none with `LARP_RR_CAMERA=0` (an identity camera, as Darner had
/// before it read the title's).
fn view() -> Option<View> {
    if std::env::var_os("LARP_RR_CAMERA").is_some_and(|v| v == "0") {
        return None;
    }
    *VIEW.lock().unwrap_or_else(|e| e.into_inner())
}

/// The two matrices Ray Reconstruction takes (`WorldToViewMatrix`, `ViewToClipMatrix`), row-major
/// for row vectors as Streamline hands them to it. The view space is D3D's, +z ahead: the title's
/// rotation with its z negated (its view looks down -z), and the projection
/// `crate::fg` gives Frame Generation, from the upscale's field of view and planes.
pub(crate) fn matrices(render: [u32; 2], near: f32, far: f32, fov: f32) -> ([f32; 16], [f32; 16]) {
    let mut world_to_view = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    if let Some(v) = view() {
        world_to_view = v.world_to_view;
        for row in &mut world_to_view[..3] {
            row[2] = -row[2];
        }
    } else {
        static TOLD: std::sync::Once = std::sync::Once::new();
        TOLD.call_once(|| tracing::warn!("Ray Reconstruction: the title's camera is not known (yet); its normals are read with an identity camera"));
    }
    let (w, h) = (render[0].max(1) as f32, render[1].max(1) as f32);
    let inverted = near > far;
    let (n, f) = (
        near.min(far).max(1e-3),
        near.max(far).min(1e6).max(near.min(far) + 1.0),
    );
    let fov = if fov.is_finite() && fov > MIN_FOV_RADIANS && fov < MAX_FOV_RADIANS {
        fov
    } else {
        60f32.to_radians()
    };
    let ys = 1.0 / (fov / 2.0).tan();
    let xs = ys / (w / h);
    let (c, d) = if inverted {
        (n / (n - f), -n * f / (n - f))
    } else {
        (f / (f - n), -n * f / (f - n))
    };
    let view_to_clip = [
        [xs, 0.0, 0.0, 0.0],
        [0.0, ys, 0.0, 0.0],
        [0.0, 0.0, c, 1.0],
        [0.0, 0.0, d, 0.0],
    ];
    (
        world_to_view.concat().try_into().unwrap_or([0.0; 16]),
        view_to_clip.concat().try_into().unwrap_or([0.0; 16]),
    )
}

/// Whether this frame's upscaler differs from the last one's: the one that takes over starts
/// anew (its history is of frames or minutes ago).
pub(crate) fn switching(by_rr: bool) -> bool {
    static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
    let now = u8::from(by_rr);
    LAST.swap(now, Relaxed) != now
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constants(rows: [[f32; 4]; 4], inverse: [[f32; 4]; 4]) -> [u8; 480] {
        let mut bytes = [0u8; 480];
        for (at, block) in [(0, rows), (32, inverse)] {
            for (i, v) in block.concat().iter().enumerate() {
                bytes[(at + i) * 4..(at + i) * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn a_rotation_is_a_camera_and_anything_else_is_not() {
        let (s, c) = (0.6f32, 0.8f32);
        let rotation = [
            [c, 0.0, -s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let inverse = [
            [c, 0.0, s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert_eq!(
            View::of_constants(&constants(rotation, inverse)),
            Some(View {
                world_to_view: rotation
            })
        );
        // Not its inverse, scaled, translated, or nothing at all.
        assert_eq!(View::of_constants(&constants(rotation, rotation)), None);
        let mut scaled = rotation;
        scaled[0][0] *= 2.0;
        assert_eq!(View::of_constants(&constants(scaled, inverse)), None);
        let mut moved = rotation;
        moved[3][0] = 5.0;
        assert_eq!(View::of_constants(&constants(moved, inverse)), None);
        assert_eq!(View::of_constants(&[0u8; 480]), None);
    }

    #[test]
    fn the_projection_puts_points_ahead_in_front() {
        let (_, p) = matrices([3440, 1440], 0.1, 1000.0, 1.0);
        // A point 10 ahead, as a row vector times the matrix: w is its distance, depth in 0..1.
        let v = [0.0f32, 0.0, 10.0, 1.0];
        let clip: Vec<f32> = (0..4)
            .map(|c| (0..4).map(|r| v[r] * p[r * 4 + c]).sum())
            .collect();
        assert!((clip[3] - 10.0).abs() < 1e-4);
        assert!(clip[2] / clip[3] > 0.0 && clip[2] / clip[3] < 1.0);
        // Inverted planes (the title's): near maps to 1.
        let (_, p) = matrices([3440, 1440], 1000.0, 0.1, 1.0);
        let v = [0.0f32, 0.0, 0.1, 1.0];
        let clip: Vec<f32> = (0..4)
            .map(|c| (0..4).map(|r| v[r] * p[r * 4 + c]).sum())
            .collect();
        assert!((clip[2] / clip[3] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn a_switch_of_upscaler_is_told_once() {
        // (Starts as neither.)
        assert!(switching(false));
        assert!(!switching(false));
        assert!(switching(true));
        assert!(!switching(true));
        assert!(switching(false));
    }
}
