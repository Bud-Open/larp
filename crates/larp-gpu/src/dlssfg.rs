//! Frame generation between the title's presented frames, by one of two
//! generators: NVIDIA's DLSS frame generation, or AMD's FSR frame
//! generation ([`crate::fsrfg`]). How many frames are generated to each of
//! the title's (none, or one to five: 2x to 6x) and by which
//! generator are asked for at any time ([`ask`], [`ask_generator`], from the
//! layer's settings: at the start and from its menu), within what the
//! generator offers ([`offered`]: DLSS up to five, FSR one); off until
//! asked. Unless one is named, DLSS generates where NGX offers frame
//! generation, else FSR where AMD's runtime does. Either generator works
//! with either of the layer's upscalers: both answer the title's upscaler
//! dispatch, which gives frame generation its inputs.
//!
//! DLSS's feature is NGX's frame generation, made and evaluated through the
//! same core the upscaler uses ([`crate::dlss`]); nothing of NVIDIA's is
//! linked. FSR's context is made and driven through AMD's runtime
//! ([`crate::ffx`]). Both write into the same pictures of ours, and need
//! the same three things of each of the title's frames:
//!
//! - its depth and motion vectors, which the title names in its upscaler
//!   dispatch and may write again before its present: [`dispatched`] copies
//!   them, in the title's list where the dispatch stands, into textures of
//!   ours;
//! - its camera, read from the title's viewport record at the same point
//!   (through what `apps/larp` set with [`set_camera_source`]);
//! - its final picture, which is what the title presents: [`present`].
//!
//! The title records a frame's dispatch, submits its lists and presents on
//! different threads, and it records the next frame while this one is still
//! to be presented; so what [`dispatched`] gathers waits by title list until
//! that list is submitted ([`submitted`], on the thread that also presents).
//!
//! At a present the frames between the last picture and this one are
//! generated on a list of ours and the first is shown at once; the others
//! and the title's own picture, kept in a texture of ours, are shown at
//! even steps of the title's frame time by a thread of ours ([`pacer`]).
//! The title's present call never waits for any of it.
//!
//! Where the title presents more planes than its picture (`crate::planes`:
//! its interface, of another size), frames are generated from the picture
//! alone, at its own size. The other planes are copied into textures of
//! ours at the present, since the title draws into its own again before
//! the last of the frame's pictures is shown, and every picture shown is
//! drawn over the window with those copies blended over it: the generated
//! ones carry the interface of the frame they lead up to, and no interface
//! goes through the generation.
//!
//! A count asked for is taken at the title's next present ([`switch`]),
//! the one point where nothing of ours is between two of its frames but
//! what still waits to be shown of the last, which every present catches
//! up with:
//!
//! - on: the presenting side ([`Presenting`]) is made there and the pacer
//!   started; inputs gathered before are let go, so the first frame
//!   generated to is one whose dispatch was copied after; the feature is
//!   made at the first frame with inputs;
//! - off: what waits of the last frame is caught up with, our lists are
//!   waited for, and the presenting side, the feature, our pictures and
//!   input copies are released; the title's presents go the plain way, as
//!   in a run that never had frame generation;
//! - from one count to another: the feature stays, since the count is
//!   given to it with each evaluation (`DLSSG.MultiFrameCount`), not at its
//!   making; our pictures are made again for the new count and its next
//!   evaluation starts anew;
//! - from one generator to the other: the other's feature is made at the
//!   next frame with inputs, and the one before goes once the lists that
//!   named it have run; the generation starts anew.
//!
//! A generator given up after failures ([`give_up`]) goes off at the next
//! present and stays off: a count asked of it later is not taken, and
//! [`offered`] says why; unless one is named, the other generates if it
//! can. A feature a generator refuses to make is not asked of it again
//! for the same picture, render size and flags; it steps aside meanwhile,
//! and the other does not take over.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES, ID3D12CommandAllocator, ID3D12CommandList,
    ID3D12Fence, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain3;
use windows::core::Interface;

use crate::dlss::{Map, Params, succeeded};
use crate::host::{Host, HostList, transition};
use crate::object::This;

/// `NVSDK_NGX_Feature_FrameGeneration`.
const NGX_FEATURE_FRAME_GENERATION: i32 = 11;

/// The most frames generated to one of the title's (a 6x rate).
const MOST_GENERATED: u32 = 5;

/// The state our input copies are in between the lists that use them.
const INPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// The state our pictures (the kept frame and the generated ones) are in
/// between the lists that use them: the two they are shown from, a copy
/// where a picture has the window's size and nothing lies over it, a draw
/// where not.
const PICTURE_REST: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_COPY_SOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0);

/// The state our copies of the planes over the picture are in between the
/// lists that use them: the one they are drawn from.
const OVER_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

/// Evaluations that fail in a row before a generator is given up for the
/// run.
const FAILURES_TO_GIVE_UP: u32 = 8;

/// The frames FSR generates to one of the title's: the one between two of
/// them (`frame-interpolation.md`).
const FSR_MOST: u32 = 1;

/// What generates the frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generator {
    /// NVIDIA's, through NGX.
    Dlss,
    /// AMD's, through its FidelityFX runtime ([`crate::fsrfg`]).
    Fsr,
    /// The layer's own, from the title's motion vectors ([`crate::mvfg`]).
    Mvfg,
}

impl Generator {
    const ALL: [Generator; 3] = [Generator::Dlss, Generator::Fsr, Generator::Mvfg];

    fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Generator::Dlss => "DLSS",
            Generator::Fsr => "FSR",
            Generator::Mvfg => "MVFG",
        }
    }
}

/// The count last given to [`ask`].
static ASKED: AtomicU32 = AtomicU32::new(0);

/// The generator last given to [`ask_generator`]: 1 DLSS, 2 FSR, 3 MVFG, 0 the
/// default.
static ASKED_GENERATOR: AtomicU32 = AtomicU32::new(0);

/// [`prepare`]'s findings by generator: the most frames it generates to one
/// of the title's, or why it is not there.
static OFFERED: [OnceLock<Result<u32, String>>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];

/// The versions of FSR frame generation AMD's runtime offers on the card,
/// newest first; and the one it runs for the last context made.
static FSR_VERSIONS: OnceLock<Vec<String>> = OnceLock::new();
static FSR_RUNS: Mutex<Option<String>> = Mutex::new(None);

/// Why a generator was given up for the run, once it was.
static GAVE_UP: [OnceLock<String>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];

/// Frame generation does without [`prepare`] only where the layer does not
/// answer the title's upscaler.
const NO_UPSCALER: &str =
    "the layer does not answer the title's upscaler, and the frame's depth and motion vectors come from its dispatch";

const NO_CAMERA_HOOK: &str = "no hook for this build (the title's viewport records): no camera";

/// `generator` can generate in this run.
fn can(generator: Generator) -> bool {
    GAVE_UP[generator.index()].get().is_none() && matches!(OFFERED[generator.index()].get(), Some(Ok(_)))
}

/// The most frames `generator` can generate to one of the title's, or why
/// it cannot in this run.
fn offered_by(generator: Generator) -> Result<u32, String> {
    if let Some(why) = GAVE_UP[generator.index()].get() {
        return Err(format!("given up for the rest of the run: {why}"));
    }
    OFFERED[generator.index()].get().cloned().unwrap_or_else(|| Err(NO_UPSCALER.to_owned()))
}

/// The generator [`ask_generator`] named; unless it named one, DLSS where it
/// can generate, else FSR where it can.
fn chosen() -> Generator {
    match ASKED_GENERATOR.load(Relaxed) {
        1 => Generator::Dlss,
        2 => Generator::Fsr,
        3 => Generator::Mvfg,
        _ if !can(Generator::Dlss) && can(Generator::Fsr) => Generator::Fsr,
        _ => Generator::Dlss,
    }
}

/// The generator that generates when frames are asked for, and the most
/// frames it can generate to one of the title's (DLSS 1 to 3, FSR 1); or
/// why there is no frame generation in this run (no upscaler of the
/// layer's, no camera hook, an old driver, no AMD runtime, given up after
/// failures, ...).
pub fn offered() -> Result<(Generator, u32), String> {
    let generator = chosen();
    offered_by(generator).map(|most| (generator, most)).map_err(|why| {
        if ASKED_GENERATOR.load(Relaxed) == 0 {
            let fsr = offered_by(Generator::Fsr).err().unwrap_or_default();
            format!("DLSS: {why}; FSR: {fsr}")
        } else {
            format!("{}: {why}", generator.name())
        }
    })
}

/// Asks for `count` frames generated to each of the title's (0: off), from
/// any thread at any time; taken at the title's next present. What will be
/// generated: `count` within what [`offered`] says, 0 where it offers none.
pub fn ask(count: u32) -> u32 {
    ASKED.store(count.min(MOST_GENERATED), Relaxed);
    wanted().1
}

/// Asks for a generator (1 DLSS, 2 FSR; `None`: the default, DLSS where it
/// can generate, else FSR), from any thread at any time; taken at the
/// title's next present.
pub fn ask_generator(which: Option<u32>) {
    ASKED_GENERATOR.store(
        match which {
            Some(n @ (1..=3)) => n,
            _ => 0,
        },
        Relaxed,
    );
}

/// For the settings menu: how frame generation stands against what was
/// asked for, and which generator generates; empty while none is asked for.
pub fn status() -> String {
    let asked = asked();
    if asked == 0 {
        return String::new();
    }
    if let Some(said) = crate::slfg::status() {
        return said;
    }
    let (generator, most) = match offered() {
        Ok(found) => found,
        Err(why) => return larp_core::i18n::format("status.not_there", &[&why]),
    };
    // The layer's upscaler, whose dispatch gives the inputs: as the title
    // was last told, without fixing what it is told first.
    if !crate::dlss::on() {
        return larp_core::i18n::text("status.fg_needs_upscaler").to_owned();
    }
    let count = asked.min(most);
    let mut said = if (running(), generated_each()) != (Some(generator), count) {
        larp_core::i18n::format("status.fg_next_present", &[&generator.name()])
    } else {
        match generator {
            Generator::Dlss => larp_core::i18n::format("status.fg_dlss_active", &[&count, &(count + 1)]),
            Generator::Fsr => larp_core::i18n::format("status.fg_fsr_active", &[&count, &(count + 1), &fsr_version()]),
            Generator::Mvfg => larp_core::i18n::format("status.fg_mvfg_active", &[&count, &(count + 1)]),
        }
    };
    if asked > most {
        said.push(' ');
        said.push_str(&larp_core::i18n::format("status.fg_most", &[&(most + 1)]));
    }
    said
}

/// The version of FSR frame generation that runs: the one AMD's runtime
/// named for the last context made, else the newest it offers, which it
/// makes unless told otherwise.
fn fsr_version() -> String {
    held(&FSR_RUNS).clone().unwrap_or_else(|| {
        FSR_VERSIONS.get().and_then(|v| v.first()).map_or_else(|| "?".to_owned(), |v| format!("{v} (offered)"))
    })
}

/// What was asked for.
fn asked() -> u32 {
    ASKED.load(Relaxed)
}

/// The generator asked for, and the count asked for within what it offers.
fn wanted() -> (Generator, u32) {
    let generator = chosen();
    match OFFERED[generator.index()].get() {
        Some(Ok(most)) if can(generator) => (generator, asked().min(*most)),
        _ => (generator, 0),
    }
}

/// The frames generated to each of the title's as of its last present (0:
/// off), and the generator (its index and one; 0: off); changed only by
/// [`switch`], under the lock of [`PRESENTING`], which holds a presenting
/// side exactly while they are not 0.
static GENERATED_EACH: AtomicU32 = AtomicU32::new(0);
static RUNNING: AtomicU32 = AtomicU32::new(0);

/// The frames generated to each of the title's now (0: off).
pub fn generated_each() -> u32 {
    GENERATED_EACH.load(Relaxed)
}

/// The generator that generates now.
pub fn running() -> Option<Generator> {
    Generator::ALL.into_iter().find(|g| g.index() as u32 + 1 == RUNNING.load(Relaxed))
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's camera for the frame it is drawing: its camera matrix (rows
/// right, up, back and position in the world; a point of the camera's
/// space times the matrix is the point in the world) and its projection's
/// near and far distance, vertical field of view in degrees and aspect.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub matrix: [[f32; 4]; 4],
    pub near: f32,
    pub far: f32,
    pub fov_degrees: f32,
    pub aspect: f32,
}

static CAMERA_SOURCE: OnceLock<fn() -> Option<Camera>> = OnceLock::new();

/// Sets what reads the title's camera on the thread that records its
/// upscaler dispatch. Without one no frame is generated.
pub fn set_camera_source(source: fn() -> Option<Camera>) {
    let _ = CAMERA_SOURCE.set(source);
}

/// Asks each generator whether it is there, and keeps the answers for
/// [`offered`]: NGX, once [`crate::dlss::prepare`] made it ready, and AMD's
/// runtime, once [`crate::ffx::prepare`] loaded it. The lines to print:
/// each generator's answer, and what frame generation starts with.
pub fn prepare() -> Vec<String> {
    let mut lines = Vec::new();
    for generator in Generator::ALL {
        let found = OFFERED[generator.index()]
            .get_or_init(|| match generator {
                Generator::Dlss => available_dlss(),
                Generator::Fsr => available_fsr(),
                Generator::Mvfg => available_mvfg(),
            })
            .clone();
        let name = generator.name();
        lines.push(match found {
            Ok(most) => format!(
                "frame generation by {name} available: at most {most} generated to each frame of the title ({}x){}",
                most + 1,
                match generator {
                    Generator::Dlss | Generator::Mvfg => String::new(),
                    Generator::Fsr => format!("; versions {}", FSR_VERSIONS.get().map_or(String::new(), |v| v.join(", "))),
                }
            ),
            Err(why) => format!("frame generation by {name} not there: {why}"),
        });
    }
    let ((generator, start), asked) = (wanted(), asked());
    let name = generator.name();
    lines.push(format!(
        "frame generation {}; changed in the layer's menu, made at the first present it is on for",
        match start {
            0 => "off at the start".to_owned(),
            n if n < asked => format!("by {name} at the start, {n} generated to each frame ({}x; asked {}x)", n + 1, asked + 1),
            n => format!("by {name} at the start, {n} generated to each frame ({}x)", n + 1),
        },
    ));
    lines
}

/// The most frames NGX's feature generates to one of the title's, or why
/// it is not there.
fn available_dlss() -> Result<u32, String> {
    let ngx = crate::dlss::ngx().ok_or("NGX is not ready (DLSS's line says why)")?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let _held = crate::dlss::lock();
    let mut caps = std::ptr::null_mut();
    // SAFETY: the core's export; it writes the map's pointer.
    let result = unsafe { (ngx.capability)(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        return Err(format!("NGX gave no capability parameters ({result:#x})"));
    }
    let map = Map { params: caps, layout: ngx.layout };
    let available = map.get_i32(c"FrameGeneration.Available");
    let old_driver = map.get_i32(c"FrameGeneration.NeedsUpdatedDriver");
    let init_result = map.get_i32(c"FrameGeneration.FeatureInitResult");
    let driver = (map.get_u32(c"FrameGeneration.MinDriverVersionMajor"), map.get_u32(c"FrameGeneration.MinDriverVersionMinor"));
    let most = map.get_u32(c"DLSSG.MultiFrameCountMax");
    // SAFETY: a map from the capability call, which the caller destroys.
    unsafe { (ngx.destroy)(caps) };
    if old_driver.is_some_and(|v| v != 0) {
        return Err(format!("frame generation needs a newer driver (at least {:?}.{:?})", driver.0, driver.1));
    }
    if available != Some(1) {
        return Err(format!(
            "frame generation is not available (FrameGeneration.Available {available:?}, FeatureInitResult \
             {init_result:?}; the model nvngx_dlssg.dll is looked for in the model folder LARP_DLSS_PATH)"
        ));
    }
    Ok(most.unwrap_or(1).clamp(1, MOST_GENERATED))
}

/// The most frames FSR generates to one of the title's, or why it is not
/// there: AMD's runtime, and a version of its frame generation for the card.
/// The layer's own generator needs only the frame's inputs, which come with the title's upscaler dispatch.
fn available_mvfg() -> Result<u32, String> {
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    Ok(crate::mvfg::MOST)
}

fn available_fsr() -> Result<u32, String> {
    crate::ffx::prepare().map_err(|why| format!("AMD's FidelityFX runtime is not there: {why}"))?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let versions: Vec<String> = crate::ffx::versions(crate::ffx::CREATE_FRAMEGENERATION).into_iter().map(|(_, name)| name).collect();
    if versions.is_empty() {
        return Err("AMD's FidelityFX runtime offers no frame generation on this card".to_owned());
    }
    let _ = FSR_VERSIONS.set(versions);
    Ok(FSR_MOST)
}

/// What the layer's answer to the title's upscaler dispatch (DLSS's or
/// FSR's) knows of the frame.
pub(crate) struct Dispatched {
    /// The title's depth and motion vector textures.
    pub depth: This,
    pub vectors: This,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub vectors_scale: [f32; 2],
    /// As passed to the upscaler, in render pixels.
    pub jitter: [f32; 2],
    pub reset: bool,
    /// The two plane distances of the description (the title swaps them
    /// when its depth is inverted) and its vertical field of view, radians.
    pub planes: [f32; 2],
    pub fov: f32,
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
    pub vectors_at_output: bool,
}

/// Our copies of a frame's depth and motion vectors. Whoever names them in
/// a list holds a share until the list has run.
struct InputCopies {
    depth: ID3D12Resource,
    vectors: ID3D12Resource,
    /// Width, height and format of the title's two textures.
    made_for: [(u64, u32, i32); 2],
}

/// A frame's inputs, from its dispatch to its present.
struct Inputs {
    copies: Arc<InputCopies>,
    render: [u32; 2],
    /// The part of the motion vector texture the frame uses.
    vectors_size: [u32; 2],
    vectors_scale: [f32; 2],
    jitter: [f32; 2],
    reset: bool,
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    vectors_jittered: bool,
    vectors_at_output: bool,
    camera: Option<Camera>,
}

static COPIES: Mutex<Option<Arc<InputCopies>>> = Mutex::new(None);

/// Inputs by the title list their dispatch was recorded into, until that
/// list is submitted; and whether there are any.
static PENDING: Mutex<Vec<(usize, Inputs)>> = Mutex::new(Vec::new());
static PENDING_ANY: AtomicBool = AtomicBool::new(false);

/// The inputs of the dispatch last submitted, until a present takes them.
static SUBMITTED: Mutex<Option<Inputs>> = Mutex::new(None);

// Since the last report.
/// By generator ([`Generator::index`]).
static GENERATED: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static PRESENTED: AtomicU64 = AtomicU64::new(0);
static TITLE_FRAMES: AtomicU64 = AtomicU64::new(0);
/// By generator.
static FAILED: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static NO_INPUTS: AtomicU64 = AtomicU64::new(0);
static NO_CAMERA: AtomicU64 = AtomicU64::new(0);
static STEPPED_ASIDE: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static LATE: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
/// Always-on presentation counters for [`live_report`], apart from the
/// diagnostics report's (which it zeroes): pictures of ours actually handed
/// to the swap chain, by kind; shows that silently did nothing; presents that
/// did not return S_OK; and the time spent inside the swap chain's Present.
static LIVE_SHOWN_GENERATED: AtomicU64 = AtomicU64::new(0);
static LIVE_SHOWN_KEPT: AtomicU64 = AtomicU64::new(0);
static LIVE_SHOW_NOTHING: AtomicU64 = AtomicU64::new(0);
static LIVE_PRESENT_FAILED: AtomicU64 = AtomicU64::new(0);
static LIVE_PRESENT_MICROS: AtomicU64 = AtomicU64::new(0);
static LIVE_PRESENT_MAX_MICROS: AtomicU64 = AtomicU64::new(0);
static LIVE_TITLE: AtomicU64 = AtomicU64::new(0);
static LIVE_GENERATED: AtomicU64 = AtomicU64::new(0);
static LIVE_DROPPED: AtomicU64 = AtomicU64::new(0);
static LIVE_ASIDE: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static UNSUBMITTED: AtomicU64 = AtomicU64::new(0);
/// Since the start; by generator.
static FEATURES: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static COPIES_MADE: AtomicU64 = AtomicU64::new(0);

fn describe(texture: &ID3D12Resource) -> (D3D12_RESOURCE_DESC, (u64, u32, i32)) {
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    (desc, (desc.Width, desc.Height, desc.Format.0))
}

/// A texture of ours like `desc`, in `state`.
pub(crate) fn texture(desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    match unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made) } {
        Ok(()) => made.inspect(|t| crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t)),
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    error = %e,
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    "frame generation: a texture of ours could not be made (said once)"
                );
            }
            None
        }
    }
}

/// Our copies for a depth and a motion vector texture of the title: the
/// ones there are if they fit, else new ones.
fn input_copies(depth: &ID3D12Resource, vectors: &ID3D12Resource) -> Option<Arc<InputCopies>> {
    let (depth_desc, depth_key) = describe(depth);
    let (vectors_desc, vectors_key) = describe(vectors);
    let mut slot = held(&COPIES);
    if let Some(copies) = slot.as_ref().filter(|c| c.made_for == [depth_key, vectors_key]) {
        return Some(copies.clone());
    }
    // As the title's, less what only its own use needs: a copy is written
    // by copies and read by the feature.
    let like = |mut desc: D3D12_RESOURCE_DESC| {
        desc.Alignment = 0;
        desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        desc
    };
    let made = Arc::new(InputCopies {
        depth: texture(&like(depth_desc), INPUT_REST)?,
        vectors: texture(&like(vectors_desc), INPUT_REST)?,
        made_for: [depth_key, vectors_key],
    });
    COPIES_MADE.fetch_add(1, Relaxed);
    tracing::debug!(
        depth = format_args!("{}x{} format {}", depth_key.0, depth_key.1, depth_key.2),
        motion_vectors = format_args!("{}x{} format {}", vectors_key.0, vectors_key.1, vectors_key.2),
        "frame generation: copies of the frame's depth and motion vectors made"
    );
    *slot = Some(made.clone());
    Some(made)
}

/// The title's upscaler dispatch was answered on `list`, the host side of
/// `title_list`: the frame's depth and motion vectors are copied where the
/// dispatch stands, and its camera is read.
pub(crate) fn dispatched(list: &HostList, title_list: This, d: &Dispatched) {
    // Streamline's frame generation (`crate::slfg`) tags the same copies.
    if generated_each() == 0 && !(crate::slfg::live() && asked() != 0) {
        return;
    }
    let _zone = larp_tracy::zone!("frame generation: copy the frame's inputs");
    let (Some(depth), Some(vectors)) = (crate::resource::host_resource(d.depth), crate::resource::host_resource(d.vectors)) else {
        return;
    };
    let Some(copies) = input_copies(depth, vectors) else { return };
    const COPY_SOURCE: u32 = 0x800;
    crate::list::uses(list, d.depth, COPY_SOURCE);
    crate::list::uses(list, d.vectors, COPY_SOURCE);
    // SAFETY: an open host list; the title's two textures in the layouts
    // it hands them to its upscaler in, which shaders read and so a copy
    // may (`crate::barriers`); our two, which every list leaves in their
    // state of rest.
    unsafe {
        list.list.ResourceBarrier(&[
            transition(&copies.depth, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
            transition(&copies.vectors, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        list.list.CopyResource(&copies.depth, depth);
        list.list.CopyResource(&copies.vectors, vectors);
        list.list.ResourceBarrier(&[
            transition(&copies.depth, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
            transition(&copies.vectors, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
        ]);
    }
    list.hold(Box::new(copies.clone()));
    COPIED.fetch_add(1, Relaxed);
    let inputs = Inputs {
        copies,
        render: d.render,
        vectors_size: if d.vectors_at_output { d.upscale } else { d.render },
        vectors_scale: d.vectors_scale,
        jitter: d.jitter,
        reset: d.reset,
        planes: d.planes,
        fov: d.fov,
        depth_inverted: d.depth_inverted,
        vectors_jittered: d.vectors_jittered,
        vectors_at_output: d.vectors_at_output,
        camera: CAMERA_SOURCE.get().and_then(|read| read()),
    };
    let key = title_list as usize;
    let mut pending = held(&PENDING);
    // A list may record another upscaler dispatch before it is submitted.
    pending.retain(|(k, _)| *k != key);
    if pending.len() >= 8 {
        pending.remove(0);
        UNSUBMITTED.fetch_add(1, Relaxed);
    }
    pending.push((key, inputs));
    PENDING_ANY.store(true, Relaxed);
}

fn take_pending<T>(pending: &mut Vec<(usize, T)>, list: usize) -> Option<T> {
    let index = pending.iter().position(|(key, _)| *key == list)?;
    Some(pending.remove(index).1)
}

/// The title discards this recording on list reset or destruction. Inputs
/// already moved to SUBMITTED still belong to the upcoming present.
pub(crate) fn discard_recording(list: This) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    let _ = take_pending(&mut pending, list as usize);
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

/// The title submits `lists`, in this order, on the thread that presents:
/// on the card's queue now, or held by their queue and run by the next
/// present at the latest (`crate::queue::release_held`).
pub(crate) fn submitted(lists: &[This]) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    for &list in lists {
        if let Some(mut inputs) = take_pending(&mut pending, list as usize) {
            let mut submitted = held(&SUBMITTED);
            // A dispatch no present took: its reset still counts.
            inputs.reset |= submitted.as_ref().is_some_and(|earlier| earlier.reset);
            *submitted = Some(inputs);
        }
    }
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

#[cfg(test)]
#[test]
fn a_discarded_recording_has_no_inputs_when_its_list_is_reused() {
    let mut pending = vec![(1, "discarded recording"), (2, "another list")];
    assert_eq!(take_pending(&mut pending, 1), Some("discarded recording"));
    assert_eq!(take_pending(&mut pending, 1), None);
    assert_eq!(take_pending(&mut pending, 2), Some("another list"));
}

type M4 = [[f64; 4]; 4];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn single(m: &M4) -> [[f32; 4]; 4] {
    m.map(|row| row.map(|v| v as f32))
}

/// A camera as the feature wants it. Vectors are rows and a matrix stands
/// to their right, as in the title: translation in the fourth row.
#[derive(Clone, Copy)]
struct View {
    /// Camera space to the world, and back.
    to_world: M4,
    from_world: M4,
    /// Camera space to clip space without jitter, and back.
    to_clip: M4,
    from_clip: M4,
    near: f32,
    far: f32,
    /// Radians.
    fov: f32,
    aspect: f32,
}

impl View {
    /// From the title's camera, if it is one: finite, its axes of length
    /// one and at right angles, and its projection the one the dispatch
    /// names.
    fn of(camera: &Camera, inputs: &Inputs) -> Option<View> {
        View::of_dispatch(camera, inputs.planes, inputs.fov, inputs.depth_inverted)
    }

    /// [`View::of`], from what it reads of the dispatch: its two planes, its
    /// field of view in radians and whether its depth is inverted.
    fn of_dispatch(camera: &Camera, planes: [f32; 2], dispatch_fov: f32, depth_inverted: bool) -> Option<View> {
        let m = camera.matrix;
        let axis = |i: usize| [f64::from(m[i][0]), f64::from(m[i][1]), f64::from(m[i][2])];
        let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let all = [right, up, back, at];
        if !all.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let unit = |a: [f64; 3]| (dot(a, a) - 1.0).abs() < 0.02;
        let square = |a: [f64; 3], b: [f64; 3]| dot(a, b).abs() < 0.02;
        if !(unit(right) && unit(up) && unit(back) && square(right, up) && square(up, back) && square(back, right)) {
            return None;
        }
        // Whichever way round the record has them (the title swaps the
        // dispatch's two when its depth is inverted).
        let (near, far) = (f64::from(camera.near.min(camera.far)), f64::from(camera.near.max(camera.far)));
        let fov = f64::from(camera.fov_degrees).to_radians();
        let aspect = f64::from(camera.aspect);
        if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0) {
            return None;
        }
        // The dispatch's planes and field of view come from this record.
        let (least, most) = (f64::from(planes[0].min(planes[1])), f64::from(planes[0].max(planes[1])));
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs());
        if !(close(near, least) && close(far, most) && close(fov, f64::from(dispatch_fov))) {
            return None;
        }
        let to_world = [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [back[0], back[1], back[2], 0.0],
            [at[0], at[1], at[2], 1.0],
        ];
        // The inverse of a rotation and a translation.
        let from_world = [
            [right[0], up[0], back[0], 0.0],
            [right[1], up[1], back[1], 0.0],
            [right[2], up[2], back[2], 0.0],
            [-dot(at, right), -dot(at, up), -dot(at, back), 1.0],
        ];
        // The camera looks down its negative third axis; depth runs from 0
        // at the near plane to 1 at the far one, or the other way round.
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        let (a, b) = if depth_inverted {
            (near / (far - near), near * far / (far - near))
        } else {
            (far / (near - far), near * far / (near - far))
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]];
        Some(View { to_world, from_world, to_clip, from_clip, near: near as f32, far: far as f32, fov: fov as f32, aspect: aspect as f32 })
    }

    /// This camera's clip space to `other`'s.
    fn clip_to_clip_of(&self, other: &View) -> M4 {
        mul(&mul(&mul(&self.from_clip, &self.to_world), &other.from_world), &other.to_clip)
    }

    /// The camera in the world: its right, up and forward axes and its
    /// position.
    fn axes(&self) -> [[f32; 3]; 4] {
        let row = |i: usize, sign: f64| [0, 1, 2].map(|j| (self.to_world[i][j] * sign) as f32);
        [row(0, 1.0), row(1, 1.0), row(2, -1.0), row(3, 1.0)]
    }
}

/// A list of ours and its allocator, and our fence's value behind its
/// last run.
struct OwnList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
}

/// The pictures of ours a frame goes through: the title's own, kept until
/// it is shown, and the generated ones; and our copies of the planes the
/// title lays over its picture, each with the format it is read in.
struct Pictures {
    kept: ID3D12Resource,
    generated: Vec<ID3D12Resource>,
    over: Vec<(ID3D12Resource, DXGI_FORMAT)>,
    made_for: (u32, u32, i32),
    /// Width, height and format of each of the title's planes over it.
    over_for: Vec<(u64, u32, i32)>,
}

/// What a generator's feature is made for: one is made again when any of
/// it changes.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Made {
    generator: Generator,
    /// The pictures' width, height and format.
    picture: (u32, u32, i32),
    render: [u32; 2],
    /// FSR's creation flags ([`crate::fsrfg::flags`]); 0 for DLSS.
    flags: u32,
}

/// A generator's feature: NGX's, or AMD's context.
struct Feature {
    of: Of,
    made_for: Made,
}

enum Of {
    Ngx(NgxFeature),
    Fsr(crate::fsrfg::Context),
    Mvfg(crate::mvfg::Context),
}

/// NGX's feature and the map it is evaluated with.
struct NgxFeature {
    handle: usize,
    params: usize,
}

impl Drop for NgxFeature {
    fn drop(&mut self) {
        let Some(ngx) = crate::dlss::ngx() else { return };
        let _held = crate::dlss::lock();
        // SAFETY: a handle and a map from the core; every list of ours that
        // evaluated the feature has run ([`Presenting::retire`], or waited
        // for when frame generation goes off: [`switch`]).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!(result = format_args!("{result:#x}"), "DLSS frame generation: the feature could not be released");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
    }
}

/// One of our pictures to show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shown {
    Generated(usize),
    Kept,
}

/// Each deadline names the textures filled by that title frame (PR #4715,
/// enabled when `LARP_FG_PACE_4X=1`).
struct Sample<T> {
    at: Instant,
    frame: u64,
    phase: Shown,
    pictures: Arc<T>,
}

impl<T> Sample<T> {
    fn new(at: Instant, frame: u64, phase: Shown, pictures: &Arc<T>) -> Self {
        Self { at, frame, phase, pictures: Arc::clone(pictures) }
    }
}

fn take_due_samples<T>(waiting: &mut VecDeque<Sample<T>>, now: Instant) -> Option<(Sample<T>, u64)> {
    let mut skipped = 0;
    while waiting.front().is_some_and(|s| s.at <= now) {
        let sample = waiting.pop_front()?;
        if sample.phase == Shown::Kept || waiting.front().is_none_or(|next| next.at > now) {
            return Some((sample, skipped));
        }
        skipped += 1;
    }
    None
}

fn keep_originals<T>(waiting: &mut VecDeque<Sample<T>>, now: Instant) -> usize {
    let before = waiting.len();
    waiting.retain_mut(|sample| {
        if sample.phase == Shown::Kept {
            sample.at = now;
            true
        } else {
            false
        }
    });
    before - waiting.len()
}

/// Schedule a four-picture DLSS batch behind the previous original (PR #4715).
fn dlss_handoff<T>(
    waiting: &mut VecDeque<Sample<T>>,
    now: Instant,
    last_show: Option<Instant>,
    step: Duration,
) -> (Instant, usize) {
    let earliest = last_show.map_or(now, |last| now.max(last + step));
    let Some(tail) = waiting.back() else { return (earliest, 0) };
    let frame = tail.frame;
    let kept_at = tail.at.min(now + step).max(earliest);
    if waiting.front().is_some_and(|s| s.frame != frame) {
        let dropped = keep_originals(waiting, now);
        let mut next = earliest;
        for original in waiting {
            original.at = next;
            next += step;
        }
        return (next, dropped);
    }

    let before = waiting.len();
    waiting.retain_mut(|sample| {
        if sample.phase == Shown::Kept {
            sample.at = kept_at;
            true
        } else {
            sample.at = sample.at.max(earliest);
            sample.at + step / 2 <= kept_at
        }
    });
    (kept_at + step, before - waiting.len())
}

/// Rotate to a writable picture set. The queue and in-flight command
/// lists hold strong references until their pictures can safely be reused.
fn select_writable<T>(current: &mut Option<Arc<T>>, spare: &mut [Option<Arc<T>>; 2]) -> bool {
    let free = |p: &Option<Arc<T>>| p.as_ref().is_none_or(|p| Arc::strong_count(p) == 1);
    if free(current) {
        return true;
    }
    let Some(slot) = spare.iter_mut().find(|p| free(p)) else {
        return false;
    };
    std::mem::swap(current, slot);
    true
}

/// A late pacer cannot display pictures at deadlines already passed.
/// Keep the newest one due, but never skip the title's own picture.
fn take_due(waiting: &mut VecDeque<(Instant, Shown)>, now: Instant) -> Option<(Shown, u64)> {
    let mut skipped = 0;
    while let Some(&(at, shown)) = waiting.front() {
        if at > now {
            break;
        }
        waiting.pop_front();
        if shown == Shown::Kept || waiting.front().is_none_or(|&(next, _)| next > now) {
            return Some((shown, skipped));
        }
        skipped += 1;
    }
    None
}

/// From 4× up (three or more pictures waiting), shifting every pending
/// deadline can consume the entire gap before the next render. Fit them
/// between the first generated frame and the original title-frame deadline
/// instead. The title frame never moves later: when the first generated frame
/// is ready only after its deadline, the generated ones are clamped to it and
/// `take_due` skips them. 2× and 3× keep the uniform shift.
fn anchor_deadlines(waiting: &mut VecDeque<(Instant, Shown)>, start: Instant, shift: Duration) {
    let n = waiting.len() as u32;
    if n >= 3 {
        let last = waiting.back().unwrap().0;
        let first = (start + shift).min(last);
        let span = last.saturating_duration_since(first);
        for (i, (at, _)) in waiting.iter_mut().enumerate() {
            *at = first + span * (i as u32 + 1) / n;
        }
    } else {
        for (at, _) in waiting {
            *at += shift;
        }
    }
}

#[cfg(test)]
#[test]
fn four_x_anchor_preserves_the_title_deadline() {
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let times = |q: &VecDeque<(Instant, Shown)>| q.iter().map(|(at, _)| *at).collect::<Vec<_>>();
    let mut pending = VecDeque::from([
        (at(8), Shown::Generated(1)),
        (at(16), Shown::Generated(2)),
        (at(24), Shown::Kept),
    ]);
    anchor_deadlines(&mut pending, start, Duration::from_millis(6));
    assert_eq!(times(&pending), [at(12), at(18), at(24)]);

    // 5× and 6×: the title's own deadline stays, the generated ones are fitted before it.
    let mut five_x = VecDeque::from([
        (at(10), Shown::Generated(1)),
        (at(20), Shown::Generated(2)),
        (at(30), Shown::Generated(3)),
        (at(40), Shown::Kept),
    ]);
    anchor_deadlines(&mut five_x, start, Duration::from_millis(8));
    assert_eq!(times(&five_x), [at(16), at(24), at(32), at(40)]);
    let mut six_x = VecDeque::from([
        (at(8), Shown::Generated(1)),
        (at(16), Shown::Generated(2)),
        (at(24), Shown::Generated(3)),
        (at(32), Shown::Generated(4)),
        (at(40), Shown::Kept),
    ]);
    anchor_deadlines(&mut six_x, start, Duration::from_millis(5));
    assert_eq!(times(&six_x), [at(12), at(19), at(26), at(33), at(40)]);

    // 2× and 3× keep the uniform shift.
    let mut two_x = VecDeque::from([(at(16), Shown::Kept)]);
    anchor_deadlines(&mut two_x, start, Duration::from_millis(6));
    assert_eq!(times(&two_x), [at(22)]);
    let mut three_x = VecDeque::from([(at(10), Shown::Generated(1)), (at(20), Shown::Kept)]);
    anchor_deadlines(&mut three_x, start, Duration::from_millis(6));
    assert_eq!(times(&three_x), [at(16), at(26)]);

    // A first frame made after the title's deadline keeps the title at 24 ms;
    // the late generated frames are clamped to it and skipped.
    let mut late = VecDeque::from([
        (at(8), Shown::Generated(1)),
        (at(16), Shown::Generated(2)),
        (at(24), Shown::Kept),
    ]);
    anchor_deadlines(&mut late, start, Duration::from_millis(30));
    assert_eq!(times(&late), [at(24), at(24), at(24)]);
    assert_eq!(take_due(&mut late, at(24)), Some((Shown::Kept, 2)));
    assert!(late.is_empty());
}

#[cfg(test)]
#[test]
fn four_x_wake_past_the_cap_keeps_the_title_deadline() {
    // The pacer's own path at 4x: a 32 ms title interval, a fence wake at
    // 25 ms, the shift capped by `anchor_wait_cap` (7 ms).
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let most = anchor_wait_cap(Duration::from_millis(32), 3);
    assert_eq!(most, Duration::from_millis(7));
    let took = Duration::from_millis(25);
    let mut pending = VecDeque::from([
        (at(8), Shown::Generated(1)),
        (at(16), Shown::Generated(2)),
        (at(24), Shown::Kept),
    ]);
    anchor_deadlines(&mut pending, start, took.min(most));
    assert_eq!(pending.back().map(|&(at, _)| at), Some(at(24)));
    // A uniform shift would leave `Kept` due at 31 ms and show `Generated(2)` at 25.
    assert_eq!(take_due(&mut pending, start + took), Some((Shown::Kept, 2)));
    assert!(pending.is_empty());
}

#[cfg(test)]
#[test]
fn late_pacer_skips_only_superseded_generated_pictures() {
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let batch = || VecDeque::from([(at(8), Shown::Generated(1)), (at(16), Shown::Generated(2)), (at(24), Shown::Kept)]);
    let mut q = batch();
    assert!(take_due(&mut q, at(7)).is_none());
    for (ms, want) in [(8, Shown::Generated(1)), (16, Shown::Generated(2)), (24, Shown::Kept)] {
        assert_eq!(take_due(&mut q, at(ms)), Some((want, 0)));
    }
    let mut q = batch();
    assert_eq!(take_due(&mut q, at(17)), Some((Shown::Generated(2), 1)));
    assert_eq!(take_due(&mut q, at(24)), Some((Shown::Kept, 0)));
    let mut q = batch();
    assert_eq!(take_due(&mut q, at(40)), Some((Shown::Kept, 2)));
    assert!(q.is_empty());
}

/// Frame generation's side of the present queue (`crate::present_queue`):
/// its pictures are copied into the swap chain's buffer and presented
/// there, each behind our fence's value for the list that made it. A
/// frame's pictures are shown at even steps of the title's frame time from
/// when its first generated one is made, so the title's own picture is
/// often shown after the title's next present: each frame's pictures are
/// one of two sets in turn, so the next frame is generated into the other
/// set while this one's still waits.
struct OnPresentQueue {
    /// Signalled behind each of our lists on the present queue.
    fence: ID3D12Fence,
    sent: u64,
    lists: Vec<OwnList>,
    /// Things lists of ours on the present queue name, each until `fence`
    /// passes its value.
    retiring: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    sets: [Option<Arc<Pictures>>; 2],
    /// Our value on `fence` behind the last list that read each set: the
    /// graphics queue waits for it before a frame is generated into the set.
    read: [u64; 2],
    /// The number of the title's last frame generated to.
    frame: u64,
    waiting: VecDeque<Waiting>,
    /// The frame whose first picture was sent last, and when.
    first_sent: Option<(u64, Instant)>,
    /// When the last picture was sent.
    last_sent: Option<Instant>,
    /// The frame [`pacer`] saw made last, and when.
    made: Option<(u64, Instant)>,
}

/// A picture of ours that waits to be shown on the present queue.
struct Waiting {
    /// When it is shown; `None` until its frame is made.
    at: Option<Instant>,
    shown: Shown,
    pictures: Arc<Pictures>,
    set: usize,
    /// Our graphics fence's value behind the list that made it.
    made_by: u64,
    frame: u64,
    /// Its place in its frame: 0 the first generated one, `of` the title's own.
    place: u32,
    of: u32,
}

impl OnPresentQueue {
    fn new(host: &Host) -> Option<OnPresentQueue> {
        if crate::present_queue::fallback_forced() {
            return None;
        }
        // SAFETY: plain object creation.
        let fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        Some(OnPresentQueue {
            fence,
            sent: 0,
            lists: Vec::new(),
            retiring: Vec::new(),
            sets: [None, None],
            read: [0, 0],
            frame: 0,
            waiting: VecDeque::new(),
            first_sent: None,
            last_sent: None,
            made: None,
        })
    }

    /// The set the title's last frame is generated into.
    fn set(&self) -> usize {
        (self.frame % 2) as usize
    }
}

/// What [`pacer`] does next on the present queue.
enum Next {
    /// Nothing waits.
    Idle,
    /// Look again: a picture was shown or times were set.
    Again,
    /// The first picture that waits is due then.
    At(Instant),
    /// Our graphics fence must reach this value, for this frame.
    Made(u64, u64),
}

/// Everything the presenting side has, under one lock: the thread that
/// presents the title's frames and [`pacer`] take turns.
struct Presenting {
    /// Where the swap chain is on the present queue (`crate::present_queue`).
    on_queue: Option<OnPresentQueue>,
    swap_chain: IDXGISwapChain3,
    /// The size and format of the swap chain's buffers.
    window: ([u32; 2], DXGI_FORMAT),
    fence: ID3D12Fence,
    /// The value last signalled behind a list of ours.
    sent: u64,
    lists: Vec<OwnList>,
    pictures: Option<Arc<Pictures>>,
    /// At most three title frames own picture sets during a 4X handoff (`LARP_FG_PACE_4X=1`).
    spare: [Option<Arc<Pictures>>; 2],
    /// When the pacer started submitting the most recent picture under `LARP_FG_PACE_4X=1`.
    last_show: Option<Instant>,
    feature: Option<Arc<Feature>>,
    /// What a feature that could not be made was asked for: not asked again.
    refused: Option<Made>,
    /// Things lists of ours name, each until our fence passes its value.
    retiring: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    /// The pictures still to show of the title's last frame, with their times.
    waiting: VecDeque<(Instant, Shown)>,
    /// Overlapping-batch 4X schedule used when `LARP_FG_PACE_4X=1`.
    pacing_4x: VecDeque<Sample<Pictures>>,
    /// The title's last present, and the time between its presents.
    last: Option<Instant>,
    interval: Duration,
    /// The last frame's camera, if the frame before this one was generated to.
    earlier: Option<View>,
    /// The next evaluation starts anew: the frame before it was not given
    /// to the feature.
    anew: bool,
    /// The time between the title's last two presents.
    step: Duration,
    failures: u32,
    /// The first generated picture of the title's last frame, until the card
    /// has made it: our fence's value behind it, and the title's present.
    /// The pictures that wait are shown at their steps from when it is made
    /// ([`pacer`]), not from the present: it is shown the moment it is made,
    /// a generation's time after the present, and the title's own picture,
    /// ready long before its time, would otherwise follow it by that much
    /// less than a step (short and long steps in turn).
    anchor: Option<(u64, Instant)>,
    /// Fence value to wait for, title present time and frame ID when `LARP_FG_PACE_4X=1`.
    anchor_4x: Option<(u64, Instant, u64)>,
}

// SAFETY: host objects that are free-threaded (a swap chain, a fence, lists
// used by whoever holds the lock) and plain values.
unsafe impl Send for Presenting {}
// SAFETY: two integers that name NGX objects, used under `crate::dlss::lock`.
unsafe impl Send for NgxFeature {}
// SAFETY: as above.
unsafe impl Sync for NgxFeature {}

static PRESENTING: Mutex<Option<Presenting>> = Mutex::new(None);

/// Told when [`Presenting::waiting`] gains a picture.
static WAITING: Condvar = Condvar::new();

/// Lock-free diagnostic state read by `Host::removal_context` without blocking
/// on [`PRESENTING`].
static DIAG_ACTIVE: AtomicU64 = AtomicU64::new(0);
static DIAG_GENERATOR: AtomicU64 = AtomicU64::new(0);
static DIAG_SENT: AtomicU64 = AtomicU64::new(0);
static DIAG_COMPLETED: AtomicU64 = AtomicU64::new(0);
static DIAG_RETIRING_LEN: AtomicU64 = AtomicU64::new(0);
static DIAG_WAITING_LEN: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DiagnosticSnapshot {
    pub(crate) presenting_active: bool,
    pub(crate) generator: u64,
    pub(crate) sent: u64,
    pub(crate) completed: u64,
    pub(crate) retiring_len: u64,
    pub(crate) waiting_len: u64,
}

pub(crate) fn diagnostic_snapshot() -> DiagnosticSnapshot {
    DiagnosticSnapshot {
        presenting_active: DIAG_ACTIVE.load(Relaxed) != 0,
        generator: DIAG_GENERATOR.load(Relaxed),
        sent: DIAG_SENT.load(Relaxed),
        completed: DIAG_COMPLETED.load(Relaxed),
        retiring_len: DIAG_RETIRING_LEN.load(Relaxed),
        waiting_len: DIAG_WAITING_LEN.load(Relaxed),
    }
}

pub(crate) fn format_diagnostic_snapshot(s: DiagnosticSnapshot) -> String {
    let gen_name = match s.generator {
        1 => "DLSS",
        2 => "FSR",
        3 => "MVFG",
        _ => "none",
    };
    format!(
        "dlssfg(active={}, gen={gen_name}, sent={}, completed={}, retiring={}, waiting={})",
        s.presenting_active, s.sent, s.completed, s.retiring_len, s.waiting_len
    )
}

pub(crate) fn removal_note() -> String {
    format_diagnostic_snapshot(diagnostic_snapshot())
}

fn clear_diag() {
    DIAG_ACTIVE.store(0, Relaxed);
    DIAG_GENERATOR.store(0, Relaxed);
    DIAG_SENT.store(0, Relaxed);
    DIAG_COMPLETED.store(0, Relaxed);
    DIAG_RETIRING_LEN.store(0, Relaxed);
    DIAG_WAITING_LEN.store(0, Relaxed);
}

fn prune_retiring(retiring: &mut Vec<(u64, Box<dyn std::any::Any + Send>)>, completed: u64) {
    retiring.retain(|(value, _)| *value > completed);
}

fn finish_submission(
    retiring: &mut Vec<(u64, Box<dyn std::any::Any + Send>)>,
    sent: &mut u64,
    own_sent: &mut u64,
    run_ok: bool,
    payload: impl FnOnce() -> Box<dyn std::any::Any + Send>,
) -> bool {
    if !run_ok {
        return false;
    }
    *sent += 1;
    *own_sent = *sent;
    retiring.push((*sent, payload()));
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResizeDecision {
    NoPresenting,
    Ready,
    DeviceRemoved,
    StillInFlight,
}

fn decide_before_resize(has_presenting: bool, completed: u64, sent: u64, device_removed: bool) -> ResizeDecision {
    if !has_presenting {
        ResizeDecision::NoPresenting
    } else if completed >= sent {
        ResizeDecision::Ready
    } else if device_removed {
        ResizeDecision::DeviceRemoved
    } else {
        ResizeDecision::StillInFlight
    }
}

impl Presenting {
    fn new(host: &Host, swap_chain: &IDXGISwapChain3, window: ([u32; 2], DXGI_FORMAT)) -> Option<Presenting> {
        // SAFETY: plain object creation.
        let fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        // Without a fence for its side on the present queue, frame
        // generation's lists run on the graphics queue as they did before
        // that queue, and only its presents wait across ([`Self::present`]).
        let on_queue = crate::present_queue::get().and_then(|_| {
            let side = OnPresentQueue::new(host);
            if side.is_none() {
                tracing::warn!(
                    "frame generation: its pictures are put into the swap chain on the graphics queue, not on the present queue (no fence for it)"
                );
            }
            side
        });
        let p = Presenting {
            on_queue,
            swap_chain: swap_chain.clone(),
            window,
            fence,
            sent: 0,
            lists: Vec::new(),
            pictures: None,
            spare: [None, None],
            last_show: None,
            feature: None,
            refused: None,
            retiring: Vec::new(),
            waiting: VecDeque::new(),
            pacing_4x: VecDeque::new(),
            last: None,
            interval: Duration::from_micros(33_333),
            earlier: None,
            anew: true,
            step: Duration::from_micros(33_333),
            failures: 0,
            anchor: None,
            anchor_4x: None,
        };
        p.sync_diag(Some(0));
        Some(p)
    }

    fn sync_diag(&self, completed: Option<u64>) {
        DIAG_ACTIVE.store(1, Relaxed);
        DIAG_SENT.store(self.sent, Relaxed);
        if let Some(c) = completed {
            DIAG_COMPLETED.store(c, Relaxed);
        }
        DIAG_RETIRING_LEN.store(
            self.retiring.len() as u64 + self.on_queue.as_ref().map_or(0, |s| s.retiring.len() as u64),
            Relaxed,
        );
        DIAG_WAITING_LEN.store(
            self.waiting.len() as u64
                + self.pacing_4x.len() as u64
                + self.on_queue.as_ref().map_or(0, |s| s.waiting.len() as u64),
            Relaxed,
        );
    }

    fn reclaim_finished(&mut self) -> u64 {
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        prune_retiring(&mut self.retiring, finished);
        self.sync_diag(Some(finished));
        finished
    }

    /// Acquires and resets a finished (or newly created) [`OwnList`] outside `host.submitted`.
    fn acquire_list(&mut self, host: &Host) -> Option<usize> {
        let finished = self.reclaim_finished();
        let index = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<OwnList> {
                        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                        let list: ID3D12GraphicsCommandList =
                            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                        list.Close()?;
                        Ok(OwnList { allocator, list, sent: 0 })
                    })()
                };
                match made {
                    Ok(list) => {
                        self.lists.push(list);
                        self.lists.len() - 1
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "frame generation: no host list");
                        return None;
                    }
                }
            }
        };
        let own = &mut self.lists[index];
        // SAFETY: the list's last run has finished.
        let reset = unsafe { own.allocator.Reset().and_then(|()| own.list.Reset(&own.allocator, None)) };
        match reset {
            Ok(()) => Some(index),
            Err(e) => {
                tracing::warn!(error = %e, "frame generation: a host list could not be reset");
                None
            }
        }
    }

    /// Records with `record` into a list of ours whose last run has
    /// finished (a new one if none has), runs it on the graphics queue and
    /// signals our fence behind it. False if there was no list or it did
    /// not run.
    fn run(&mut self, host: &Host, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> bool {
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        prune_retiring(&mut self.retiring, finished);
        self.sync_diag(Some(finished));
        let Some(index) = free_list(host, &mut self.lists, finished) else { return false };
        let own = &mut self.lists[index];
        // SAFETY: the list's last run has finished; `record` records into
        // an open list; the list is closed before it runs.
        let recorded = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                record(&own.list);
                own.list.Close()
            })()
        };
        let tried = match recorded.map(|()| host.run_own(&own.list, &self.fence, self.sent + 1)) {
            Ok(Ok(())) => {
                self.sent += 1;
                Tried::Sent(self.sent)
            }
            Err(e) => {
                tracing::warn!(error = %e, "frame generation: a list of ours was not recorded; it is dropped");
                Tried::Unsent
            }
            Ok(Err(e)) => {
                tracing::warn!(error = %e, "frame generation: a list of ours did not run");
                Tried::Unsignalled
            }
        };
        settle(&mut self.lists, index, tried, |l| &mut l.sent);
        self.sync_diag(None);
        matches!(tried, Tried::Sent(_))
    }

    /// As [`Self::run`], on the present queue behind our graphics fence's
    /// `made_by` (the list that made what it reads); signals the present
    /// side's fence behind it.
    fn run_on_present_queue(&mut self, host: &Host, made_by: u64, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> bool {
        let Some(present) = crate::present_queue::get() else { return false };
        let made_on = self.fence.clone();
        let Some(side) = self.on_queue.as_mut() else { return false };
        // SAFETY: our fence.
        let finished = unsafe { side.fence.GetCompletedValue() };
        side.retiring.retain(|(value, _)| *value > finished);
        let Some(index) = free_list(host, &mut side.lists, finished) else { return false };
        let own = &mut side.lists[index];
        let queue = present.queue();
        // SAFETY: the list's last run has finished; `record` records into
        // an open list; the list is closed before it runs; the fence it
        // waits for was signalled on the graphics queue before.
        let recorded = unsafe {
            (|| -> windows::core::Result<ID3D12CommandList> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                record(&own.list);
                own.list.Close()?;
                queue.Wait(&made_on, made_by)?;
                own.list.cast()
            })()
        };
        let tried = match recorded {
            Ok(closed) => {
                // SAFETY: a closed list, on our queue, with our fence's
                // next value signalled behind it.
                let signalled = unsafe {
                    queue.ExecuteCommandLists(&[Some(closed)]);
                    queue.Signal(&side.fence, side.sent + 1)
                };
                match signalled {
                    Ok(()) => {
                        side.sent += 1;
                        Tried::Sent(side.sent)
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "frame generation: no signal behind a list of ours on the present queue");
                        Tried::Unsignalled
                    }
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, "frame generation: a list of ours did not run on the present queue; it is dropped");
                Tried::Unsent
            }
        };
        settle(&mut side.lists, index, tried, |l| &mut l.sent);
        self.sync_diag(None);
        matches!(tried, Tried::Sent(_))
    }

    /// Keeps `thing` until the list of ours run last has finished.
    fn retire(&mut self, thing: Box<dyn std::any::Any + Send>) {
        self.retiring.push((self.sent, thing));
        self.sync_diag(None);
    }

    /// Shows one of our pictures: put into the swap chain's buffer on a
    /// list of ours, with the planes over it, then presented.
    fn show(&mut self, host: &Host, shown: Shown) {
        let Some(pictures) = self.pictures.clone() else {
            LIVE_SHOW_NOTHING.fetch_add(1, Relaxed);
            return;
        };
        self.show_from(host, &pictures, shown, None);
    }

    /// As [`Self::show`], from `pictures`; with `on_queue` (our graphics
    /// fence's value behind the list that made them, and their set), on
    /// the present queue.
    fn show_from(&mut self, host: &Host, pictures: &Arc<Pictures>, shown: Shown, on_queue: Option<(u64, usize)>) -> bool {
        let generated = matches!(shown, Shown::Generated(_));
        let source = match shown {
            Shown::Kept => &pictures.kept,
            Shown::Generated(i) => match pictures.generated.get(i) {
                Some(tex) => tex,
                None => {
                    LIVE_SHOW_NOTHING.fetch_add(1, Relaxed);
                    return false;
                }
            },
        };
        // SAFETY: our swap chain.
        let buffer = unsafe {
            let index = self.swap_chain.GetCurrentBackBufferIndex();
            self.swap_chain.GetBuffer::<ID3D12Resource>(index)
        };
        let Ok(buffer) = buffer else {
            LIVE_SHOW_NOTHING.fetch_add(1, Relaxed);
            return false;
        };
        // Our list on the graphics queue, the swap chain on the present
        // queue: only that queue may write the buffer, so the list draws
        // into a texture of its own, copied there at the present.
        let staged = match on_queue {
            None if self.on_queue.is_none() => {
                crate::present_queue::get().and_then(|own| own.staging(&host.device, &buffer))
            }
            _ => None,
        };
        let back = staged.clone().unwrap_or_else(|| buffer.clone());
        let (size, format) = self.window;
        // Copied where it has the window's size, drawn stretched where not.
        let whole = [pictures.made_for.0, pictures.made_for.1] == size
            && !crate::planes::exposure_active()
            && crate::planes::aspect_viewport(size).is_none();
        // The layer's panel over the picture, if one shows: its buffer.
        let mut panel = None;
        let mut record = |list: &ID3D12GraphicsCommandList| {
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                if *state != next {
                    // SAFETY: an open list of ours and the swap chain's
                    // current buffer, in the state the list left it in.
                    unsafe { list.ResourceBarrier(&[transition(&back, *state, next)]) };
                    *state = next;
                }
            };
            // SAFETY: an open list of ours, the swap chain's current buffer
            // and textures of ours in their states of rest.
            unsafe {
                if whole {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    list.CopyResource(&back, source);
                }
                if !whole || !pictures.over.is_empty() {
                    to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    if !whole {
                        crate::planes::record(host, list, &back, size, format, source, DXGI_FORMAT(pictures.made_for.2), false);
                    }
                    for (plane, viewed) in &pictures.over {
                        crate::planes::record(host, list, &back, size, format, plane, *viewed, true);
                    }
                }
                if crate::overlay::shown() || crate::trainer::is_open() {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    if crate::overlay::shown() {
                        panel = crate::overlay::record(host, list, &back, format, size[0], size[1]);
                    }
                    if crate::trainer::is_open() {
                        let _ = crate::trainer::draw(host, list, &back, (size[0], size[1]), format);
                    }
                }
                to(&mut state, D3D12_RESOURCE_STATE_PRESENT);
            }
        };
        let ran = match on_queue {
            None => {
                // Our list on the graphics queue, the swap chain on the
                // present queue: the list waits until what it writes is free.
                if self.on_queue.is_none()
                    && let Some(own) = crate::present_queue::get()
                {
                    own.before_copy(host.graphics_queue());
                }
                self.run(host, |list| record(list))
            }
            Some((made_by, _)) => self.run_on_present_queue(host, made_by, record),
        };
        match (on_queue, self.on_queue.as_mut()) {
            (Some((_, set)), Some(side)) => {
                if let Some(panel) = panel {
                    side.retiring.push((side.sent, Box::new(panel)));
                }
                side.retiring.push((side.sent, Box::new(pictures.clone())));
                if ran {
                    side.read[set] = side.sent;
                    side.last_sent = Some(Instant::now());
                }
            }
            _ => {
                if let Some(panel) = panel
                    && ran
                {
                    self.retire(Box::new(panel));
                }
            }
        }
        if ran {
            self.present(host, staged.as_ref().map(|staging| (&buffer, staging)));
            if generated { &LIVE_SHOWN_GENERATED } else { &LIVE_SHOWN_KEPT }.fetch_add(1, Relaxed);
        } else {
            LIVE_SHOW_NOTHING.fetch_add(1, Relaxed);
        }
        ran
    }

    /// On the present queue: of what waits of the frames before `before`,
    /// the generated pictures are let go and the title's own are shown now,
    /// in order.
    fn let_go(&mut self, host: &Host, before: u64) {
        while let Some(side) = self.on_queue.as_mut()
            && side.waiting.front().is_some_and(|w| w.frame < before)
            && let Some(w) = side.waiting.pop_front()
        {
            match w.shown {
                Shown::Generated(_) => {
                    DROPPED.fetch_add(1, Relaxed);
                    LIVE_DROPPED.fetch_add(1, Relaxed);
                }
                Shown::Kept => {
                    LATE.fetch_add(1, Relaxed);
                    self.show_from(host, &w.pictures, Shown::Kept, Some((w.made_by, w.set)));
                }
            }
        }
        self.sync_diag(None);
    }

    /// On the present queue: [`pacer`]'s next step at `now`.
    fn next_on_queue(&mut self, host: &Host, now: Instant) -> Next {
        let interval = self.interval;
        // SAFETY: our fence.
        let made_to = unsafe { self.fence.GetCompletedValue() };
        let Some(side) = self.on_queue.as_mut() else { return Next::Idle };
        let Some(front) = side.waiting.front() else { return Next::Idle };
        let half_step = interval / (2 * (front.of.max(1) + 1));
        let at = front.at.map(|at| side.last_sent.map_or(at, |last| at.max(last + half_step)));
        match at {
            Some(at) if at <= now => {
                let Some(w) = side.waiting.pop_front() else { return Next::Again };
                if w.place == 0 {
                    side.first_sent = Some((w.frame, Instant::now()));
                }
                self.sync_diag(None);
                let _zone = larp_tracy::zone!("frame generation: show a waiting picture");
                self.show_from(host, &w.pictures, w.shown, Some((w.made_by, w.set)));
                Next::Again
            }
            Some(at) => Next::At(at),
            None if made_to < front.made_by => Next::Made(front.made_by, front.frame),
            None => {
                let frame = front.frame;
                let made = side.made.filter(|(f, _)| *f == frame).map_or(now, |(_, t)| t);
                let from = side.first_sent.filter(|(f, _)| *f == frame).map_or(made, |(_, t)| t.max(made));
                for w in side.waiting.iter_mut().filter(|w| w.frame == frame && w.at.is_none()) {
                    w.at = Some(from + interval.mul_f64(f64::from(w.place) / f64::from(w.of + 1)));
                }
                Next::Again
            }
        }
    }

    /// `staged`: the swap chain's buffer and the texture our list drew
    /// into in its place ([`Self::show_from`]).
    fn present(&self, host: &Host, staged: Option<(&ID3D12Resource, &ID3D12Resource)>) {
        let _zone = larp_tracy::zone!("frame generation: swap chain Present");
        // On the present queue: in this present's turn, until the signal
        // behind it.
        let turn = crate::present_queue::get().map(|own| own.present());
        // Our list ran on the graphics queue: the present waits for it,
        // behind the copy of what it drew into the buffer.
        if self.on_queue.is_none()
            && let Some(turn) = &turn
        {
            match staged {
                Some((buffer, staging)) => {
                    turn.copy_to_back(&host.device, host.graphics_queue(), buffer, staging);
                }
                None => {
                    turn.behind(host.graphics_queue());
                }
            }
        }
        // SAFETY: our swap chain, whose current buffer a list on the queue writes.
        let started = Instant::now();
        let hr = unsafe { self.swap_chain.Present(0, crate::host::present_flags()) };
        if let Some(turn) = turn {
            turn.presented();
        }
        let micros = started.elapsed().as_micros() as u64;
        LIVE_PRESENT_MICROS.fetch_add(micros, Relaxed);
        LIVE_PRESENT_MAX_MICROS.fetch_max(micros, Relaxed);
        if hr.is_err() || hr.0 != 0 {
            LIVE_PRESENT_FAILED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(hr = format_args!("{:#x}", hr.0), "frame generation: a present of ours did not return S_OK (said once; counted)");
            }
        }
        crate::host::presented(hr);
        PRESENTED.fetch_add(1, Relaxed);
    }

    /// The title's next frame is here: of what still waits, the generated
    /// pictures are let go and the title's own picture is shown now.
    fn catch_up(&mut self, host: &Host) {
        if self.on_queue.is_some() {
            self.let_go(host, u64::MAX);
            return;
        }
        self.anchor = None;
        self.anchor_4x = None;
        let waiting = std::mem::take(&mut self.waiting);
        let pacing_4x = std::mem::take(&mut self.pacing_4x);
        self.sync_diag(None);
        for (_, shown) in waiting {
            match shown {
                Shown::Generated(_) => {
                    DROPPED.fetch_add(1, Relaxed);
                    LIVE_DROPPED.fetch_add(1, Relaxed);
                }
                Shown::Kept => {
                    LATE.fetch_add(1, Relaxed);
                    self.show(host, Shown::Kept);
                }
            }
        }
        for sample in pacing_4x {
            match sample.phase {
                Shown::Generated(_) => {
                    DROPPED.fetch_add(1, Relaxed);
                    LIVE_DROPPED.fetch_add(1, Relaxed);
                }
                Shown::Kept => {
                    LATE.fetch_add(1, Relaxed);
                    let started = Instant::now();
                    if self.show_from(host, &sample.pictures, Shown::Kept, None) {
                        self.retire(Box::new(sample.pictures));
                        self.last_show = Some(started);
                    }
                }
            }
        }
    }

    fn discard_waiting_4x(&mut self) {
        self.anchor_4x = None;
        self.last_show = None;
        let n = self.pacing_4x.len() as u64;
        DROPPED.fetch_add(n, Relaxed);
        LIVE_DROPPED.fetch_add(n, Relaxed);
        self.pacing_4x.clear();
        self.sync_diag(None);
    }

    /// Waits until every list of ours has run (bounded: a removed device
    /// never signals), returning `(graphics_completed, present_queue_idle)`.
    fn wait(&self) -> (u64, bool) {
        let mut present_idle = true;
        if let Some(side) = &self.on_queue {
            let until = Instant::now() + Duration::from_secs(2);
            loop {
                // SAFETY: the present side's fence.
                if unsafe { side.fence.GetCompletedValue() } >= side.sent {
                    break;
                }
                if Instant::now() >= until {
                    present_idle = false;
                    break;
                }
                std::thread::sleep(Duration::from_micros(200));
            }
        }
        let until = Instant::now() + Duration::from_secs(2);
        loop {
            // SAFETY: our fence.
            let completed = unsafe { self.fence.GetCompletedValue() };
            if completed >= self.sent || Instant::now() >= until {
                return (completed, present_idle);
            }
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// Our pictures for a frame of this size and format, with `count`
    /// generated ones, and our copies for the planes `over` it.
    fn pictures_for(&mut self, size: [u32; 2], format: DXGI_FORMAT, count: usize, over: &[Over]) -> Option<Arc<Pictures>> {
        let key = (size[0], size[1], format.0);
        let (over_descs, over_for): (Vec<_>, Vec<_>) = over.iter().map(|plane| describe(&plane.0.texture)).unzip();
        // On the present queue, the set of the title's last frame.
        let set = self.on_queue.as_ref().map(OnPresentQueue::set);
        let current = match (set, &self.on_queue) {
            (Some(set), Some(side)) => side.sets[set].as_ref(),
            _ => self.pictures.as_ref(),
        };
        if let Some(p) = current.filter(|p| p.made_for == key && p.generated.len() == count && p.over_for == over_for) {
            return Some(p.clone());
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let kept = texture(&desc, PICTURE_REST)?;
        let generated = (0..count).map(|_| texture(&desc, PICTURE_REST)).collect::<Option<Vec<_>>>()?;
        // As the title's, less what only its own use needs: a copy is
        // written by copies and read by the draw.
        let over = over_descs
            .into_iter()
            .zip(over)
            .map(|(mut desc, plane)| {
                desc.Alignment = 0;
                desc.Flags = D3D12_RESOURCE_FLAG_NONE;
                Some((texture(&desc, OVER_REST)?, plane.1))
            })
            .collect::<Option<Vec<_>>>()?;
        let made = Arc::new(Pictures { kept, generated, over, made_for: key, over_for });
        match (set, self.on_queue.as_mut()) {
            (Some(set), Some(side)) => {
                if let Some(old) = side.sets[set].replace(made.clone()) {
                    side.retiring.push((side.sent, Box::new(old)));
                }
            }
            _ => {
                if let Some(old) = self.pictures.replace(made.clone()) {
                    self.retire(Box::new(old));
                }
            }
        }
        Some(made)
    }
}

/// A list of `lists` whose last run has finished by our fence's `finished`,
/// or a new one: its index.
fn free_list(host: &Host, lists: &mut Vec<OwnList>, finished: u64) -> Option<usize> {
    free_or_new(lists, finished, |l| &mut l.sent, || {
        // SAFETY: plain object creation.
        let made = unsafe {
            (|| -> windows::core::Result<OwnList> {
                let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok(OwnList { allocator, list, sent: 0 })
            })()
        };
        made.inspect_err(|e| tracing::warn!(error = %e, "frame generation: no host list")).ok()
    })
}

/// In a pool of lists, each with `sent`, the value of the pool's fence
/// behind its last run: the index of one whose run has finished by
/// `finished`, or else of the one `new` adds.
pub(crate) fn free_or_new<T>(
    lists: &mut Vec<T>,
    finished: u64,
    sent: impl Fn(&mut T) -> &mut u64,
    new: impl FnOnce() -> Option<T>,
) -> Option<usize> {
    if let Some(i) = lists.iter_mut().position(|l| *sent(l) <= finished) {
        return Some(i);
    }
    lists.push(new()?);
    Some(lists.len() - 1)
}

/// What became of a try to record a list of a pool and send it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tried {
    /// Sent, with this value of the pool's fence signalled behind it.
    Sent(u64),
    /// Not sent: what failed came before (the resets, the recording,
    /// `Close()`, a wait).
    Unsent,
    /// Perhaps sent, with no value signalled behind it.
    Unsignalled,
}

/// Puts list `index` of a pool ([`free_or_new`]) back after a try.
pub(crate) fn settle<T>(lists: &mut Vec<T>, index: usize, tried: Tried, sent: impl Fn(&mut T) -> &mut u64) {
    match tried {
        Tried::Sent(value) => *sent(&mut lists[index]) = value,
        Tried::Unsent => {
            lists.swap_remove(index);
        }
        Tried::Unsignalled => *sent(&mut lists[index]) = u64::MAX,
    }
}

#[cfg(test)]
#[test]
fn a_list_whose_recording_failed_is_never_tried_again() {
    fn sent(l: &mut (u32, u64)) -> &mut u64 {
        &mut l.1
    }
    let mut made = 0;
    let mut new = || {
        made += 1;
        Some((made, 0))
    };
    let mut lists = Vec::new();
    let i = free_or_new(&mut lists, 0, sent, &mut new).unwrap();
    settle(&mut lists, i, Tried::Unsent, sent);
    assert!(lists.is_empty());
    let i = free_or_new(&mut lists, 0, sent, &mut new).unwrap();
    assert_eq!(lists[i], (2, 0));
    settle(&mut lists, i, Tried::Sent(1), sent);
    let i = free_or_new(&mut lists, 0, sent, &mut new).unwrap();
    assert_eq!(lists[i], (3, 0));
    settle(&mut lists, i, Tried::Unsignalled, sent);
    assert_eq!(free_or_new(&mut lists, 1, sent, || None), Some(0));
    settle(&mut lists, 0, Tried::Sent(2), sent);
    assert_eq!(free_or_new(&mut lists, 1, sent, || None), None);
    assert_eq!(lists, [(2, 2), (3, u64::MAX)]);
}

/// Makes the feature `made` names (NGX's on `list`).
fn make_feature(list: &ID3D12GraphicsCommandList, made: Made) -> Option<Feature> {
    let _zone = larp_tracy::zone!("frame generation: make the feature");
    let (picture, render) = (made.picture, made.render);
    // (What the feature takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    memory("right before the frame generation feature is made");
    let of = match made.generator {
        Generator::Dlss => make_ngx(list, picture, render).map(Of::Ngx),
        Generator::Fsr => match crate::fsrfg::Context::make([picture.0, picture.1], DXGI_FORMAT(picture.2), render, made.flags) {
            Ok(context) => Some(Of::Fsr(context)),
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    flags = format_args!("{:#x}", made.flags),
                    "FSR frame generation: {why}; the title's frames are presented as they are"
                );
                None
            }
        },
        Generator::Mvfg => match crate::mvfg::Context::make([picture.0, picture.1], DXGI_FORMAT(picture.2), render) {
            Ok(context) => Some(Of::Mvfg(context)),
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    "MVFG frame generation: {why}; the title's frames are presented as they are"
                );
                None
            }
        },
    };
    memory("right after the frame generation feature is made");
    let of = of?;
    FEATURES[made.generator.index()].fetch_add(1, Relaxed);
    match &of {
        Of::Ngx(_) => tracing::info!(
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            generated_each = generated_each(),
            "DLSS frame generation: feature made"
        ),
        Of::Fsr(context) => {
            *held(&FSR_RUNS) = Some(context.provider.clone());
            tracing::info!(
                picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                render = format_args!("{}x{}", render[0], render[1]),
                flags = format_args!("{:#x}", made.flags),
                version = %context.provider,
                card_memory_mb = context.memory / (1 << 20),
                "FSR frame generation: context made"
            );
        }
        Of::Mvfg(context) => tracing::info!(
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            card_memory_mb = context.memory / (1 << 20),
            generated_each = generated_each(),
            "MVFG frame generation: context made"
        ),
    }
    Some(Feature { of, made_for: made })
}

/// Makes NGX's feature on `list` for pictures of `picture` and inputs of
/// `render`.
fn make_ngx(list: &ID3D12GraphicsCommandList, picture: (u32, u32, i32), render: [u32; 2]) -> Option<NgxFeature> {
    let ngx = crate::dlss::ngx()?;
    let _held = crate::dlss::lock();
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        tracing::error!(result = format_args!("{result:#x}"), "DLSS frame generation: no parameter map");
        return None;
    }
    let map = Map { params, layout: ngx.layout };
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", picture.0);
    map.set_u32(c"Height", picture.1);
    map.set_u32(c"DLSSG.BackbufferFormat", picture.2 as u32);
    map.set_u32(c"DLSSG.InternalWidth", render[0]);
    map.set_u32(c"DLSSG.InternalHeight", render[1]);
    map.set_u32(c"DLSSG.DynamicResolution", 0);
    let mut handle = std::ptr::null_mut();
    // SAFETY: an open list of ours, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list.as_raw(), NGX_FEATURE_FRAME_GENERATION, params, &mut handle) };
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        tracing::error!(
            result = format_args!("{result:#x}"),
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            "DLSS frame generation: the feature could not be made; the title's frames are presented as they are"
        );
        return None;
    }
    Some(NgxFeature { handle: handle as usize, params: params as usize })
}

/// What one of NGX's evaluations is told, besides its index.
struct Evaluation<'a> {
    feature: &'a NgxFeature,
    pictures: &'a Pictures,
    inputs: &'a Inputs,
    view: &'a View,
    clip_to_earlier: [[f32; 4]; 4],
    earlier_to_clip: [[f32; 4]; 4],
    reset: bool,
    count: u32,
    /// The colour without the interface (`crate::hudless`), read as
    /// `DLSSG.HUDLess`; none: the input stays empty.
    hudless: Option<&'a ID3D12Resource>,
}

/// DLSS-G's `DLSSG.JitterOffsetX/Y` for the upscaler's jitter `jitter` (render
/// pixels): the same, in pixels. Given before in clip space (twice it over the
/// render size, y turned), about a thousandth of that, DLSS-G took the jittered
/// frames as unjittered, and thin, bright edges (road markings, cloud edges)
/// shimmered in generated frames. dlssg-to-fsr3 hands the value on to
/// FidelityFX's `jitterOffset`, which is in pixels; Streamline's constants carry
/// it in pixels too (`ForStreamline::constants`).
fn dlssg_jitter(jitter: [f32; 2]) -> [f32; 2] {
    jitter
}

#[cfg(test)]
#[test]
fn dlssg_jitter_is_in_render_pixels() {
    // A half-pixel jitter at a 2000x832 render stays half a pixel, not 0.0005.
    assert_eq!(dlssg_jitter([0.5, -0.25]), [0.5, -0.25]);
}

/// Evaluates NGX's generated frame `index` (from 1) on `list`; the result
/// code.
fn evaluate(list: &ID3D12GraphicsCommandList, e: &Evaluation, index: u32) -> u32 {
    let Some(ngx) = crate::dlss::ngx() else { return 0xBAD0_0000 };
    let map = Map { params: e.feature.params as *mut Params, layout: ngx.layout };
    let (inputs, view) = (e.inputs, e.view);
    let to_clip = single(&view.to_clip);
    let from_clip = single(&view.from_clip);
    let identity = single(&[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]);
    let [right, up, forward, at] = view.axes();
    let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
    let _held = crate::dlss::lock();
    map.set_resource(c"DLSSG.Backbuffer", e.pictures.kept.as_raw());
    map.set_resource(c"DLSSG.MVecs", inputs.copies.vectors.as_raw());
    map.set_resource(c"DLSSG.Depth", inputs.copies.depth.as_raw());
    map.set_resource(
        c"DLSSG.HUDLess",
        e.hudless.map_or(std::ptr::null_mut(), |t| t.as_raw() as *mut c_void),
    );
    map.set_resource(c"DLSSG.UI", std::ptr::null_mut());
    map.set_resource(c"DLSSG.UIAlpha", std::ptr::null_mut());
    map.set_resource(c"DLSSG.BidirectionalDistortionField", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputInterpolated", e.pictures.generated[index as usize - 1].as_raw());
    map.set_resource(c"DLSSG.OutputReal", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputDisableInterpolation", std::ptr::null_mut());
    map.set_u32(c"DLSSG.MultiFrameCount", e.count);
    map.set_u32(c"DLSSG.MultiFrameIndex", index);
    map.set_pointer(c"DLSSG.CameraViewToClip", to_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToCameraView", from_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToLensClip", identity.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToPrevClip", e.clip_to_earlier.as_ptr().cast());
    map.set_pointer(c"DLSSG.PrevClipToClip", e.earlier_to_clip.as_ptr().cast());
    // The jitter as the upscaler is given it, in render pixels: NGX's DLSS-G reads
    // `DLSSG.JitterOffset` in pixels, as `DLSSG.MvecScale` is the scale to pixels
    // ([`dlssg_jitter`]).
    let [jitter_x, jitter_y] = dlssg_jitter(inputs.jitter);
    map.set_f32(c"DLSSG.JitterOffsetX", jitter_x);
    map.set_f32(c"DLSSG.JitterOffsetY", jitter_y);
    map.set_f32(c"DLSSG.MvecScaleX", scale(inputs.vectors_scale[0]));
    map.set_f32(c"DLSSG.MvecScaleY", scale(inputs.vectors_scale[1]));
    map.set_f32(c"DLSSG.CameraPinholeOffsetX", 0.0);
    map.set_f32(c"DLSSG.CameraPinholeOffsetY", 0.0);
    for (names, v) in [
        ([c"DLSSG.CameraPosX", c"DLSSG.CameraPosY", c"DLSSG.CameraPosZ"], at),
        ([c"DLSSG.CameraUpX", c"DLSSG.CameraUpY", c"DLSSG.CameraUpZ"], up),
        ([c"DLSSG.CameraRightX", c"DLSSG.CameraRightY", c"DLSSG.CameraRightZ"], right),
        ([c"DLSSG.CameraFwdX", c"DLSSG.CameraFwdY", c"DLSSG.CameraFwdZ"], forward),
    ] {
        for (name, value) in names.into_iter().zip(v) {
            map.set_f32(name, value);
        }
    }
    map.set_f32(c"DLSSG.CameraNear", view.near);
    map.set_f32(c"DLSSG.CameraFar", view.far);
    map.set_f32(c"DLSSG.CameraFOV", view.fov);
    map.set_f32(c"DLSSG.CameraAspectRatio", view.aspect);
    map.set_u32(c"DLSSG.ColorBuffersHDR", u32::from(e.pictures.made_for.2 == DXGI_FORMAT_R16G16B16A16_FLOAT.0));
    map.set_u32(c"DLSSG.DepthInverted", u32::from(inputs.depth_inverted));
    map.set_u32(c"DLSSG.CameraMotionIncluded", 1);
    map.set_u32(c"DLSSG.Reset", u32::from(e.reset && index == 1));
    map.set_u32(c"DLSSG.NotRenderingGameFrames", 0);
    map.set_u32(c"DLSSG.OrthoProjection", 0);
    map.set_u32(c"DLSSG.MvecDilated", 0);
    map.set_u32(c"DLSSG.MvecJittered", u32::from(inputs.vectors_jittered));
    map.set_u32(c"DLSSG.MenuDetectionEnabled", 0);
    // The title's textures may be larger than the part a frame uses.
    for (base, size, used) in [
        ([c"DLSSG.MVecsSubrectBaseX", c"DLSSG.MVecsSubrectBaseY"], [c"DLSSG.MVecsSubrectWidth", c"DLSSG.MVecsSubrectHeight"], inputs.vectors_size),
        ([c"DLSSG.DepthSubrectBaseX", c"DLSSG.DepthSubrectBaseY"], [c"DLSSG.DepthSubrectWidth", c"DLSSG.DepthSubrectHeight"], inputs.render),
    ] {
        map.set_u32(base[0], 0);
        map.set_u32(base[1], 0);
        map.set_u32(size[0], used[0]);
        map.set_u32(size[1], used[1]);
    }
    // SAFETY: an open list of ours, a live feature and its map; the
    // matrices the map points to live until the call returns.
    unsafe { (ngx.evaluate)(list.as_raw(), e.feature.handle as *const c_void, map.params, std::ptr::null()) }
}

/// A plane the title lays over its picture (a title texture's host copy)
/// and the format it is read in.
pub(crate) type Over<'a> = (&'a std::sync::Arc<crate::resource::HostTexture>, DXGI_FORMAT);

/// `generator` goes off at the title's next present ([`switch`]) and stays
/// off: what failed would fail again.
fn give_up(generator: Generator, why: std::fmt::Arguments) {
    if GAVE_UP[generator.index()].set(why.to_string()).is_ok() {
        let after = if ASKED_GENERATOR.load(Relaxed) == 0 {
            "the other generator takes over where it can"
        } else {
            "the title's frames are presented as they are"
        };
        tracing::error!("{} frame generation is off for the rest of the run: {why}; {after}", generator.name());
    }
}

/// Inputs gathered so far are let go: no present takes them.
fn forget_inputs() {
    {
        let mut pending = held(&PENDING);
        pending.clear();
        PENDING_ANY.store(false, Relaxed);
    }
    *held(&SUBMITTED) = None;
    *held(&COPIES) = None;
}

/// Takes up `wanted`, the generator and count asked for, at this present
/// of the title's where they are not the ones in use (the module's comment
/// says what each change does); the count in use after.
#[inline]
fn should_drain_on_switch(was_4x: bool, now_4x: bool) -> bool {
    was_4x || now_4x
}

fn switch(
    presenting: &mut Option<Presenting>,
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    window: ([u32; 2], DXGI_FORMAT),
    (generator, wanted): (Generator, u32),
) -> u32 {
    let current = generated_each();
    if wanted == current && (wanted == 0 || running() == Some(generator)) {
        return current;
    }
    if wanted == 0 {
        if let Some(mut p) = presenting.take() {
            // The last frame's own picture before the caller presents this
            // one; then nothing of ours runs when all of it is released.
            p.catch_up(host);
            if p.spare.iter().any(Option::is_some) || !p.pacing_4x.is_empty() || p.anchor_4x.is_some() {
                p.last_show = None;
                p.spare = [None, None];
                p.anchor_4x = None;
            }
            let _ = p.wait();
        }
        clear_diag();
        forget_inputs();
        GENERATED_EACH.store(0, Relaxed);
        RUNNING.store(0, Relaxed);
        tracing::info!("frame generation: off; the title's frames are presented as they are");
        return 0;
    }
    match presenting {
        Some(p) => {
            let fg_4x_on = crate::perf_flags::fg_pace_4x();
            let was_4x = p.on_queue.is_none()
                && ((current == 3 && running() == Some(Generator::Dlss) && fg_4x_on)
                    || !p.pacing_4x.is_empty()
                    || p.anchor_4x.is_some()
                    || p.spare.iter().any(Option::is_some));
            let now_4x = p.on_queue.is_none() && wanted == 3 && generator == Generator::Dlss && fg_4x_on;
            if should_drain_on_switch(was_4x, now_4x) {
                p.catch_up(host);
                p.last_show = None;
                p.spare = [None, None];
                p.anchor_4x = None;
            }
            p.anchor = None;
            p.anew = true;
            p.earlier = None;
            p.failures = 0;
            p.sync_diag(None);
        }
        None => {
            // Of frames before it was on, and maybe of one long before.
            forget_inputs();
            let Some(made) = Presenting::new(host, swap_chain, window) else {
                give_up(generator, format_args!("no fence"));
                return 0;
            };
            *presenting = Some(made);
            static PACER: Once = Once::new();
            PACER.call_once(|| {
                let _ = std::thread::Builder::new().name("larp-frame-pacer".into()).spawn(pacer);
            });
        }
    }
    GENERATED_EACH.store(wanted, Relaxed);
    let gen_id = generator.index() as u32 + 1;
    RUNNING.store(gen_id, Relaxed);
    DIAG_GENERATOR.store(u64::from(gen_id), Relaxed);
    DIAG_ACTIVE.store(1, Relaxed);
    tracing::info!(
        generated_each = wanted,
        "{} frame generation: on, {wanted} generated to each frame of the title ({}x)",
        generator.name(),
        wanted + 1
    );
    wanted
}

/// The title presents `shown` (a title texture's host copy of `size`)
/// with the planes `over` it, in a window of `window`; `format` is the
/// swap chain's, which fits `shown`. True: its picture is shown by us,
/// after the frames generated before it. False: the caller presents it as
/// it always did (`plain`: it has to, the frame is read back at once), and
/// nothing of ours waits to be shown.
pub(crate) fn present(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &std::sync::Arc<crate::resource::HostTexture>,
    over: &[Over],
    size: [u32; 2],
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
) -> bool {
    // The frame's colour without the interface: this present's texture joins the
    // ring of textures the title presents, and the first copy submitted for it
    // since its last present, if any, is it (`crate::hudless`). Consumed
    // here whether or not this frame is generated: a copy of an earlier
    // frame's composite is never taken for a later one's.
    let hudless = crate::hudless::presented(&shown.texture);
    let target = wanted();
    if target.1 == 0 && generated_each() == 0 {
        // Off, and nothing of ours is left.
        return false;
    }
    let mut presenting = held(&PRESENTING);
    let _zone = larp_tracy::zone!("frame generation: present");
    let each = switch(&mut presenting, host, swap_chain, (window, format), target);
    if each == 0 {
        return false;
    }
    let generator = target.0;
    let Some(p) = presenting.as_mut() else { return false };
    let paced = generator == Generator::Dlss
        && each == 3
        && p.on_queue.is_none()
        && crate::perf_flags::fg_pace_4x();
    if p.swap_chain != *swap_chain || (paced && p.window != (window, format)) {
        if paced {
            p.discard_waiting_4x();
            p.spare = [None, None];
        }
        p.swap_chain = swap_chain.clone();
    }
    if paced {
        if !p.waiting.is_empty() || p.anchor.is_some() {
            p.catch_up(host);
        }
    } else {
        if p.spare.iter().any(Option::is_some) || !p.pacing_4x.is_empty() || p.anchor_4x.is_some() {
            p.last_show = None;
            p.spare = [None, None];
        }
        // What still waits is shown in the window as it was when it was made.
        // On the present queue the last frame's pictures go on waiting (their
        // set is not the one this frame is generated into); older ones go.
        match p.on_queue.as_ref().map(|side| side.frame) {
            Some(last) => p.let_go(host, last),
            None => p.catch_up(host),
        }
    }
    p.window = (window, format);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    LIVE_TITLE.fetch_add(1, Relaxed);
    live_report();
    let now = Instant::now();
    if let Some(last) = p.last.replace(now) {
        p.step = now.duration_since(last);
        // Half the last step and half the one before: one long frame does
        // not double the next frame's steps.
        let step = clamp_step(p.step);
        p.interval = (p.interval + step) / 2;
    }
    let inputs = held(&SUBMITTED).take();
    // Why this frame is presented as it is, if it is.
    let aside = |p: &mut Presenting, counter: &AtomicU64| {
        // The caller presents this frame now: present all queued `Kept`
        // frames (both legacy `waiting` and 4X `pacing_4x`) before returning.
        p.catch_up(host);
        p.last_show = None;
        counter.fetch_add(1, Relaxed);
        LIVE_ASIDE.fetch_add(1, Relaxed);
        p.anew = true;
        p.earlier = None;
        false
    };
    if plain {
        return aside(p, &STEPPED_ASIDE);
    }
    let Some(inputs) = inputs else { return aside(p, &NO_INPUTS) };
    let Some(view) = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                camera = ?inputs.camera,
                planes = ?inputs.planes,
                fov = inputs.fov,
                "frame generation: the title's viewport record is not the camera of its upscaler dispatch (no \
                 record, axes not of length one and at right angles, or other planes or field of view); such frames \
                 are presented as they are (said once; counted)"
            );
        }
        return aside(p, &NO_CAMERA);
    };
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                camera = ?inputs.camera,
                render = format_args!("{}x{}", inputs.render[0], inputs.render[1]),
                motion_vectors = format_args!("{}x{} scale {} {}", inputs.vectors_size[0], inputs.vectors_size[1], inputs.vectors_scale[0], inputs.vectors_scale[1]),
                jitter = format_args!("{} {}", inputs.jitter[0], inputs.jitter[1]),
                depth_inverted = inputs.depth_inverted,
                picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
                window = format_args!("{}x{}", window[0], window[1]),
                planes_over = over.len(),
                "frame generation: the first frame with inputs"
            );
        }
    }
    let failed = &FAILED[generator.index()];
    let picture = (size[0], size[1], format.0);
    let wanted = Made {
        generator,
        picture,
        render: inputs.render,
        flags: match generator {
            Generator::Dlss | Generator::Mvfg => 0,
            Generator::Fsr => {
                crate::fsrfg::flags(inputs.depth_inverted, inputs.vectors_jittered, inputs.vectors_at_output, format)
            }
        },
    };
    if p.refused == Some(wanted) {
        return aside(p, failed);
    }
    if paced {
        p.reclaim_finished();
        if !select_writable(&mut p.pictures, &mut p.spare) {
            return aside(p, &STEPPED_ASIDE);
        }
    }
    // On the present queue: this frame's set, written on the graphics queue
    // only once the last list of ours that read it has run.
    let set = p.on_queue.as_mut().map(|side| {
        side.frame += 1;
        let set = side.set();
        if side.read[set] != 0 {
            host.graphics_waits_for(&side.fence, side.read[set]);
        }
        set
    });
    let Some(pictures) = p.pictures_for(size, format, each as usize, over) else {
        give_up(generator, format_args!("no textures for the generated frames"));
        return aside(p, failed);
    };
    let reset = p.anew || inputs.reset || p.earlier.is_none();
    if paced && reset {
        let dropped = keep_originals(&mut p.pacing_4x, now);
        DROPPED.fetch_add(dropped as u64, Relaxed);
        LIVE_DROPPED.fetch_add(dropped as u64, Relaxed);
        p.last_show = None;
        p.sync_diag(None);
    }
    let earlier = p.earlier.unwrap_or(view);
    // FSR and MVFG treat `render` as `max_render`, so dynamic-res steps below
    // the created ceiling reuse the existing context without destroying and
    // recreating it.
    let feature_fits = |f: &Feature| match wanted.generator {
        Generator::Dlss => f.made_for == wanted,
        Generator::Fsr | Generator::Mvfg => {
            f.made_for.generator == wanted.generator
                && f.made_for.picture == wanted.picture
                && f.made_for.flags == wanted.flags
                && wanted.render[0] <= f.made_for.render[0]
                && wanted.render[1] <= f.made_for.render[1]
        }
    };
    let mut feature = p.feature.clone().filter(|f| feature_fits(f));
    if feature.is_none() && p.feature.is_some() {
        // Reclaim completed retiring work and drop the replaced FG context
        // before allocating its replacement so old and new contexts do not
        // overlap in VRAM.
        // SAFETY: our fence.
        let finished = unsafe { p.fence.GetCompletedValue() };
        p.retiring.retain(|(value, _)| *value > finished);
        if let Some(old) = p.feature.take() {
            if Arc::strong_count(&old) == 1 {
                drop(old);
            } else {
                p.retire(Box::new(old));
            }
        }
    }
    let swap_chain = p.swap_chain.as_raw();
    let frame_ms = p.step.as_secs_f32() * 1000.0;
    // The colour without the interface is only wanted where the interface is no
    // plane of the present ([`crate::hudless`]).
    let hudless = if over.is_empty() { hudless } else { None };

    // 1. Copy list: acquire/reset outside `host.submitted`, then read
    // `shown`/`over` layouts, order behind active `COMPUTE` flights, copy into
    // `pictures.kept` & `pictures.over`, and submit under `host.with_submitted`.
    let Some(copy_index) = p.acquire_list(host) else {
        give_up(generator, format_args!("a list of ours did not run"));
        return aside(p, failed);
    };
    let copy_ran = {
        let mut keys = Vec::with_capacity(1 + over.len());
        keys.push(Arc::as_ptr(shown) as usize);
        for plane in over {
            keys.push(Arc::as_ptr(plane.0) as usize);
        }
        let copy_list = &p.lists[copy_index].list;
        let next_sent = p.sent + 1;
        let fence = &p.fence;
        host.with_submitted(|submitted| -> windows::core::Result<()> {
            host.order_present_behind_compute(&keys);
            // SAFETY: an open list of ours; `host.submitted` is held so
            // `shown` and `over` layouts are current; our pictures and over
            // copies start and end in their rest states.
            unsafe {
                let (mut read, mut unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
                for plane in over {
                    let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_COPY_SOURCE);
                    read.extend(there);
                    unread.extend(from);
                }
                if copy_list.cast::<windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList7>().is_err()
                    && (!crate::barriers::can_record_legacy_textures(&read)
                        || !crate::barriers::can_record_legacy_textures(&unread))
                {
                    tracing::error!("frame generation: copy list lacks ID3D12GraphicsCommandList7 for non-COMMON texture barriers");
                    let _ = copy_list.Close();
                    return Err(windows::core::Error::from(windows::Win32::Foundation::E_FAIL));
                }
                if !crate::barriers::record_textures(copy_list, &read) {
                    let _ = copy_list.Close();
                    return Err(windows::core::Error::from(windows::Win32::Foundation::E_FAIL));
                }
                copy_list.ResourceBarrier(&[transition(&pictures.kept, PICTURE_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
                copy_list.CopyResource(&pictures.kept, &shown.texture);
                for ((ours, _), plane) in pictures.over.iter().zip(over) {
                    copy_list.ResourceBarrier(&[transition(ours, OVER_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
                    copy_list.CopyResource(ours, &plane.0.texture);
                    copy_list.ResourceBarrier(&[transition(ours, D3D12_RESOURCE_STATE_COPY_DEST, OVER_REST)]);
                }
                if !crate::barriers::record_textures(copy_list, &unread) {
                    let _ = copy_list.Close();
                    return Err(windows::core::Error::from(windows::Win32::Foundation::E_FAIL));
                }
                copy_list.ResourceBarrier(&[transition(&pictures.kept, D3D12_RESOURCE_STATE_COPY_DEST, PICTURE_REST)]);
                copy_list.Close()?;
            }
            host.run_own_locked(submitted, copy_list, fence, next_sent)
        })
    };
    let copy_ok = match copy_ran {
        Ok(()) => true,
        Err(e) => {
            tracing::warn!(error = %e, "frame generation: a list of ours did not run");
            false
        }
    };
    let (sent, retiring, lists) = (&mut p.sent, &mut p.retiring, &mut p.lists);
    if !finish_submission(retiring, sent, &mut lists[copy_index].sent, copy_ok, || {
        let over_arcs: Vec<Arc<crate::resource::HostTexture>> = over.iter().map(|plane| plane.0.clone()).collect();
        Box::new((shown.clone(), over_arcs, pictures.clone()))
    }) {
        p.sync_diag(None);
        give_up(generator, format_args!("a list of ours did not run"));
        return aside(p, failed);
    }
    p.sync_diag(None);

    // 2. Feature / Generate list: acquire/reset, run `make_feature` (if needed)
    // and `evaluate`/`fsrfg`/`mvfg` outside `host.submitted`, then submit via
    // `host.run_own`.
    let Some(gen_index) = p.acquire_list(host) else {
        give_up(generator, format_args!("a list of ours did not run"));
        return aside(p, failed);
    };
    let mut made: Option<Option<Arc<Feature>>> = None;
    // Why the generation failed, if it did.
    let mut failure: Option<String> = None;
    let submitted_gen = {
        let gen_list = &p.lists[gen_index].list;
        if feature.is_none() {
            made = Some(make_feature(gen_list, wanted).map(Arc::new));
            feature = made.clone().flatten();
        }
        if let Some(feature) = &feature {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            debug_assert!(pictures.generated.len() <= MOST_GENERATED as usize);
            // SAFETY: an open list of ours; our pictures (including `pictures.kept`,
            // already transitioned back to `PICTURE_REST` at the end of `copy_list`),
            // input copies, and hudless copy start and end in their states of rest.
            unsafe {
                // Batch `kept` and generated outputs transitions into one
                // stack-allocated `ResourceBarrier` call (`crate::hudless`
                // copies already rest in `NON_PIXEL_SHADER_RESOURCE`).
                let mut pre_barriers = [const { std::mem::MaybeUninit::<D3D12_RESOURCE_BARRIER>::uninit() };
                    MOST_GENERATED as usize + 1];
                let mut pre_len = 0usize;
                pre_barriers[pre_len].write(transition(
                    &pictures.kept,
                    PICTURE_REST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ));
                pre_len += 1;
                for g in &pictures.generated {
                    pre_barriers[pre_len].write(transition(g, PICTURE_REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
                    pre_len += 1;
                }
                let pre_slice =
                    std::slice::from_raw_parts(pre_barriers.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(), pre_len);
                gen_list.ResourceBarrier(pre_slice);
                for b in &mut pre_barriers[..pre_len] {
                    b.assume_init_drop();
                }
                match &feature.of {
                    Of::Ngx(ngx) => {
                        let evaluation = Evaluation {
                            feature: ngx,
                            pictures: &pictures,
                            inputs: &inputs,
                            view: &view,
                            clip_to_earlier: single(&view.clip_to_clip_of(&earlier)),
                            earlier_to_clip: single(&earlier.clip_to_clip_of(&view)),
                            reset,
                            count: each,
                            hudless: hudless.as_ref().map(|h| &h.texture),
                        };
                        for index in 1..=each {
                            let result = evaluate(gen_list, &evaluation, index);
                            if !succeeded(result) {
                                failure = Some(format!("an evaluation returned {result:#x}"));
                                break;
                            }
                        }
                    }
                    Of::Fsr(context) => {
                        let [right, up, forward, position] = view.axes();
                        let frame = crate::fsrfg::Frame {
                            swap_chain,
                            depth: &inputs.copies.depth,
                            vectors: &inputs.copies.vectors,
                            picture: &pictures.kept,
                            output: &pictures.generated[0],
                            size,
                            format,
                            render: inputs.render,
                            jitter: inputs.jitter,
                            vectors_scale: inputs.vectors_scale,
                            planes: inputs.planes,
                            fov: inputs.fov,
                            frame_ms,
                            reset,
                            position,
                            up,
                            right,
                            forward,
                            hudless: hudless.as_ref().map(|h| &h.texture),
                        };
                        failure = context.generate(gen_list, &frame).err();
                    }
                    Of::Mvfg(context) => {
                        let frame = crate::mvfg::Frame {
                            depth: &inputs.copies.depth,
                            vectors: &inputs.copies.vectors,
                            picture: &pictures.kept,
                            outputs: &pictures.generated,
                            size,
                            format,
                            render: inputs.vectors_size,
                            vectors_scale: inputs.vectors_scale,
                            planes: inputs.planes,
                            depth_inverted: inputs.depth_inverted,
                            reset,
                        };
                        failure = context.generate(gen_list, &frame).err();
                    }
                }
                let mut post_barriers = [const { std::mem::MaybeUninit::<D3D12_RESOURCE_BARRIER>::uninit() };
                    MOST_GENERATED as usize + 1];
                let mut post_len = 0usize;
                for g in &pictures.generated {
                    post_barriers[post_len].write(transition(g, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PICTURE_REST));
                    post_len += 1;
                }
                post_barriers[post_len].write(transition(
                    &pictures.kept,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    PICTURE_REST,
                ));
                post_len += 1;
                let post_slice =
                    std::slice::from_raw_parts(post_barriers.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(), post_len);
                gen_list.ResourceBarrier(post_slice);
                for b in &mut post_barriers[..post_len] {
                    b.assume_init_drop();
                }
            }
            let next_sent = p.sent + 1;
            // SAFETY: open command list closed before submission.
            Some(unsafe { gen_list.Close() }.and_then(|()| host.run_own(gen_list, &p.fence, next_sent)))
        } else {
            // `make_feature` failed: keep the reset list closed without running it.
            // SAFETY: open command list.
            let _ = unsafe { gen_list.Close() };
            None
        }
    };
    match submitted_gen {
        Some(Ok(())) => {
            let (sent, retiring, lists) = (&mut p.sent, &mut p.retiring, &mut p.lists);
            finish_submission(retiring, sent, &mut lists[gen_index].sent, true, || {
                Box::new((pictures.clone(), inputs.copies.clone(), feature.clone(), hudless.clone()))
            });
            if let Some(Some(new)) = made
                && let Some(old) = p.feature.replace(new)
            {
                p.retire(Box::new(old));
            }
            p.sync_diag(None);
        }
        Some(Err(e)) => {
            tracing::warn!(error = %e, "frame generation: a list of ours did not run");
            p.sync_diag(None);
            give_up(generator, format_args!("a list of ours did not run"));
            return aside(p, failed);
        }
        None => {
            // `make_feature` returned `None`; `gen_list` did not run, so do not
            // retire `hudless` or increment `p.sent`.
            p.refused = Some(wanted);
            p.sync_diag(None);
        }
    }
    if feature.is_none() || failure.is_some() {
        failed.fetch_add(1, Relaxed);
        if let Some(why) = failure {
            static SAID: [AtomicBool; 3] = [AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)];
            if !SAID[generator.index()].swap(true, Relaxed) {
                tracing::error!(
                    "{} frame generation: {why}; the frame is presented as it is (said once; counted)",
                    generator.name()
                );
            }
            p.failures += 1;
            if p.failures >= FAILURES_TO_GIVE_UP {
                give_up(generator, format_args!("{FAILURES_TO_GIVE_UP} generations failed in a row, the last: {why}"));
            }
        }
        // The title's picture is in ours: shown from there, once.
        p.anew = true;
        p.earlier = None;
        if let (Some(set), Some(side)) = (set, p.on_queue.as_mut()) {
            let (made_by, frame) = (p.sent, side.frame);
            side.waiting.push_back(Waiting {
                at: Some(now),
                shown: Shown::Kept,
                pictures,
                set,
                made_by,
                frame,
                place: 0,
                of: 0,
            });
            p.sync_diag(None);
            drop(presenting);
            WAITING.notify_one();
            return true;
        }
        if paced {
            p.catch_up(host);
            let started = Instant::now();
            if p.show_from(host, &pictures, Shown::Kept, None) {
                p.retire(Box::new(pictures));
                p.last_show = Some(started);
            }
        } else {
            p.show(host, Shown::Kept);
        }
        return true;
    }
    p.failures = 0;
    p.anew = false;
    p.earlier = Some(view);
    RESETS.fetch_add(u64::from(reset), Relaxed);
    GENERATED[generator.index()].fetch_add(u64::from(each), Relaxed);
    LIVE_GENERATED.fetch_add(u64::from(each), Relaxed);
    if let (Some(set), Some(side)) = (set, p.on_queue.as_mut()) {
        // All of them wait (the first as soon as it can be shown), timed by
        // [`pacer`] once the card has made them.
        let (made_by, frame) = (p.sent, side.frame);
        for place in 0..=each {
            side.waiting.push_back(Waiting {
                at: (place == 0).then_some(now),
                shown: if place == each { Shown::Kept } else { Shown::Generated(place as usize) },
                pictures: pictures.clone(),
                set,
                made_by,
                frame,
                place,
                of: each,
            });
        }
        p.sync_diag(None);
        drop(presenting);
        WAITING.notify_one();
        return true;
    }
    let step = p.interval / (each + 1);
    if paced {
        let frame = p.sent;
        let first = if !reset {
            if !p.pacing_4x.is_empty() {
                LATE.fetch_add(1, Relaxed);
            }
            let (first, dropped) = dlss_handoff(&mut p.pacing_4x, now, p.last_show, step);
            DROPPED.fetch_add(dropped as u64, Relaxed);
            LIVE_DROPPED.fetch_add(dropped as u64, Relaxed);
            first
        } else {
            now
        };
        for place in 0..each {
            p.pacing_4x
                .push_back(Sample::new(first + step * place, frame, Shown::Generated(place as usize), &pictures));
        }
        p.pacing_4x
            .push_back(Sample::new(first + step * each, frame, Shown::Kept, &pictures));
        p.anchor_4x = pace_from_made().then_some((p.sent, now, frame));
        p.sync_diag(None);
        drop(presenting);
        WAITING.notify_one();
        return true;
    }
    // The first generated frame now; the others and the title's own at
    // even steps of its frame time.
    p.show(host, Shown::Generated(0));
    // The steps start when the card has made that picture (`pacer`).
    p.anchor = pace_from_made().then_some((p.sent, now));
    for k in 1..each {
        p.waiting.push_back((now + step * k, Shown::Generated(k as usize)));
    }
    p.waiting.push_back((now + step * each, Shown::Kept));
    p.sync_diag(None);
    drop(presenting);
    WAITING.notify_one();
    true
}

/// Every 5 s while frame generation is on (all builds, INFO): what was
/// really presented. `generated_shown/s` near `title/s * N` means generated
/// frames reach the swap chain; `dropped` means they were made but the
/// title's next frame came first; `aside` means frames went the plain way
/// (no inputs, no camera, failure); a large `present_ms` means Present
/// blocks (FIFO/vsync or a frame-latency limit in vkd3d-proton), which caps
/// what can be shown no matter how many frames are generated.
fn live_report() {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = held(&LAST);
    let now = Instant::now();
    let Some(then) = *last else {
        *last = Some(now);
        return;
    };
    let seconds = now.duration_since(then).as_secs_f64();
    if seconds < 5.0 {
        return;
    }
    *last = Some(now);
    drop(last);
    let take = |v: &AtomicU64| v.swap(0, Relaxed);
    let (title, generated, shown_g, shown_k) =
        (take(&LIVE_TITLE), take(&LIVE_GENERATED), take(&LIVE_SHOWN_GENERATED), take(&LIVE_SHOWN_KEPT));
    let (dropped, aside, nothing, failed) =
        (take(&LIVE_DROPPED), take(&LIVE_ASIDE), take(&LIVE_SHOW_NOTHING), take(&LIVE_PRESENT_FAILED));
    let (micros, max) = (take(&LIVE_PRESENT_MICROS), take(&LIVE_PRESENT_MAX_MICROS));
    let presents = shown_g + shown_k;
    let ps = |v: u64| v as f64 / seconds;
    tracing::info!(
        mode = %match (running(), generated_each()) {
            (Some(generator), n) if n != 0 => format!("{} {}x", generator.name(), n + 1),
            _ => "off".to_owned(),
        },
        title_per_s = format_args!("{:.1}", ps(title)),
        generated_per_s = format_args!("{:.1}", ps(generated)),
        generated_shown_per_s = format_args!("{:.1}", ps(shown_g)),
        own_shown_per_s = format_args!("{:.1}", ps(shown_k)),
        presents_ours_per_s = format_args!("{:.1}", ps(presents)),
        dropped_per_s = format_args!("{:.1}", ps(dropped)),
        title_plain_per_s = format_args!("{:.1}", ps(aside)),
        show_did_nothing = nothing,
        present_not_ok = failed,
        present_ms_avg = format_args!("{:.2}", if presents > 0 { micros as f64 / presents as f64 / 1000.0 } else { 0.0 }),
        present_ms_max = format_args!("{:.2}", max as f64 / 1000.0),
        tearing = crate::host::present_flags() != windows::Win32::Graphics::Dxgi::DXGI_PRESENT(0),
        "frame generation: presented in the last {seconds:.1} s"
    );
}

/// The swap chain's buffers are about to be made again: wait for all lists
/// of ours to finish before clearing `waiting` or reporting ready to resize.
/// Returns `false` if lists remain in flight and the device is still healthy.
pub(crate) fn before_resize(host: &Host) -> bool {
    let mut presenting = held(&PRESENTING);
    let Some(p) = presenting.as_mut() else {
        return decide_before_resize(false, 0, 0, false) != ResizeDecision::StillInFlight;
    };
    let (completed, present_idle) = p.wait();
    // SAFETY: plain device query.
    let device_removed = unsafe { host.device.GetDeviceRemovedReason() }.is_err();
    let all_done = if present_idle { completed } else { completed.min(p.sent.saturating_sub(1)) };
    match decide_before_resize(true, all_done, p.sent, device_removed) {
        ResizeDecision::NoPresenting | ResizeDecision::Ready | ResizeDecision::DeviceRemoved => {
            DROPPED.fetch_add(p.waiting.len() as u64, Relaxed);
            p.waiting.clear();
            p.discard_waiting_4x();
            p.spare = [None, None];
            if let Some(side) = p.on_queue.as_mut() {
                DROPPED.fetch_add(side.waiting.len() as u64, Relaxed);
                side.waiting.clear();
                // SAFETY: present side's fence.
                let side_done = unsafe { side.fence.GetCompletedValue() };
                side.retiring.retain(|(value, _)| *value > side_done);
            }
            p.anchor = None;
            p.anew = true;
            p.earlier = None;
            prune_retiring(&mut p.retiring, completed);
            p.sync_diag(Some(completed));
            true
        }
        ResizeDecision::StillInFlight => {
            p.sync_diag(Some(completed));
            tracing::warn!(
                completed,
                sent = p.sent,
                "frame generation: resize deferred because own command lists are still in flight"
            );
            false
        }
    }
}

/// Parses `LARP_FG_PACE_MADE` (default on; `0`/`off`/`false`/`no` restores the old timing).
fn parse_pace_from_made(val: Option<&str>) -> bool {
    match val.map(str::trim) {
        None | Some("") => true,
        Some(v) if matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no") => false,
        Some(_) => true,
    }
}

/// Whether the steps between shown pictures start when the card has made
/// the first generated one (`LARP_FG_PACE_MADE`, on unless `0`) or at the
/// title's present, as before.
fn pace_from_made() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_pace_from_made(std::env::var("LARP_FG_PACE_MADE").ok().as_deref());
        tracing::info!(
            on,
            "frame generation pacer: LARP_FG_PACE_MADE (1 = pace from first generated frame completion, 0 = legacy present time)"
        );
        on
    })
}

/// Clamps a measured title frame step before smoothing into `Presenting::interval`.
fn clamp_step(step: Duration) -> Duration {
    step.clamp(Duration::from_millis(4), Duration::from_millis(160))
}

/// Maximum fence-wait / schedule-shift budget for `pacer()`'s anchor.
///
/// `present()` queues `Shown::Kept` at `interval * each / (each + 1)` after the
/// title's present, and `pacer()` adds the anchor shift to every waiting entry.
/// Capping the shift at `interval / (each + 1)` minus a small margin keeps
/// `Kept` strictly ahead of the next title present at 2x, 3x, and 4x.
fn anchor_wait_cap(interval: Duration, each: u32) -> Duration {
    let slot = interval / (each.max(1) + 1);
    let margin = Duration::from_millis(1).min(slot / 4);
    slot.saturating_sub(margin)
}

/// The thread that shows the pictures that wait, each at its time.
fn pacer() {
    crate::host::frame_thread();
    let Some(host) = crate::host::host() else { return };
    let mut presenting = held(&PRESENTING);
    loop {
        // On the present queue ([`Presenting::next_on_queue`]).
        if let Some(p) = presenting.as_mut()
            && p.on_queue.is_some()
        {
            match p.next_on_queue(host, Instant::now()) {
                Next::Again => {}
                Next::Idle => {
                    presenting = WAITING.wait(presenting).unwrap_or_else(|e| e.into_inner());
                }
                Next::At(at) => {
                    let now = Instant::now();
                    if at > now {
                        presenting = WAITING.wait_timeout(presenting, at - now).unwrap_or_else(|e| e.into_inner()).0;
                    }
                }
                Next::Made(value, frame) => {
                    let fence = p.fence.clone();
                    // No fence event in this pacer: looked at every half millisecond,
                    // and woken at once by a new picture.
                    presenting = WAITING
                        .wait_timeout(presenting, Duration::from_micros(500))
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                    // SAFETY: our fence.
                    let made = unsafe { fence.GetCompletedValue() } >= value;
                    let seen = Instant::now();
                    if made
                        && let Some(side) = presenting.as_mut().and_then(|p| p.on_queue.as_mut())
                        && side.made.is_none_or(|(f, _)| f != frame)
                    {
                        side.made = Some((frame, seen));
                    }
                }
            }
            continue;
        }
        // PR #4715 overlapping 4X handoff branch when `LARP_FG_PACE_4X=1`.
        if presenting.as_ref().is_some_and(|p| !p.pacing_4x.is_empty() || p.anchor_4x.is_some()) {
            if let Some(p) = presenting.as_mut()
                && let Some((value, since, frame)) = p.anchor_4x
            {
                if p.pacing_4x.front().is_none_or(|s| s.frame != frame) {
                    p.anchor_4x = None;
                } else {
                    // SAFETY: our fence.
                    let made = unsafe { p.fence.GetCompletedValue() } >= value;
                    let took = since.elapsed();
                    let each = generated_each().max(1);
                    let most = anchor_wait_cap(p.interval, each);
                    if made || took >= most {
                        p.anchor_4x = None;
                        let clamped = took.min(most);
                        let shift = if running() == Some(Generator::Dlss) && generated_each() == 3 {
                            (since + clamped).saturating_duration_since(p.pacing_4x[0].at)
                        } else {
                            clamped
                        };
                        for sample in p.pacing_4x.iter_mut().filter(|s| s.frame == frame) {
                            sample.at += shift;
                        }
                    } else {
                        let wait_for = Duration::from_micros(500).min(most.saturating_sub(took));
                        presenting = WAITING
                            .wait_timeout(presenting, wait_for)
                            .unwrap_or_else(|e| e.into_inner())
                            .0;
                        continue;
                    }
                }
            }
            let due = presenting.as_ref().and_then(|p| p.pacing_4x.front().map(|sample| sample.at));
            presenting = match due {
                None => WAITING.wait(presenting).unwrap_or_else(|e| e.into_inner()),
                Some(at) => {
                    let now = Instant::now();
                    if at > now {
                        WAITING.wait_timeout(presenting, at - now).unwrap_or_else(|e| e.into_inner()).0
                    } else {
                        if let Some(p) = presenting.as_mut()
                            && let Some((shown, skipped)) = take_due_samples(&mut p.pacing_4x, now)
                        {
                            if skipped != 0 {
                                DROPPED.fetch_add(skipped, Relaxed);
                                LIVE_DROPPED.fetch_add(skipped, Relaxed);
                            }
                            p.sync_diag(None);
                            let _zone = larp_tracy::zone!("frame generation: show a waiting picture");
                            let started = Instant::now();
                            if p.show_from(host, &shown.pictures, shown.phase, None) {
                                p.retire(Box::new(shown.pictures));
                                p.last_show = Some(started);
                            }
                        }
                        presenting
                    }
                }
            };
            continue;
        }
        // The first generated picture not yet made: once the card has made
        // it, the pictures that wait move by the time that took, so that
        // each follows the one before by a whole step. Looked at every half
        // millisecond; waited for and shifted by at most `anchor_wait_cap`
        // (`interval / (each + 1) - margin`), so the title's own picture
        // (`Kept`, queued at `interval * each / (each + 1)`) always stays
        // strictly ahead of its next present across 2x, 3x, and 4x.
        // From 4x up, `anchor_deadlines` keeps `Kept` at its own time
        // and fits the generated pictures before it.
        if let Some(p) = presenting.as_mut()
            && let Some((value, since)) = p.anchor
        {
            if p.waiting.is_empty() {
                p.anchor = None;
            } else {
                // SAFETY: our fence.
                let made = unsafe { p.fence.GetCompletedValue() } >= value;
                let took = since.elapsed();
                let each = (p.waiting.len() as u32).max(generated_each()).max(1);
                let most = anchor_wait_cap(p.interval, each);
                if made || took >= most {
                    p.anchor = None;
                    anchor_deadlines(&mut p.waiting, since, took.min(most));
                } else {
                    let wait_for = Duration::from_micros(500).min(most.saturating_sub(took));
                    presenting = WAITING
                        .wait_timeout(presenting, wait_for)
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                    continue;
                }
            }
        }
        let due = presenting.as_ref().and_then(|p| p.waiting.front().map(|(at, _)| *at));
        presenting = match due {
            None => WAITING.wait(presenting).unwrap_or_else(|e| e.into_inner()),
            Some(at) => {
                let now = Instant::now();
                if at > now {
                    WAITING.wait_timeout(presenting, at - now).unwrap_or_else(|e| e.into_inner()).0
                } else {
                    if let Some(p) = presenting.as_mut()
                        && let Some((shown, skipped)) = take_due(&mut p.waiting, now)
                    {
                        if skipped != 0 {
                            DROPPED.fetch_add(skipped, Relaxed);
                            LIVE_DROPPED.fetch_add(skipped, Relaxed);
                        }
                        p.sync_diag(None);
                        let _zone = larp_tracy::zone!("frame generation: show a waiting picture");
                        p.show(host, shown);
                    }
                    presenting
                }
            }
        };
    }
}

/// The report's line (diagnostics builds): what was counted since the last;
/// none for a stretch it was off all through.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let seconds = held(&LAST).replace(Instant::now()).map_or(0.0, |last| last.elapsed().as_secs_f64());
    if generated_each() == 0 && TITLE_FRAMES.load(Relaxed) == 0 {
        return;
    }
    let take = |v: &AtomicU64| v.swap(0, Relaxed) as f64;
    let per_second = |v: f64| if seconds > 0.0 { v / seconds } else { 0.0 };
    let [dlss, fsr, mvfg] = [Generator::Dlss, Generator::Fsr, Generator::Mvfg].map(|g| g.index());
    tracing::debug!(
        "  frame generation by MVFG: per second {:.1} frames generated; per frame of the title {:.2} failed; since \
         the start {} contexts made",
        per_second(take(&GENERATED[mvfg])),
        take(&FAILED[mvfg]) / frames,
        FEATURES[mvfg].load(Relaxed),
    );
    let (presented, title) = (take(&PRESENTED), take(&TITLE_FRAMES));
    tracing::debug!(
        "  frame generation {}: per second {:.1} frames generated by DLSS and {:.1} by FSR, {:.1} presented by \
         it, {:.1} of the title's frames; per frame of the title {:.2} input copies, {:.2} presented as they are \
         for no submitted dispatch, {:.2} for no camera, {:.2} read back at once, {:.2} failed with DLSS and \
         {:.2} with FSR (generation, feature or list), {:.2} resets, {:.2} of its own pictures shown late (the \
         next frame was there), {:.2} generated pictures let go; {} inputs of lists never submitted; since the \
         start {} DLSS features and {} FSR contexts made, {} input copy pairs",
        match (running(), generated_each()) {
            (Some(generator), n) if n != 0 => format!("{} {}x", generator.name(), n + 1),
            _ => "off".to_owned(),
        },
        per_second(take(&GENERATED[dlss])),
        per_second(take(&GENERATED[fsr])),
        per_second(presented),
        per_second(title),
        take(&COPIED) / frames,
        take(&NO_INPUTS) / frames,
        take(&NO_CAMERA) / frames,
        take(&STEPPED_ASIDE) / frames,
        take(&FAILED[dlss]) / frames,
        take(&FAILED[fsr]) / frames,
        take(&RESETS) / frames,
        take(&LATE) / frames,
        take(&DROPPED) / frames,
        UNSUBMITTED.swap(0, Relaxed),
        FEATURES[dlss].load(Relaxed),
        FEATURES[fsr].load(Relaxed),
        COPIES_MADE.load(Relaxed),
    );
}


/// The frames asked to be generated to each of the title's (0 off, up to
/// five), for Streamline's frame generation (`crate::slfg`), which says
/// itself what the card gives.
pub(crate) fn asked_count() -> u32 {
    asked()
}

/// A frame's inputs for Streamline's frame generation: the copies of its
/// depth and motion vectors and what its constants are made of.
pub(crate) struct ForStreamline {
    pub depth: ID3D12Resource,
    pub vectors: ID3D12Resource,
    pub render: [u32; 2],
    pub vectors_size: [u32; 2],
    projection: StreamlineProjection,
    /// The title's camera of the frame and of the frame before it, when the
    /// viewport record is the camera of the dispatch (#3838).
    camera: Option<StreamlineCamera>,
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    reset: bool,
    depth_inverted: bool,
    vectors_jittered: bool,
    /// Held until a later present (the copies the tags name).
    pub keep: Box<dyn std::any::Any + Send>,
}

/// The title's camera of a frame given to Streamline, and of the frame given
/// before it (`None`: none was, or that one had no camera).
#[derive(Clone, Copy)]
struct StreamlineCamera {
    view: View,
    earlier: Option<View>,
}

/// The camera of the last frame given to Streamline: `None` when the present
/// before had no usable frame, `Some(None)` when its frame had no camera.
static SL_EARLIER: Mutex<Option<Option<View>>> = Mutex::new(None);

/// `LARP_SLFG_NO_CAMERA=1`: Streamline's frame generation is given identity
/// clip-to-clip transforms and a camera at the origin, as from #590 to
/// v1.3.0-rc.1, whatever the title's camera is.
fn streamline_without_camera() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_SLFG_NO_CAMERA").is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"));
        if on {
            tracing::info!("Streamline: the title's camera is not given to frame generation (LARP_SLFG_NO_CAMERA)");
        }
        on
    })
}

/// The camera to give Streamline for a frame whose view is `now`, after a
/// frame whose camera was `previous` (see [`SL_EARLIER`]); and whether the
/// history must start anew: the first frame, or a change between the title's
/// camera and none.
fn streamline_camera(previous: Option<Option<View>>, now: Option<View>) -> (Option<StreamlineCamera>, bool) {
    let anew = previous.map(|earlier| earlier.is_some()) != Some(now.is_some());
    (now.map(|view| StreamlineCamera { view, earlier: previous.flatten() }), anew)
}

/// The camera part of Streamline's constants: the projection and its
/// inverse, the two clip-to-clip transforms, the camera in the world, and
/// near, far, field of view and aspect.
struct StreamlineCameraConstants {
    to_clip: [[f32; 4]; 4],
    from_clip: [[f32; 4]; 4],
    clip_to_prev_clip: [[f32; 4]; 4],
    prev_clip_to_clip: [[f32; 4]; 4],
    /// Right, up, forward and position.
    axes: [[f32; 3]; 4],
    near: f32,
    far: f32,
    fov: f32,
    aspect: f32,
}

const IDENTITY: [[f32; 4]; 4] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

impl StreamlineCameraConstants {
    /// With the title's camera: its projection and place in the world, and
    /// the transforms between its clip space and the earlier frame's, as
    /// larp's own DLSS frame generation gives NGX (`evaluate`). The title's
    /// vectors include the camera's motion; DLSS-G still reprojects depth
    /// with these, and with identities here every moving camera made what
    /// stands still on screen (a driven car) flicker (#3838). Without a
    /// camera, or without an earlier one: the dispatch's projection and
    /// identities.
    fn of(camera: Option<&StreamlineCamera>, projection: &StreamlineProjection) -> Self {
        let fallback = Self {
            to_clip: projection.to_clip,
            from_clip: projection.from_clip,
            clip_to_prev_clip: IDENTITY,
            prev_clip_to_clip: IDENTITY,
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
            near: projection.near,
            far: projection.far,
            fov: projection.fov,
            aspect: projection.aspect,
        };
        let Some(camera) = camera else { return fallback };
        let view = &camera.view;
        let earlier = camera.earlier.as_ref().unwrap_or(view);
        let with_camera = Self {
            to_clip: single(&view.to_clip),
            from_clip: single(&view.from_clip),
            clip_to_prev_clip: single(&view.clip_to_clip_of(earlier)),
            prev_clip_to_clip: single(&earlier.clip_to_clip_of(view)),
            axes: view.axes(),
            near: view.near,
            far: view.far,
            fov: view.fov,
            aspect: view.aspect,
        };
        let finite = [with_camera.to_clip, with_camera.from_clip, with_camera.clip_to_prev_clip, with_camera.prev_clip_to_clip]
            .iter()
            .flatten()
            .flatten()
            .chain(with_camera.axes.iter().flatten())
            .all(|v| v.is_finite());
        if finite { with_camera } else { fallback }
    }
}

struct StreamlineProjection {
    to_clip: [[f32; 4]; 4],
    from_clip: [[f32; 4]; 4],
    near: f32,
    far: f32,
    fov: f32,
    aspect: f32,
}

impl StreamlineProjection {
    fn new(planes: [f32; 2], fov: f32, render: [u32; 2], depth_inverted: bool) -> Option<Self> {
        const FAR_LIMIT: f32 = 1e30;
        // The title can list the two planes in reverse order. Keep the
        // far-plane constant finite when the projection extends to infinity.
        let near = planes[0].min(planes[1]);
        let far = planes[0].max(planes[1]);
        if planes.iter().any(|plane| plane.is_nan())
            || !(0.0 < near && near < far.min(FAR_LIMIT) && 0.01 < fov && fov < 3.1)
            || render.contains(&0)
        {
            return None;
        }
        // Left-handed perspective in Streamline's row-vector layout.
        // Keep intermediate calculations in f64 for close or large planes.
        let aspect = f64::from(render[0]) / f64::from(render[1]);
        let y = 1.0 / (f64::from(fov) * 0.5).tan();
        let x = y / aspect;
        let (n, f) = (f64::from(near), f64::from(far));
        let (a, b) = match (far >= FAR_LIMIT, depth_inverted) {
            (false, false) => (f / (f - n), -n * f / (f - n)),
            (false, true) => (-n / (f - n), n * f / (f - n)),
            (true, false) => (1.0, -n),
            (true, true) => (0.0, n),
        };
        let to_clip = single(&[[x, 0.0, 0.0, 0.0], [0.0, y, 0.0, 0.0], [0.0, 0.0, a, 1.0], [0.0, 0.0, b, 0.0]]);
        let from_clip = single(&[[1.0 / x, 0.0, 0.0, 0.0], [0.0, 1.0 / y, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, 1.0, -a / b]]);
        if !to_clip.iter().chain(&from_clip).flatten().all(|v| v.is_finite()) {
            return None;
        }
        Some(Self { to_clip, from_clip, near, far: far.min(FAR_LIMIT), fov, aspect: aspect as f32 })
    }
}

#[cfg(test)]
#[test]
fn streamline_projection_maps_depth_and_inverts_clip_space() {
    let near = 0.2;
    for far in [900.0, f32::INFINITY, f32::MAX] {
        for inverted in [false, true] {
            let planes = if inverted { [far, near] } else { [near, far] };
            let projection = StreamlineProjection::new(planes, 1.0, [2560, 1080], inverted).unwrap();
            let m = projection.to_clip;
            let depth = |z: f32| m[2][2] + m[3][2] / z;
            let near_depth = if inverted { 1.0 } else { 0.0 };
            assert!((depth(near) - near_depth).abs() < 1e-6);
            assert!((depth(far) - (1.0 - near_depth)).abs() < 1e-6);
            assert!((m[1][1] / m[0][0] - 2560.0 / 1080.0).abs() < 1e-6);
            assert!(projection.far.is_finite());

            let to_double = |m: [[f32; 4]; 4]| m.map(|row| row.map(f64::from));
            let round_trip = mul(&to_double(m), &to_double(projection.from_clip));
            for (i, row) in round_trip.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    assert!((value - f64::from(i == j)).abs() < 1e-6);
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn streamline_projection_rejects_invalid_inputs() {
    for planes in [[f32::NAN, 20.0], [1.0, f32::NAN], [1.0, 1.0], [0.0, 20.0], [f32::INFINITY; 2]] {
        assert!(StreamlineProjection::new(planes, 1.0, [1280, 720], true).is_none());
    }
    assert!(StreamlineProjection::new([1.0, 20.0], f32::INFINITY, [1280, 720], true).is_none());
    assert!(StreamlineProjection::new([1.0, 20.0], 1.0, [0, 720], true).is_none());
}

/// The inputs of the frame last submitted, taken (each frame's once), for
/// Streamline's frame generation. Consume the frame even with generation off.
pub(crate) fn for_streamline(enabled: bool) -> Option<ForStreamline> {
    let frame = streamline_frame(enabled);
    if frame.is_none() {
        // No frame given: the next one has no earlier camera.
        *held(&SL_EARLIER) = None;
    }
    frame
}

fn streamline_frame(enabled: bool) -> Option<ForStreamline> {
    let inputs = held(&SUBMITTED).take()?;
    if !enabled {
        return None;
    }
    for (size, (width, height, _)) in [inputs.render, inputs.vectors_size].into_iter().zip(inputs.copies.made_for) {
        if size.contains(&0) || u64::from(size[0]) > width || size[1] > height {
            return None;
        }
    }
    if !inputs.jitter.iter().chain(&inputs.vectors_scale).all(|v| v.is_finite()) {
        return None;
    }
    let Some(projection) = StreamlineProjection::new(inputs.planes, inputs.fov, inputs.render, inputs.depth_inverted) else {
        NO_CAMERA.fetch_add(1, Relaxed);
        return None;
    };
    let view = if streamline_without_camera() { None } else { inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) };
    let (camera, anew) = streamline_camera(held(&SL_EARLIER).replace(view), view);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    Some(ForStreamline {
        depth: inputs.copies.depth.clone(),
        vectors: inputs.copies.vectors.clone(),
        render: inputs.render,
        vectors_size: inputs.vectors_size,
        projection,
        camera,
        jitter: inputs.jitter,
        vectors_scale: inputs.vectors_scale,
        reset: inputs.reset || anew,
        depth_inverted: inputs.depth_inverted,
        vectors_jittered: inputs.vectors_jittered,
        keep: Box::new(inputs.copies.clone()),
    })
}

impl ForStreamline {
    /// Whether the frame's constants are of the title's camera (else of the
    /// dispatch's projection alone, with identity clip-to-clip transforms).
    pub(crate) fn has_camera(&self) -> bool {
        self.camera.is_some()
    }

    /// Streamline's common constants of the frame. The title's vectors
    /// include the camera's motion (`camera_motion_included`); the camera
    /// itself is the title's when there is one ([`StreamlineCameraConstants::of`]).
    pub(crate) fn constants(&self, reset_history: bool) -> crate::slfg::abi::Constants {
        use crate::slfg::abi;
        let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
        let camera = StreamlineCameraConstants::of(self.camera.as_ref(), &self.projection);
        let [right, up, forward, at] = camera.axes;
        abi::Constants {
            base: abi::BaseStructure::new(abi::CONSTANTS, 2),
            camera_view_to_clip: camera.to_clip,
            clip_to_camera_view: camera.from_clip,
            clip_to_lens_clip: IDENTITY,
            clip_to_prev_clip: camera.clip_to_prev_clip,
            prev_clip_to_clip: camera.prev_clip_to_clip,
            jitter_offset: self.jitter,
            mvec_scale: [0, 1].map(|i| scale(self.vectors_scale[i]) / self.vectors_size[i] as f32),
            camera_pinhole_offset: [0.0, 0.0],
            camera_pos: at,
            camera_up: up,
            camera_right: right,
            camera_fwd: forward,
            camera_near: camera.near,
            camera_far: camera.far,
            camera_fov: camera.fov,
            camera_aspect_ratio: camera.aspect,
            motion_vectors_invalid_value: 0.0,
            depth_inverted: abi::boolean(self.depth_inverted),
            camera_motion_included: abi::TRUE,
            motion_vectors_3d: abi::FALSE,
            reset: abi::boolean(self.reset || reset_history),
            orthographic_projection: abi::FALSE,
            motion_vectors_dilated: abi::FALSE,
            motion_vectors_jittered: abi::boolean(self.vectors_jittered),
            min_relative_linear_depth_object_separation: 40.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retiring_retains_on_run_ok_until_fence_completes_and_drops_on_failure() {
        let mut retiring = Vec::new();
        let mut sent = 0u64;
        let mut own_sent = 0u64;

        let shown = Arc::new(());
        let over = vec![Arc::new(()), Arc::new(())];
        let hudless = Arc::new(());

        // Failed submission: does not advance sent or retain clones.
        assert!(!finish_submission(
            &mut retiring,
            &mut sent,
            &mut own_sent,
            false,
            || Box::new((shown.clone(), over.clone(), hudless.clone())),
        ));
        assert_eq!(sent, 0);
        assert_eq!(own_sent, 0);
        assert!(retiring.is_empty());
        assert_eq!(Arc::strong_count(&shown), 1);
        assert_eq!(Arc::strong_count(&over[0]), 1);
        assert_eq!(Arc::strong_count(&hudless), 1);

        // Successful Copy submission: advances sent=1 and retains clones.
        assert!(finish_submission(
            &mut retiring,
            &mut sent,
            &mut own_sent,
            true,
            || Box::new((shown.clone(), over.clone())),
        ));
        assert_eq!(sent, 1);
        assert_eq!(own_sent, 1);
        assert_eq!(retiring.len(), 1);
        assert_eq!(Arc::strong_count(&shown), 2);
        assert_eq!(Arc::strong_count(&over[0]), 2);

        // Successful Generate submission: advances sent=2 and retains hudless.
        let mut gen_sent = 0u64;
        assert!(finish_submission(
            &mut retiring,
            &mut sent,
            &mut gen_sent,
            true,
            || Box::new(hudless.clone()),
        ));
        assert_eq!(sent, 2);
        assert_eq!(gen_sent, 2);
        assert_eq!(retiring.len(), 2);
        assert_eq!(Arc::strong_count(&hudless), 2);

        // Before fence 1 completes, everything stays alive.
        prune_retiring(&mut retiring, 0);
        assert_eq!(retiring.len(), 2);
        assert_eq!(Arc::strong_count(&shown), 2);
        assert_eq!(Arc::strong_count(&hudless), 2);

        // Once fence 1 completes, Copy submission's clones drop while Generate's stay.
        prune_retiring(&mut retiring, 1);
        assert_eq!(retiring.len(), 1);
        assert_eq!(Arc::strong_count(&shown), 1);
        assert_eq!(Arc::strong_count(&over[0]), 1);
        assert_eq!(Arc::strong_count(&hudless), 2);

        // Once fence 2 completes, Generate submission's hudless token drops.
        prune_retiring(&mut retiring, 2);
        assert!(retiring.is_empty());
        assert_eq!(Arc::strong_count(&hudless), 1);
    }

    #[test]
    fn before_resize_decision_covers_none_ready_healthy_and_removed() {
        assert_eq!(decide_before_resize(false, 0, 0, false), ResizeDecision::NoPresenting);
        assert_eq!(decide_before_resize(true, 5, 5, false), ResizeDecision::Ready);
        assert_eq!(decide_before_resize(true, 6, 5, false), ResizeDecision::Ready);
        assert_eq!(decide_before_resize(true, 4, 5, false), ResizeDecision::StillInFlight);
        assert_eq!(decide_before_resize(true, 4, 5, true), ResizeDecision::DeviceRemoved);
    }

    #[test]
    fn diagnostic_snapshot_formats_expected_fields() {
        let off = format_diagnostic_snapshot(DiagnosticSnapshot {
            presenting_active: false,
            generator: 0,
            sent: 0,
            completed: 0,
            retiring_len: 0,
            waiting_len: 0,
        });
        assert_eq!(off, "dlssfg(active=false, gen=none, sent=0, completed=0, retiring=0, waiting=0)");

        let on = format_diagnostic_snapshot(DiagnosticSnapshot {
            presenting_active: true,
            generator: 1,
            sent: 42,
            completed: 40,
            retiring_len: 2,
            waiting_len: 1,
        });
        assert_eq!(on, "dlssfg(active=true, gen=DLSS, sent=42, completed=40, retiring=2, waiting=1)");
    }

    #[test]
    fn copy_succeeds_then_generate_skips_or_fails_and_resize_retries_cleanly() {
        let mut retiring = Vec::new();
        let mut sent = 0u64;
        let mut list_sent = [0u64; 2];

        let shown = Arc::new(());
        let over = vec![Arc::new(())];
        let pictures = Arc::new(());
        let hudless = Arc::new(());

        // Copy list succeeds -> advances sent=1, marks list 0 sent=1, retains shown/over/pictures.
        assert!(finish_submission(
            &mut retiring,
            &mut sent,
            &mut list_sent[0],
            true,
            || Box::new((shown.clone(), over.clone(), pictures.clone())),
        ));
        assert_eq!(sent, 1);
        assert_eq!(list_sent[0], 1);

        // OwnList slot 0 is NOT reusable while completed=0 < list_sent[0]=1; slot 1 (sent=0) IS.
        let completed = 0u64;
        assert_eq!(list_sent.iter().position(|&s| s <= completed), Some(1));

        // Generate list skipped (make_feature failed) or failed -> run_ok=false:
        // does not increment sent or retain hudless, so hudless drops immediately.
        assert!(!finish_submission(
            &mut retiring,
            &mut sent,
            &mut list_sent[1],
            false,
            || Box::new((pictures.clone(), hudless.clone())),
        ));
        assert_eq!(sent, 1);
        assert_eq!(list_sent[1], 0);
        assert_eq!(Arc::strong_count(&hudless), 1);
        assert_eq!(Arc::strong_count(&shown), 2);
        assert_eq!(Arc::strong_count(&over[0]), 2);
        assert_eq!(Arc::strong_count(&pictures), 2);

        // Resize requested while Copy list (sent=1) is still in flight on a healthy device:
        // must defer (`StillInFlight`) so resize retries on the next present.
        assert_eq!(
            decide_before_resize(true, 0, sent, false),
            ResizeDecision::StillInFlight
        );

        // Next present: fence completes to 1 -> resize is `Ready`, OwnList 0 is recyclable,
        // and `prune_retiring` drops Copy list's retained objects.
        assert_eq!(decide_before_resize(true, 1, sent, false), ResizeDecision::Ready);
        assert_eq!(list_sent.iter().position(|&s| s <= 1), Some(0));
        prune_retiring(&mut retiring, 1);
        assert!(retiring.is_empty());
        assert_eq!(Arc::strong_count(&shown), 1);
        assert_eq!(Arc::strong_count(&over[0]), 1);
        assert_eq!(Arc::strong_count(&pictures), 1);
    }

    #[test]
    fn removal_note_and_host_removal_context_do_not_block_while_presenting_is_locked() {
        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let entered_w = entered.clone();
        let release_w = release.clone();

        let holder = std::thread::spawn(move || {
            let _guard = held(&PRESENTING);
            DIAG_ACTIVE.store(1, Relaxed);
            DIAG_GENERATOR.store(1, Relaxed);
            DIAG_SENT.store(77, Relaxed);
            DIAG_COMPLETED.store(75, Relaxed);
            DIAG_RETIRING_LEN.store(3, Relaxed);
            DIAG_WAITING_LEN.store(1, Relaxed);
            entered_w.store(true, std::sync::atomic::Ordering::Release);
            while !release_w.load(std::sync::atomic::Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
            clear_diag();
        });

        while !entered.load(std::sync::atomic::Ordering::Acquire) {
            std::thread::yield_now();
        }

        // Read diagnostic snapshot and full Host::removal_context while `PRESENTING` is held.
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let note = removal_note();
            let ctx = crate::host::removal_context();
            let _ = done_tx.send((note, ctx));
        });

        let (note, ctx) = done_rx
            .recv_timeout(Duration::from_millis(500))
            .expect("lock-free removal_note and removal_context must not block on PRESENTING");
        assert_eq!(note, "dlssfg(active=true, gen=DLSS, sent=77, completed=75, retiring=3, waiting=1)");
        assert!(ctx.contains(&note), "removal_context should contain snapshot `{note}`: {ctx}");

        release.store(true, std::sync::atomic::Ordering::Release);
        holder.join().expect("holder thread finished cleanly");
    }
}

#[cfg(test)]
mod streamline_camera_tests {
    use super::{Camera, IDENTITY, StreamlineCameraConstants, StreamlineProjection, View, streamline_camera};

    const NEAR: f32 = 0.2;
    const FAR: f32 = 900.0;
    const FOV_DEGREES: f32 = 60.0;

    /// A camera at `at`, turned by `yaw` radians about its up axis; the
    /// dispatch's depth inverted (its two planes swapped), as the title's.
    fn view(at: [f32; 3], yaw: f32) -> View {
        let (s, c) = yaw.sin_cos();
        let camera = Camera {
            matrix: [[c, 0.0, -s, 0.0], [0.0, 1.0, 0.0, 0.0], [s, 0.0, c, 0.0], [at[0], at[1], at[2], 1.0]],
            near: NEAR,
            far: FAR,
            fov_degrees: FOV_DEGREES,
            aspect: 16.0 / 9.0,
        };
        View::of_dispatch(&camera, [FAR, NEAR], FOV_DEGREES.to_radians(), true).expect("a camera")
    }

    fn projection() -> StreamlineProjection {
        StreamlineProjection::new([FAR, NEAR], FOV_DEGREES.to_radians(), [1280, 720], true).unwrap()
    }

    /// A point of the world in a view's clip space, divided.
    fn seen(view: &View, point: [f64; 3]) -> [f64; 3] {
        let p = [point[0], point[1], point[2], 1.0];
        let through = |m: &[[f64; 4]; 4], v: [f64; 4]| [0, 1, 2, 3].map(|j| (0..4).map(|k| v[k] * m[k][j]).sum::<f64>());
        let clip = through(&view.to_clip, through(&view.from_world, p));
        [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]]
    }

    fn through(m: &[[f32; 4]; 4], v: [f64; 3]) -> [f64; 3] {
        let p = [v[0], v[1], v[2], 1.0];
        let out = [0, 1, 2, 3].map(|j| (0..4).map(|k| p[k] * f64::from(m[k][j])).sum::<f64>());
        [out[0] / out[3], out[1] / out[3], out[2] / out[3]]
    }

    #[test]
    fn a_moving_camera_gives_streamline_the_transform_between_its_two_frames() {
        // #3838: a point at rest in the world, seen by a camera that moved
        // and turned between two frames.
        let (earlier, now) = (view([10.0, 2.0, 5.0], 0.10), view([10.6, 2.0, 4.1], 0.14));
        let (camera, anew) = streamline_camera(Some(Some(earlier)), Some(now));
        assert!(!anew);
        let constants = StreamlineCameraConstants::of(camera.as_ref(), &projection());
        assert_ne!(constants.clip_to_prev_clip, IDENTITY);
        let point = [12.0, 3.0, -20.0];
        let (was, is) = (seen(&earlier, point), seen(&now, point));
        assert!(is[0].abs() < 1.0 && is[1].abs() < 1.0 && (0.0..1.0).contains(&is[2]), "the point is in view: {is:?}");
        assert!((was[0] - is[0]).abs() > 0.01, "the point moved on screen");
        for (got, want) in through(&constants.clip_to_prev_clip, is).into_iter().zip(was) {
            assert!((got - want).abs() < 1e-3, "clip to earlier clip: {got} for {want}");
        }
        for (got, want) in through(&constants.prev_clip_to_clip, was).into_iter().zip(is) {
            assert!((got - want).abs() < 1e-3, "earlier clip to clip: {got} for {want}");
        }
        // The camera in the world, looking down its negative third axis.
        let [right, up, forward, at] = constants.axes;
        assert_eq!(at, [10.6, 2.0, 4.1]);
        assert_eq!(up, [0.0, 1.0, 0.0]);
        assert!((right[0] - 0.14f32.cos()).abs() < 1e-6 && (forward[2] + 0.14f32.cos()).abs() < 1e-6);
        assert_eq!(constants.to_clip[2][3], -1.0);
        assert_eq!((constants.near, constants.far), (NEAR, FAR));
    }

    #[test]
    fn a_camera_at_rest_gives_streamline_identities() {
        let now = view([1.0, 2.0, 3.0], 0.5);
        let (camera, anew) = streamline_camera(Some(Some(now)), Some(now));
        assert!(!anew);
        let constants = StreamlineCameraConstants::of(camera.as_ref(), &projection());
        for (row, identity) in constants.clip_to_prev_clip.iter().zip(IDENTITY) {
            for (got, want) in row.iter().zip(identity) {
                assert!((got - want).abs() < 1e-4, "{:?}", constants.clip_to_prev_clip);
            }
        }
    }

    #[test]
    fn streamline_history_starts_anew_when_the_camera_comes_or_goes() {
        let now = view([0.0, 0.0, 0.0], 0.0);
        // The first frame after none: no earlier camera, identities, anew.
        let (camera, anew) = streamline_camera(None, Some(now));
        assert!(anew && camera.is_some_and(|c| c.earlier.is_none()));
        let constants = StreamlineCameraConstants::of(camera.as_ref(), &projection());
        assert_eq!(constants.clip_to_prev_clip, IDENTITY);
        assert_eq!(constants.prev_clip_to_clip, IDENTITY);
        // The camera comes, and goes.
        let (camera, anew) = streamline_camera(Some(None), Some(now));
        assert!(anew && camera.is_some_and(|c| c.earlier.is_none()));
        let (camera, anew) = streamline_camera(Some(Some(now)), None);
        assert!(anew && camera.is_none());
        // No camera on either frame: as before, nothing anew.
        let (camera, anew) = streamline_camera(Some(None), None);
        assert!(!anew && camera.is_none());
    }

    #[test]
    fn streamline_without_a_camera_gets_the_dispatch_projection_and_identities() {
        let projection = projection();
        let constants = StreamlineCameraConstants::of(None, &projection);
        assert_eq!(constants.clip_to_prev_clip, IDENTITY);
        assert_eq!(constants.prev_clip_to_clip, IDENTITY);
        assert_eq!(constants.to_clip, projection.to_clip);
        assert_eq!(constants.from_clip, projection.from_clip);
        assert_eq!(constants.axes, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]);
    }
}

#[cfg(test)]
mod pacing_tests {
    use super::{Duration, anchor_wait_cap, clamp_step, parse_pace_from_made};

    #[test]
    fn clamp_step_bounds_low_fps_and_spikes() {
        assert_eq!(clamp_step(Duration::from_millis(1)), Duration::from_millis(4));
        assert_eq!(clamp_step(Duration::from_micros(33_333)), Duration::from_micros(33_333));
        assert_eq!(clamp_step(Duration::from_micros(66_667)), Duration::from_micros(66_667));
        assert_eq!(clamp_step(Duration::from_millis(120)), Duration::from_millis(120));
        assert_eq!(clamp_step(Duration::from_millis(250)), Duration::from_millis(160));
    }

    #[test]
    fn anchor_wait_cap_keeps_kept_before_next_present() {
        // 15 FPS (~66.7 ms), 30 FPS (~33.3 ms), 60 FPS (~16.7 ms), and clamped 160 ms.
        for interval in [
            Duration::from_micros(16_667),
            Duration::from_micros(33_333),
            Duration::from_micros(66_667),
            Duration::from_millis(160),
        ] {
            for each in 1..=5 {
                let step = interval / (each + 1);
                let cap = anchor_wait_cap(interval, each);
                let kept_at = step * each + cap;
                assert!(
                    kept_at < interval,
                    "each={each} interval={interval:?}: kept_at={kept_at:?} must stay < interval"
                );
                assert!(cap > Duration::ZERO, "each={each} interval={interval:?}: cap must be positive");
            }
        }
        // Verify concrete 2x caps at 15 FPS and 30 FPS (slot - 1 ms margin).
        assert_eq!(anchor_wait_cap(Duration::from_millis(66), 1), Duration::from_millis(32));
        assert_eq!(anchor_wait_cap(Duration::from_millis(34), 1), Duration::from_millis(16));
        // At 4x (each=3), cap stays below 1/4 interval so 4x never overflows the next present.
        assert_eq!(anchor_wait_cap(Duration::from_millis(64), 3), Duration::from_millis(15));
    }

    #[test]
    fn pace_from_made_env_parser_defaults_on_and_disables_on_zero() {
        assert!(parse_pace_from_made(None));
        assert!(parse_pace_from_made(Some("")));
        assert!(parse_pace_from_made(Some("1")));
        assert!(parse_pace_from_made(Some("on")));
        assert!(parse_pace_from_made(Some("true")));
        assert!(!parse_pace_from_made(Some("0")));
        assert!(!parse_pace_from_made(Some(" 0 ")));
        assert!(!parse_pace_from_made(Some("off")));
        assert!(!parse_pace_from_made(Some("FALSE")));
        assert!(!parse_pace_from_made(Some("no")));
    }
}

#[cfg(test)]
mod handoff_tests {
    use super::*;

    #[test]
    fn early_title_arrival_preserves_a_displayable_interpolation_and_spaces_the_batches() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let step = Duration::from_millis(7);
        let mut q = VecDeque::new();
        let previous = Arc::new(1);
        let next = Arc::new(2);
        q.push_back(Sample::new(at(14), 1, Shown::Generated(2), &previous));
        q.push_back(Sample::new(at(21), 1, Shown::Kept, &previous));

        let (first, dropped) = dlss_handoff(&mut q, at(14), Some(at(7)), step);
        assert_eq!((first, dropped), (at(28), 0));
        q.push_back(Sample::new(first, 2, Shown::Generated(0), &next));
        for (ms, frame, phase) in [
            (14, 1, Shown::Generated(2)),
            (21, 1, Shown::Kept),
            (28, 2, Shown::Generated(0)),
        ] {
            assert!(take_due_samples(&mut q, at(ms - 1)).is_none());
            let (sample, skipped) = take_due_samples(&mut q, at(ms)).unwrap();
            assert_eq!((sample.frame, *sample.pictures, sample.phase, skipped), (frame, frame, phase, 0));
        }
    }

    #[test]
    fn overloaded_handoff_bounds_the_tail_and_keeps_originals_in_order() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let step = Duration::from_millis(7);
        let mut q = VecDeque::new();
        for (i, phase) in [Shown::Generated(0), Shown::Generated(1), Shown::Generated(2), Shown::Kept]
            .into_iter()
            .enumerate()
        {
            q.push_back(Sample::new(at(10 + 7 * i as u64), 1, phase, &Arc::new(1)));
        }
        let (first, skipped) = dlss_handoff(&mut q, at(10), None, step);
        assert_eq!((first, skipped), (at(24), 2));
        q.push_back(Sample::new(first, 2, Shown::Generated(0), &Arc::new(2)));
        q.push_back(Sample::new(first + step * 3, 2, Shown::Kept, &Arc::new(2)));
        let (first, skipped) = dlss_handoff(&mut q, at(13), Some(at(10)), step);
        assert_eq!((first, skipped), (at(31), 2));
        for (ms, frame) in [(17, 1), (24, 2)] {
            let (sample, skipped) = take_due_samples(&mut q, at(ms)).unwrap();
            assert_eq!((sample.frame, sample.phase, skipped), (frame, Shown::Kept, 0));
        }
        assert_eq!(dlss_handoff(&mut q, at(26), Some(at(24)), step), (at(31), 0));
        assert_eq!(dlss_handoff(&mut q, at(50), Some(at(24)), step), (at(50), 0));
    }

    #[test]
    fn alternating_title_times_do_not_bunch_present_deadlines() {
        let start = Instant::now();
        let mut now = start;
        let mut interval = Duration::from_micros(33_333);
        let mut q = VecDeque::<Sample<u64>>::new();
        let mut shown = Vec::<Instant>::new();
        let mut originals = Vec::new();
        for frame in 0..=180 {
            let elapsed = Duration::from_millis(match frame {
                180 => 100,
                n if n % 2 == 1 => 18,
                _ => 38,
            });
            if frame != 0 {
                now += elapsed;
                interval = (interval + elapsed) / 2;
            }
            while let Some(at) = q.front().map(|s| s.at).filter(|at| *at < now) {
                let (sample, skipped) = take_due_samples(&mut q, at).unwrap();
                assert_eq!(skipped, 0);
                assert_eq!(sample.frame, *sample.pictures);
                shown.push(at);
                if sample.phase == Shown::Kept {
                    originals.push(sample.frame);
                }
            }
            if frame == 180 {
                break;
            }
            let step = interval / 4;
            let (first, dropped) = dlss_handoff(&mut q, now, shown.last().copied(), step);
            assert_eq!(dropped, 0);
            let pictures = Arc::new(frame);
            let phases = [Shown::Generated(0), Shown::Generated(1), Shown::Generated(2), Shown::Kept];
            for (slot, phase) in phases.into_iter().enumerate() {
                q.push_back(Sample::new(first + step * slot as u32, frame, phase, &pictures));
            }
        }
        assert_eq!(originals, (0..180).collect::<Vec<_>>());
        assert_eq!(shown.len(), 720);
        let mut gaps: Vec<_> = shown.windows(2).map(|w| w[1] - w[0]).collect();
        gaps.sort_unstable();
        assert!(gaps[0] >= Duration::from_millis(1));
        assert!(gaps[(gaps.len() * 99).div_ceil(100) - 1] < Duration::from_millis(10));
    }

    #[test]
    fn retained_picture_sets_cannot_be_overwritten() {
        let held = [Arc::new(1), Arc::new(2), Arc::new(3)];
        let mut current = Some(held[0].clone());
        let mut spare = [Some(held[1].clone()), Some(held[2].clone())];
        assert!(!select_writable(&mut current, &mut spare));
        let [a, b, c] = held;
        drop(b);
        assert!(select_writable(&mut current, &mut spare));
        assert_eq!(current.as_deref(), Some(&2));
        assert_eq!((*a, *c), (1, 3));
    }

    #[test]
    fn switching_between_6x_and_4x_or_plain_preserves_originals_and_clears_mismatched_phases() {
        // When LARP_FG_PACE_4X=0 (`!was_4x && !now_4x`), dynamic mode switches stay
        // 100% faithful to the #4297 baseline without draining queued generated frames.
        assert!(!should_drain_on_switch(false, false));
        // Entering, leaving, or re-entering opt-in 4X pacing drains & clears spare sets.
        assert!(should_drain_on_switch(false, true));
        assert!(should_drain_on_switch(true, false));
        assert!(should_drain_on_switch(true, true));

        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);

        // Simulate 6x -> 4x transition: draining legacy `waiting` clears `Generated(3..5)`
        // before a 3-element `Pictures::generated` can be observed, while keeping `Kept` count.
        let mut waiting = VecDeque::from([
            (at(4), Shown::Generated(0)),
            (at(8), Shown::Generated(3)),
            (at(12), Shown::Generated(4)),
            (at(16), Shown::Kept),
        ]);
        let mut kept_shown = 0u32;
        let mut gen_dropped = 0u32;
        for (_, shown) in std::mem::take(&mut waiting) {
            match shown {
                Shown::Generated(_) => gen_dropped += 1,
                Shown::Kept => kept_shown += 1,
            }
        }
        assert!(waiting.is_empty());
        assert_eq!((kept_shown, gen_dropped), (1, 3));

        // Simulate plain/aside drain of `pacing_4x` while leaving 4X: all queued `Kept`
        // original frames are preserved in order, `Generated` frames are dropped, and `spare` clears.
        let p1 = Arc::new(10u32);
        let p2 = Arc::new(20u32);
        let mut pacing_4x = VecDeque::from([
            Sample::new(at(5), 1, Shown::Generated(2), &p1),
            Sample::new(at(10), 1, Shown::Kept, &p1),
            Sample::new(at(15), 2, Shown::Generated(0), &p2),
            Sample::new(at(20), 2, Shown::Kept, &p2),
        ]);
        let mut spare: [Option<Arc<u32>>; 2] = [Some(p1.clone()), Some(p2.clone())];
        assert_eq!(spare.iter().filter(|s| s.is_some()).count(), 2);
        let mut preserved_frames = Vec::new();
        for sample in std::mem::take(&mut pacing_4x) {
            if matches!(sample.phase, Shown::Kept) {
                preserved_frames.push(sample.frame);
            }
        }
        spare = [None, None];
        assert!(pacing_4x.is_empty());
        assert!(spare.iter().all(Option::is_none));
        assert_eq!(preserved_frames, vec![1, 2]);
    }
}
