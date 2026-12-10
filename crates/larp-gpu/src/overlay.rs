//! Panels of text the layer draws over the frame it presents: the settings
//! menu (`larp_hle::settings`) in the middle, the performance panel
//! ([`perf`]) in the top left corner, and the pipelines' progress
//! (`crate::pipeline`) in the middle of the top, each shown and hidden on
//! its own.
//! Drawn on the host side, at the output size, after the title's frame is
//! copied into the swap chain's buffer.
//!
//! A panel is opaque. It is drawn into pixels on the processor once per
//! change of its content, into an upload buffer of its own, and each
//! present while it shows copies that buffer into the back buffer
//! (`CopyTextureRegion`), on either path a picture reaches the swap chain
//! by (`Host::present`, and frame generation's own presents). With none
//! shown, the present reads one flag and nothing else is done; nothing runs
//! on the recording threads.

pub(crate) mod font;
pub mod perf;

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// The colour of a span of text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Heading,
    Text,
    Dim,
    /// A value as it stands.
    Value,
    /// A value fixed elsewhere (by the environment).
    Fixed,
    /// "Takes effect at once".
    Now,
    /// "Takes effect at the next start".
    Later,
    /// A colour of its own (the performance panel's memory pools).
    Rgb([u8; 3]),
}

/// What a row is, which sets its height and its background.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Band {
    Plain,
    /// The panel's title row.
    Title,
    /// The row the cursor is on.
    Selected,
    /// A thin row with a line across.
    Rule,
    /// A bar graph across the row, oldest bar first, the newest against
    /// the right margin: each bar's height (255 the row's) and colour.
    /// Its spans are not drawn.
    Bars(Vec<(u8, Tone)>),
    /// A row of two lines' height whose first span is drawn at twice the
    /// size (each of its characters takes two columns); the other spans
    /// stand on its baseline.
    Head,
    /// A thin bar across the row, `thick` pixels high before scaling, a
    /// pixel below the row's top: a dim track, the parts laid on it from
    /// the left (each's length in 65,535ths of the track, and its colour),
    /// and a light mark across the row's height at `mark` (the same
    /// scale). The row is three pixels higher than the bar. Its spans are
    /// not drawn.
    Meter { parts: Vec<(u16, [u8; 3])>, mark: Option<u16>, thick: u8 },
}

/// Text at a column of the panel's grid.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub column: u16,
    pub text: String,
    pub tone: Tone,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub band: Band,
    pub spans: Vec<Span>,
}

/// A panel: rows of spans on a grid `columns` characters wide (what is
/// past the edge is cut).
#[derive(Debug, Clone, PartialEq)]
pub struct Panel {
    pub columns: u16,
    pub rows: Vec<Row>,
}

/// A place a panel is drawn at, each with a panel of its own: the middle
/// of the output (the menu's, [`show`]), its top left corner
/// ([`show_in_corner`]) and the middle of its top ([`show_at_top`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Middle = 0,
    Corner = 1,
    Top = 2,
}

const PLACES: [Place; 3] = [Place::Middle, Place::Corner, Place::Top];

/// A place's panel: whether it shows, and the panel with its number (one
/// more at each show, over all places).
struct Slot {
    shown: AtomicBool,
    panel: Mutex<Option<(u64, Panel)>>,
}

static SLOTS: [Slot; 3] = [const { Slot { shown: AtomicBool::new(false), panel: Mutex::new(None) } }; 3];
/// Whether any panel shows: the one thing the present reads while none does.
static SHOWN: AtomicBool = AtomicBool::new(false);
/// Held while a place's flag and [`SHOWN`] change together, so that one
/// place hiding does not clear [`SHOWN`] while the other is being shown.
static CHANGING: Mutex<()> = Mutex::new(());
static NUMBER: AtomicU64 = AtomicU64::new(0);

fn put(place: Place, panel: Panel) {
    let slot = &SLOTS[place as usize];
    let number = NUMBER.fetch_add(1, Ordering::Relaxed) + 1;
    *slot.panel.lock().unwrap_or_else(|e| e.into_inner()) = Some((number, panel));
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    slot.shown.store(true, Ordering::Release);
    SHOWN.store(true, Ordering::Release);
}

fn take_away(place: Place) {
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    SLOTS[place as usize].shown.store(false, Ordering::Release);
    SHOWN.store(SLOTS.iter().any(|s| s.shown.load(Ordering::Acquire)), Ordering::Release);
}

/// Shows `panel` in the middle from the next present on, in place of the
/// one shown there.
pub fn show(panel: Panel) {
    put(Place::Middle, panel);
}

/// Shows no panel in the middle from the next present on.
pub fn hide() {
    take_away(Place::Middle);
}

/// Shows `panel` in the top left corner from the next present on, in place
/// of the one shown there.
pub(crate) fn show_in_corner(panel: Panel) {
    put(Place::Corner, panel);
}

/// Shows no panel in the corner from the next present on.
pub(crate) fn hide_corner() {
    take_away(Place::Corner);
}

/// Shows `panel` in the middle of the top from the next present on, in
/// place of the one shown there.
pub(crate) fn show_at_top(panel: Panel) {
    put(Place::Top, panel);
}

/// Shows no panel at the top from the next present on.
pub(crate) fn hide_top() {
    take_away(Place::Top);
}

fn parse_off_present_env(val: Option<&str>) -> bool {
    match val.map(str::trim) {
        None | Some("") => true,
        Some(v) => !matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"),
    }
}

/// `LARP_OVERLAY_OFF_PRESENT` (default on; `0`/`off` disables for A/B): builds
/// and rasterizes the corner performance panel on a dedicated worker thread so
/// `Host::present` never stalls ~15 ms on 4K refreshes.
pub(crate) fn off_present_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_off_present_env(std::env::var("LARP_OVERLAY_OFF_PRESENT").ok().as_deref());
        tracing::info!(on, "overlay: LARP_OVERLAY_OFF_PRESENT (default 1 = off-present worker thread, 0 = inline present)");
        on
    })
}

/// Runs `job` on the overlay's own thread in FIFO order, keeping panel build
/// and rasterization off the present thread ([`off_present_enabled`]). Falls
/// back to running inline if the thread cannot be spawned.
pub(crate) fn off_present(job: impl FnOnce() + Send + 'static) {
    type Job = Box<dyn FnOnce() + Send>;
    static TO: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Job>>>> = OnceLock::new();
    let to = TO.get_or_init(|| {
        let (to, from) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("larp overlay".into())
            .spawn(move || {
                for job in from {
                    job();
                }
            })
            .ok()
            .map(|_| Mutex::new(to))
    });
    let job: Job = Box::new(job);
    let job = match to {
        Some(to) => match to.lock().unwrap_or_else(|e| e.into_inner()).send(job) {
            Ok(()) => return,
            Err(e) => e.0,
        },
        None => job,
    };
    job();
}

/// The number of the panel currently shown at `place`, if one is set.
fn number_at(place: Place) -> Option<u64> {
    SLOTS[place as usize].panel.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|p| p.0)
}

/// Whether a panel is to be drawn.
pub(crate) fn shown() -> bool {
    SHOWN.load(Ordering::Acquire)
}

/// A cell of the grid before scaling: the smoothed glyph (10 x 18) and a
/// pixel of space on either side and below it.
const CELL_W: u32 = 12;
const GLYPH_H: u32 = 18;
/// Rows' heights before scaling, and the panel's margin.
const ROW_H: u32 = 26;
const TITLE_H: u32 = 34;
const RULE_H: u32 = 12;
const MARGIN: u32 = 20;

/// How a panel is drawn: the scale of its pixels, and its spacing before
/// scaling.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Look {
    /// Pixels of the picture for one before scaling; need not be whole.
    scale: f32,
    /// Around the rows, and between the panel's sides and its text.
    margin: u32,
    /// A plain row's height.
    row: u32,
    /// A line around the panel.
    border: bool,
}

impl Look {
    /// The settings menu's, at a whole scale.
    fn menu(scale: u32) -> Look {
        Look { scale: scale as f32, margin: MARGIN, row: ROW_H, border: true }
    }

    /// The corner panel's: closer set, with no line around it.
    fn corner(scale: f32) -> Look {
        Look { scale, margin: 12, row: 22, border: false }
    }

    /// A length before scaling, in the picture's pixels.
    fn px(&self, v: u32) -> u32 {
        (v as f32 * self.scale).round() as u32
    }
}

const BACKGROUND: [u8; 3] = [16, 18, 24];
const BORDER: [u8; 3] = [58, 74, 102];
const TITLE_BAND: [u8; 3] = [26, 32, 46];
const SELECTED_BAND: [u8; 3] = [36, 54, 86];
const RULE: [u8; 3] = [46, 54, 70];
const MARK: [u8; 3] = [238, 241, 246];

fn tone(tone: Tone) -> [u8; 3] {
    match tone {
        Tone::Heading => [238, 241, 246],
        Tone::Text => [214, 220, 230],
        Tone::Dim => [128, 138, 152],
        Tone::Value => [146, 210, 255],
        Tone::Fixed => [228, 182, 100],
        Tone::Now => [132, 204, 148],
        Tone::Later => [212, 170, 112],
        Tone::Rgb(colour) => colour,
    }
}

fn row_height(band: &Band, look: &Look) -> u32 {
    match band {
        Band::Title => TITLE_H,
        Band::Rule => RULE_H,
        Band::Bars(_) | Band::Head => 2 * look.row,
        Band::Meter { thick, .. } => u32::from(*thick) + 3,
        Band::Plain | Band::Selected => look.row,
    }
}

/// Where the first row starts before scaling: a title row against the
/// border, any other a margin below it.
fn top(panel: &Panel, look: &Look) -> u32 {
    if panel.rows.first().is_some_and(|r| r.band == Band::Title) { 1 } else { look.margin }
}

/// The panel's size in pixels before scaling.
fn size(panel: &Panel, look: &Look) -> (u32, u32) {
    let width = 2 * look.margin + u32::from(panel.columns) * CELL_W;
    let height = top(panel, look) + look.margin + panel.rows.iter().map(|r| row_height(&r.band, look)).sum::<u32>();
    (width, height)
}

/// The largest whole scale at which the menu's panel fits the output, from
/// one for each 1080 rows of it; 0 if it does not fit at 1.
fn scale(panel: &Panel, width: u32, height: u32) -> u32 {
    let (w, h) = size(panel, &Look::menu(1));
    let mut s = (height / 1080).max(1);
    while s > 0 && (w * s > width || h * s > height) {
        s -= 1;
    }
    s
}

/// A panel drawn: `width` x `height` pixels, RGB, rows top to bottom.
pub(crate) struct Picture {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<[u8; 3]>,
}

/// Draws `panel` as `look` has it. An edge is its place before scaling
/// times the look's scale, rounded to a pixel. A glyph's pixels are laid
/// over the picture by how much of each of the picture's they cover, so
/// text keeps its shape at a scale that is not whole; at a whole scale
/// every pixel is covered wholly or not at all.
fn raster(panel: &Panel, look: Look) -> Picture {
    let (w, h) = size(panel, &look);
    let px = |v: u32| look.px(v);
    let (width, height) = (px(w).max(1), px(h).max(1));
    let one = px(1).max(1);
    let mut pixels = vec![BACKGROUND; (width * height) as usize];
    let mut fill = |x0: u32, y0: u32, x1: u32, y1: u32, colour: [u8; 3]| {
        let (x0, x1) = (x0.min(width), x1.min(width));
        for y in y0..y1.min(height) {
            let row = (y * width) as usize;
            if x0 < x1 {
                pixels[row + x0 as usize..row + x1 as usize].fill(colour);
            }
        }
    };
    if look.border {
        fill(0, 0, width, one, BORDER);
        fill(0, height - one, width, height, BORDER);
        fill(0, 0, one, height, BORDER);
        fill(width - one, 0, width, height, BORDER);
    }
    let mut y = top(panel, &look);
    // Text, drawn once the bands are down: column, top before scaling, the
    // glyphs' size (1, or 2 for a head row's first span), text, colour.
    let mut texts: Vec<(u32, u32, u32, &str, [u8; 3])> = Vec::new();
    for row in &panel.rows {
        let rh = row_height(&row.band, &look);
        let (y0, y1) = (px(y), px(y + rh));
        match &row.band {
            Band::Title => fill(one, y0, width - one, y1, TITLE_BAND),
            Band::Selected => fill(px(look.margin / 2), y0, width - px(look.margin / 2), y1, SELECTED_BAND),
            Band::Rule => {
                let line = px(y + rh / 2);
                fill(px(look.margin), line, width - px(look.margin), line + one, RULE);
            }
            Band::Bars(bars) => {
                // A baseline, and the bars standing on it in slots of three
                // (two of bar, one of gap) before scaling.
                let (left, right) = (look.margin, w - look.margin);
                let base = y + rh - 1;
                fill(px(left), px(base), px(right), y1, RULE);
                let shown = bars.len().min(((right - left) / 3) as usize);
                let mut x = right - shown as u32 * 3;
                for &(tall, tone_of) in &bars[bars.len() - shown..] {
                    let bar = (u32::from(tall) * (rh - 2) / 255).max(u32::from(tall > 0));
                    fill(px(x), px(base - bar), px(x + 2), px(base), tone(tone_of));
                    x += 3;
                }
                y += rh;
                continue;
            }
            Band::Meter { parts, mark, thick } => {
                let (left, right) = (px(look.margin), px(w - look.margin));
                let (top, bottom) = (px(y + 1), px(y + 1 + u32::from(*thick)));
                let bottom = bottom.max(top + 1);
                fill(left, top, right, bottom, RULE);
                let along = |at: u64| left + (at * u64::from(right - left) / u64::from(u16::MAX)) as u32;
                let mut at = 0u64;
                for &(len, colour) in parts {
                    let next = (at + u64::from(len)).min(u64::from(u16::MAX));
                    fill(along(at), top, along(next), bottom, colour);
                    at = next;
                }
                if let Some(mark) = mark {
                    let x = along(u64::from(*mark)).min(right - one);
                    fill(x, y0, x + one, y1, MARK);
                }
                y += rh;
                continue;
            }
            Band::Plain | Band::Head => {}
        }
        // Glyphs sit in the middle of their row. In a head row the first
        // span's are twice the size and the others stand on its baseline (a
        // glyph's is 14 of its 18 rows down).
        let head = row.band == Band::Head;
        let first = y + rh.saturating_sub(GLYPH_H * if head { 2 } else { 1 }) / 2;
        for (n, span) in row.spans.iter().enumerate() {
            let (big, at) = match (head, n) {
                (true, 0) => (2, first),
                (true, _) => (1, first + 14),
                (false, _) => (1, first),
            };
            texts.push((u32::from(span.column), at, big, span.text.as_str(), tone(span.tone)));
        }
        y += rh;
    }
    let is_zh_tw = larp_core::i18n::language() == "zh-TW";
    for (column, top, big, text, colour) in texts {
        let mut col = column;
        for c in text.chars() {
            let cw = larp_core::i18n::char_width(c) as u32 * big;
            if col + cw > u32::from(panel.columns) {
                break;
            }
            if c == ' ' {
                col += cw;
                continue;
            }
            if c.is_ascii() {
                let glyph = font::glyph(c);
                let left = look.margin + col * CELL_W + big;
                // The picture's pixels for one of the glyph's.
                let k = look.scale * big as f32;
                let (x0, y0) = (px(left), px(top));
                let x1 = px(left + glyph[0].len() as u32 * big).min(width);
                let y1 = px(top + GLYPH_H * big).min(height);
                for y in y0..y1 {
                    let (v0, v1) = ((y - y0) as f32 / k, (y + 1 - y0) as f32 / k);
                    for x in x0..x1 {
                        let (u0, u1) = ((x - x0) as f32 / k, (x + 1 - x0) as f32 / k);
                        let mut cover = 0.0f32;
                        for gy in (v0 as usize)..glyph.len().min(v1.ceil() as usize) {
                            let tall = v1.min(gy as f32 + 1.0) - v0.max(gy as f32);
                            for gx in (u0 as usize)..glyph[gy].len().min(u1.ceil() as usize) {
                                if glyph[gy][gx] {
                                    cover += tall * (u1.min(gx as f32 + 1.0) - u0.max(gx as f32));
                                }
                            }
                        }
                        let cover = (cover / ((u1 - u0) * (v1 - v0))).clamp(0.0, 1.0);
                        if cover > 0.0 {
                            let at = (y * width + x) as usize;
                            let under = pixels[at];
                            pixels[at] = std::array::from_fn(|n| {
                                (f32::from(under[n]) + (f32::from(colour[n]) - f32::from(under[n])) * cover).round() as u8
                            });
                        }
                    }
                }
            } else {
                let left = look.margin + col * CELL_W;
                let (x0, y0) = (px(left), px(top));
                let cell_w_px = px(cw * CELL_W).max(1);
                let cell_h_px = px(GLYPH_H * big).max(1);
                if let Some(mask) = font::rasterize_unicode(c, cell_w_px, cell_h_px, is_zh_tw) {
                    let x1 = (x0 + cell_w_px).min(width);
                    let y1 = (y0 + cell_h_px).min(height);
                    for y in y0..y1 {
                        let my = (y - y0) as usize;
                        for x in x0..x1 {
                            let mx = (x - x0) as usize;
                            let alpha = mask[my * cell_w_px as usize + mx];
                            if alpha > 0 {
                                let cover = f32::from(alpha) / 255.0;
                                let at = (y * width + x) as usize;
                                let under = pixels[at];
                                pixels[at] = std::array::from_fn(|n| {
                                    (f32::from(under[n]) + (f32::from(colour[n]) - f32::from(under[n])) * cover).round()
                                        as u8
                                });
                            }
                        }
                    }
                }
            }
            col += cw;
        }
    }
    Picture {
        width,
        height,
        pixels,
    }
}

/// How a back buffer's texel is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Texel {
    Rgba8,
    Bgra8,
    Rgb10a2,
    /// Four half floats; the colours are made linear.
    Rgba16f,
}

impl Texel {
    pub(crate) fn bytes(self) -> usize {
        if self == Texel::Rgba16f { 8 } else { 4 }
    }
}

/// An f32 in [0, 1] as an IEEE half (normal values and zero only).
fn half(v: f32) -> u16 {
    if v <= 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    if exp <= 0 {
        return 0;
    }
    ((exp as u16) << 10) | ((bits >> 13) & 0x3FF) as u16
}

/// Writes `picture` into `to`, rows `pitch` bytes apart, as `texel`s.
/// The colours are display values: stored as they are in the eight- and
/// ten-bit formats (which the title's frame fills with display values),
/// made linear for the float one.
///
/// # Safety
/// `to` must be writable for `pitch * picture.height` bytes, and `pitch`
/// at least `picture.width * texel.bytes()`.
pub(crate) unsafe fn encode(picture: &Picture, texel: Texel, to: *mut u8, pitch: usize) {
    let linear = |v: u8| {
        let c = f32::from(v) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    for y in 0..picture.height as usize {
        let row = &picture.pixels[y * picture.width as usize..(y + 1) * picture.width as usize];
        // SAFETY: inside the caller's rows.
        let out = unsafe { to.add(y * pitch) };
        for (x, &[r, g, b]) in row.iter().enumerate() {
            // SAFETY: as above; `x` is below the width.
            unsafe {
                match texel {
                    Texel::Rgba8 => out
                        .add(4 * x)
                        .cast::<[u8; 4]>()
                        .write_unaligned([r, g, b, 255]),
                    Texel::Bgra8 => out
                        .add(4 * x)
                        .cast::<[u8; 4]>()
                        .write_unaligned([b, g, r, 255]),
                    Texel::Rgb10a2 => {
                        let ten = |v: u8| u32::from(v) * 1023 / 255;
                        let v = ten(r) | ten(g) << 10 | ten(b) << 20 | 3 << 30;
                        out.add(4 * x).cast::<u32>().write_unaligned(v);
                    }
                    Texel::Rgba16f => {
                        let v = [half(linear(r)), half(linear(g)), half(linear(b)), half(1.0)];
                        out.add(8 * x).cast::<[u16; 4]>().write_unaligned(v);
                    }
                }
            }
        }
    }
}

/// The panel to draw at `place`: its number, its picture and the look it
/// was drawn with (`look_of` gives it, or none if the panel does not fit),
/// unless it is the one numbered `drawn`. Drawn outside the place's lock,
/// which [`show`] takes.
fn picture(place: Place, drawn: u64, draw: impl FnOnce(&Panel) -> Option<(Picture, u32)>) -> Option<(u64, Picture, u32)> {
    let (number, panel) = {
        let panel = SLOTS[place as usize].panel.lock().unwrap_or_else(|e| e.into_inner());
        let (number, panel) = panel.as_ref()?;
        if *number == drawn {
            return None;
        }
        (*number, panel.clone())
    };
    let (picture, inset) = draw(&panel)?;
    Some((number, picture, inset))
}

/// `picture` made `fx` as wide and `fy` as high, each pixel the mean of what it covers:
/// the window stretches the swap chain's buffer to another shape (a monitor wider than
/// 16:9), and the title's picture is drawn narrower to make up for it
/// (`planes::aspect_viewport`); so is a panel, or the window would stretch it.
fn squeeze(picture: Picture, fx: f32, fy: f32) -> Picture {
    let (w, h) = (picture.width as usize, picture.height as usize);
    let nw = ((w as f32 * fx).round() as usize).clamp(1, w.max(1));
    let nh = ((h as f32 * fy).round() as usize).clamp(1, h.max(1));
    if nw == w && nh == h {
        return picture;
    }
    // Each of `to` taking the mean of the `from` it covers, along one axis.
    fn weights(from: usize, to: usize) -> Vec<Vec<(usize, f32)>> {
        let step = from as f32 / to as f32;
        (0..to)
            .map(|i| {
                let (a, b) = (i as f32 * step, (i + 1) as f32 * step);
                (a.floor() as usize..(b.ceil() as usize).min(from))
                    .map(|j| (j, ((j + 1) as f32).min(b) - (j as f32).max(a)))
                    .filter(|&(_, wt)| wt > 0.0)
                    .map(|(j, wt)| (j, wt / step))
                    .collect()
            })
            .collect()
    }
    let (wx, wy) = (weights(w, nw), weights(h, nh));
    let mut across = vec![[0f32; 3]; nw * h];
    for y in 0..h {
        for (x, taps) in wx.iter().enumerate() {
            let mut sum = [0f32; 3];
            for &(j, wt) in taps {
                let p = picture.pixels[y * w + j];
                for n in 0..3 {
                    sum[n] += f32::from(p[n]) * wt;
                }
            }
            across[y * nw + x] = sum;
        }
    }
    let mut pixels = vec![[0u8; 3]; nw * nh];
    for (y, taps) in wy.iter().enumerate() {
        for x in 0..nw {
            let mut sum = [0f32; 3];
            for &(j, wt) in taps {
                let p = across[j * nw + x];
                for n in 0..3 {
                    sum[n] += p[n] * wt;
                }
            }
            pixels[y * nw + x] = sum.map(|v| v.round().clamp(0.0, 255.0) as u8);
        }
    }
    Picture { width: nw as u32, height: nh as u32, pixels }
}

/// How much narrower (or lower) a panel is drawn on an output `width` x `height`, so that
/// the window's stretch gives it back its shape, in 4096ths: `(4096, 4096)` when the
/// window has the buffer's shape.
fn squeeze_of(width: u32, height: u32) -> (u32, u32) {
    match crate::planes::aspect_viewport([width, height]) {
        Some(vp) if width > 0 && height > 0 => (
            ((vp.Width / width as f32) * 4096.0).round().clamp(256.0, 4096.0) as u32,
            ((vp.Height / height as f32) * 4096.0).round().clamp(256.0, 4096.0) as u32,
        ),
        _ => (4096, 4096),
    }
}

pub(crate) use copy::{cycle_corner_scale, record};

/// Preset corner/perf overlay scales cycled live with `Shift+F9`.
const PERF_SCALE_PRESETS: [f32; 4] = [0.75, 1.5, 2.0, 2.5];
const PRESET_UNSET: u32 = u32::MAX;

/// User-cycled preset index (`PRESET_UNSET` while auto or env override is active).
static CORNER_SCALE_PRESET: AtomicU32 = AtomicU32::new(PRESET_UNSET);
/// Last active corner scale bits, so the first `Shift+F9` steps cleanly to the
/// next larger preset from the current effective scale.
static LAST_CORNER_SCALE: AtomicU32 = AtomicU32::new(0);

fn parse_perf_overlay_scale(raw: Option<&str>) -> Option<f32> {
    let parsed = raw?.trim().parse::<f32>().ok()?;
    (parsed.is_finite() && parsed > 0.0).then(|| parsed.clamp(0.5, 4.0))
}

fn env_perf_overlay_scale() -> Option<f32> {
    static ENV: OnceLock<Option<f32>> = OnceLock::new();
    *ENV.get_or_init(|| {
        let scale = parse_perf_overlay_scale(std::env::var("LARP_PERF_OVERLAY_SCALE").ok().as_deref());
        if let Some(s) = scale {
            tracing::info!(scale = s, "perf overlay: scale overridden by LARP_PERF_OVERLAY_SCALE");
        }
        scale
    })
}

/// Computes the corner/perf overlay scale in `0.5..=4.0`:
/// 1. Live `Shift+F9` preset override (`cycle_override`) takes precedence;
/// 2. Else `LARP_PERF_OVERLAY_SCALE` (`env_override`);
/// 3. Else automatic scaling: on high-res displays (`back_height >= 1440`)
///    reporting unscaled 96 DPI (typical under Wine/Proton on 4K), scale
///    proportionally from 1080p (`(back_height / 1080) * 0.75`, giving `1.5x`
///    at 2160p and `1.0x` at 1440p); otherwise follow monitor DPI and stretch.
fn compute_corner_scale(
    back_height: u32,
    dpi: u32,
    client_height: u32,
    env_override: Option<f32>,
    cycle_override: Option<f32>,
) -> f32 {
    if let Some(scale) = cycle_override {
        return scale.clamp(0.5, 4.0);
    }
    if let Some(scale) = env_override {
        return scale.clamp(0.5, 4.0);
    }
    const AT_96_DPI: f32 = 0.75;
    let raw = if back_height >= 1440 && dpi <= 96 {
        (back_height as f32 / 1080.0) * AT_96_DPI
    } else {
        let stretch = if client_height > 0 { back_height as f32 / client_height as f32 } else { 1.0 };
        dpi as f32 / 96.0 * AT_96_DPI * stretch
    };
    ((raw * 8.0).round() / 8.0).clamp(0.5, 4.0)
}

/// Picks the next preset index for `Shift+F9`, starting cleanly after the
/// currently active scale when no preset was chosen yet.
fn next_scale_preset(current_preset: u32, current_scale: f32) -> usize {
    if (current_preset as usize) < PERF_SCALE_PRESETS.len() {
        (current_preset as usize + 1) % PERF_SCALE_PRESETS.len()
    } else {
        PERF_SCALE_PRESETS
            .iter()
            .position(|&p| p > current_scale + 0.05)
            .unwrap_or(0)
    }
}

/// The copy of the drawn panel into the back buffer (D3D12).
mod copy {
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    use super::{
        CORNER_SCALE_PRESET, LAST_CORNER_SCALE, Look, PERF_SCALE_PRESETS, PLACES, Panel, Picture, Place, SLOTS, Texel,
        compute_corner_scale, encode, env_perf_overlay_scale, next_scale_preset, number_at, off_present,
        off_present_enabled, picture, raster, scale, size, squeeze, squeeze_of,
    };

    /// A place's drawn panel: an upload buffer laid out as a texture of the
    /// back buffer's format, for one output, and the number of the panel in
    /// it. A changed panel is drawn into a new buffer; the one before lives
    /// on with the lists that copy from it.
    struct Drawn {
        output: (u32, u32, i32, (u32, u32), u32),
        buffer: Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        number: u64,
        /// How far the picture stands in from the output's edges (the
        /// corner's panel).
        inset: u32,
    }

    /// Between the corner's panel and the output's edges, before scaling.
    const CORNER_INSET: u32 = 16;

    /// Cycles the corner/perf overlay scale live through `0.75x / 1.5x / 2.0x / 2.5x`.
    /// Because `Drawn::output` keys on the active scale bits, the next present
    /// immediately re-rasterizes the panel without toggling its visibility.
    pub(crate) fn cycle_corner_scale() -> f32 {
        let cur_preset = CORNER_SCALE_PRESET.load(Ordering::Acquire);
        let last_bits = LAST_CORNER_SCALE.load(Ordering::Acquire);
        let cur_scale = if last_bits != 0 {
            f32::from_bits(last_bits)
        } else {
            env_perf_overlay_scale().unwrap_or(0.75)
        };
        let next = next_scale_preset(cur_preset, cur_scale);
        CORNER_SCALE_PRESET.store(next as u32, Ordering::Release);
        let scale = PERF_SCALE_PRESETS[next];
        LAST_CORNER_SCALE.store(scale.to_bits(), Ordering::Release);
        tracing::info!(scale, "perf overlay: scale cycled (Shift+F9)");
        scale
    }

    /// The scale the corner's panel is drawn at.
    fn corner_scale(back_height: u32) -> f32 {
        let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, back_height));
        let preset = CORNER_SCALE_PRESET.load(Ordering::Acquire);
        let cycle_override = PERF_SCALE_PRESETS.get(preset as usize).copied();
        let scale = compute_corner_scale(
            back_height,
            dpi,
            client_height,
            env_perf_overlay_scale(),
            cycle_override,
        );
        LAST_CORNER_SCALE.store(scale.to_bits(), Ordering::Release);
        scale
    }

    static DRAWN: [Mutex<Option<Drawn>>; 3] = [const { Mutex::new(None) }; 3];

    /// A pre-rasterized and format-encoded panel built on the overlay worker
    /// thread for `output`, waiting for the present thread to upload.
    struct Ready {
        output: (u32, u32, i32, (u32, u32), u32),
        number: u64,
        width: u32,
        height: u32,
        inset: u32,
        encoded: Vec<u8>,
    }

    static READY: [Mutex<Option<Ready>>; 3] = [const { Mutex::new(None) }; 3];
    /// Whether the overlay worker thread is currently rasterizing this place.
    static MAKING: [std::sync::atomic::AtomicBool; 3] = [const { std::sync::atomic::AtomicBool::new(false) }; 3];

    struct ClearMaking(usize);
    impl Drop for ClearMaking {
        fn drop(&mut self) {
            MAKING[self.0].store(false, Ordering::Release);
        }
    }

    fn draw_panel(
        place: Place,
        panel: &Panel,
        width: u32,
        height: u32,
        (fx, fy): (f32, f32),
        active_corner_scale: f32,
    ) -> Option<(Picture, u32)> {
        let (picture, inset) = match place {
            Place::Middle => {
                let s = scale(panel, width, height);
                (s > 0).then_some(())?;
                (raster(panel, Look::menu(s)), 0)
            }
            Place::Corner | Place::Top => {
                let look = Look::corner(active_corner_scale);
                let (w, h) = size(panel, &look);
                (look.px(w + 2 * CORNER_INSET) <= width && look.px(h + 2 * CORNER_INSET) <= height).then_some(())?;
                (raster(panel, look), look.px(CORNER_INSET))
            }
        };
        Some((squeeze(picture, fx, fy), inset))
    }

    fn texel(format: DXGI_FORMAT) -> Option<Texel> {
        Some(match format {
            DXGI_FORMAT_R8G8B8A8_UNORM => Texel::Rgba8,
            DXGI_FORMAT_B8G8R8A8_UNORM => Texel::Bgra8,
            DXGI_FORMAT_R10G10B10A2_UNORM => Texel::Rgb10a2,
            DXGI_FORMAT_R16G16B16A16_FLOAT => Texel::Rgba16f,
            _ => return None,
        })
    }

    /// Records into `list` the copies of the panels shown into `back` (in
    /// the copy-destination state, `width` x `height` of `format`), drawing
    /// a panel first if it changed. Returns the buffers copied from, which
    /// the caller keeps until the list has run; `None` if nothing was
    /// recorded.
    pub(crate) fn record(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
    ) -> Option<Vec<ID3D12Resource>> {
        let texel = texel(format)?;
        let buffers: Vec<ID3D12Resource> = PLACES
            .iter()
            .filter(|&&place| SLOTS[place as usize].shown.load(std::sync::atomic::Ordering::Acquire))
            .filter_map(|&place| record_one(host, list, back, format, texel, width, height, place))
            .collect();
        (!buffers.is_empty()).then_some(buffers)
    }

    /// [`record`] for the panel at `place`.
    #[allow(clippy::too_many_arguments)]
    fn record_one(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        texel: Texel,
        width: u32,
        height: u32,
        place: Place,
    ) -> Option<ID3D12Resource> {
        let mut drawn = DRAWN[place as usize].lock().unwrap_or_else(|e| e.into_inner());
        let sq = squeeze_of(width, height);
        let active_corner_scale = match place {
            Place::Middle => 0.0,
            Place::Corner | Place::Top => corner_scale(height),
        };
        let output = (width, height, format.0, sq, active_corner_scale.to_bits());
        if drawn.as_ref().is_some_and(|d| d.output != output) {
            *drawn = None;
        }
        let d = drawn.get_or_insert_with(|| Drawn { output, buffer: None, number: 0, inset: 0 });
        let (fx, fy) = (sq.0 as f32 / 4096.0, sq.1 as f32 / 4096.0);
        let pitch_of = move |w: u32| {
            (w as u64 * texel.bytes() as u64).next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT))
        };
        // The corner's performance panel refreshes every 250 ms; rasterize and
        // encode it on the overlay worker thread so `Host::present` never stalls.
        let made: Option<(u64, u32, u32, u32, Option<Picture>, Option<Vec<u8>>)> =
            if place == Place::Corner && off_present_enabled() {
                let ready = {
                    let mut slot = READY[place as usize].lock().unwrap_or_else(|e| e.into_inner());
                    match slot.take() {
                        Some(r) if r.output == output && r.number > d.number => Some(r),
                        Some(r) if r.output == output => {
                            *slot = Some(r);
                            None
                        }
                        _ => None,
                    }
                };
                let have = ready.as_ref().map_or(d.number, |r| r.number);
                if number_at(place).is_some_and(|n| n != have)
                    && !MAKING[place as usize].swap(true, Ordering::AcqRel)
                {
                    off_present(move || {
                        let _clear = ClearMaking(place as usize);
                        let built = picture(place, 0, |p| {
                            draw_panel(place, p, width, height, (fx, fy), active_corner_scale)
                        });
                        if let Some((number, pic, inset)) = built {
                            let pitch = pitch_of(pic.width);
                            let mut encoded = vec![0u8; (pitch * u64::from(pic.height)) as usize];
                            // SAFETY: `encoded` is `pitch` bytes a row for `pic.height` rows.
                            unsafe { encode(&pic, texel, encoded.as_mut_ptr(), pitch as usize) };
                            *READY[place as usize].lock().unwrap_or_else(|e| e.into_inner()) = Some(Ready {
                                output,
                                number,
                                width: pic.width,
                                height: pic.height,
                                inset,
                                encoded,
                            });
                        }
                    });
                }
                ready.map(|r| (r.number, r.width, r.height, r.inset, None, Some(r.encoded)))
            } else {
                picture(place, d.number, |p| {
                    draw_panel(place, p, width, height, (fx, fy), active_corner_scale)
                })
                .map(|(number, pic, inset)| (number, pic.width, pic.height, inset, Some(pic), None))
            };
        if let Some((number, pic_w, pic_h, inset, pic, encoded)) = made {
            let pitch = pitch_of(pic_w);
            let total = pitch * u64::from(pic_h);
            let (resource, data) = host.upload_buffer(crate::hostmem::Pool::Upload, total)?;
            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: format,
                    Width: pic_w,
                    Height: pic_h,
                    Depth: 1,
                    RowPitch: pitch as u32,
                },
            };
            match (encoded.filter(|e| e.len() as u64 == total), pic) {
                // SAFETY: `data` is mapped upload memory of `total` bytes; `e` was
                // encoded at this exact pitch on the overlay worker thread.
                (Some(e), _) => unsafe { std::ptr::copy_nonoverlapping(e.as_ptr(), data, e.len()) },
                // SAFETY: `data` is mapped upload memory of `pitch * pic.height` bytes.
                (None, Some(pic)) => unsafe { encode(&pic, texel, data, pitch as usize) },
                (None, None) => return None,
            }
            d.buffer = Some((resource, footprint));
            d.number = number;
            d.inset = inset;
        }
        let (buffer, footprint) = d.buffer.as_ref()?;
        let f = footprint.Footprint;
        let inset = d.inset;
        if f.Width + inset > width || f.Height + inset > height {
            return None;
        }
        let (x, y) = match place {
            Place::Middle => ((width - f.Width) / 2, (height - f.Height) / 2),
            Place::Corner => (inset, inset),
            Place::Top => ((width - f.Width) / 2, inset),
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(back) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list; the back buffer is a copy destination and
        // holds the footprint at (x, y); the caller keeps the buffer until
        // the list has run.
        unsafe { list.CopyTextureRegion(&to, x, y, 0, &from, None) };
        Some(buffer.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_corner_scale_auto_scales_high_res_unscaled_dpi() {
        // 4K under Wine/Proton (96 DPI) defaults to 1.5x instead of tiny 0.75x.
        assert_eq!(compute_corner_scale(2160, 96, 2160, None, None), 1.5);
        // 1440p at 96 DPI scales to 1.0x.
        assert_eq!(compute_corner_scale(1440, 96, 1440, None, None), 1.0);
        // 1080p at 96 DPI keeps classic 0.75x.
        assert_eq!(compute_corner_scale(1080, 96, 1080, None, None), 0.75);
        // Windows with explicit 150% DPI (144) keeps DPI formula: 144/96 * 0.75 = 1.125.
        assert_eq!(compute_corner_scale(2160, 144, 2160, None, None), 1.125);
        // Env override wins over auto and clamps to 0.5..=4.0.
        assert_eq!(compute_corner_scale(2160, 96, 2160, Some(2.0), None), 2.0);
        assert_eq!(compute_corner_scale(2160, 96, 2160, Some(9.0), None), 4.0);
        assert_eq!(compute_corner_scale(2160, 96, 2160, Some(0.1), None), 0.5);
        // Live Shift+F9 cycle override wins over env and auto.
        assert_eq!(compute_corner_scale(2160, 96, 2160, Some(2.0), Some(2.5)), 2.5);
    }

    #[test]
    fn parse_perf_overlay_scale_validates_and_clamps() {
        assert_eq!(parse_perf_overlay_scale(None), None);
        assert_eq!(parse_perf_overlay_scale(Some("")), None);
        assert_eq!(parse_perf_overlay_scale(Some("abc")), None);
        assert_eq!(parse_perf_overlay_scale(Some("0")), None);
        assert_eq!(parse_perf_overlay_scale(Some("-1.5")), None);
        assert_eq!(parse_perf_overlay_scale(Some("NaN")), None);
        assert_eq!(parse_perf_overlay_scale(Some("inf")), None);
        assert_eq!(parse_perf_overlay_scale(Some("0.2")), Some(0.5));
        assert_eq!(parse_perf_overlay_scale(Some(" 1.75 ")), Some(1.75));
        assert_eq!(parse_perf_overlay_scale(Some("6.0")), Some(4.0));
    }

    #[test]
    fn next_scale_preset_steps_from_effective_scale_and_wraps() {
        // From 4K default 1.5x -> first Shift+F9 jumps to 2.0x (index 2).
        assert_eq!(next_scale_preset(PRESET_UNSET, 1.5), 2);
        assert_eq!(PERF_SCALE_PRESETS[2], 2.0);
        // From 2.0x -> 2.5x (index 3) -> wraps to 0.75x (index 0) -> 1.5x (index 1).
        assert_eq!(next_scale_preset(2, 2.0), 3);
        assert_eq!(next_scale_preset(3, 2.5), 0);
        assert_eq!(next_scale_preset(0, 0.75), 1);
        assert_eq!(next_scale_preset(1, 1.5), 2);
        // From 1080p default 0.75x -> first Shift+F9 jumps to 1.5x (index 1).
        assert_eq!(next_scale_preset(PRESET_UNSET, 0.75), 1);
        // From >= 2.5x env override -> wraps to 0.75x (index 0).
        assert_eq!(next_scale_preset(PRESET_UNSET, 2.5), 0);
    }

    #[test]
    fn off_present_env_and_fifo_worker_thread() {
        assert!(parse_off_present_env(None));
        assert!(parse_off_present_env(Some("")));
        assert!(parse_off_present_env(Some("1")));
        assert!(parse_off_present_env(Some("on")));
        assert!(!parse_off_present_env(Some("0")));
        assert!(!parse_off_present_env(Some("off")));
        assert!(!parse_off_present_env(Some("FALSE")));
        assert!(!parse_off_present_env(Some("no")));

        let (to, from) = std::sync::mpsc::channel();
        let here = std::thread::current().id();
        for i in 0..50usize {
            let to = to.clone();
            off_present(move || to.send((i, std::thread::current().id())).expect("receiver alive"));
        }
        let got: Vec<_> = (0..50)
            .map(|_| from.recv_timeout(std::time::Duration::from_secs(5)).expect("a job ran"))
            .collect();
        assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), (0..50).collect::<Vec<_>>());
        assert!(got.iter().all(|g| g.1 != here));
    }
}
