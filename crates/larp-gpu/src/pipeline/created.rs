//! Every pipeline the title creates, kept on disk as the title described
//! it with the containers of its shaders, so that the next start can make
//! the host pipeline of each before the title creates it (`make::listed`).
//!
//! The title creates its whole set while it loads, the same in every run:
//! some 60,000 in its first seconds, before its menu (54,474 vertex and
//! pixel pipelines, its 2,682 compute, 2,829 with a mesh stage), and some
//! 23,500 after the start is pressed, about 23 s before its world's first
//! frame (21,984 of them with a mesh stage: the world's materials); tens
//! more in minutes of play. It never says which of
//! them a place in the world draws with: its own are precompiled, so it
//! creates every permutation and binds what it needs. Compiled anew the
//! second batch takes minutes (3.5 of them on 32 threads) and
//! the title gives it 23 seconds; with this list they are compiled while
//! the menu shows.
//!
//! A record is one creation: its shaders by stage and container hash, then
//! the subobjects of its stream that the graphics state reads
//! (`GraphicsState::read`), as the title passed them, with an input
//! layout's elements and names written out in place of its pointers. A
//! record replayed goes through the same reading as the title's call, so
//! the list outlives a change to how those subobjects are read, and a
//! change to the translator. A subobject type the reading newly takes is
//! not in the records written before: the runs after such a change list
//! those creations again, and the files are then to be deleted for a run
//! to write anew.
//!
//! Three files beside the pipelines' blobs. [`FILE`]: [`TAG`], then each record
//! behind its length. [`SHADERS_FILE`]: the containers the records name.
//! [`QUADS_FILE`]: the keys of the pipelines a draw asked a quad mask
//! variant of, which the title says only at the draw ([`note_quad`]). A
//! run appends what the files lack; creations are told apart by the key a
//! title pipeline has across runs (`make::key_of`: the title's bytes can
//! differ in their padding). The creating thread only puts its record
//! aside ([`note`]); the files are read and written by whoever saves
//! ([`save`]: the blobs' writer, and the end). A run's first save reads the files whole
//! and works out every record's key, on the saving thread. A file's
//! reading ends at the first record that does not read (one a kill cut
//! short), and the next append writes over it.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::io::{BufReader, Read as _, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::PCSTR;

use super::Shader;
use super::host::GraphicsState;

const FILE: &str = "created-pipelines.bin";
const TAG: &[u8; 8] = b"VICPSOS1";
/// The containers of the listed creations' shaders, each behind its length.
const SHADERS_FILE: &str = "created-shaders.bin";
const SHADERS_TAG: &[u8; 8] = b"VICPSHD1";
/// The keys of the pipelines a draw asked a quad mask variant of, a line each.
const QUADS_FILE: &str = "quad-pipelines.txt";

/// The stages a record names, by their number in it.
const STAGES: [&str; 8] = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];

/// The input layout's subobject type: the one whose data is pointers.
const INPUT_LAYOUT: u32 = 12;

/// One creation, taken down while the title's description is read.
pub(crate) struct Record {
    /// Per shader: its stage's number, then its container hash.
    shaders: Vec<u8>,
    count: u8,
    /// The subobjects of a stream, each as its type, its length and its
    /// data; `None` for a description that is no stream.
    state: Option<Vec<u8>>,
}

impl Record {
    pub(crate) fn new(stream: bool) -> Record {
        Record { shaders: Vec::new(), count: 0, state: stream.then(Vec::new) }
    }

    pub(crate) fn shader(&mut self, s: &Shader) {
        let (Some(stage), Ok(hash)) = (STAGES.iter().position(|&n| n == s.stage), u64::from_str_radix(&s.hash, 16))
        else {
            return;
        };
        self.shaders.push(stage as u8);
        self.shaders.extend_from_slice(&hash.to_le_bytes());
        self.count += 1;
    }

    /// Takes down a subobject the graphics state read.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`, `size` bytes long.
    pub(crate) unsafe fn subobject(&mut self, kind: u32, at: *const u8, size: usize) {
        let Some(state) = &mut self.state else { return };
        let mut data = Vec::new();
        if kind == INPUT_LAYOUT {
            // SAFETY: an input layout's description lies at +8; its
            // elements and their names are the title's, alive for the call.
            unsafe {
                let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                if layout.pInputElementDescs.is_null() {
                    return;
                }
                let elements = std::slice::from_raw_parts(layout.pInputElementDescs, layout.NumElements as usize);
                data.extend_from_slice(&layout.NumElements.to_le_bytes());
                for e in elements {
                    let name = CStr::from_ptr(e.SemanticName.0.cast()).to_bytes();
                    data.extend_from_slice(&(name.len() as u32).to_le_bytes());
                    data.extend_from_slice(name);
                    for field in [
                        e.SemanticIndex,
                        e.Format.0 as u32,
                        e.InputSlot,
                        e.AlignedByteOffset,
                        e.InputSlotClass.0 as u32,
                        e.InstanceDataStepRate,
                    ] {
                        data.extend_from_slice(&field.to_le_bytes());
                    }
                }
            }
        } else {
            // SAFETY: the caller's subobject; its data begins at +4.
            data.extend_from_slice(unsafe { std::slice::from_raw_parts(at.add(4), size.saturating_sub(4)) });
        }
        state.extend_from_slice(&kind.to_le_bytes());
        state.extend_from_slice(&(data.len() as u32).to_le_bytes());
        state.extend_from_slice(&data);
    }

    fn body(&self) -> Vec<u8> {
        let mut body = vec![self.count];
        body.extend_from_slice(&self.shaders);
        body.push(u8::from(self.state.is_some()));
        body.extend_from_slice(self.state.as_deref().unwrap_or_default());
        body
    }
}

/// This run's creations: their keys and their shaders' hashes, and what
/// of them is not looked up in the files yet (records by key, containers
/// by hash); and the pipelines a draw asked a quad mask variant of.
#[derive(Default)]
struct Noted {
    keys: HashSet<String>,
    fresh: Vec<(String, Vec<u8>)>,
    shaders: HashSet<String>,
    fresh_shaders: Vec<(String, Arc<Shader>)>,
    quads: HashSet<String>,
    fresh_quads: Vec<String>,
}

static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

/// The title created the pipeline with `key`, described by `record`, of
/// `shaders`: put aside for the next save, with the containers of its
/// shaders, if this run has not seen the key. Nothing is kept without a
/// cache folder.
pub(crate) fn note(key: &str, record: &Record, shaders: &[Arc<Shader>]) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Noted::default);
    if noted.keys.insert(key.to_owned()) {
        noted.fresh.push((key.to_owned(), record.body()));
        for s in shaders {
            if noted.shaders.insert(s.hash.clone()) {
                noted.fresh_shaders.push((s.hash.clone(), Arc::clone(s)));
            }
        }
    }
}

/// A draw asked for the quad mask variant of the pipeline with `key`.
pub(crate) fn note_quad(key: &str) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Noted::default);
    if noted.quads.insert(key.to_owned()) {
        noted.fresh_quads.push(key.to_owned());
    }
}

/// Whether anything waits for a save.
pub(crate) fn waiting() -> bool {
    NOTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|n| !n.fresh.is_empty() || !n.fresh_shaders.is_empty() || !n.fresh_quads.is_empty())
}

/// The files as the saves of this run know them: the keys of the list's
/// records, the hashes of the stored containers, each file's length up to
/// its last whole record, and the pipelines with a quad mask variant.
struct Disk {
    keys: HashSet<String>,
    whole: u64,
    shaders: HashSet<String>,
    shaders_whole: u64,
    quads: HashSet<String>,
}

static DISK: Mutex<Option<Disk>> = Mutex::new(None);

/// Writes `bodies`, each behind its length, at `whole` of the file at
/// `path` (behind `tag` in a new file); the file's length then.
fn append(path: &Path, whole: u64, tag: &[u8; 8], bodies: &[(String, Vec<u8>)]) -> std::io::Result<u64> {
    let mut out = Vec::new();
    if whole == 0 {
        out.extend_from_slice(tag);
    }
    for (_, body) in bodies {
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
    }
    let mut file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
    file.set_len(whole)?;
    file.seek(SeekFrom::End(0))?;
    file.write_all(&out)?;
    file.sync_data()?;
    Ok(whole + out.len() as u64)
}

/// Appends what was put aside and the files lack: the containers first,
/// so that the list names no shader the store has not. How many creations
/// it wrote and how many the list holds then; `None` with no cache folder
/// or nothing put aside. What a failed write leaves unwritten is put aside
/// again.
pub(crate) fn save() -> Option<std::io::Result<(usize, usize)>> {
    let dir = super::blobs::dir()?;
    // Held over the writes: one save at a time.
    let mut disk = DISK.lock().unwrap_or_else(|e| e.into_inner());
    let (fresh, fresh_shaders, fresh_quads) = {
        let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
        let noted = noted.as_mut()?;
        (
            std::mem::take(&mut noted.fresh),
            std::mem::take(&mut noted.fresh_shaders),
            std::mem::take(&mut noted.fresh_quads),
        )
    };
    if fresh.is_empty() && fresh_shaders.is_empty() && fresh_quads.is_empty() {
        return None;
    }
    let disk = disk.get_or_insert_with(|| {
        let (records, whole) = parse(&std::fs::read(dir.join(FILE)).unwrap_or_default());
        let mut shaders = HashSet::new();
        let shaders_whole = visit_shaders(&std::fs::read(dir.join(SHADERS_FILE)).unwrap_or_default(), |hash, _| {
            shaders.insert(hash.to_hex()[..16].to_owned());
        });
        Disk {
            keys: records.iter().map(Listed::key).collect(),
            whole,
            shaders,
            shaders_whole,
            quads: quads(),
        }
    });
    let (to_append, already_persisted): (Vec<_>, Vec<_>) =
        fresh_shaders.into_iter().partition(|(hash, _)| !disk.shaders.contains(hash));
    for (_, s) in already_persisted {
        s.mark_persisted();
    }
    let new: Vec<_> = fresh.into_iter().filter(|(key, _)| !disk.keys.contains(key)).collect();
    let new_quads: Vec<_> = fresh_quads.into_iter().filter(|key| !disk.quads.contains(key)).collect();
    let put_back = |new_shaders: Vec<(String, Arc<Shader>)>, new, new_quads: Vec<String>| {
        if let Some(noted) = NOTED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            noted.fresh_shaders.extend(new_shaders);
            noted.fresh.extend::<Vec<_>>(new);
            noted.fresh_quads.extend(new_quads);
        }
    };
    if !to_append.is_empty() {
        let mut serialized = Vec::with_capacity(to_append.len());
        let mut persisted_shaders = Vec::with_capacity(to_append.len());
        for (hash, s) in &to_append {
            let Some(bytes) = s.container_bytes() else {
                let missing = s.hash.clone();
                put_back(to_append, new, new_quads);
                return Some(Err(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("container bytes of {missing} not held nor stored"),
                )));
            };
            serialized.push((hash.clone(), bytes.to_vec()));
            persisted_shaders.push(Arc::clone(s));
        }
        match append(&dir.join(SHADERS_FILE), disk.shaders_whole, SHADERS_TAG, &serialized) {
            Ok(whole) => {
                disk.shaders_whole = whole;
                disk.shaders.extend(to_append.into_iter().map(|(hash, _)| hash));
                for s in persisted_shaders {
                    s.mark_persisted();
                }
            }
            Err(e) => {
                put_back(to_append, new, new_quads);
                return Some(Err(e));
            }
        }
    }
    if !new.is_empty() {
        match append(&dir.join(FILE), disk.whole, TAG, &new) {
            Ok(whole) => disk.whole = whole,
            Err(e) => {
                put_back(Vec::new(), new, new_quads);
                return Some(Err(e));
            }
        }
    }
    let count = new.len();
    disk.keys.extend(new.into_iter().map(|(key, _)| key));
    if !new_quads.is_empty() {
        let written = std::fs::OpenOptions::new().create(true).append(true).open(dir.join(QUADS_FILE)).and_then(|mut file| {
            file.write_all(new_quads.iter().map(|key| format!("{key}\n")).collect::<String>().as_bytes())
        });
        match written {
            Ok(()) => disk.quads.extend(new_quads),
            Err(e) => {
                put_back(Vec::new(), Vec::new(), new_quads);
                return Some(Err(e));
            }
        }
    }
    Some(Ok((count, disk.keys.len())))
}

/// Visit only complete records, hashing each container once from its actual bytes.
fn visit_shaders<'a>(bytes: &'a [u8], mut visit: impl FnMut(blake3::Hash, &'a [u8])) -> u64 {
    if !bytes.starts_with(SHADERS_TAG) {
        return 0;
    }
    let mut at = Reader(&bytes[SHADERS_TAG.len()..]);
    let mut whole = SHADERS_TAG.len();
    while let Some(container) = at.u32().and_then(|len| at.bytes(len as usize)) {
        whole += 4 + container.len();
        visit(blake3::hash(container), container);
    }
    whole as u64
}

pub(crate) fn container_bytes() -> Vec<u8> {
    super::blobs::dir().and_then(|dir| std::fs::read(dir.join(SHADERS_FILE)).ok()).unwrap_or_default()
}

struct ShaderIndex {
    path: std::path::PathBuf,
    file_len: u64,
    modified: Option<std::time::SystemTime>,
    prefix: [u8; 64],
    prefix_len: usize,
    whole: u64,
    at: HashMap<String, (u64, u32)>,
}

/// Byte offset and length index of containers stored in `created-shaders.bin`,
/// keyed by the 16-hex-char BLAKE3 short hash (`Shader.hash`), so shed
/// containers can be reloaded on demand without re-scanning the file.
static SHADER_AT: Mutex<Option<ShaderIndex>> = Mutex::new(None);

fn read_exact_or_eof(file: &mut impl std::io::Read, buf: &mut [u8]) -> std::io::Result<bool> {
    let mut read = 0;
    while read < buf.len() {
        match file.read(&mut buf[read..]) {
            Ok(0) => return Ok(false),
            Ok(n) => read += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn file_fingerprint(path: &Path) -> Option<(u64, Option<std::time::SystemTime>, [u8; 64], usize)> {
    let mut file = std::fs::File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    let mut prefix = [0u8; 64];
    let mut prefix_len = 0;
    while prefix_len < prefix.len() {
        match std::io::Read::read(&mut file, &mut prefix[prefix_len..]) {
            Ok(0) => break,
            Ok(n) => prefix_len += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    Some((meta.len(), meta.modified().ok(), prefix, prefix_len))
}

fn index_shaders_from(path: &Path, start: u64, at: &mut HashMap<String, (u64, u32)>) -> std::io::Result<u64> {
    let mut file = std::fs::File::open(path)?;
    let mut whole = start;
    if whole < SHADERS_TAG.len() as u64 {
        let mut tag = [0; SHADERS_TAG.len()];
        if !read_exact_or_eof(&mut file, &mut tag)? || &tag != SHADERS_TAG {
            return Ok(0);
        }
        whole = SHADERS_TAG.len() as u64;
    } else {
        file.seek(SeekFrom::Start(whole))?;
    }
    let mut reader = BufReader::with_capacity(64 << 10, file);
    let mut length = [0; 4];
    let mut body = Vec::new();
    while read_exact_or_eof(&mut reader, &mut length)? {
        let len = u32::from_le_bytes(length);
        if body.try_reserve(len as usize).is_err() && len as usize > body.capacity() {
            break;
        }
        body.resize(len as usize, 0);
        if !read_exact_or_eof(&mut reader, &mut body)? {
            break;
        }
        at.insert(blake3::hash(&body).to_hex()[..16].to_owned(), (whole + 4, len));
        whole += 4 + u64::from(len);
    }
    Ok(whole)
}

fn read_container_at(path: &Path, offset: u64, len: u32) -> Option<Vec<u8>> {
    let mut file = std::fs::File::open(path).ok()?;
    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut bytes = vec![0; len as usize];
    file.read_exact(&mut bytes).ok()?;
    Some(bytes)
}

/// Reloads a persisted container from `created-shaders.bin` by `short` hash.
pub(super) fn load_shader_bytes(short: &str) -> Option<Arc<[u8]>> {
    let path = super::blobs::dir()?.join(SHADERS_FILE);
    load_shader_bytes_in(&path, short)
}

fn load_shader_bytes_in(path: &Path, short: &str) -> Option<Arc<[u8]>> {
    let (file_len, modified, prefix, prefix_len) = file_fingerprint(path)?;
    let mut guard = SHADER_AT.lock().unwrap_or_else(|e| e.into_inner());
    let idx = guard.get_or_insert_with(|| ShaderIndex {
        path: path.to_path_buf(),
        file_len,
        modified,
        prefix,
        prefix_len,
        whole: 0,
        at: HashMap::new(),
    });
    if idx.path != path
        || file_len < idx.whole
        || idx.modified != modified
        || idx.prefix_len != prefix_len
        || idx.prefix[..prefix_len] != prefix[..prefix_len]
    {
        idx.path = path.to_path_buf();
        idx.file_len = file_len;
        idx.modified = modified;
        idx.prefix = prefix;
        idx.prefix_len = prefix_len;
        idx.whole = 0;
        idx.at.clear();
    }
    for _ in 0..2 {
        if let Some(&(offset, len)) = idx.at.get(short) {
            if let Some(bytes) = read_container_at(path, offset, len)
                && blake3::hash(&bytes).to_hex()[..16] == *short
            {
                return Some(Arc::from(bytes));
            }
            idx.at.clear();
            idx.whole = 0;
        }
        match index_shaders_from(path, idx.whole, &mut idx.at) {
            Ok(whole) => {
                idx.whole = whole;
                idx.file_len = file_len;
            }
            Err(e) => {
                tracing::warn!(error = %e, "shader containers: created-shaders.bin could not be read back");
                return None;
            }
        }
    }
    None
}

/// The listed thread owns this index. Many recipes name the same shader: a
/// repeat should neither hash its bytes again nor contend with live creations.
pub(crate) struct ListedShaders<'a>(HashMap<String, (blake3::Hash, &'a [u8], Option<Arc<Shader>>)>);

impl<'a> ListedShaders<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        if !bytes.starts_with(SHADERS_TAG) {
            return Self(HashMap::new());
        }
        // Scan record boundaries sequentially (length-prefixed, very fast),
        // then BLAKE3-hash the containers in parallel when the catalog is large.
        let mut at = Reader(&bytes[SHADERS_TAG.len()..]);
        let mut containers: Vec<&'a [u8]> = Vec::new();
        while let Some(container) = at.u32().and_then(|len| at.bytes(len as usize)) {
            containers.push(container);
        }
        let mut entries = HashMap::with_capacity(containers.len());
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 8));
        if containers.len() < 64 || threads <= 1 {
            for container in containers {
                let full = blake3::hash(container);
                entries.insert(full.to_hex()[..16].to_owned(), (full, container, None));
            }
            return Self(entries);
        }
        let chunk_size = containers.len().div_ceil(threads);
        let hashed: Vec<Vec<(String, blake3::Hash, &'a [u8])>> = std::thread::scope(|scope| {
            let handles: Vec<_> = containers
                .chunks(chunk_size)
                .map(|chunk| {
                    scope.spawn(move || {
                        let mut out = Vec::with_capacity(chunk.len());
                        for &container in chunk {
                            let full = blake3::hash(container);
                            out.push((full.to_hex()[..16].to_owned(), full, container));
                        }
                        out
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        for part in hashed {
            for (short, full, container) in part {
                entries.insert(short, (full, container, None));
            }
        }
        Self(entries)
    }

    pub(crate) fn resolve(&mut self, stage: &'static str, short: &str) -> Option<Arc<Shader>> {
        let (full, bytes, held) = self.0.get_mut(short)?;
        let shader = held.get_or_insert_with(|| {
            let shader = super::shader_hashed(stage, bytes, *full);
            shader.mark_persisted();
            shader
        });
        Some(shader.clone())
    }
}

/// The keys of the pipelines a draw of some run asked a quad mask variant
/// of.
pub(crate) fn quads() -> HashSet<String> {
    let Some(dir) = super::blobs::dir() else { return HashSet::new() };
    let listed = std::fs::read_to_string(dir.join(QUADS_FILE)).unwrap_or_default();
    listed.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect()
}

/// One creation read back from the file.
pub(crate) struct Listed {
    /// Stage and container hash, as `Shader` has them.
    pub(crate) shaders: Vec<(&'static str, String)>,
    /// Raw subobject stream (`kind: u32, len: u32, data: [u8; len]`, repeated);
    /// `None` if it was no stream. Kept as one flat buffer instead of a `Vec`
    /// per subobject to avoid ~1M tiny heap allocations when loading ~100k records.
    state: Option<Vec<u8>>,
}

impl Listed {
    /// The graphics state the title's call made of these subobjects.
    pub(crate) fn graphics(&self) -> Option<Box<GraphicsState>> {
        let mut graphics = Box::new(GraphicsState::default());
        let mut at = Reader(self.state.as_deref()?);
        while !at.0.is_empty() {
            let Some(kind) = at.u32() else { break };
            let Some(len) = at.u32().map(|n| n as usize) else { break };
            let Some(data) = at.bytes(len) else { break };
            if kind == INPUT_LAYOUT {
                let Some((names, elements)) = input_layout(data) else { continue };
                let layout =
                    D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elements.as_ptr(), NumElements: elements.len() as u32 };
                let mut subobject = [0u64; 3];
                subobject[0] = u64::from(kind);
                // SAFETY: the layout fits at +8 of the 24 bytes; the state
                // copies the elements and their names (`names` and
                // `elements` live until after the call).
                unsafe {
                    subobject.as_mut_ptr().cast::<u8>().add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().write_unaligned(layout);
                    graphics.read(kind, subobject.as_ptr().cast());
                }
                drop(names);
            } else {
                // The type, then the data as the title had it at +4; the
                // room of the largest subobject, so a short record reads
                // zeros.
                let mut subobject = [0u8; 4 + 336];
                subobject[..4].copy_from_slice(&kind.to_le_bytes());
                let copy_len = data.len().min(336);
                subobject[4..4 + copy_len].copy_from_slice(&data[..copy_len]);
                // SAFETY: a whole subobject of any type the state reads.
                unsafe { graphics.read(kind, subobject.as_ptr()) };
            }
        }
        Some(graphics)
    }

    /// The key the title pipeline has across runs (`make::key_of`).
    pub(crate) fn key(&self) -> String {
        super::make::key_of(self.shaders.iter().map(|(stage, hash)| (*stage, hash.as_str())), self.graphics().as_deref())
    }
}

/// An input layout's names and elements from a record's data.
fn input_layout(data: &[u8]) -> Option<(Vec<CString>, Vec<D3D12_INPUT_ELEMENT_DESC>)> {
    let mut at = Reader(data);
    let count = at.u32()?;
    let mut names = Vec::new();
    let mut fields = Vec::new();
    for _ in 0..count {
        let len = at.u32()? as usize;
        names.push(CString::new(at.bytes(len)?).ok()?);
        fields.push([at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?]);
    }
    let elements = names
        .iter()
        .zip(fields)
        .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name.as_ptr().cast()),
            SemanticIndex: f[0],
            Format: DXGI_FORMAT(f[1] as i32),
            InputSlot: f[2],
            AlignedByteOffset: f[3],
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
            InstanceDataStepRate: f[5],
        })
        .collect();
    Some((names, elements))
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(taken)
    }

    fn u8(&mut self) -> Option<u8> {
        self.bytes(1).map(|b| b[0])
    }

    fn u32(&mut self) -> Option<u32> {
        self.bytes(4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.bytes(8).and_then(|b| b.try_into().ok()).map(u64::from_le_bytes)
    }
}

/// One record's body.
fn listed(body: &[u8]) -> Option<Listed> {
    let mut at = Reader(body);
    let count = usize::from(at.u8()?);
    let mut shaders = Vec::with_capacity(count);
    for _ in 0..count {
        let stage = *STAGES.get(usize::from(at.u8()?))?;
        shaders.push((stage, format!("{:016x}", at.u64()?)));
    }
    let state = match at.u8()? {
        0 => None,
        _ => {
            let raw = at.0;
            // Validate every subobject is complete before accepting the record.
            while !at.0.is_empty() {
                let _kind = at.u32()?;
                let len = at.u32()? as usize;
                let _ = at.bytes(len)?;
            }
            Some(raw.to_vec())
        }
    };
    Some(Listed { shaders, state })
}

/// The records of a file's bytes, and the length up to the last whole one
/// (0 for a file of another tag, or none).
fn parse(bytes: &[u8]) -> (Vec<Listed>, u64) {
    let mut records = Vec::new();
    if !bytes.starts_with(TAG) {
        return (records, 0);
    }
    let mut at = Reader(&bytes[TAG.len()..]);
    let mut whole = TAG.len();
    while let Some(record) = at.u32().and_then(|len| Some((len, at.bytes(len as usize)?))).and_then(|(len, body)| {
        listed(body).map(|l| (len, l))
    }) {
        whole += 4 + record.0 as usize;
        records.push(record.1);
    }
    (records, whole as u64)
}

/// Every creation the file holds; empty with no cache
/// folder or no file.
pub(crate) fn list() -> Vec<Listed> {
    let Some(dir) = super::blobs::dir() else { return Vec::new() };
    parse(&std::fs::read(dir.join(FILE)).unwrap_or_default()).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listed_shaders_share_live_creations_and_ignore_a_torn_last_record() {
        let data = b"synthetic listed shader";
        let mut file = SHADERS_TAG.to_vec();
        file.extend_from_slice(&(data.len() as u32).to_le_bytes());
        file.extend_from_slice(data);
        let whole = file.len();
        file.extend_from_slice(&12u32.to_le_bytes());
        file.push(9);
        let mut count = 0;
        assert_eq!(visit_shaders(&file, |_, _| count += 1), whole as u64);
        assert_eq!(count, 1);
        let live = super::super::shader("pixel", data);
        let mut stored = ListedShaders::new(&file);
        assert!(stored.resolve("pixel", "not in the file").is_none());
        for _ in 0..2 { assert!(Arc::ptr_eq(&live, &stored.resolve("pixel", &live.hash).unwrap())); }
    }

    #[test]
    fn a_let_go_container_is_read_back_from_the_file_also_once_appended_or_replaced() {
        *SHADER_AT.lock().unwrap() = None;
        let path = std::env::temp_dir().join(format!("larp-container-reload-{}.bin", std::process::id()));
        let write_file = |containers: &[&[u8]]| {
            let mut bytes = SHADERS_TAG.to_vec();
            for c in containers {
                bytes.extend_from_slice(&(c.len() as u32).to_le_bytes());
                bytes.extend_from_slice(c);
            }
            std::fs::write(&path, bytes).unwrap();
        };
        let short = |bytes: &[u8]| blake3::hash(bytes).to_hex()[..16].to_owned();
        let (a, b, c): (&[u8], &[u8], &[u8]) = (b"first container", b"second, longer container", b"third");
        write_file(&[a, b]);
        assert_eq!(load_shader_bytes_in(&path, &short(b)).as_deref(), Some(b));
        assert_eq!(load_shader_bytes_in(&path, &short(a)).as_deref(), Some(a));
        assert_eq!(load_shader_bytes_in(&path, &short(c)), None);
        write_file(&[a, b, c]);
        assert_eq!(load_shader_bytes_in(&path, &short(c)).as_deref(), Some(c));
        write_file(&[c, b, a]);
        assert_eq!(load_shader_bytes_in(&path, &short(a)).as_deref(), Some(a));
        assert_eq!(load_shader_bytes_in(&path, &short(b)).as_deref(), Some(b));
        let _ = std::fs::remove_file(&path);
        *SHADER_AT.lock().unwrap() = None;
    }

    #[test]
    fn torn_tail_preserves_complete_prefix_records() {
        *SHADER_AT.lock().unwrap() = None;
        let path = std::env::temp_dir().join(format!("larp-container-torn-{}.bin", std::process::id()));
        let short = |bytes: &[u8]| blake3::hash(bytes).to_hex()[..16].to_owned();
        let (a, b): (&[u8], &[u8]) = (b"complete container A", b"complete container B");
        let mut bytes = SHADERS_TAG.to_vec();
        for c in [a, b] {
            bytes.extend_from_slice(&(c.len() as u32).to_le_bytes());
            bytes.extend_from_slice(c);
        }
        // Torn 2-byte length header at the tail must not hide `a` or `b`.
        let mut torn_hdr = bytes.clone();
        torn_hdr.extend_from_slice(&[0x20, 0x00]);
        std::fs::write(&path, &torn_hdr).unwrap();
        assert_eq!(load_shader_bytes_in(&path, &short(a)).as_deref(), Some(a));
        assert_eq!(load_shader_bytes_in(&path, &short(b)).as_deref(), Some(b));

        // Truncated record body at the tail must also leave `a` and `b` intact.
        let mut torn_body = bytes;
        torn_body.extend_from_slice(&128u32.to_le_bytes());
        torn_body.extend_from_slice(b"short");
        std::fs::write(&path, &torn_body).unwrap();
        assert_eq!(load_shader_bytes_in(&path, &short(a)).as_deref(), Some(a));
        assert_eq!(load_shader_bytes_in(&path, &short(b)).as_deref(), Some(b));
        let _ = std::fs::remove_file(&path);
        *SHADER_AT.lock().unwrap() = None;
    }

    #[test]
    fn same_length_file_replacement_reindexes_from_start() {
        *SHADER_AT.lock().unwrap() = None;
        let path = std::env::temp_dir().join(format!("larp-container-samelen-{}.bin", std::process::id()));
        let write_file = |containers: &[&[u8]]| {
            let mut bytes = SHADERS_TAG.to_vec();
            for c in containers {
                bytes.extend_from_slice(&(c.len() as u32).to_le_bytes());
                bytes.extend_from_slice(c);
            }
            std::fs::write(&path, bytes).unwrap();
        };
        let short = |bytes: &[u8]| blake3::hash(bytes).to_hex()[..16].to_owned();
        let (a, b, c): (&[u8], &[u8], &[u8]) = (b"container-slot-AAA", b"container-slot-BBB", b"container-slot-CCC");
        assert_eq!(a.len(), c.len());
        write_file(&[a, b]);
        assert_eq!(load_shader_bytes_in(&path, &short(a)).as_deref(), Some(a));
        // Overwrite with exact same total file size (`[a, b]` -> `[c, b]`) within same ms.
        write_file(&[c, b]);
        assert_eq!(load_shader_bytes_in(&path, &short(c)).as_deref(), Some(c));
        assert_eq!(load_shader_bytes_in(&path, &short(b)).as_deref(), Some(b));
        let _ = std::fs::remove_file(&path);
        *SHADER_AT.lock().unwrap() = None;
    }

    #[test]
    #[ignore = "offline timing: LARP_LIST_BENCH_DIR is a private, populated pipeline cache"]
    fn compare_listed_shader_resolution() {
        use std::time::Instant;
        let Some(dir) = std::env::var_os("LARP_LIST_BENCH_DIR").map(std::path::PathBuf::from) else { return };
        let recipes = parse(&std::fs::read(dir.join(FILE)).unwrap()).0;
        let bytes = std::fs::read(dir.join(SHADERS_FILE)).unwrap();
        let mut expected = None;
        for fast in [false, true, true, false] {
            let began = Instant::now();
            let mut stored = ListedShaders::new(&bytes);
            let mut used = 0;
            let mut fingerprint = blake3::Hasher::new();
            for r in &recipes {
                for (stage, short) in &r.shaders {
                    let s = if fast { stored.resolve(stage, short).unwrap() }
                        else { super::super::shader(stage, stored.0.get(short).unwrap().1) };
                    fingerprint.update(s.stage.as_bytes());
                    fingerprint.update(s.hash.as_bytes());
                    used += 1;
                }
            }
            let digest = fingerprint.finalize();
            assert_eq!(expected.get_or_insert(digest), &digest);
            println!("listed resolver cached={fast} records={} references={used} containers={} ms={:.2}", recipes.len(), stored.0.len(), began.elapsed().as_secs_f64() * 1000.0);
        }
    }
}
