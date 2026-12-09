//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

pub mod bvh;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod gfx10;
pub mod identity;
pub mod io;
pub mod ir;
pub mod native;
pub mod resource;
pub mod spill;
pub mod structure;

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use identity::sources_digest;
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, native_programs,
};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}

/// The translator's own sources, by name, by which translations kept on
/// disk tell whether this translator made them (`larp-gpu` `shader_cache`,
/// through [`sources_digest`], which reads them [`identity::normalized`]:
/// without comments, tests or layout): a rebuild that changed no code here
/// keeps them (the fork larp-amd, 4436f8f1). Every source file of the crate
/// but the data files of the rules by hash (`emit/by_hash/*.rs` and
/// `emit/sites/table.rs`, the tables read by the code of `emit::by_hash` and
/// `emit::sites`): each translation is kept by what of them applies to its
/// program instead ([`emit::rules_for`]); and but the test modules of their
/// own files (`emit/buffer_tests.rs`, `identity_tests.rs`, `ir/tests.rs`),
/// which a build that translates does not hold. `identity::tests` checks
/// that no other file is left out.
pub fn sources() -> &'static [(&'static str, &'static str)] {
    macro_rules! sources {
        ($($file:literal,)*) => {
            &[$(($file, include_str!($file))),*]
        };
    }
    sources![
        "bvh.rs",
        "dxbc.rs",
        "dxil.rs",
        "emit/alike.rs",
        "emit/bitcode.rs",
        "emit/bitcode/opt.rs",
        "emit/bitcode/opt/guarded_facts.rs",
        "emit/bitcode/pairs.rs",
        "emit/bitcode/reuse.rs",
        "emit/bitcode/uniformity.rs",
        "emit/by_hash.rs",
        "emit/container.rs",
        "emit/counted.rs",
        "emit/halves.rs",
        "emit/host.rs",
        "emit/intersect.rs",
        "emit/lower.rs",
        "emit/lower/fp16.rs",
        "emit/lower/perm.rs",
        "emit/made.rs",
        "emit/mod.rs",
        "emit/own_bits.rs",
        "emit/rayquery.rs",
        "emit/rect.rs",
        "emit/sampler.rs",
        "emit/shader.rs",
        "emit/sites.rs",
        "emit/threading.rs",
        "emit/validator.rs",
        "emit/wave.rs",
        "gfx10/fields.rs",
        "gfx10/mod.rs",
        "gfx10/opcodes.rs",
        "gfx10/sp3.rs",
        "identity.rs",
        "io.rs",
        "ir.rs",
        "lib.rs",
        "native.rs",
        "resource.rs",
        "spill.rs",
        "structure.rs",
    ]
}

/// The switches the translation of a shader reads (`LARP_...`): part of
/// what a kept translation was made with.
pub const SWITCHES: &[&str] = &[
    "LARP_CBV_COALESCE",
    "LARP_CFG_GUARD_OPT",
    "LARP_CODE_TABLE_ROOT",
    "LARP_CROSS_BLOCK_REUSE",
    "LARP_EVEN_HALF_LOAD",
    "LARP_F16_RNE_OPT",
    "LARP_F16_RTZ",
    "LARP_FAST_FP_MATH",
    "LARP_FAST_NORM",
    "LARP_FLOAT_WEB_OPT",
    "LARP_INT_BIT_OPT",
    "LARP_JOIN_EDGES",
    "LARP_LICM_CBUF",
    "LARP_LICM_OPT",
    "LARP_LOOP_EXIT",
    "LARP_LOOP_REPORT",
    "LARP_MEM_DIR_OPT",
    "LARP_MESH_EDGE_FLAGS",
    "LARP_MLEG_FOLD",
    "LARP_MESH_LS32",
    "LARP_NATIVE_FP16",
    "LARP_NATIVE_INT_OPS",
    "LARP_PING_PONG_LDS",
    "LARP_RAW_LOAD_OPT",
    "LARP_SHADER_LOOP_LIMIT",
    "LARP_SHADER_OPT",
    "LARP_SHADER_SINK",
    "LARP_SHADOW_LOOPS_OPEN",
    "LARP_SINK_OPT",
    "LARP_TYPED_HEAP_ATOMIC",
    "LARP_UNIFORM_JOIN_OPT",
    "LARP_V92_LOWER_OPT",
    "LARP_V93_OPT",
    "LARP_V94_LOAD_OPT",
    "LARP_V94_MLEG_DEEP",
    "LARP_W32_BARRIER_OPT",
    "LARP_W32_DISJOINT_LDS",
];
