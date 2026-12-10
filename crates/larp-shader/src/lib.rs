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

/// Subsystem sources included per-program via [`emit::rules_for`] rather than
/// hashing them into every shader's global key (`emit/rayquery.rs` + `emit/sites/plan.rs`
/// for inline ray-query sites, `emit/alike.rs` for `by_hash::ALIKE`, `emit/own_bits.rs`
/// for wave64 compute shaders split across wave32 host waves, `emit/intersect.rs` for BVH ops,
/// `emit/lower/perm.rs` for `v_perm_b32`/`v_movrel*`, and `emit/counted.rs` for backward
/// branches). Note: `emit/bitcode/pairs.rs` stays in global `sources()` because `dx_code()` is
/// called by general `emit/bitcode.rs` mesh folding.
pub(crate) const SCOPED_ALIKE: &str = include_str!("emit/alike.rs");
pub(crate) const SCOPED_COUNTED: &str = include_str!("emit/counted.rs");
pub(crate) const SCOPED_INTERSECT: &str = include_str!("emit/intersect.rs");
pub(crate) const SCOPED_OWN_BITS: &str = include_str!("emit/own_bits.rs");
pub(crate) const SCOPED_PERM: &str = include_str!("emit/lower/perm.rs");
pub(crate) const SCOPED_RAYQUERY: &str = include_str!("emit/rayquery.rs");
pub(crate) const SCOPED_SITES_PLAN: &str = include_str!("emit/sites/plan.rs");

/// The translator's core sources, by name, by which translations kept on disk
/// tell whether this translator made them (`larp-gpu` `shader_cache`,
/// through [`sources_digest`], which reads them [`identity::normalized`]:
/// without comments, tests or layout): a rebuild that changed no code here
/// keeps them (the fork larp-amd, 4436f8f1).
///
/// Excluded here (all verified in `identity::tests`):
/// - Data files of rules by hash (`emit/by_hash/*.rs`, `emit/sites/table.rs`):
///   keyed per program via [`emit::rules_for`].
/// - Scoped subsystem implementations ([`scoped_sources`]): keyed per matching
///   program inside [`emit::rules_for`].
/// - Auxiliary/non-translator sources ([`aux_sources`]) and test-only modules
///   (`emit/buffer_tests.rs`, `identity_tests.rs`, `ir/tests.rs`).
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
        "emit/bitcode.rs",
        "emit/bitcode/opt.rs",
        "emit/bitcode/opt/guarded_facts.rs",
        "emit/bitcode/pairs.rs",
        "emit/bitcode/reuse.rs",
        "emit/bitcode/uniformity.rs",
        "emit/by_hash.rs",
        "emit/container.rs",
        "emit/halves.rs",
        "emit/lower.rs",
        "emit/lower/fp16.rs",
        "emit/made.rs",
        "emit/mod.rs",
        "emit/sampler.rs",
        "emit/shader.rs",
        "emit/sites.rs",
        "emit/threading.rs",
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

/// Optional translation subsystems hashed per-program in [`emit::rules_for`]
/// rather than globally in [`sources`].
pub fn scoped_sources() -> &'static [(&'static str, &'static str)] {
    &[
        ("emit/alike.rs", SCOPED_ALIKE),
        ("emit/counted.rs", SCOPED_COUNTED),
        ("emit/intersect.rs", SCOPED_INTERSECT),
        ("emit/lower/perm.rs", SCOPED_PERM),
        ("emit/own_bits.rs", SCOPED_OWN_BITS),
        ("emit/rayquery.rs", SCOPED_RAYQUERY),
        ("emit/sites/plan.rs", SCOPED_SITES_PLAN),
    ]
}

/// Crate source files outside shader translation (`emit::translate` /
/// `emit::translate_quad_masked`): host D3D12 test runner, DXIL validator
/// wrapper, and the synthetic geometry shader `rect_list_gs`.
pub fn aux_sources() -> &'static [(&'static str, &'static str)] {
    &[
        ("emit/host.rs", include_str!("emit/host.rs")),
        ("emit/rect.rs", include_str!("emit/rect.rs")),
        ("emit/validator.rs", include_str!("emit/validator.rs")),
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
    "LARP_MASK_RECIPES",
    "LARP_MEM_DIR_OPT",
    "LARP_MESH_EDGE_FLAGS",
    "LARP_MLEG_FOLD",
    "LARP_MESH_LS32",
    "LARP_MOVREL_WATERFALL",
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
