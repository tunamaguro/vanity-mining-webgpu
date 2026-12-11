//! WGSL sources.
//!
//! WGSL has no `#include`, so a shader is built by concatenating these modules,
//! each after the ones it depends on.

/// 256-bit unsigned integer arithmetic (`U256`, `u256_add`, `u256_mul`, ...).
pub const U256: &str = include_str!("shaders/u256.wgsl");

/// Arithmetic mod secp256k1's field prime p (`fe_add`, `fe_mul`, `fe_inv`, ...) on the `Fe`
/// limbs: field.wgsl with the generated field_limbs.wgsl. Goes after [`U256`].
pub const FIELD: &str = concat!(
    include_str!("shaders/field.wgsl"),
    "\n",
    include_str!("shaders/field_limbs.wgsl")
);

/// Points on secp256k1 (`Point`, `G`, `point_add`, `point_double`).
/// Goes after [`U256`] and [`FIELD`].
pub const POINT: &str = include_str!("shaders/point.wgsl");

/// The key search kernel (`search`). Goes after [`U256`], [`FIELD`], [`POINT`] and the
/// matcher, with one of [`CHECK`], [`CHECK_QUEUED`] and [`CHECK_CANDIDATES`] after it.
pub const SEARCH: &str = include_str!("shaders/search.wgsl");

/// The search kernel's `check` that matches keys on the GPU, with the matcher from
/// [`crate::matcher::wgsl`].
pub const CHECK: &str = include_str!("shaders/check.wgsl");

/// The search kernel's `check` that matches keys on the GPU like [`CHECK`], but queues the keys
/// that get through the filter and matches them together, with the matcher from
/// [`crate::matcher::wgsl`]: for patterns where [`crate::matcher::queues_checks`] holds.
pub const CHECK_QUEUED: &str = include_str!("shaders/check_queued.wgsl");

/// The search kernel's `check` that leaves the matching of candidates to the CPU, with the
/// matcher from [`crate::matcher::wgsl_candidates`]: for patterns where
/// [`crate::matcher::reports_candidates`] holds.
pub const CHECK_CANDIDATES: &str = include_str!("shaders/check_candidates.wgsl");

/// EXPERIMENT: the search kernel split into a pipeline that makes public keys and one that
/// matches them (`generate`, `check_pass`). Goes after [`SEARCH`] and its check.
pub const SPLIT: &str = include_str!("shaders/split.wgsl");
