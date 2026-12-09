//! WGSL sources.
//!
//! WGSL has no `#include`, so a shader is built by concatenating these modules,
//! each after the ones it depends on.

/// 256-bit unsigned integer arithmetic (`U256`, `u256_add`, `u256_mul`, ...).
pub const U256: &str = include_str!("shaders/u256.wgsl");

/// Arithmetic mod secp256k1's field prime p (`fe_add`, `fe_mul`, `fe_inv`, ...).
/// Goes after [`U256`].
pub const FIELD: &str = include_str!("shaders/field.wgsl");

/// Points on secp256k1 (`Point`, `G`, `point_add`, `point_double`).
/// Goes after [`U256`] and [`FIELD`].
pub const POINT: &str = include_str!("shaders/point.wgsl");

/// npub characters of a public key (`NpubChars`, `npub_chars`). Goes after [`U256`].
pub const NPUB: &str = include_str!("shaders/npub.wgsl");

/// Matching npub characters against the patterns (`Condition`, `matching_group`).
/// Goes after [`NPUB`].
pub const PATTERN: &str = include_str!("shaders/pattern.wgsl");

/// The key search kernel (`search`). Goes after [`U256`], [`FIELD`], [`POINT`], [`NPUB`] and
/// [`PATTERN`].
pub const SEARCH: &str = include_str!("shaders/search.wgsl");
