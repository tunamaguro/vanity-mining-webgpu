//! WGSL sources.
//!
//! WGSL has no `#include`, so a shader is built by concatenating these modules,
//! each after the ones it depends on.

/// 256-bit unsigned integer arithmetic (`U256`, `u256_add`, `u256_mul`, ...).
pub const U256: &str = include_str!("shaders/u256.wgsl");
