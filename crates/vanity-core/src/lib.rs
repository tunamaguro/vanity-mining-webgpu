//! Shared core of the Nostr vanity key miner: pattern handling, key encoding
//! and the WebGPU search kernel. Used by both the CLI and the web build.

pub mod bech32;
pub mod diag;
pub mod gpu;
pub mod keys;
pub mod pattern;

pub use diag::{DiagStep, run_diagnostics};
pub use gpu::{Miner, MinerConfig, MinerError, StepOutput, tune_iterations};
pub use k256::Scalar;
pub use keys::FoundKey;
pub use pattern::{KeyFormat, Pattern, PatternError};
