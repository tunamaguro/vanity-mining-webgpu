//! GPU vanity key search for Nostr, shared by the CLI and Web front ends.

pub mod error;
#[cfg(not(target_arch = "wasm32"))]
mod executor;
pub mod gpu;
pub mod matcher;
pub mod nip19;
pub mod pattern;
pub mod search;
pub mod shader;
pub mod tune;

pub use error::{Error, ErrorKind, Result, ResultExt};
#[cfg(not(target_arch = "wasm32"))]
pub use executor::block_on;
