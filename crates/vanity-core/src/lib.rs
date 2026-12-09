//! GPU vanity key search for Nostr, shared by the CLI and Web front ends.

pub mod error;
pub mod gpu;

pub use error::{Error, ErrorKind, Result, ResultExt};
