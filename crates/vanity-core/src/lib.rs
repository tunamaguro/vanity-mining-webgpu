//! GPU vanity key search for Nostr, shared by the CLI and Web front ends.

pub mod error;
pub mod gpu;
pub mod matcher;
pub mod nip19;
pub mod pattern;
pub mod search;
pub mod shader;
pub mod tune;

pub use error::{Error, ErrorKind, Result, ResultExt};
