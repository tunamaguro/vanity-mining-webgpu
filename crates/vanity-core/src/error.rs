//! The crate's error type.
//!
//! - [`ErrorKind`] is the only part callers can inspect. Add a variant when a caller needs to
//!   react differently; give it data only when the caller should see that data.
//! - Everything else (notes, the wgpu error underneath, where it happened) stays inside the
//!   [`Error`] and only shows up in its `Debug` output, as a pseudo-backtrace. Front ends can
//!   still add links of their own with [`Error::context`] / [`ResultExt`].
//!
//! An error is a chain of links. Each link records the [`Location`] it was made at: constructors,
//! [`Error::context`] and [`Error::change_kind`] are `#[track_caller]`, and so are the `From`
//! impls for foreign errors, so `?` on a foreign error records the line of the `?`.

use core::fmt;
use core::panic::Location;
use std::borrow::Cow;

pub type Result<T, E = Error> = core::result::Result<T, E>;

/// What went wrong, as far as callers need to know.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErrorKind {
    /// No GPU adapter is available, or none matches `WGPU_ADAPTER_NAME`.
    AdapterNotFound,
    /// The GPU device could not be opened.
    DeviceUnavailable,
    /// wgpu or the driver would not compile the search shader.
    ShaderRejected,
    /// Results could not be copied back from the GPU.
    Readback,
    /// A search pattern cannot be used; the note says why.
    InvalidPattern,
    /// The GPU reported a match that the CPU's check rejected, which means a bug in the shader
    /// or a misbehaving GPU.
    GpuMismatch,
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::AdapterNotFound => "no usable GPU adapter",
            Self::DeviceUnavailable => "could not open the GPU device",
            Self::ShaderRejected => "the GPU rejected the search shader",
            Self::Readback => "could not read results back from the GPU",
            Self::InvalidPattern => "invalid pattern",
            Self::GpuMismatch => "the GPU reported a key that the CPU check rejected",
        })
    }
}

type BoxError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// An [`ErrorKind`] plus hidden details. See the [module docs](self).
pub struct Error(Box<Link>);

struct Link {
    kind: ErrorKind,
    location: &'static Location<'static>,
    note: Option<Cow<'static, str>>,
    cause: Option<Cause>,
}

enum Cause {
    /// The error this link was added to, one step further down the call stack.
    Inner(Error),
    /// The foreign error at the bottom of the chain.
    Foreign(BoxError),
}

impl Error {
    /// Starts a chain at the caller's location.
    #[track_caller]
    pub fn new(kind: ErrorKind) -> Self {
        Self::link(kind, None)
    }

    /// Starts a chain at the caller's location, keeping a foreign error as the hidden cause.
    #[track_caller]
    pub fn foreign(kind: ErrorKind, error: impl Into<BoxError>) -> Self {
        Self::link(kind, Some(Cause::Foreign(error.into())))
    }

    /// Sets the note of the outermost link. Notes only appear in the `Debug` output.
    pub fn with_note(mut self, note: impl Into<Cow<'static, str>>) -> Self {
        self.0.note = Some(note.into());
        self
    }

    /// Adds a link with a note at the caller's location. The kind stays the same.
    #[track_caller]
    pub fn context(self, note: impl Into<Cow<'static, str>>) -> Self {
        let kind = self.0.kind.clone();
        Self::link(kind, Some(Cause::Inner(self))).with_note(note)
    }

    /// Adds a link at the caller's location that reports a different kind.
    #[track_caller]
    pub fn change_kind(self, kind: ErrorKind) -> Self {
        Self::link(kind, Some(Cause::Inner(self)))
    }

    pub fn kind(&self) -> &ErrorKind {
        &self.0.kind
    }

    #[track_caller]
    fn link(kind: ErrorKind, cause: Option<Cause>) -> Self {
        Self(Box::new(Link {
            kind,
            location: Location::caller(),
            note: None,
            cause,
        }))
    }

    /// Links from the outermost (most recently added) to the innermost.
    fn links(&self) -> impl Iterator<Item = &Link> {
        core::iter::successors(Some(&*self.0), |link| match &link.cause {
            Some(Cause::Inner(inner)) => Some(&*inner.0),
            _ => None,
        })
    }

    fn foreign_cause(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.links().last()?.cause {
            Some(Cause::Foreign(error)) => Some(&**error),
            _ => None,
        }
    }
}

/// The kind only. With `{:#}`, a one-line message for users instead: the kind, then every note
/// from the outermost link to the innermost, then the foreign error and its sources, joined by
/// ": " (no locations).
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self.kind(), f)?;
        if f.alternate() {
            for link in self.links() {
                if let Some(note) = &link.note {
                    write!(f, ": {note}")?;
                }
            }
            let mut cause = self.foreign_cause();
            while let Some(error) = cause {
                write!(f, ": {error}")?;
                cause = error.source();
            }
        }
        Ok(())
    }
}

/// The pseudo-backtrace: innermost link first, like a real backtrace.
///
/// ```text
/// no usable GPU adapter (AdapterNotFound)
///    0: no usable GPU adapter: No suitable graphics adapter found, at crates/vanity-core/src/gpu.rs:80:19
///    1: picking an adapter, at crates/vanity-core/src/gpu.rs:50:14
/// ```
///
/// A link's message is its note, prefixed with its kind when the kind differs from the line
/// before (the first line counts as the header's kind); a link without a note shows its kind.
/// The innermost link also shows the foreign error it wraps, with that error's sources.
impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({:?})", self.kind(), self.kind())?;

        let mut links: Vec<&Link> = self.links().collect();
        links.reverse();
        let mut previous_kind = self.kind();
        for (i, link) in links.into_iter().enumerate() {
            write!(f, "\n   {i}: ")?;

            let show_kind = link.note.is_none() || link.kind != *previous_kind;
            if show_kind {
                write!(f, "{}", link.kind)?;
            }
            if let Some(note) = &link.note {
                if show_kind {
                    f.write_str(": ")?;
                }
                f.write_str(note)?;
            }
            if i == 0 {
                let mut cause = self.foreign_cause();
                while let Some(error) = cause {
                    write!(f, ": {error}")?;
                    cause = error.source();
                }
            }

            write!(f, ", at {}", link.location)?;
            previous_kind = &link.kind;
        }
        Ok(())
    }
}

/// `source()` is left as `None` on purpose: the causes are internal details.
impl std::error::Error for Error {}

/// [`Error::context`] and [`Error::change_kind`] on a `Result`.
pub trait ResultExt<T> {
    fn context(self, note: impl Into<Cow<'static, str>>) -> Result<T>;
    fn change_kind(self, kind: ErrorKind) -> Result<T>;
}

// `match` instead of `map_err`: a closure would not pass the caller's location through.
impl<T> ResultExt<T> for Result<T> {
    #[track_caller]
    fn context(self, note: impl Into<Cow<'static, str>>) -> Result<T> {
        match self {
            Ok(value) => Ok(value),
            Err(error) => Err(error.context(note)),
        }
    }

    #[track_caller]
    fn change_kind(self, kind: ErrorKind) -> Result<T> {
        match self {
            Ok(value) => Ok(value),
            Err(error) => Err(error.change_kind(kind)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct Foreign;

    impl fmt::Display for Foreign {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("foreign failure")
        }
    }

    impl std::error::Error for Foreign {}

    impl From<Foreign> for Error {
        #[track_caller]
        fn from(error: Foreign) -> Self {
            Error::foreign(ErrorKind::DeviceUnavailable, error)
        }
    }

    #[test]
    fn alternate_display_is_one_line_for_users() {
        let error = Error::from(Foreign)
            .with_note("opening the device")
            .context("starting the search");
        assert_eq!(format!("{error}"), "could not open the GPU device");
        assert_eq!(
            format!("{error:#}"),
            "could not open the GPU device: starting the search: opening the device: foreign failure"
        );
    }

    /// The `Debug` output with each location cut to its file and line. Not the column:
    /// `column!()` gives the macro's own, not that of the call it would point at.
    fn debug_to_the_line(error: &Error) -> String {
        let debug = format!("{error:?}");
        let lines: Vec<&str> = debug
            .lines()
            .map(|line| match line.rsplit_once(':') {
                Some((rest, column)) if column.parse::<u32>().is_ok() => rest,
                _ => line,
            })
            .collect();
        lines.join("\n")
    }

    #[test]
    fn new_records_the_caller() {
        let error = Error::new(ErrorKind::AdapterNotFound);
        let line = line!() - 1;
        assert_eq!(
            debug_to_the_line(&error),
            format!(
                "no usable GPU adapter (AdapterNotFound)\n   \
                 0: no usable GPU adapter, at {}:{line}",
                file!()
            )
        );
    }

    #[test]
    fn question_mark_records_its_own_line() {
        let mut line = 0;
        let mut run = || -> Result<()> {
            line = line!() + 1;
            Err(Foreign)?;
            Ok(())
        };
        let error = run().unwrap_err();
        assert_eq!(error.kind(), &ErrorKind::DeviceUnavailable);
        assert_eq!(
            debug_to_the_line(&error),
            format!(
                "could not open the GPU device (DeviceUnavailable)\n   \
                 0: could not open the GPU device: foreign failure, at {}:{line}",
                file!()
            )
        );
    }

    #[test]
    fn context_and_change_kind_build_a_chain() {
        // Each `line!() - 1` is the line of the statement just above it.
        let inner = Error::foreign(ErrorKind::DeviceUnavailable, Foreign);
        let line0 = line!() - 1;
        let middle = Err::<(), _>(inner).context("opening");
        let line1 = line!() - 1;
        let error = middle.change_kind(ErrorKind::AdapterNotFound).unwrap_err();
        let line2 = line!() - 1;

        assert_eq!(error.kind(), &ErrorKind::AdapterNotFound);
        assert_eq!(
            debug_to_the_line(&error),
            format!(
                "no usable GPU adapter (AdapterNotFound)\n   \
                 0: could not open the GPU device: foreign failure, at {file}:{line0}\n   \
                 1: opening, at {file}:{line1}\n   \
                 2: no usable GPU adapter, at {file}:{line2}",
                file = file!(),
            )
        );
    }

    #[test]
    fn display_and_source_hide_the_details() {
        let error = Error::foreign(ErrorKind::DeviceUnavailable, Foreign).with_note("secret");
        assert_eq!(error.to_string(), "could not open the GPU device");
        assert!(std::error::Error::source(&error).is_none());
    }
}
