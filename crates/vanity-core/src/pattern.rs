//! Search patterns: what an npub (or hex public key) has to look like.

use crate::bech32;
use std::fmt;

/// Which textual form of the public key the pattern is matched against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyFormat {
    /// The part of `npub1...` after `npub1`: 52 data chars + 6 checksum chars.
    Npub,
    /// 64 lowercase hex characters of the x-only public key.
    Hex,
}

impl KeyFormat {
    /// Length of the matched string.
    pub fn string_len(self) -> usize {
        match self {
            KeyFormat::Npub => bech32::DATA_CHARS_32 + bech32::CHECKSUM_CHARS,
            KeyFormat::Hex => 64,
        }
    }

    /// Number of characters derived directly from the key (no checksum).
    pub fn data_len(self) -> usize {
        match self {
            KeyFormat::Npub => bech32::DATA_CHARS_32,
            KeyFormat::Hex => 64,
        }
    }

    fn radix(self) -> f64 {
        match self {
            KeyFormat::Npub => 32.0,
            KeyFormat::Hex => 16.0,
        }
    }

    /// The string the pattern is matched against.
    pub fn body(self, x: &[u8; 32]) -> String {
        match self {
            KeyFormat::Npub => bech32::encode_body("npub", x),
            KeyFormat::Hex => x.iter().map(|b| format!("{b:02x}")).collect(),
        }
    }

    fn char_value(self, c: char) -> Option<u8> {
        match self {
            KeyFormat::Npub => bech32::char_value(c),
            KeyFormat::Hex => c.to_digit(16).map(|d| d as u8),
        }
    }
}

/// Error for an invalid pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatternError {
    /// No prefix, suffix or substring was given.
    Empty,
    /// A character that can never appear in the chosen format.
    InvalidChar { pattern: String, ch: char },
    /// Longer than the key string itself.
    TooLong { pattern: String, max: usize },
}

impl fmt::Display for PatternError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PatternError::Empty => {
                write!(f, "at least one of prefix / suffix / contains is required")
            }
            PatternError::InvalidChar { pattern, ch } => write!(
                f,
                "'{ch}' in \"{pattern}\" can never appear (bech32 uses only qpzry9x8gf2tvdw0s3jn54khce6mua7l; 1, b, i, o are not allowed)"
            ),
            PatternError::TooLong { pattern, max } => {
                write!(f, "\"{pattern}\" is longer than {max} characters")
            }
        }
    }
}

impl std::error::Error for PatternError {}

/// A compiled pattern. All given parts must match at the same time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pattern {
    pub format: KeyFormat,
    /// Character values (5-bit for npub, 4-bit for hex).
    pub prefix: Vec<u8>,
    pub suffix: Vec<u8>,
    pub contains: Vec<u8>,
}

impl Pattern {
    /// Build a pattern. Empty strings are treated as "not given".
    ///
    /// For npub, a leading `npub1` on the prefix is ignored, so both
    /// `npub1abc` and `abc` mean "starts with npub1abc".
    pub fn new(
        format: KeyFormat,
        prefix: Option<&str>,
        suffix: Option<&str>,
        contains: Option<&str>,
    ) -> Result<Self, PatternError> {
        let prefix = prefix.map(|p| {
            let lower = p.trim().to_ascii_lowercase();
            match format {
                KeyFormat::Npub => lower.strip_prefix("npub1").unwrap_or(&lower).to_string(),
                KeyFormat::Hex => lower.strip_prefix("0x").unwrap_or(&lower).to_string(),
            }
        });
        let parse = |s: Option<&str>| -> Result<Vec<u8>, PatternError> {
            let Some(s) = s else { return Ok(Vec::new()) };
            let s = s.trim();
            if s.len() > format.string_len() {
                return Err(PatternError::TooLong {
                    pattern: s.to_string(),
                    max: format.string_len(),
                });
            }
            s.chars()
                .map(|c| {
                    format.char_value(c).ok_or(PatternError::InvalidChar {
                        pattern: s.to_string(),
                        ch: c,
                    })
                })
                .collect()
        };
        let pattern = Pattern {
            format,
            prefix: parse(prefix.as_deref())?,
            suffix: parse(suffix)?,
            contains: parse(contains)?,
        };
        if pattern.prefix.is_empty() && pattern.suffix.is_empty() && pattern.contains.is_empty() {
            return Err(PatternError::Empty);
        }
        Ok(pattern)
    }

    /// Reference (CPU) matcher on the encoded body.
    pub fn matches_body(&self, body: &str) -> bool {
        let vals: Vec<u8> = body
            .chars()
            .map(|c| self.format.char_value(c).unwrap_or(255))
            .collect();
        let n = vals.len();
        if self.prefix.len() > n || self.suffix.len() > n || self.contains.len() > n {
            return false;
        }
        vals.starts_with(&self.prefix)
            && vals.ends_with(&self.suffix)
            && (self.contains.is_empty()
                || vals
                    .windows(self.contains.len())
                    .any(|w| w == self.contains))
    }

    /// Does the x-only public key match?
    pub fn matches_x(&self, x: &[u8; 32]) -> bool {
        self.matches_body(&self.format.body(x))
    }

    /// Rough number of keys that have to be tried for one hit.
    pub fn expected_attempts(&self) -> f64 {
        let r = self.format.radix();
        let mut p = 1.0;
        p /= r.powi(self.prefix.len() as i32);
        p /= r.powi(self.suffix.len() as i32);
        if !self.contains.is_empty() {
            let positions =
                (self.format.string_len() + 1).saturating_sub(self.contains.len()) as f64;
            p *= (positions / r.powi(self.contains.len() as i32)).min(1.0);
        }
        1.0 / p
    }

    /// True if the GPU has to build the full string (checksum included).
    pub(crate) fn needs_full_string(&self) -> bool {
        !self.suffix.is_empty()
            || !self.contains.is_empty()
            || self.prefix.len() > self.format.data_len()
    }

    /// Human readable description, e.g. `npub1abc…xyz`.
    pub fn describe(&self) -> String {
        let to_str = |v: &[u8]| -> String {
            v.iter()
                .map(|&c| match self.format {
                    KeyFormat::Npub => bech32::CHARSET[c as usize] as char,
                    KeyFormat::Hex => char::from_digit(u32::from(c), 16).unwrap(),
                })
                .collect()
        };
        let head = match self.format {
            KeyFormat::Npub => "npub1",
            KeyFormat::Hex => "",
        };
        let mut s = format!("{head}{}…{}", to_str(&self.prefix), to_str(&self.suffix));
        if !self.contains.is_empty() {
            s.push_str(&format!(" (contains \"{}\")", to_str(&self.contains)));
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_matches() {
        let p = Pattern::new(KeyFormat::Npub, Some("npub1ab"), None, None);
        assert!(matches!(p, Err(PatternError::InvalidChar { ch: 'b', .. })));
        let p = Pattern::new(
            KeyFormat::Npub,
            Some("NPUB10elf"),
            Some("ptg"),
            Some("dma8"),
        )
        .unwrap();
        assert!(p.matches_body("0elfcs4fr0l0r8af98jlmgdh9c8tcxjvz9qkw038js35mp4dma8qzvjptg"));
        assert!(!p.matches_body("0elfcs4fr0l0r8af98jlmgdh9c8tcxjvz9qkw038js35mp4dmx8qzvjptg"));
        assert_eq!(
            Pattern::new(KeyFormat::Hex, None, None, None),
            Err(PatternError::Empty)
        );
        let h = Pattern::new(KeyFormat::Hex, Some("0xdead"), None, Some("beef")).unwrap();
        assert!(h.matches_body("deadbeef"));
    }

    #[test]
    fn difficulty() {
        let p = Pattern::new(KeyFormat::Npub, Some("aa"), None, None).unwrap();
        assert_eq!(p.expected_attempts(), 1024.0);
    }
}
