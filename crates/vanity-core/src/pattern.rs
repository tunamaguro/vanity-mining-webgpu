//! What to look for in an npub.
//!
//! A [`Condition`] looks at the 58 characters after `npub1`: 52 for the key and 6 for the
//! checksum. A [`Group`] holds when every one of its conditions holds, and [`Patterns`] match a
//! key when at least one of their groups holds.
//!
//! The text form, which [`Group`] parses: conditions written `kind:text` and joined by commas,
//! such as `prefix:zap,suffix:xyz`. The kinds are `prefix`, `suffix` and `contains`.

use core::fmt;
use core::str::FromStr;

use crate::error::{Error, ErrorKind, Result};
use crate::nip19::{ALPHABET, NPUB_PREFIX};

/// How many characters a condition can see: everything after `npub1`.
pub const NPUB_CHARS: usize = 58;

/// u32 words per condition in the layout of `Condition` in `shaders/pattern.wgsl`.
pub const CONDITION_WORDS: usize = 3 + NPUB_CHARS;

/// Where in the characters a condition's text has to appear.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// At the start.
    Prefix,
    /// At the end.
    Suffix,
    /// Anywhere.
    Contains,
}

impl Kind {
    /// The value of `KIND_*` in `shaders/pattern.wgsl`.
    fn code(self) -> u32 {
        match self {
            Self::Prefix => 0,
            Self::Suffix => 1,
            Self::Contains => 2,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Prefix => "prefix",
            Self::Suffix => "suffix",
            Self::Contains => "contains",
        }
    }
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Kind {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        [Self::Prefix, Self::Suffix, Self::Contains]
            .into_iter()
            .find(|kind| kind.name() == s)
            .ok_or_else(|| {
                invalid(format!(
                    "unknown kind {s:?}: use prefix, suffix or contains"
                ))
            })
    }
}

/// One kind of text at one kind of place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Condition {
    kind: Kind,
    text: String,
}

impl Condition {
    /// `text` may be in either case, and a prefix may include the `npub1` at the start.
    pub fn new(kind: Kind, text: &str) -> Result<Self> {
        let mut text = text.to_ascii_lowercase();
        if kind == Kind::Prefix
            && let Some(rest) = text.strip_prefix(NPUB_PREFIX)
        {
            text = rest.to_string();
        }
        if text.is_empty() {
            return Err(invalid(format!("the {kind} is empty")));
        }
        if let Some(c) = text
            .chars()
            .find(|&c| !c.is_ascii() || !ALPHABET.contains(&(c as u8)))
        {
            return Err(invalid(format!(
                "{c:?} in {kind}:{text} never appears in an npub, which only uses {}",
                core::str::from_utf8(ALPHABET).unwrap()
            )));
        }
        if text.len() > NPUB_CHARS {
            return Err(invalid(format!(
                "{kind}:{text} is {} characters long, but an npub has only {NPUB_CHARS} after npub1",
                text.len()
            )));
        }
        Ok(Self { kind, text })
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// The text in lower case, without `npub1`.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Whether the condition holds for `chars`, the characters after `npub1`.
    pub fn matches(&self, chars: &str) -> bool {
        match self.kind {
            Kind::Prefix => chars.starts_with(&self.text),
            Kind::Suffix => chars.ends_with(&self.text),
            Kind::Contains => chars.contains(&self.text),
        }
    }
}

impl fmt::Display for Condition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.kind, self.text)
    }
}

/// Conditions that must all hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Group(Vec<Condition>);

impl Group {
    pub fn new(conditions: Vec<Condition>) -> Result<Self> {
        if conditions.is_empty() {
            return Err(invalid("a group needs at least one condition"));
        }
        Ok(Self(conditions))
    }

    pub fn conditions(&self) -> &[Condition] {
        &self.0
    }

    /// Whether every condition holds for `chars`, the characters after `npub1`.
    pub fn matches(&self, chars: &str) -> bool {
        self.0.iter().all(|condition| condition.matches(chars))
    }
}

impl FromStr for Group {
    type Err = Error;

    /// Parses `kind:text,kind:text,...`.
    fn from_str(s: &str) -> Result<Self> {
        let mut conditions = Vec::new();
        for part in s.split(',') {
            let part = part.trim();
            let Some((kind, text)) = part.split_once(':') else {
                return Err(invalid(format!(
                    "{part:?} should look like kind:text, for example prefix:zap"
                )));
            };
            conditions.push(Condition::new(kind.trim().parse()?, text.trim())?);
        }
        Self::new(conditions)
    }
}

impl fmt::Display for Group {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, condition) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(",")?;
            }
            write!(f, "{condition}")?;
        }
        Ok(())
    }
}

/// Groups of which at least one must hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Patterns(Vec<Group>);

impl Patterns {
    pub fn new(groups: Vec<Group>) -> Result<Self> {
        if groups.is_empty() {
            return Err(invalid("there has to be at least one pattern"));
        }
        Ok(Self(groups))
    }

    pub fn groups(&self) -> &[Group] {
        &self.0
    }

    /// The index of the first group that holds for `npub` (a whole `npub1...` string).
    pub fn matching_group(&self, npub: &str) -> Option<usize> {
        let chars = npub
            .strip_prefix(NPUB_PREFIX)
            .expect("an npub starts with npub1");
        self.0.iter().position(|group| group.matches(chars))
    }

    /// Every condition in the layout of `Condition` in `shaders/pattern.wgsl`, group by group:
    /// group index, kind, length, then the characters as 5-bit values, padded with zeros to 58.
    pub fn to_gpu_words(&self) -> Vec<u32> {
        let mut words = Vec::new();
        for (group, conditions) in self.0.iter().enumerate() {
            for condition in conditions.conditions() {
                let start = words.len();
                words.extend([
                    group as u32,
                    condition.kind.code(),
                    condition.text.len() as u32,
                ]);
                words.extend(condition.text.bytes().map(char_value));
                words.resize(start + CONDITION_WORDS, 0);
            }
        }
        words
    }
}

impl fmt::Display for Patterns {
    /// The groups, separated by ` | `.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, group) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(" | ")?;
            }
            write!(f, "{group}")?;
        }
        Ok(())
    }
}

/// The 5-bit value of a bech32 character, which must be in [`ALPHABET`].
fn char_value(c: u8) -> u32 {
    ALPHABET
        .iter()
        .position(|&a| a == c)
        .expect("checked by Condition::new") as u32
}

#[track_caller]
fn invalid(note: impl Into<std::borrow::Cow<'static, str>>) -> Error {
    Error::new(ErrorKind::InvalidPattern).with_note(note)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(s: &str) -> Group {
        s.parse().unwrap_or_else(|e| panic!("{s}: {e:?}"))
    }

    fn rejects(s: &str, why: &str) {
        let error = s.parse::<Group>().expect_err(s);
        assert_eq!(error.kind(), &ErrorKind::InvalidPattern);
        let debug = format!("{error:?}");
        assert!(debug.contains(why), "{s}: {debug}");
    }

    #[test]
    fn parses_and_prints_groups() {
        // Only a prefix drops npub1; "npub1" could never appear later anyway (no b or 1).
        let parsed = group(" prefix:NPUB1Zap , suffix:xyz,contains:Q9");
        assert_eq!(parsed.to_string(), "prefix:zap,suffix:xyz,contains:q9");
        assert_eq!(parsed.conditions()[0].kind(), Kind::Prefix);
    }

    #[test]
    fn rejects_bad_patterns() {
        rejects("prefix:", "empty");
        rejects("prefix:abc", "'b'");
        rejects("contains:nostr", "'o'");
        rejects(&format!("suffix:{}", "q".repeat(59)), "59 characters");
        rejects("start:abc", "unknown kind");
        rejects("zap", "kind:text");
        rejects("prefix:zap,", "kind:text");
    }

    #[test]
    fn first_matching_group_wins() {
        let patterns =
            Patterns::new(vec![group("prefix:qq,suffix:zz"), group("contains:x")]).unwrap();
        let npub = |chars: &str| format!("npub1{chars}");
        assert_eq!(patterns.matching_group(&npub("qqxzz")), Some(0));
        assert_eq!(patterns.matching_group(&npub("qqx")), Some(1));
        assert_eq!(patterns.matching_group(&npub("qqzz")), Some(0));
        assert_eq!(patterns.matching_group(&npub("pqzz")), None);
    }

    #[test]
    fn gpu_layout() {
        let patterns =
            Patterns::new(vec![group("prefix:qp"), group("suffix:l,contains:z")]).unwrap();
        let words = patterns.to_gpu_words();
        assert_eq!(words.len(), 3 * CONDITION_WORDS);
        assert_eq!(words[..5], [0, 0, 2, 0, 1]);
        assert_eq!(words[CONDITION_WORDS..CONDITION_WORDS + 4], [1, 1, 1, 31]);
        assert_eq!(
            words[2 * CONDITION_WORDS..2 * CONDITION_WORDS + 4],
            [1, 2, 1, 2]
        );
        assert!(words[5..CONDITION_WORDS].iter().all(|&w| w == 0));
    }
}
