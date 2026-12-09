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

/// The one character position after `npub1` that is not free: the 52nd holds x's lowest bit
/// followed by four zero bits, so it is always `q` (0) or `s` (16).
const LAST_DATA_CHAR: usize = 51;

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
        // Where the text would sit over the 52nd character, if prefix or suffix puts it there.
        let over_last_data_char = match kind {
            Kind::Prefix => Some(LAST_DATA_CHAR),
            Kind::Suffix => LAST_DATA_CHAR.checked_sub(NPUB_CHARS - text.len()),
            Kind::Contains => None,
        };
        if let Some(i) = over_last_data_char
            && let Some(c) = text.as_bytes().get(i)
            && !matches!(c, b'q' | b's')
        {
            return Err(invalid(format!(
                "{kind}:{text} can never match: it puts {:?} at the 52nd character after npub1, \
                 which is always q or s",
                *c as char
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

    /// Roughly the chance that a random key satisfies the condition, counting every character
    /// as one of 32 equally likely ones.
    pub fn probability(&self) -> f64 {
        let len = self.text.len();
        let at_one_place = 32f64.powi(-(len as i32));
        match self.kind {
            Kind::Prefix | Kind::Suffix => at_one_place,
            Kind::Contains => (at_one_place * (NPUB_CHARS - len + 1) as f64).min(1.0),
        }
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

    /// Roughly the chance that a random key satisfies every condition, taking them to be
    /// independent.
    pub fn probability(&self) -> f64 {
        self.0.iter().map(Condition::probability).product()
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

    /// Roughly the chance that a random key matches at least one group, taking the groups to
    /// be independent. On average a match turns up every `1 / probability` keys.
    pub fn probability(&self) -> f64 {
        // 1 − Π(1 − p), through logarithms: written out directly, 1 − p rounds to 1 once p is
        // below about 1e-16 (an 11-character prefix), and the whole thing to 0.
        let log_none = self
            .0
            .iter()
            .map(|group| (-group.probability()).ln_1p())
            .sum::<f64>();
        -log_none.exp_m1()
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
        rejects(&format!("prefix:{}p", "q".repeat(51)), "never match");
        rejects(&format!("suffix:p{}", "q".repeat(6)), "never match");
    }

    #[test]
    fn the_52nd_character_may_be_q_or_s() {
        group(&format!("prefix:{}s", "q".repeat(51)));
        group(&format!("suffix:q{}", "p".repeat(6)));
        // Shorter suffixes stay inside the checksum, which can be anything.
        group(&format!("suffix:{}", "p".repeat(6)));
        group(&format!("contains:{}", "p".repeat(10)));
    }

    #[test]
    fn probabilities() {
        // Patterns::probability goes through logarithms, which costs the last bit or so.
        #[track_caller]
        fn close(got: f64, expected: f64) {
            assert!(
                (got / expected - 1.0).abs() < 1e-12,
                "probability {got:e}, expected {expected:e}"
            );
        }
        let p = |groups: &[&str]| {
            let groups = groups.iter().map(|g| group(g)).collect();
            Patterns::new(groups).unwrap().probability()
        };
        close(p(&["prefix:zap"]), 1.0 / 32768.0);
        close(p(&["prefix:zap,suffix:q"]), 1.0 / 32768.0 / 32.0);
        close(p(&["contains:q"]), 1.0);
        close(p(&["contains:qq"]), 57.0 / 1024.0);
        close(p(&["prefix:q", "prefix:p"]), 1.0 - (31.0f64 / 32.0).powi(2));
        close(p(&["contains:q", "prefix:p"]), 1.0);

        // Long patterns keep their tiny probabilities instead of rounding to 0.
        for len in [10, 20, 51] {
            let text = "q".repeat(len);
            let one = 32f64.powi(-(len as i32));
            close(p(&[&format!("prefix:{text}")]), one);
            close(
                p(&[&format!("prefix:{text}"), &format!("suffix:{text}")]),
                2.0 * one,
            );
        }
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
