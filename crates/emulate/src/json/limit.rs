//! The limits a reading of JSON enforces: how deep values may nest and how
//! long the text may be.

use std::fmt;

/// The most arrays and objects that may stand one inside another.
///
/// A top-level array is at level one, an array inside it at level two.
/// The reader keeps one entry of its own stack a level, so the limit bounds
/// its memory as well as what a deeply nested file can ask of anything
/// that walks the value afterwards.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct NestingLimit(u32);

impl NestingLimit {
    /// 128 levels: far more than any file a model is released with needs
    /// (a safetensors header nests three deep, a tokenizer file five).
    pub const DEFAULT: Self = Self(128);

    /// No limit.
    pub const UNLIMITED: Self = Self(u32::MAX);

    /// At most `levels` levels.
    #[must_use]
    pub const fn levels(levels: u32) -> Self {
        Self(levels)
    }

    /// The number of levels.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Default for NestingLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl fmt::Display for NestingLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::UNLIMITED { formatter.pad("unlimited") } else { self.0.fmt(formatter) }
    }
}

/// The most bytes the text may have.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct LengthLimit(u64);

impl LengthLimit {
    /// 64 MiB: several times the largest tokenizer file of a released model,
    /// and far beyond a safetensors header.
    pub const DEFAULT: Self = Self(1 << 26);

    /// No limit.
    pub const UNLIMITED: Self = Self(u64::MAX);

    /// At most `bytes` bytes.
    #[must_use]
    pub const fn bytes(bytes: u64) -> Self {
        Self(bytes)
    }

    /// The number of bytes.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl Default for LengthLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl fmt::Display for LengthLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::UNLIMITED { formatter.pad("unlimited") } else { self.0.fmt(formatter) }
    }
}

/// How to read JSON: the limits the reading enforces.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ParseOptions {
    /// How deep arrays and objects may nest.
    pub nesting: NestingLimit,
    /// How long the text may be.
    pub length: LengthLimit,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_is_the_number_it_was_made_of() {
        assert_eq!(NestingLimit::levels(7).get(), 7);
        assert_eq!(LengthLimit::bytes(7).get(), 7);
        assert!(NestingLimit::DEFAULT < NestingLimit::UNLIMITED);
        assert!(LengthLimit::DEFAULT < LengthLimit::UNLIMITED);
        assert_eq!(NestingLimit::default(), NestingLimit::DEFAULT);
        assert_eq!(LengthLimit::default(), LengthLimit::DEFAULT);
        assert_eq!(
            ParseOptions::default(),
            ParseOptions { nesting: NestingLimit::DEFAULT, length: LengthLimit::DEFAULT }
        );
    }

    #[test]
    fn a_limit_prints_as_its_number_and_no_limit_as_a_word() {
        assert_eq!(NestingLimit::levels(3).to_string(), "3");
        assert_eq!(NestingLimit::UNLIMITED.to_string(), "unlimited");
        assert_eq!(LengthLimit::bytes(1024).to_string(), "1024");
        assert_eq!(LengthLimit::UNLIMITED.to_string(), "unlimited");
        assert_eq!(format!("[{:>4}]", NestingLimit::levels(5)), "[   5]");
    }
}
