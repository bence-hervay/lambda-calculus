//! Whole factors by which a picture is enlarged.

use std::fmt;
use std::num::NonZeroU32;

/// How many times larger a picture is drawn: every pixel becomes a square of
/// this many pixels a side. Never zero.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Scale(NonZeroU32);

impl Scale {
    /// The original size.
    pub const ONE: Self = Self(NonZeroU32::MIN);

    /// A scale of `factor`, or `None` if `factor` is zero.
    #[must_use]
    pub const fn new(factor: u32) -> Option<Self> {
        match NonZeroU32::new(factor) {
            Some(factor) => Some(Self(factor)),
            None => None,
        }
    }

    /// The factor.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

impl Default for Scale {
    fn default() -> Self {
        Self::ONE
    }
}

impl fmt::Display for Scale {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scale_is_never_zero() {
        assert_eq!(Scale::new(0), None);
        assert_eq!(Scale::new(1), Some(Scale::ONE));
        assert_eq!(Scale::default(), Scale::ONE);
        let twelve = Scale::new(12).expect("twelve is not zero");
        assert_eq!(twelve.get(), 12);
        assert_eq!(twelve.to_string(), "12");
        assert_eq!(size_of::<Option<Scale>>(), size_of::<u32>());
    }
}
