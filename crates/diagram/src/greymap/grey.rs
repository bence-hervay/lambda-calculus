//! One pixel of a frame.

use std::fmt;

/// How much of an output pixel is lit, in 255ths: 0 is background and 255
/// is a pixel wholly covered by lines.
///
/// A grey says nothing about colours: whether lines are white or black is
/// decided by the [export](crate::export), as for a bitmap.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Grey(u8);

impl Grey {
    /// Nothing lit.
    pub const BACKGROUND: Self = Self(0);

    /// Everything lit.
    pub const FULL: Self = Self(u8::MAX);

    /// The grey `level / 255`.
    #[must_use]
    pub const fn new(level: u8) -> Self {
        Self(level)
    }

    /// The level, from 0 to 255.
    #[must_use]
    pub const fn get(self) -> u8 {
        self.0
    }

    /// Whether nothing is lit.
    #[must_use]
    pub const fn is_background(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Display for Grey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}
