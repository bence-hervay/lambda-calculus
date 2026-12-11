//! The bound on how large a bitmap is built.

use std::fmt;

/// The most pixels a bitmap that is being built may hold.
///
/// The bitmap of a diagram grows with the *product* of the number of
/// variables of the term and its nesting depth, so its size is worked out
/// first and compared with this limit before any memory is asked for.
///
/// # Memory
///
/// A bitmap takes one bit per pixel, with every row rounded up to a whole
/// byte: `height × ⌈width ∕ 8⌉` bytes. For a picture many pixels wide that
/// is an eighth of a byte per pixel, 32 MiB at the
/// [default limit](Self::DEFAULT). Narrow pictures waste most of their last
/// byte: a diagram is at least three pixels wide, and a tower of
/// abstractions three pixels wide takes a whole byte per row, a third of a
/// byte per pixel, which is 85 MiB at the default limit. A bitmap one pixel
/// wide, which no diagram is, takes a byte per pixel. In every case the
/// bitmap is never more bytes than it has pixels.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct PixelLimit(u64);

impl PixelLimit {
    /// 2²⁸ pixels: a square of 16384 pixels a side.
    pub const DEFAULT: Self = Self(1 << 28);

    /// No bound but the memory of the machine: a bitmap that cannot be
    /// allocated is an [error](crate::BitmapError::OutOfMemory), not a
    /// crash.
    pub const UNLIMITED: Self = Self(u64::MAX);

    /// A limit of exactly `pixels` pixels.
    #[must_use]
    pub const fn pixels(pixels: u64) -> Self {
        Self(pixels)
    }

    /// The number of pixels allowed.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// The [default](Self::DEFAULT) limit.
impl Default for PixelLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl fmt::Display for PixelLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_the_documented_constant() {
        assert_eq!(PixelLimit::default(), PixelLimit::DEFAULT);
        assert_eq!(PixelLimit::DEFAULT.get(), 16_384 * 16_384);
        assert_eq!(PixelLimit::pixels(99).get(), 99);
        assert_eq!(PixelLimit::pixels(99).to_string(), "99");
        assert!(PixelLimit::DEFAULT < PixelLimit::UNLIMITED);
        assert_eq!(size_of::<PixelLimit>(), size_of::<u64>());
    }
}
