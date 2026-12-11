//! The two states of a pixel.

/// What a pixel of a [`Bitmap`](super::Bitmap) is: part of a line, or
/// background.
///
/// A bitmap has no colours. Whether lit means white or black is decided
/// when the bitmap is [exported](crate::export).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Pixel {
    /// Background: stored as a zero bit.
    #[default]
    Unlit,
    /// Part of a line: stored as a one bit.
    Lit,
}

impl Pixel {
    /// Both states.
    pub const ALL: [Self; 2] = [Self::Unlit, Self::Lit];

    /// Whether the pixel is part of a line.
    #[must_use]
    pub const fn is_lit(self) -> bool {
        matches!(self, Self::Lit)
    }

    /// The pixel a stored bit stands for.
    pub(crate) const fn of_bit(bit: bool) -> Self {
        if bit { Self::Lit } else { Self::Unlit }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pixel_is_unlit_until_something_is_drawn() {
        assert_eq!(Pixel::default(), Pixel::Unlit);
        assert!(Pixel::Lit.is_lit());
        assert!(!Pixel::Unlit.is_lit());
        assert_eq!(Pixel::ALL.map(|pixel| Pixel::of_bit(pixel.is_lit())), Pixel::ALL);
    }
}
