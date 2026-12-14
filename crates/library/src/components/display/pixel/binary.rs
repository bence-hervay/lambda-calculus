//! Two pixels of most contrast, for pictures of two colours.

use super::shade::Shade;
use super::size::PixelSize;

/// The emptiest pixel of a size and the densest, which share their
/// footprint exactly, so that a write swaps one for the other: off is
/// [`Shade::empty`], on is [`Shade::full`].
///
/// Neither can go further. A column of a diagram is lined from the top down
/// to its occurrence, and its stem runs from its binder down to its link:
/// what a column lights is an interval, so a texture is the same in every
/// band and only its slots can differ.
///
/// * Off lights the least a pitch can: one mark, the bar that ends the
///   pixel and the two stems the border needs, `8` pixels of a band's `8P`.
///   Its other slots are occurrences that the pixel's width needs; their
///   stems end in a balanced tree of links at the top, the shallowest tree
///   that holds them, the only scaffolding it adds.
/// * On lines every slot and gives it a stem, five pixels of a slot's eight
///   in every band, the densest texture a diagram has; the links of its
///   slots hang below the lines, as shallow as a tree of them can be.
///
/// So the contrast grows with the size: a pitch has `P` slots and the trees
/// `log₂ P` levels, and off tends to black, `1/P` and its tree, while on
/// tends to five eighths.
///
/// ```
/// use lambda_library::components::display::pixel::{Binary, PixelSize, Shade};
///
/// let binary = Binary::new(PixelSize::new(8)?);
/// assert_eq!(binary.off(), Shade::empty(binary.size()));
/// assert_eq!(binary.shade(true), binary.on());
/// let (off, on) = (binary.off().texture(), binary.on().texture());
/// // A band of off lights one pixel of eighty, of on 393 of 640.
/// assert_eq!((80 * off.lit, off.area), (off.area, 640));
/// assert_eq!(on.lit, 393);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Binary {
    size: PixelSize,
}

impl Binary {
    /// The pair of `size`.
    #[must_use]
    pub const fn new(size: PixelSize) -> Self {
        Self { size }
    }

    /// The size of both pixels.
    #[must_use]
    pub const fn size(self) -> PixelSize {
        self.size
    }

    /// The emptiest pixel.
    #[must_use]
    pub const fn off(self) -> Shade {
        Shade::empty(self.size)
    }

    /// The densest pixel.
    #[must_use]
    pub const fn on(self) -> Shade {
        Shade::full(self.size)
    }

    /// On if `on`, off if not.
    #[must_use]
    pub const fn shade(self, on: bool) -> Shade {
        if on { self.on() } else { self.off() }
    }
}
