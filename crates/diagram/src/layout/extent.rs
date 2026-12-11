//! The size of a diagram that has not been built.

use std::fmt;

use lambda_term::Depth;

use super::footprint::Size;
use crate::diagram::Style;
use crate::geometry::{Dimensions, Height, Width};

/// How large the diagram of a term is: the size of its picture and the
/// number of its segments.
///
/// An extent is worked out on the term as a graph, without laying anything
/// out, so it is known in no time even for a term whose diagram could never
/// be built. Get one from [`Layouter::extent`](crate::Layouter::extent);
/// the [errors](crate::LayoutError) of layout carry the extent of what they
/// refused.
///
/// The numbers count things that sharing makes astronomically many, so they
/// **saturate**: `u64::MAX` means "at least `u64::MAX`". `Display` and the
/// error messages write a saturated number as `at least 18446744073709551615`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Extent {
    /// The width of the picture in pixels: four for every variable
    /// occurrence, less one. Saturating.
    pub width: u64,
    /// The height of the picture in pixels. Exact: nesting cannot be deeper
    /// than a store has nodes.
    pub height: u64,
    /// The number of segments in the diagram. Saturating.
    pub segments: u64,
}

impl Extent {
    /// The extent of a term whose picture has the given size and whose
    /// free variables need `free_depth` invisible binders.
    pub(super) fn of(size: Size, free_depth: Depth, style: Style) -> Self {
        // Every term has a variable, and every variable a binder, drawn or
        // not: there is at least one band, and the subtraction is safe.
        let bands = u64::from(free_depth.get()) + u64::from(size.height);
        let height = match style {
            Style::Standard => 2 * bands + 1,
            Style::Alternative => 2 * bands - 1,
        };
        // The gap to a right neighbour is not part of the picture.
        let width = match size.pitch() {
            u64::MAX => u64::MAX,
            pitch => pitch - 1,
        };
        Self { width, height, segments: size.segments }
    }

    /// The number of pixels in the picture. Saturating.
    #[must_use]
    pub const fn pixel_count(self) -> u64 {
        self.width.saturating_mul(self.height)
    }

    /// The size of the picture, if a diagram of `style` can be that large.
    pub(super) fn dimensions(self, style: Style) -> Option<Dimensions> {
        let largest = largest_dimensions(style);
        let width = u32::try_from(self.width).ok().filter(|&width| width <= largest.width.get())?;
        let height =
            u32::try_from(self.height).ok().filter(|&height| height <= largest.height.get())?;
        Some(Dimensions::new(Width::new(width), Height::new(height)))
    }
}

/// The size of the largest diagram there can be in `style`.
///
/// Columns end at `u32::MAX`, and a diagram has at most as many bands as
/// binders can be nested, [`Depth::MAX`]. That many bands are `u32::MAX`
/// rows in the standard style and two rows fewer in the alternative style.
pub(super) const fn largest_dimensions(style: Style) -> Dimensions {
    let rows = match style {
        Style::Standard => 2 * Depth::MAX.get() + 1,
        Style::Alternative => 2 * Depth::MAX.get() - 1,
    };
    Dimensions::new(Width::new(u32::MAX), Height::new(rows))
}

/// A count that may have saturated, written so that it cannot be mistaken
/// for an exact one.
pub(super) struct AtLeast(pub(super) u64);

impl fmt::Display for AtLeast {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            u64::MAX => write!(formatter, "at least {}", u64::MAX),
            exact => exact.fmt(formatter),
        }
    }
}

/// For example `11 pixels wide and 9 pixels high, in 10 segments`.
impl fmt::Display for Extent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} pixels wide and {} pixels high, in {} segments",
            AtLeast(self.width),
            self.height,
            AtLeast(self.segments)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn size(variables: u64, height: u32, segments: u64) -> Size {
        Size { variables, segments, height }
    }

    #[test]
    fn the_picture_is_four_columns_a_variable_and_two_rows_a_band() {
        let church_two = size(3, 4, 9);
        let standard = Extent::of(church_two, Depth::ZERO, Style::Standard);
        assert_eq!(standard, Extent { width: 11, height: 9, segments: 9 });
        assert_eq!(standard.pixel_count(), 99);
        assert_eq!(standard.to_string(), "11 pixels wide and 9 pixels high, in 9 segments");
        let alternative = Extent::of(church_two, Depth::ZERO, Style::Alternative);
        assert_eq!(alternative, Extent { width: 11, height: 7, segments: 9 });
    }

    #[test]
    fn invisible_binders_add_their_bands() {
        let extent = Extent::of(size(1, 0, 1), Depth::new(3), Style::Standard);
        assert_eq!(extent, Extent { width: 3, height: 7, segments: 1 });
    }

    #[test]
    fn saturated_counts_stay_saturated_and_say_so() {
        let extent = Extent::of(size(u64::MAX, 100, u64::MAX), Depth::ZERO, Style::Standard);
        assert_eq!(extent, Extent { width: u64::MAX, height: 201, segments: u64::MAX });
        assert_eq!(extent.pixel_count(), u64::MAX);
        assert_eq!(
            extent.to_string(),
            "at least 18446744073709551615 pixels wide and 201 pixels high, \
             in at least 18446744073709551615 segments"
        );
        // A pitch that saturates only when multiplied is saturated too.
        let nearly = Extent::of(size(u64::MAX / 2, 0, 1), Depth::new(1), Style::Standard);
        assert_eq!(nearly.width, u64::MAX);
    }

    #[test]
    fn the_largest_diagram_is_as_wide_as_columns_go_and_as_deep_as_binders_nest() {
        let widest = size(1 << 30, 0, 1);
        let too_wide = size((1 << 30) + 1, 0, 1);
        let deepest = Depth::MAX;
        for style in Style::ALL {
            let largest = Extent::of(widest, deepest, style);
            assert_eq!(largest.dimensions(style), Some(largest_dimensions(style)));
            assert_eq!(Extent::of(too_wide, deepest, style).dimensions(style), None);
            // One band more than binders can be nested.
            let too_deep = Extent::of(size(1, 1, 1), deepest, style);
            assert_eq!(too_deep.dimensions(style), None, "{style}");
        }
        assert_eq!(largest_dimensions(Style::Standard).height.get(), u32::MAX);
        assert_eq!(largest_dimensions(Style::Alternative).height.get(), u32::MAX - 2);
    }
}
