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

    /// The size of the picture as [`Dimensions`], which is what a canvas
    /// that is to hold the picture is made with.
    ///
    /// An extent counts in 64 bits and saturates; a picture has sides of
    /// at most `u32::MAX` pixels, because that is as far as its
    /// [columns](crate::Column) and [rows](crate::Row) are numbered. The
    /// canvas for several pictures is the one that
    /// [encloses](Dimensions::enclosing) the dimensions of each.
    ///
    /// ```
    /// use lambda_diagram::{Dimensions, Extent, Height, Width};
    ///
    /// let extent = Extent { width: 11, height: 9, segments: 9 };
    /// assert_eq!(extent.dimensions()?, Dimensions::new(Width::new(11), Height::new(9)));
    ///
    /// let too_wide = Extent { width: 1 << 32, height: 9, segments: 9 };
    /// assert_eq!(
    ///     too_wide.dimensions().unwrap_err().to_string(),
    ///     "a picture 4294967296 pixels wide and 9 pixels high was asked for, \
    ///      and a picture is at most 4294967295 pixels a side"
    /// );
    /// # Ok::<(), lambda_diagram::PictureTooLarge>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Fails if the picture is wider or higher than `u32::MAX` pixels.
    pub fn dimensions(self) -> Result<Dimensions, PictureTooLarge> {
        match (u32::try_from(self.width), u32::try_from(self.height)) {
            (Ok(width), Ok(height)) => Ok(Dimensions::new(Width::new(width), Height::new(height))),
            _ => Err(PictureTooLarge { extent: self }),
        }
    }

    /// The size of the picture, if a diagram of `style` can be that large:
    /// a picture whose sides have numbers can still be nested deeper than
    /// binders nest.
    pub(super) fn dimensions_in(self, style: Style) -> Option<Dimensions> {
        let largest = largest_dimensions(style);
        self.dimensions().ok().filter(|dimensions| {
            dimensions.width <= largest.width && dimensions.height <= largest.height
        })
    }
}

/// An [`Extent`] that is no picture: wider or higher than the coordinates
/// of a picture reach.
///
/// This is the refusal of [`Extent::dimensions`], which knows an extent and
/// nothing else. A [`Layouter`](crate::Layouter) that refuses a term for
/// its size says so with a [`LayoutError`](crate::LayoutError), which also
/// knows the term and the style.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PictureTooLarge {
    /// The extent that was to become a picture.
    pub extent: Extent,
}

impl fmt::Display for PictureTooLarge {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "a picture {} pixels wide and {} pixels high was asked for, \
             and a picture is at most {} pixels a side",
            AtLeast(self.extent.width),
            self.extent.height,
            u32::MAX
        )
    }
}

impl std::error::Error for PictureTooLarge {}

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
            assert_eq!(largest.dimensions_in(style), Some(largest_dimensions(style)));
            assert_eq!(Extent::of(too_wide, deepest, style).dimensions_in(style), None);
            // One band more than binders can be nested.
            let too_deep = Extent::of(size(1, 1, 1), deepest, style);
            assert_eq!(too_deep.dimensions_in(style), None, "{style}");
        }
        assert_eq!(largest_dimensions(Style::Standard).height.get(), u32::MAX);
        assert_eq!(largest_dimensions(Style::Alternative).height.get(), u32::MAX - 2);
    }

    #[test]
    fn an_extent_is_a_canvas_when_both_sides_have_numbers() {
        let dimensions = |width, height| Dimensions::new(Width::new(width), Height::new(height));
        let extent = |width, height| Extent { width, height, segments: 1 };
        let longest = u64::from(u32::MAX);
        assert_eq!(extent(11, 9).dimensions(), Ok(dimensions(11, 9)));
        assert_eq!(extent(0, 0).dimensions(), Ok(dimensions(0, 0)));
        // Exactly as far as coordinates reach, and one pixel further.
        assert_eq!(extent(longest, longest).dimensions(), Ok(dimensions(u32::MAX, u32::MAX)));
        for refused in [extent(longest + 1, 9), extent(11, longest + 1), extent(u64::MAX, 9)] {
            assert_eq!(refused.dimensions(), Err(PictureTooLarge { extent: refused }));
        }
    }

    #[test]
    fn an_extent_that_is_no_canvas_says_what_was_asked_for_and_the_limit() {
        let refused = Extent { width: 7, height: 1 << 32, segments: 5 }.dimensions().unwrap_err();
        assert_eq!(
            refused.to_string(),
            "a picture 7 pixels wide and 4294967296 pixels high was asked for, \
             and a picture is at most 4294967295 pixels a side"
        );
        let saturated = Extent { width: u64::MAX, height: 3, segments: u64::MAX };
        assert_eq!(
            saturated.dimensions().unwrap_err().to_string(),
            "a picture at least 18446744073709551615 pixels wide and 3 pixels high was asked \
             for, and a picture is at most 4294967295 pixels a side"
        );
    }

    #[test]
    fn a_canvas_can_be_deeper_than_a_diagram_of_its_style() {
        // One band more than binders nest: in the alternative style the
        // rows still have numbers, so there is a canvas of that size, and
        // no diagram to draw on it.
        let too_deep = Extent::of(size(1, 1, 1), Depth::MAX, Style::Alternative);
        assert_eq!(too_deep.height, u64::from(u32::MAX));
        assert!(too_deep.dimensions().is_ok());
        assert_eq!(too_deep.dimensions_in(Style::Alternative), None);
    }
}
