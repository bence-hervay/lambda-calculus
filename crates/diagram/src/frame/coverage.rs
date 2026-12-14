//! How much of an output pixel is lit, exactly.

use super::error::FrameError;
use super::rounding::Rounding;
use crate::bitmap::PixelLimit;
use crate::geometry::{Column, Dimensions, Row};
use crate::greymap::{Grey, Greymap};

/// The part of an output pixel that lines of the picture cover: the
/// fraction `lit / area`, exact.
///
/// The box of the picture an output pixel stands for is measured in small
/// cells: a pixel of the picture is `numerator` of them a side on each
/// axis, and an output pixel `denominator`, so that every edge of either
/// lies on the edge of a cell. `area` is the number of cells in the box and
/// `lit` the number of them inside lit pixels.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Coverage {
    lit: u128,
    area: u128,
}

impl Coverage {
    /// The coverage `lit / area`, or `None` if `area` is zero or less than
    /// `lit`.
    #[must_use]
    pub const fn new(lit: u128, area: u128) -> Option<Self> {
        if area == 0 || lit > area { None } else { Some(Self { lit, area }) }
    }

    /// The cells of the box that are lit.
    #[must_use]
    pub const fn lit(self) -> u128 {
        self.lit
    }

    /// The cells of the box.
    #[must_use]
    pub const fn area(self) -> u128 {
        self.area
    }

    /// The grey of the pixel, rounded as `rounding` says; see
    /// [`Rounding`] for the rule.
    #[must_use]
    pub const fn grey(self, rounding: Rounding) -> Grey {
        let nearest = nearest_grey(self.lit, self.area);
        let level = match rounding {
            Rounding::Visible if nearest == 0 && self.lit > 0 => 1,
            Rounding::Visible | Rounding::Nearest => nearest,
        };
        Grey::new(level)
    }
}

/// `⌊(510 · lit + area) / (2 · area)⌋`, the nearest of the 256 greys to
/// `lit / area` with ties going up, for `lit` at most `area`.
const fn nearest_grey(lit: u128, area: u128) -> u8 {
    if area < 1 << 119 {
        // Nothing here reaches 2¹²⁸.
        return ((510 * lit + area) / (2 * area)) as u8;
    }
    // The grey is the largest `g` with `(2g − 1) · area ≤ 510 · lit`,
    // compared in 256 bits.
    let twice_lit = product(lit, 510);
    let (mut low, mut high) = (0_u8, u8::MAX);
    while low < high {
        let middle = high - (high - low) / 2;
        let bound = product(area, 2 * middle as u64 - 1);
        if bound.0 < twice_lit.0 || (bound.0 == twice_lit.0 && bound.1 <= twice_lit.1) {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    low
}

/// `value · factor` in 256 bits, as its high and low halves.
const fn product(value: u128, factor: u64) -> (u128, u128) {
    let low_part = (value as u64) as u128 * factor as u128;
    let high_part = (value >> 64) * factor as u128;
    let (low, carry) = low_part.overflowing_add(high_part << 64);
    ((high_part >> 64) + carry as u128, low)
}

/// The grey of a pixel of which `lit` of `area` cells are lit, by the rule
/// of [`Coverage::grey`], in 64-bit arithmetic where it is exact.
pub(super) fn grey_of(lit: u64, area: u64, rounding: Rounding) -> u8 {
    if lit == 0 {
        return 0;
    }
    let nearest = if area < 1 << 54 {
        (510 * lit + area) / (2 * area)
    } else {
        let wide = (510 * u128::from(lit) + u128::from(area)) / (2 * u128::from(area));
        wide as u64
    };
    let level = match rounding {
        Rounding::Visible => nearest.max(1),
        Rounding::Nearest => nearest,
    };
    level as u8
}

/// The exact coverage of every pixel of a frame.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Coverages {
    dimensions: Dimensions,
    /// The cells of one output pixel.
    area: u64,
    /// The lit cells of every pixel, row after row from the top.
    lit: Vec<u64>,
}

impl Coverages {
    /// The coverages of a frame of `dimensions`, from the lit cells of
    /// each pixel row by row, in boxes of `area` cells.
    pub(crate) fn from_parts(dimensions: Dimensions, area: u64, lit: Vec<u64>) -> Self {
        debug_assert_eq!(lit.len() as u64, dimensions.pixel_count(), "one count a pixel");
        debug_assert!(lit.iter().all(|&lit| lit <= area), "a box holds its lit cells");
        Self { dimensions, area, lit }
    }

    /// The size of the frame.
    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    /// The coverage of the pixel at `column` and `row`, or `None` outside
    /// the frame.
    #[must_use]
    pub fn get(&self, column: Column, row: Row) -> Option<Coverage> {
        self.dimensions.contains(column, row).then(|| {
            let offset =
                row.get() as usize * self.dimensions.width.get() as usize + column.get() as usize;
            Coverage { lit: u128::from(self.lit[offset]), area: u128::from(self.area) }
        })
    }

    /// The frame in greys, each rounded as `rounding` says.
    ///
    /// # Errors
    ///
    /// Fails if there is no memory for the greymap.
    pub fn greymap(&self, rounding: Rounding) -> Result<Greymap, FrameError> {
        let mut greymap = Greymap::new(self.dimensions, PixelLimit::UNLIMITED)?;
        for (grey, &lit) in greymap.as_bytes_mut().iter_mut().zip(&self.lit) {
            *grey = grey_of(lit, self.area, rounding);
        }
        Ok(greymap)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn grey(lit: u128, area: u128, rounding: Rounding) -> u8 {
        Coverage::new(lit, area).unwrap().grey(rounding).get()
    }

    #[test]
    fn a_coverage_is_a_fraction_of_at_most_one() {
        assert_eq!(Coverage::new(3, 2), None);
        assert_eq!(Coverage::new(0, 0), None);
        let half = Coverage::new(2, 4).unwrap();
        assert_eq!((half.lit(), half.area()), (2, 4));
    }

    #[test]
    fn the_grey_is_the_nearest_and_a_faint_pixel_stays_visible_unless_asked() {
        assert_eq!(grey(0, 7, Rounding::Visible), 0);
        assert_eq!(grey(7, 7, Rounding::Nearest), 255);
        assert_eq!(grey(1, 2, Rounding::Nearest), 128, "127.5 goes up");
        // 1/510 is exactly half of the step to grey 1: it goes up.
        assert_eq!(grey(1, 510, Rounding::Nearest), 1);
        assert_eq!(grey(1, 511, Rounding::Nearest), 0);
        assert_eq!(grey(1, 511, Rounding::Visible), 1);
        assert_eq!(grey(1, u128::MAX, Rounding::Visible), 1);
        assert_eq!(grey(1, u128::MAX, Rounding::Nearest), 0);
        assert_eq!(grey(u128::MAX, u128::MAX, Rounding::Nearest), 255);
        // 509/510 is the least coverage that is 255.
        assert_eq!(grey(509, 510, Rounding::Nearest), 255);
        assert_eq!(grey(508, 510, Rounding::Nearest), 254);
    }

    proptest! {
        /// A coverage means its value: the same fraction in larger cells,
        /// past 2¹¹⁹ where the grey is worked out in 256 bits, is the
        /// same grey.
        #[test]
        fn the_grey_depends_on_the_fraction_alone(
            area in 1_u128..100_000,
            numerator in 0_u128..=1_000,
            shift in 0_u32..108,
            nearest in any::<bool>(),
        ) {
            let rounding = if nearest { Rounding::Nearest } else { Rounding::Visible };
            let lit = area * numerator / 1_000;
            let scaled = grey(lit << shift, area << shift, rounding);
            prop_assert_eq!(scaled, grey(lit, area, rounding));
        }

        #[test]
        fn the_fast_grey_is_the_exact_one(
            area in prop_oneof![1_u64..2000, 1_u64..(1 << 54), (1_u64 << 54)..u64::MAX],
            fraction in 0.0_f64..=1.0,
            nearest in any::<bool>(),
        ) {
            let rounding = if nearest { Rounding::Nearest } else { Rounding::Visible };
            let lit = ((area as f64) * fraction) as u64;
            let lit = lit.min(area);
            let exact = grey(u128::from(lit), u128::from(area), rounding);
            prop_assert_eq!(grey_of(lit, area, rounding), exact);
        }
    }
}

/// The coverage of a frame split by marked subterms, as
/// [`frame_coverage_marked`](crate::Layouter::frame_coverage_marked)
/// counts it: added up pixel by pixel, the parts are the whole coverage.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MarkedCoverages {
    /// What lies inside no marked occurrence.
    pub rest: Coverages,
    /// What lies inside the occurrences of each mark, in the order the
    /// marks were given.
    pub marks: Vec<Coverages>,
}
