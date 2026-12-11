//! The vertical unit of a diagram.

use lambda_term::{Depth, Level};

use crate::geometry::Row;

/// One of the horizontal bands a diagram is divided into, counted from the
/// top of the picture.
///
/// **Band `y` is where the binder of level `y` draws its line, and a
/// subterm at depth `y` starts in band `y`.** The two say the same thing
/// from both sides: an abstraction at depth `y` is the binder of level `y`,
/// its line is in band `y`, and its body, at depth `y + 1`, starts one band
/// further down.
///
/// A band owns two pixel rows, an upper one, `2y − 1`, and a lower one,
/// `2y`. Horizontal lines are drawn on lower rows; a vertical line always
/// covers both rows of every band it passes through. Band 0 has only its
/// lower row.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(super) struct Band(u32);

impl Band {
    /// The band in which the binder of `level` draws its line.
    pub(super) const fn of_binder(level: Level) -> Self {
        Self::of_subterm(level.binder_depth())
    }

    /// The band in which a subterm at `depth` starts.
    pub(super) const fn of_subterm(depth: Depth) -> Self {
        Self(depth.get())
    }

    /// The band `bands` further down.
    pub(super) const fn below(self, bands: u32) -> Self {
        Self(self.0 + bands)
    }

    /// The next band down.
    pub(super) const fn next(self) -> Self {
        self.below(1)
    }

    /// The upper of the two pixel rows of the band. Band 0 has none.
    pub(super) const fn upper_row(self) -> Row {
        Row::new(2 * self.0 - 1)
    }

    /// The lower of the two pixel rows of the band: the row of an
    /// abstraction line or of a link in this band.
    pub(super) const fn lower_row(self) -> Row {
        Row::new(2 * self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_band_owns_the_odd_row_above_its_even_row() {
        let band = |depth| Band::of_subterm(Depth::new(depth));
        assert_eq!((band(1).upper_row(), band(1).lower_row()), (Row::new(1), Row::new(2)));
        assert_eq!((band(7).upper_row(), band(7).lower_row()), (Row::new(13), Row::new(14)));
        assert_eq!(band(0).lower_row(), Row::new(0));
        assert_eq!(band(3).below(4), band(7));
        assert_eq!(band(3).next(), band(4));
    }

    #[test]
    fn a_binder_draws_its_line_in_the_band_its_abstraction_starts_in() {
        for depth in [0, 1, 5] {
            let depth = Depth::new(depth);
            // An abstraction at this depth is the binder of the next level.
            assert_eq!(Band::of_binder(depth.next_level()), Band::of_subterm(depth));
        }
    }

    #[test]
    fn the_deepest_band_ends_in_the_last_row_but_one() {
        let deepest = Band::of_subterm(Depth::MAX);
        assert_eq!(deepest.lower_row(), Row::new(u32::MAX - 1));
    }
}
