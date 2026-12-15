//! A picture cut into bands stacked like lines of text.

use std::num::{NonZeroU32, NonZeroU64};

/// How a frame cuts the picture into bands, stacked top to bottom like
/// the lines of a text.
///
/// Band `k` is the columns of the picture from `k · width` up to
/// `(k + 1) · width`, drawn with its left edge where the left edge of the
/// picture is and its top `k · pitch` output rows below the top of the
/// picture; it owns the output rows from its top up to the top of the
/// next band. Lines and stems that cross the edge of a band are cut
/// there, and what lies below the rows of a band or right of the last
/// band is not drawn.
///
/// A diagram of a large computation is far wider than high, and kept in
/// proportion it is a thin line across a frame; cut into bands it can
/// fill the frame at one scale on both axes. See
/// [`Framing::Bands`](crate::Framing::Bands).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Bands {
    /// How many bands there are.
    pub count: NonZeroU32,
    /// The columns of the picture in each band.
    pub width: NonZeroU64,
    /// The output rows from the top of one band to the top of the next: a
    /// band and the gap below it.
    pub pitch: NonZeroU32,
}

impl Bands {
    /// One band, the whole picture: a frame that is not cut.
    pub const ONE: Self =
        Self { count: NonZeroU32::MIN, width: NonZeroU64::MAX, pitch: NonZeroU32::MAX };

    /// The band that column `column` of the picture falls in, which may be
    /// past the last.
    pub(crate) const fn of(self, column: u64) -> u64 {
        match self.width.get() {
            // A frame that is not cut, as most are, divides nothing.
            u64::MAX => (column == u64::MAX) as u64,
            width => column / width,
        }
    }

    /// The first column of the picture in band `band`.
    pub(crate) const fn first_column(self, band: u64) -> u64 {
        band * self.width.get()
    }

    /// Whether `band` is one of the bands.
    pub(crate) const fn contains(self, band: u64) -> bool {
        band < self.count.get() as u64
    }

    /// The output row of the top of band `band` when the picture's top is
    /// in output row `origin`.
    pub(crate) const fn top(self, origin: u32, band: u64) -> u64 {
        origin as u64 + band * self.pitch.get() as u64
    }

    /// The band that owns output row `row` when the picture's top is in
    /// output row `origin`, if any does.
    pub(crate) const fn owning(self, origin: u32, row: u64) -> Option<u64> {
        if row < origin as u64 {
            return None;
        }
        let band = (row - origin as u64) / self.pitch.get() as u64;
        if self.contains(band) { Some(band) } else { None }
    }
}

impl Default for Bands {
    fn default() -> Self {
        Self::ONE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_band_is_a_run_of_columns_and_owns_the_rows_down_to_the_next() {
        let bands = Bands {
            count: NonZeroU32::new(3).unwrap(),
            width: NonZeroU64::new(10).unwrap(),
            pitch: NonZeroU32::new(4).unwrap(),
        };
        assert_eq!((bands.of(0), bands.of(9), bands.of(10), bands.of(35)), (0, 0, 1, 3));
        assert!(bands.contains(2) && !bands.contains(3));
        assert_eq!((bands.first_column(2), bands.top(5, 2)), (20, 13));
        assert_eq!(bands.owning(5, 4), None);
        assert_eq!(bands.owning(5, 5), Some(0));
        assert_eq!(bands.owning(5, 8), Some(0));
        assert_eq!(bands.owning(5, 9), Some(1));
        assert_eq!(bands.owning(5, 16), Some(2));
        assert_eq!(bands.owning(5, 17), None);
        assert_eq!(Bands::ONE.owning(0, u64::from(u32::MAX) - 1), Some(0));
        assert_eq!(Bands::ONE.of(u64::MAX - 1), 0);
    }
}
