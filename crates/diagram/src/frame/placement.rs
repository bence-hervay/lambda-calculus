//! Where subterms are drawn in the picture of a term.

use crate::geometry::PictureSize;

/// Where one occurrence of a subterm is drawn in the picture of a term:
/// the box of its picture, in pixels of the picture, counted from the top
/// left corner of the whole.
///
/// The box runs from the upper row of the subterm's band, where the stems
/// of its free variables come in, to the last row its picture reaches; a
/// closed term at the top has no row above the picture. Its width is the
/// subterm's own: the picture of a subterm is the same wherever it is
/// drawn.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Placement {
    /// The column of its left edge.
    pub left: u64,
    /// The row of its top edge.
    pub top: u64,
    /// Its columns and rows.
    pub size: PictureSize,
}

/// How a subterm is located in a picture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LocateOptions {
    /// The occurrences given of each subterm at most, the leftmost first.
    /// A subterm of a graph can occur in its tree more times than there
    /// are pixels; the search stops once it has found as many.
    pub occurrences: u32,
}

impl LocateOptions {
    /// The first occurrence of each subterm.
    pub const DEFAULT: Self = Self { occurrences: 1 };
}

impl Default for LocateOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}
