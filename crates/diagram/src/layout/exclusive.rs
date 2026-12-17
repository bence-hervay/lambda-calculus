//! Which pixels of a diagram each segment alone accounts for.
//!
//! Segments of one direction never share a pixel, but a vertical and a
//! horizontal segment can. Placement draws every horizontal line on the
//! lower row of a band and every vertical line through both rows of each
//! band it passes, and the two kinds meet in exactly two ways:
//!
//! * **A variable's stem crosses the lines of the binders between its own
//!   binder and itself.** It starts just below the line of its binder and
//!   runs down through the band of every binder in between, whose line
//!   spans the whole body and so the stem's column. The lines of the
//!   invisible binders of a term's free variables are not drawn, so the
//!   stem crosses nothing there. In the standard style the stem ends in
//!   the band of the variable, where no binder draws a line; in the
//!   alternative style it ends one band higher, on the line of the
//!   innermost binder.
//! * **A link meets a stem at each of its ends.** The stems of the
//!   function and of the argument are carried down to the band of the link,
//!   by an extension or because the stem already reaches it.
//!
//! So each pixel is given to one segment: a crossing to the line, the end
//! of a link to the stem it meets. A horizontal segment then accounts for
//! a run of its row, a link for its row without its two ends; a vertical
//! segment for its whole column, except, for a variable's stem, the lower
//! rows of the bands in which it crosses a line. The tests check that the
//! pixels accounted for this way are exactly the lit pixels of the bitmap,
//! each once.

use lambda_term::Depth;

use crate::diagram::{Role, Segment, Style};
use crate::geometry::{Column, Line, Row};

/// The pixels of one segment that no other segment of its diagram
/// accounts for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Exclusive {
    /// The pixels of `row` from `left` to `right`, both included.
    Run {
        /// The row.
        row: Row,
        /// The first column.
        left: Column,
        /// The last column, never left of `left`.
        right: Column,
    },
    /// The pixels of `column` from `top` to `bottom`, both included, except
    /// those in the even rows from `crossed.0` to `crossed.1`, if there are
    /// any. Both of those rows are even and lie between `top` and `bottom`.
    Column {
        /// The column.
        column: Column,
        /// The first row.
        top: Row,
        /// The last row, never above `top`.
        bottom: Row,
        /// The first and the last of the rows on which the segment crosses
        /// a line, which accounts for those pixels instead.
        crossed: Option<(Row, Row)>,
    },
}

/// The pixels `segment` alone accounts for, in a diagram of `style` whose
/// free variables are bound by `free_depth` invisible binders.
pub(crate) fn exclusive(segment: Segment, style: Style, free_depth: Depth) -> Exclusive {
    match (segment.line(), segment.role()) {
        (Line::Horizontal { row, left, right }, Role::ApplicationLink) => {
            // Function and argument stems are at least four columns apart.
            Exclusive::Run { row, left: left.right_by(1), right: Column::new(right.get() - 1) }
        }
        (Line::Horizontal { row, left, right }, _) => Exclusive::Run { row, left, right },
        (Line::Vertical { column, top, bottom }, Role::VariableStem) => {
            // The lines of the visible binders are on even rows from 2k on.
            let first_line = 2 * free_depth.get();
            // The stem starts on an odd row, so its first even row is the
            // next one.
            let first = (top.get() + 1).max(first_line);
            let last = match style {
                // The last row is the variable's own, where no line is.
                Style::Standard => bottom.get().checked_sub(2),
                Style::Alternative => Some(bottom.get()),
            };
            let crossed =
                last.filter(|&last| first <= last).map(|last| (Row::new(first), Row::new(last)));
            Exclusive::Column { column, top, bottom, crossed }
        }
        (Line::Vertical { column, top, bottom }, _) => {
            Exclusive::Column { column, top, bottom, crossed: None }
        }
    }
}

impl Exclusive {
    /// The number of pixels accounted for.
    #[cfg(test)]
    pub(crate) fn pixel_count(self) -> u64 {
        match self {
            Self::Run { left, right, .. } => u64::from(right.get() - left.get()) + 1,
            Self::Column { top, bottom, crossed, .. } => {
                let crossed = crossed.map_or(0, |(first, last)| (last.get() - first.get()) / 2 + 1);
                u64::from(bottom.get() - top.get()) + 1 - u64::from(crossed)
            }
        }
    }

    /// Whether the pixel at `column` and `row` is accounted for.
    #[cfg(test)]
    pub(crate) fn contains(self, at_column: Column, at_row: Row) -> bool {
        match self {
            Self::Run { row, left, right } => {
                row == at_row && left <= at_column && at_column <= right
            }
            Self::Column { column, top, bottom, crossed } => {
                let crossed = crossed.is_some_and(|(first, last)| {
                    first <= at_row && at_row <= last && at_row.get().is_multiple_of(2)
                });
                column == at_column && top <= at_row && at_row <= bottom && !crossed
            }
        }
    }
}
