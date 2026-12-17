//! The lines of a diagram as one segment a node.
//!
//! A diagram draws an abstraction as its line, an application as its link,
//! and a variable as the line that hangs down from its binder, which the
//! applications below it lengthen in its own column. Taken so, every node
//! has exactly one segment, straight down or straight across.
//!
//! What a beta-step turns each segment into is a [`Pair`](super::Pair).

use std::collections::HashMap;

use lambda_diagram::Role;

use super::tree::{Shape, Tree};
use crate::picture::PictureBox;

/// A line of a diagram one picture pixel thick, as the segment along its
/// middle, in picture pixels: straight down or straight across, as every
/// line of a diagram is.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Segment {
    /// A line down the middle of a column of pixels.
    Down {
        /// The middle of the column.
        column: f64,
        /// Its top end.
        top: f64,
        /// Its bottom end, at or below the top.
        bottom: f64,
    },
    /// A line across the middle of a row of pixels.
    Across {
        /// The middle of the row.
        row: f64,
        /// Its left end.
        left: f64,
        /// Its right end, at or right of the left.
        right: f64,
    },
}

impl Segment {
    /// The segment along the middle of the pixels `rectangle` covers, a
    /// line that runs down or across.
    #[must_use]
    pub fn of(rectangle: PictureBox, down: bool) -> Self {
        if down {
            Self::Down {
                column: (rectangle.left + rectangle.right) / 2.0,
                top: rectangle.top,
                bottom: rectangle.bottom,
            }
        } else {
            Self::Across {
                row: (rectangle.top + rectangle.bottom) / 2.0,
                left: rectangle.left,
                right: rectangle.right,
            }
        }
    }

    /// The pixels the line covers, half a pixel either side of its middle;
    /// a line of no length covers none.
    #[must_use]
    pub fn rectangle(self) -> PictureBox {
        match self {
            Self::Down { column, top, bottom } => {
                PictureBox { left: column - 0.5, top, right: column + 0.5, bottom }
            }
            Self::Across { row, left, right } => {
                PictureBox { left, top: row - 0.5, right, bottom: row + 0.5 }
            }
        }
    }

    /// Whether it runs down.
    #[must_use]
    pub const fn is_down(self) -> bool {
        matches!(self, Self::Down { .. })
    }

    /// How long it is.
    #[must_use]
    pub fn length(self) -> f64 {
        match self {
            Self::Down { top, bottom, .. } => bottom - top,
            Self::Across { left, right, .. } => right - left,
        }
    }

    /// Its two ends: the top and the bottom of a line down, the left and
    /// the right of one across.
    #[must_use]
    pub const fn ends(self) -> ((f64, f64), (f64, f64)) {
        match self {
            Self::Down { column, top, bottom } => ((column, top), (column, bottom)),
            Self::Across { row, left, right } => ((left, row), (right, row)),
        }
    }

    /// The same line shrunk to no length at its first end, its top or its
    /// left.
    #[must_use]
    pub const fn shrunk_to_start(self) -> Self {
        match self {
            Self::Down { column, top, .. } => Self::Down { column, top, bottom: top },
            Self::Across { row, left, .. } => Self::Across { row, left, right: left },
        }
    }

    /// The same line moved `by` to the right.
    #[must_use]
    pub fn moved_right(self, by: f64) -> Self {
        match self {
            Self::Down { column, top, bottom } => Self::Down { column: column + by, top, bottom },
            Self::Across { row, left, right } => {
                Self::Across { row, left: left + by, right: right + by }
            }
        }
    }

    /// The line cut `part` of the way along it, from 0 to 1, from its
    /// first end: the piece before the cut and the piece after it.
    #[must_use]
    pub fn split(self, part: f64) -> (Self, Self) {
        let ((start_x, start_y), (end_x, end_y)) = self.ends();
        let at = (start_x + (end_x - start_x) * part, start_y + (end_y - start_y) * part);
        match self {
            Self::Down { column, top, bottom } => {
                (Self::Down { column, top, bottom: at.1 }, Self::Down { column, top: at.1, bottom })
            }
            Self::Across { row, left, right } => {
                (Self::Across { row, left, right: at.0 }, Self::Across { row, left: at.0, right })
            }
        }
    }

    /// The segment `amount` of the way from `self` to `other`, from 0 to
    /// 1: the line moved and lengthened or shortened along its own
    /// direction, every edge of its rectangle on its straight way.
    ///
    /// # Panics
    ///
    /// Panics if one runs down and the other across: a line keeps its
    /// direction.
    #[must_use]
    pub fn mixed(self, other: Self, amount: f64) -> Self {
        let mix = |from: f64, to: f64| from + (to - from) * amount;
        match (self, other) {
            (
                Self::Down { column, top, bottom },
                Self::Down { column: other_column, top: other_top, bottom: other_bottom },
            ) => Self::Down {
                column: mix(column, other_column),
                top: mix(top, other_top),
                bottom: mix(bottom, other_bottom),
            },
            (
                Self::Across { row, left, right },
                Self::Across { row: other_row, left: other_left, right: other_right },
            ) => Self::Across {
                row: mix(row, other_row),
                left: mix(left, other_left),
                right: mix(right, other_right),
            },
            _ => panic!("a line keeps its direction: {self:?} cannot become {other:?}"),
        }
    }

    /// How far it goes on its way to `other`: how far its middle goes,
    /// and then, between two that go as far, how far the end that goes
    /// furthest does.
    #[must_use]
    pub fn travel(self, other: Self) -> (f64, f64) {
        let distance = |from: (f64, f64), to: (f64, f64)| (to.0 - from.0).hypot(to.1 - from.1);
        let middle = |segment: Self| {
            let ((x0, y0), (x1, y1)) = segment.ends();
            ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        };
        let (from, to) = (self.ends(), other.ends());
        (distance(middle(self), middle(other)), distance(from.0, to.0).max(distance(from.1, to.1)))
    }
}

/// The segment of every node of `tree`, position by position: an
/// abstraction's line, an application's link, and a variable's line with
/// the lengthenings the applications below it draw in its column.
///
/// # Panics
///
/// Panics if the tree has a node without its line, which a tree laid out
/// by the layouter never has.
#[must_use]
pub fn node_segments(tree: &Tree) -> Vec<Segment> {
    let places = tree.places();
    let mut lines: Vec<Option<PictureBox>> = vec![None; places.len()];
    // The variable whose line is in each column.
    let mut columns: HashMap<i64, usize> = HashMap::new();
    for stroke in tree.strokes() {
        let index = stroke.position.index();
        match stroke.role {
            Role::VariableStem => {
                columns.insert(stroke.rectangle.left as i64, index);
                lines[index] = Some(stroke.rectangle);
            }
            Role::AbstractionLine | Role::ApplicationLink => lines[index] = Some(stroke.rectangle),
            Role::FunctionStemExtension | Role::ArgumentStemExtension => {}
        }
    }
    for stroke in tree.strokes() {
        if matches!(stroke.role, Role::FunctionStemExtension | Role::ArgumentStemExtension) {
            let owner = columns.get(&(stroke.rectangle.left as i64)).copied();
            debug_assert!(owner.is_some(), "a stem lengthens the line of a variable");
            if let Some(owner) = owner {
                let line = lines[owner].get_or_insert(stroke.rectangle);
                *line = line.union(stroke.rectangle);
            }
        }
    }
    places
        .iter()
        .zip(lines)
        .map(|(place, line)| {
            let line = line.expect("every node has its line");
            Segment::of(line, matches!(place.shape, Shape::Var(_)))
        })
        .collect()
}
