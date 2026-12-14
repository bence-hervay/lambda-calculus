//! The lines of a diagram as one segment a node, and what a beta-step
//! turns each segment into.
//!
//! A diagram draws an abstraction as its line, an application as its link,
//! and a variable as the line that hangs down from its binder, which the
//! applications below it lengthen in its own column. Taken so, every node
//! has exactly one segment, straight down or straight across, and a step
//! is a literal substitution: the segments of the context and the body are
//! the same segments after it; every occurrence of the bound variable gets
//! a whole copy of the argument, carried from where the argument is, every
//! copy alike, and the occurrence's own line stays in its column, its top
//! coming down onto the foot of the copy above it; the redex's abstraction
//! line and application link shrink along themselves and fade; and an
//! argument that no copy is made of fades where it is. No segment turns or
//! tilts: each keeps its direction, and moves and lengthens or shortens
//! along it.

use std::collections::HashMap;

use lambda_diagram::{Orientation, Role};

use super::provenance::{Arrival, Departure, Provenance};
use super::tree::{Position, Shape, Tree};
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

/// What a segment before a step becomes in it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pairing {
    /// The same node after the step, of the context or of the body.
    Same,
    /// A node of the argument, carried by one of its copies from where
    /// the argument is to the occurrence the copy takes the place of.
    /// Every copy is carried alike, and the argument's own place is left
    /// empty; the argument's leftmost line, which reaches down to the
    /// redex's link, ends at the foot of the copy.
    Copied {
        /// Which copy, counted from the left.
        copy: u32,
    },
    /// An occurrence of the bound variable, whose line stays in its
    /// column, its foot where the body takes it: only its top comes down,
    /// onto the foot of the copy that takes the place above it, so that
    /// the two end as one line. It may end with no length.
    Occurrence,
    /// The redex's abstraction line or application link, which shrinks
    /// along itself to its left end, where the contractum stands and the
    /// function hangs, and fades; or the stub by which the redex lengthens
    /// the argument's leftmost line from the argument's own foot down to
    /// the link, which goes with the link: it hangs from the link's right
    /// end as that comes left, shrinking down onto it, and fades.
    Shrinks,
    /// A node of an argument no copy is made of, which fades where it is.
    FadesOut,
}

/// A segment before a step and what it is after it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Pair {
    /// Where it is before the step.
    pub from: Segment,
    /// Where it is after it.
    pub to: Segment,
    /// What the step makes of it.
    pub pairing: Pairing,
    /// The node it belongs to before the step.
    pub before: Position,
    /// The node it belongs to, or is drawn as part of, after the step.
    pub after: Option<Position>,
}

/// The leftmost variable of the subterm at `root` of `tree`, whose node
/// segments are `segments`, and the subterm's own foot in its column: how
/// far down the lines the subterm draws itself reach there, one band
/// below its lowest line across. The applications around it may lengthen
/// that line further.
fn own_foot(tree: &Tree, segments: &[Segment], root: Position) -> (Position, f64) {
    let end = tree.place(root).end;
    let leftmost = (root.index()..end.index())
        .find(|&at| matches!(tree.places()[at].shape, Shape::Var(_)))
        .expect("a term has a variable");
    let Segment::Down { column, .. } = segments[leftmost] else {
        panic!("a variable's line runs down");
    };
    // The subterm's own strokes are those of its positions, in preorder.
    let strokes = tree.place(root).strokes.start..tree.place(Position(end.0 - 1)).strokes.end;
    let foot = tree.strokes()[strokes]
        .iter()
        .filter(|stroke| {
            stroke.role.orientation() == Orientation::Vertical
                && (stroke.rectangle.left + stroke.rectangle.right) / 2.0 == column
        })
        .map(|stroke| stroke.rectangle.bottom)
        .fold(f64::NEG_INFINITY, f64::max);
    (Position(leftmost as u32), foot)
}

/// A line down cut at `at`: the part above and the part below, either of
/// which may have no length.
fn cut_at(segment: Segment, at: f64) -> (Segment, Segment) {
    let Segment::Down { column, top, bottom } = segment else {
        panic!("a variable's line runs down");
    };
    let at = at.clamp(top, bottom);
    (Segment::Down { column, top, bottom: at }, Segment::Down { column, top: at, bottom })
}

/// What the step `provenance` describes makes of every segment, from the
/// diagram of `before`, whose node segments are `from`, to that of
/// `after`, whose node segments are `to`.
///
/// Every node after the step is the end of exactly one pair that is
/// [`Same`](Pairing::Same) or [`Copied`](Pairing::Copied), which ends on
/// its segment, but for the leftmost variable of each copy: that ends at
/// the copy's foot, and the [`Occurrence`](Pairing::Occurrence) the copy
/// replaced ends on the rest of its line, below. Every segment before the
/// step is the start of exactly one pair, but for those of an argument
/// that is copied, each of which starts one pair a copy, and for the
/// leftmost line of an argument that is copied, which starts them down to
/// the argument's own foot and, if the redex lengthens it further, one
/// more pair that [`Shrinks`](Pairing::Shrinks) from there down to the
/// link. So every copy travels in its own shape, its foot a band below
/// its lowest line across. Every pair keeps its segment's direction.
///
/// # Panics
///
/// Panics if the segments or the provenance belong to other trees.
#[must_use]
pub fn pairs(
    (before, from): (&Tree, &[Segment]),
    (after, to): (&Tree, &[Segment]),
    provenance: &Provenance,
) -> Vec<Pair> {
    assert_eq!(from.len(), before.places().len(), "a segment for every node before");
    assert_eq!(to.len(), after.places().len(), "a segment for every node after");
    // The leftmost variable of each copy and its own foot.
    let mut feet = vec![(Position::ROOT, 0.0); provenance.copies() as usize];
    for (index, origin) in provenance.origins().iter().enumerate() {
        if let Arrival::Copy { copy } = origin.arrival
            && origin.position == provenance.argument()
        {
            feet[copy as usize] = own_foot(after, to, Position(index as u32));
        }
    }
    // The line of a copy's leftmost variable down to the copy's foot, and
    // the rest of it, which the occurrence becomes.
    let cut = |copy: u32| {
        let (leftmost, foot) = feet[copy as usize];
        let (upper, lower) = cut_at(to[leftmost.index()], foot);
        (leftmost, upper, lower)
    };
    // The argument's leftmost line down to its own foot, which every copy
    // carries, and the stub below it, down to the redex's link. An
    // argument no copy is made of fades whole.
    let (leftmost, foot) = own_foot(before, from, provenance.argument());
    let foot = if provenance.copies() > 0 { foot } else { f64::INFINITY };
    let (own, stub) = cut_at(from[leftmost.index()], foot);
    let from_of =
        |position: Position| if position == leftmost { own } else { from[position.index()] };
    let mut pairs = Vec::with_capacity(to.len() + 3 + provenance.copies() as usize);
    for (index, origin) in provenance.origins().iter().enumerate() {
        let position = Position(index as u32);
        let (pairing, target) = match origin.arrival {
            Arrival::Context | Arrival::Body => (Pairing::Same, to[index]),
            Arrival::Copy { copy } => {
                let (leftmost, upper, _) = cut(copy);
                (Pairing::Copied { copy }, if leftmost == position { upper } else { to[index] })
            }
        };
        pairs.push(Pair {
            from: from_of(origin.position),
            to: target,
            pairing,
            before: origin.position,
            after: Some(position),
        });
    }
    if let (Segment::Down { bottom, .. }, Segment::Across { left, .. }) =
        (stub, from[provenance.redex().index()])
        && stub.length() > 0.0
    {
        // The stub's right edge is the link's right end, and stays on it
        // as it comes to the link's left end.
        let column = left - 0.5;
        pairs.push(Pair {
            from: stub,
            to: Segment::Down { column, top: bottom, bottom },
            pairing: Pairing::Shrinks,
            before: leftmost,
            after: None,
        });
    }
    for (index, departure) in provenance.departures().iter().enumerate() {
        let segment = from_of(Position(index as u32));
        let (target, pairing, after) = match *departure {
            Departure::Context | Departure::Body => continue,
            Departure::Argument if provenance.copies() > 0 => continue,
            Departure::Argument => (segment, Pairing::FadesOut, None),
            Departure::Occurrence { copy } => {
                let (leftmost, _, lower) = cut(copy);
                (lower, Pairing::Occurrence, Some(leftmost))
            }
            Departure::Redex => (segment.shrunk_to_start(), Pairing::Shrinks, None),
        };
        pairs.push(Pair {
            from: segment,
            to: target,
            pairing,
            before: Position(index as u32),
            after,
        });
    }
    pairs
}
