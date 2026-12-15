//! The lines of a diagram as one segment a node, and what a beta-step
//! turns each segment into.
//!
//! A diagram draws an abstraction as its line, an application as its link,
//! and a variable as the line that hangs down from its binder, which the
//! applications below it lengthen in its own column. Taken so, every node
//! has exactly one segment, straight down or straight across.
//!
//! A step contracts a redex `(λx. B) A`. Every segment of the diagram
//! before it has exactly one role, and every role one motion, in which
//! the segment goes straight from where it starts to where it ends, both
//! its ends at once, keeping its direction, on the step's one easing:
//!
//! 1. **Binder.** The line of `λx` is cut half way between the lines of
//!    the occurrences of `x`, one piece over each. Each piece keeps its
//!    height and narrows to the unit square over its occurrence's line,
//!    and goes with that line's top to the top of the copy that takes
//!    the occurrence's place, where it is hidden as it lands. If `x` does
//!    not occur, the line shrinks to its left end as it fades.
//! 2. **Occurrence.** The whole line of an occurrence of `x`, however far
//!    the applications below it lengthen it, shrinks to nothing at the
//!    bottom of that unit square, at the top of the copy.
//! 3. **Copy.** Every occurrence gets a whole copy of `A`, every copy
//!    starting on `A` alike. Every segment of `A` goes to its counterpart
//!    in the copy: where it is and how long it is both go from the one to
//!    the other, so that a line of `A` bound outside it lengthens or
//!    shortens to reach its binder from the copy's place, and `A`'s
//!    leftmost line to reach the line across the copy hangs from.
//! 4. **Discarded argument.** If `x` does not occur, `A` slides right by
//!    its own width as it fades.
//! 5. **Link.** The application's link shrinks to its left end, beside
//!    the line the function hangs from, wherever that goes, and into the
//!    line across above it on that line, fading as it shrinks.
//! 6. **Everything else**, the context and the body, goes from its place
//!    before the step to its place after it.
//!
//! The diagram before the step is the first frame and the diagram after
//! it the last, pixel for pixel: at rest, the link is drawn over the row
//! of `A`'s leftmost line it crosses, and every segment after the step is
//! the end of exactly one motion of rule 3 or 6.

use std::collections::HashMap;

use lambda_diagram::Role;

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

/// The role a segment has in a step, which says how it moves: one for
/// every segment of the diagram before the step, and the motion of the
/// rule of that role in the module's list.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pairing {
    /// Everything else, the context and the body (rule 6): the same node
    /// after the step, from its place before to its place after.
    Rest,
    /// A node of the argument carried to its counterpart in one of its
    /// copies (rule 3): position and length both go from the one to the
    /// other.
    Copy {
        /// Which copy, counted from the left.
        copy: u32,
    },
    /// An occurrence of the redex's variable (rule 2): its whole line, red
    /// however long the applications below it make it, shrinks to nothing
    /// at the top of the copy that takes its place.
    Occurrence {
        /// The copy that takes its place.
        copy: u32,
    },
    /// A piece of the redex's abstraction line over one occurrence of its
    /// variable (rule 1): it keeps its height and narrows to the unit
    /// square at the top of its occurrence's line, going with it to the
    /// top of the copy.
    Binder {
        /// The copy that takes the place of its occurrence.
        copy: u32,
    },
    /// The redex's abstraction line when its variable does not occur
    /// (rule 1): there is no piece to keep, and it shrinks to its left end
    /// as it fades.
    Unused,
    /// The redex's application link (rule 5): it shrinks to its left end,
    /// beside the line the function hangs from, wherever that goes, into
    /// the line across above it on that line, fading as it shrinks.
    Link,
    /// A node of an argument no copy is made of (rule 4): it slides right
    /// by the argument's width as it fades.
    Discarded,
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
    /// The node it is after the step, or, for a line of the redex that
    /// goes, the line of the copy it goes to.
    pub after: Option<Position>,
}

/// The first variable at or below `root` of `tree`, in preorder: the one
/// whose line is the subterm's leftmost.
pub(super) fn leftmost_variable(tree: &Tree, root: Position) -> Position {
    let end = tree.place(root).end.index();
    let at = (root.index()..end).find(|&at| matches!(tree.places()[at].shape, Shape::Var(_)));
    Position(at.expect("a term has a variable") as u32)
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

/// The top of each copy of the step `provenance` describes, in the diagram
/// `after`, whose node segments are `to`: the copy's leftmost line, and
/// the top edge of the row the copy's own place starts on, two rows for
/// every binder around it, counted from the row of the redex's
/// abstraction line, `binder_row`, which has `binder_depth` around it.
/// The copy's leftmost line always crosses that row: an abstraction draws
/// its line across there, and a variable bound further out passes it on
/// its way down.
fn copy_tops(
    (after, to): (&Tree, &[Segment]),
    provenance: &Provenance,
    (binder_row, binder_depth): (f64, u32),
) -> Vec<(Position, f64, f64)> {
    let mut tops = vec![(Position::ROOT, 0.0, 0.0); provenance.copies() as usize];
    for (index, origin) in provenance.origins().iter().enumerate() {
        if let Arrival::Copy { copy } = origin.arrival
            && origin.position == provenance.argument()
        {
            let root = Position(index as u32);
            let leftmost = leftmost_variable(after, root);
            let Segment::Down { column, .. } = to[leftmost.index()] else {
                panic!("a variable's line runs down");
            };
            let depth = f64::from(after.place(root).depth) - f64::from(binder_depth);
            tops[copy as usize] = (leftmost, column, binder_row + 2.0 * depth);
        }
    }
    tops
}

/// What the step `provenance` describes makes of every segment, from the
/// diagram of `before`, whose node segments are `from`, to that of
/// `after`, whose node segments are `to`, by the rules of the module's
/// list.
///
/// Every node before the step has exactly one role. Every node after it
/// is the end of exactly one pair, a [`Rest`](Pairing::Rest) or a
/// [`Copy`](Pairing::Copy), which ends on its segment; everything else
/// ends as nothing, faded or hidden under a copy. Every node before it
/// starts one pair, but for the argument, which starts one a copy, and
/// the redex's abstraction line, which starts one a piece. Every pair
/// keeps its segment's direction.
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
    let redex = provenance.redex();
    let binder = Position(redex.0 + 1);
    let Segment::Across { row: binder_middle, .. } = from[binder.index()] else {
        panic!("an abstraction's line runs across");
    };
    let binder_depth = before.place(binder).depth;
    let tops = copy_tops((after, to), provenance, (binder_middle - 0.5, binder_depth));
    // The argument's leftmost line leaves the row of the redex's link to
    // the link, which is drawn over it at rest.
    let leftmost = leftmost_variable(before, provenance.argument());
    let link_row = match from[redex.index()] {
        Segment::Across { row, .. } if provenance.copies() > 0 => row - 0.5,
        _ => f64::INFINITY,
    };
    let (root, _) = cut_at(from[leftmost.index()], link_row);
    let from_of =
        |position: Position| if position == leftmost { root } else { from[position.index()] };
    // How far an argument no copy is made of slides: its width.
    let dropped = if provenance.copies() == 0 {
        let argument = provenance.argument();
        let end = before.place(argument).end;
        (argument.index()..end.index())
            .map(|at| from[at].rectangle())
            .reduce(PictureBox::union)
            .map_or(0.0, |whole| whole.right - whole.left)
    } else {
        0.0
    };
    let mut pairs = Vec::with_capacity(to.len() + 2 + provenance.copies() as usize);
    // Rules 3 and 6: every node after the step, from the node it comes
    // from.
    for (index, origin) in provenance.origins().iter().enumerate() {
        let pairing = match origin.arrival {
            Arrival::Context | Arrival::Body => Pairing::Rest,
            Arrival::Copy { copy } => Pairing::Copy { copy },
        };
        pairs.push(Pair {
            from: from_of(origin.position),
            to: to[index],
            pairing,
            before: origin.position,
            after: Some(Position(index as u32)),
        });
    }
    // Rules 1, 2, 4 and 5: what goes.
    for (index, departure) in provenance.departures().iter().enumerate() {
        let position = Position(index as u32);
        let segment = from_of(position);
        let (target, pairing, after) = match *departure {
            Departure::Context | Departure::Body => continue,
            Departure::Argument if provenance.copies() > 0 => continue,
            Departure::Argument => (segment.moved_right(dropped), Pairing::Discarded, None),
            Departure::Occurrence { copy } => {
                let (line, column, top) = tops[copy as usize];
                let point = Segment::Down { column, top: top + 1.0, bottom: top + 1.0 };
                (point, Pairing::Occurrence { copy }, Some(line))
            }
            Departure::Redex if position == binder && provenance.copies() > 0 => {
                pairs.extend(pieces(segment, position, provenance, from_of, &tops));
                continue;
            }
            Departure::Redex if position == binder => {
                (segment.shrunk_to_start(), Pairing::Unused, None)
            }
            Departure::Redex => (segment.shrunk_to_start(), Pairing::Link, None),
        };
        pairs.push(Pair { from: segment, to: target, pairing, before: position, after });
    }
    if let Some((drawn, link)) = attached_link(before, from, provenance, &pairs) {
        let pair = pairs
            .iter_mut()
            .find(|pair| pair.pairing == Pairing::Link)
            .expect("the redex has its link");
        (pair.from, pair.to) = (drawn, link);
    }
    pairs
}

/// The pieces the line `bar` of the redex's abstraction, at `position`, is
/// cut into, one over each occurrence of its variable: cut half way
/// between the occurrences' lines, the outer pieces to its ends, each
/// keeping its height and narrowing to the unit square over its
/// occurrence's line, which goes to the top of the copy that takes the
/// occurrence's place, `tops` says where. `line` is the line of a position
/// before the step.
fn pieces(
    bar: Segment,
    position: Position,
    provenance: &Provenance,
    line: impl Fn(Position) -> Segment,
    tops: &[(Position, f64, f64)],
) -> Vec<Pair> {
    let Segment::Across { row, left, right } = bar else {
        panic!("an abstraction's line runs across")
    };
    let mut occurrences: Vec<(f64, u32)> = provenance
        .departures()
        .iter()
        .enumerate()
        .filter_map(|(index, departure)| match *departure {
            Departure::Occurrence { copy } => match line(Position(index as u32)) {
                Segment::Down { column, .. } => Some((column, copy)),
                Segment::Across { .. } => None,
            },
            Departure::Context | Departure::Body | Departure::Argument | Departure::Redex => None,
        })
        .collect();
    occurrences.sort_by(|one, other| one.0.total_cmp(&other.0));
    (0..occurrences.len())
        .map(|at| {
            let (column, copy) = occurrences[at];
            let from_left = if at == 0 { left } else { (occurrences[at - 1].0 + column) / 2.0 };
            let from_right =
                occurrences.get(at + 1).map_or(right, |&(next, _)| (column + next) / 2.0);
            let (landing, to, top) = tops[copy as usize];
            Pair {
                from: Segment::Across { row, left: from_left, right: from_right },
                to: Segment::Across { row: top + 0.5, left: to - 0.5, right: to + 0.5 },
                pairing: Pairing::Binder { copy },
                before: position,
                after: Some(landing),
            }
        })
        .collect()
}

/// Where the link of the redex of the step `provenance` describes, from
/// the diagram of `before`, whose node segments are `from`, goes as it
/// shrinks, given the `pairs` of the rest, from where it is drawn in the
/// step to where it goes: into its left end, beside the line its function
/// hangs from, wherever that line goes, as [`link_target`] says, and into
/// the lowest line across above it on that line, on the row where that
/// line goes. None if it is no link, or the line it hangs on goes nowhere.
fn attached_link(
    before: &Tree,
    from: &[Segment],
    provenance: &Provenance,
    pairs: &[Pair],
) -> Option<(Segment, Segment)> {
    let redex = provenance.redex();
    let Segment::Across { row, left, right } = from[redex.index()] else { return None };
    // The function's leftmost line, which the link hangs on by its left
    // end, and where that line goes.
    let hung = leftmost_variable(before, Position(redex.0 + 1));
    let Segment::Down { column, .. } = from[hung.index()] else { return None };
    let goes = |position: Position| {
        pairs.iter().find(|pair| {
            pair.before == position
                && matches!(pair.pairing, Pairing::Rest | Pairing::Occurrence { .. })
        })
    };
    let Segment::Down { column: hung_to, .. } = goes(hung)?.to else {
        return None;
    };
    // The lowest line across above the link on that line.
    let above = from
        .iter()
        .enumerate()
        .filter_map(|(index, segment)| match *segment {
            Segment::Across { row: other, left, right }
                if other < row && left <= column && column <= right =>
            {
                Some((other, Position(index as u32)))
            }
            Segment::Across { .. } | Segment::Down { .. } => None,
        })
        .max_by(|first, second| first.0.total_cmp(&second.0))?
        .1;
    let Segment::Across { row: above_to, .. } = pairs
        .iter()
        .filter(|pair| pair.before == above)
        .filter(|pair| {
            matches!(pair.pairing, Pairing::Rest | Pairing::Unused | Pairing::Binder { .. })
        })
        .find(|pair| match pair.from {
            Segment::Across { left, right, .. } => left <= column && column <= right,
            Segment::Down { .. } => false,
        })?
        .to
    else {
        return None;
    };
    Some(link_target((row, above_to), (left, right), (column, hung_to)))
}

/// Where a link from `left` to `right` on `row`, hanging on the line in
/// `column`, is drawn in its step, and where it ends, on `to_row`, once
/// that line has gone to the column `to`: drawn from the line's right
/// edge, or from where it starts if that is further right, so that it
/// never covers the line, and ending as nothing at that end, as far from
/// the line as it starts.
pub(super) fn link_target(
    (row, to_row): (f64, f64),
    (left, right): (f64, f64),
    (column, to): (f64, f64),
) -> (Segment, Segment) {
    // A line takes the half unit either side of its column.
    let start = left.max(column + 0.5).min(right);
    let end = to + (start - column);
    (
        Segment::Across { row, left: start, right },
        Segment::Across { row: to_row, left: end, right: end },
    )
}
