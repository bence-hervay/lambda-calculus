//! The lines of a diagram as one segment a node, and what a beta-step
//! turns each segment into.
//!
//! A diagram draws an abstraction as its line, an application as its link,
//! and a variable as the line that hangs down from its binder, which the
//! applications below it lengthen in its own column. Taken so, every node
//! has exactly one segment, straight down or straight across.
//!
//! A step contracts a redex `(λx. B) A` as a literal substitution. Each
//! segment of the diagram before it has one part in the step, and each
//! part one motion, in which the segment goes straight from where it
//! starts to where it ends, keeping its direction, on the step's one
//! easing:
//!
//! 1. **Binder.** The line of `λx` is cut half way between the lines of
//!    the occurrences of `x`, one piece over each, which goes with the top
//!    of its occurrence's line as a T, its arms shrinking onto that line,
//!    to the unit over the foot of the copy that takes the occurrence's
//!    place. If `x` does not occur, the line shrinks along itself to its
//!    left end and fades.
//! 2. **Occurrence.** The line of an occurrence of `x` stays in its
//!    column. The variable itself is its line down to the top edge of the
//!    line across it meets, or to a unit above its own foot if it meets
//!    none: its bottom stays on that line as the line goes, and its top
//!    comes down onto the copy's foot. The rest of its line, which the
//!    applications below it lengthen it by, goes to the rest of the copy's
//!    line below.
//! 3. **Copy.** Every occurrence gets a whole copy of `A`, carried from
//!    where `A` is, every copy alike. `A`'s root, its leftmost line down to
//!    the link but for the link's row, goes to the root of the copy, down
//!    to the copy's foot: a unit below the copy's lowest line across, or,
//!    for a copy that is a bare variable, with no line across, as far down
//!    as the occurrence it replaces is red, so that the copies keep the
//!    lengths of their occurrences. Every other segment of `A` goes to its
//!    counterpart in the copy.
//! 4. **Discarded argument.** If `x` does not occur, `A` slides right by
//!    its own width as it fades.
//! 5. **Link.** The application's link, drawn beside the line the
//!    function hangs on, goes with the copy that takes the place of the
//!    leftmost occurrence of `x`: its right end stays on that copy's foot,
//!    on the row under it, and its left end beside the line the function
//!    hangs on, wherever the two go, so that it stretches or shrinks
//!    between them, to nothing if the occurrence is that line. If `x` does
//!    not occur, it slides right with `A`, keeping its length. It fades as
//!    it goes.
//! 6. **Everything else**, the context and the body, goes from its place
//!    before the step to its place after it.
//!
//! No segment turns or tilts: each keeps its direction, and moves and
//! lengthens or shortens along it.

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

/// What a segment before a step becomes in it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pairing {
    /// The same node after the step, of the context or of the body.
    Same,
    /// A node of the argument, carried by one of its copies from where
    /// the argument is to the occurrence the copy takes the place of.
    /// Every copy is carried alike, and the argument's own place is left
    /// empty. The argument's root, its leftmost line, which reaches down to
    /// the redex's link, goes whole, the link's row left to the link; it
    /// only shrinks from below, to the copy's foot, a unit below the
    /// copy's lowest line across.
    Copied {
        /// Which copy, counted from the left.
        copy: u32,
    },
    /// An occurrence of the bound variable, whose line stays in its
    /// column, its foot where the body takes it: its top comes down onto
    /// the foot of the copy that takes the place above it, so that the two
    /// end as one line, and its bottom stays on the top edge of the line
    /// across it meets, wherever that line goes. Where the copy's foot is
    /// on that line, it shrinks to nothing. Where applications below the
    /// variable lengthen its line, this is the variable's own line, from
    /// its binder down to the line across it meets, and the rest is an
    /// [`Extension`](Self::Extension).
    Occurrence,
    /// What goes on below the line across an occurrence meets, in its
    /// column: the line the applications below hang their function or
    /// argument from. It goes where the occurrence goes, down from the
    /// foot of the variable's line before the step to the foot of the
    /// occurrence's after it, but it is not the variable.
    Extension,
    /// The redex's abstraction line if its variable does not occur, which
    /// shrinks to its left end and fades.
    Shrinks,
    /// The redex's application link, drawn from the right edge of the
    /// line the function hangs from, or from where it starts if that is
    /// further right, so that it never covers the line, which fades as it
    /// goes with the copy that takes the place of the leftmost occurrence,
    /// its right end on that copy's foot and its left end beside the line
    /// the function hangs from, wherever the two go; or with an argument
    /// no copy is made of, keeping its length.
    Link,
    /// A piece of the redex's abstraction line over one occurrence of its
    /// variable, cut half way between the occurrences' lines: it goes with
    /// the top of its occurrence's line as a T, in its colours, its arms
    /// shrinking onto the line, whose edges they reach as the copy's foot
    /// does, so that the unit over the line is all that is left, under
    /// the copy's foot. It never fades.
    Cap {
        /// The copy that takes the place of its occurrence.
        copy: u32,
    },
    /// A node of an argument no copy is made of, which slides right by the
    /// argument's width as it fades, out of the way of the step.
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
/// segments are `segments`, and the foot of the subterm's root in that
/// variable's column: a unit below the subterm's lowest line across, so
/// that its root is a unit long; for a subterm with no line across, a
/// variable, a unit above the foot of its own stem, on the top edge of the
/// line across it meets if it meets one. Never lower than a unit above the
/// bottom of the variable's line, so that what lengthens it below keeps a
/// unit at least, nor higher than its top.
fn root_foot(tree: &Tree, segments: &[Segment], root: Position) -> (Position, f64) {
    let end = tree.place(root).end;
    let leftmost = (root.index()..end.index())
        .find(|&at| matches!(tree.places()[at].shape, Shape::Var(_)))
        .expect("a term has a variable");
    let Segment::Down { column, top, bottom } = segments[leftmost] else {
        panic!("a variable's line runs down");
    };
    // The subterm's own strokes are those of its positions, in preorder.
    let strokes = tree.place(root).strokes.start..tree.place(Position(end.0 - 1)).strokes.end;
    let strokes = &tree.strokes()[strokes];
    let lowest = |orientation: Orientation, column: Option<f64>| {
        strokes
            .iter()
            .filter(|stroke| stroke.role.orientation() == orientation)
            .filter(|stroke| {
                column.is_none_or(|column| {
                    (stroke.rectangle.left + stroke.rectangle.right) / 2.0 == column
                })
            })
            .map(|stroke| stroke.rectangle.bottom)
            .reduce(f64::max)
    };
    let foot = match lowest(Orientation::Horizontal, None) {
        Some(line) => line + 1.0,
        // A variable's own line reaches into the line across it meets, if
        // it meets one, as an occurrence's does: its foot is a unit above.
        None => lowest(Orientation::Vertical, Some(column)).unwrap_or(bottom) - 1.0,
    };
    (Position(leftmost as u32), foot.min(bottom - 1.0).max(top))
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

/// The foot of the variable at `position` of `tree` itself: the bottom of
/// its own stroke, above what the applications below it lengthen its line
/// by.
fn own_foot(tree: &Tree, position: Position) -> f64 {
    tree.strokes_of(position)
        .iter()
        .find(|stroke| stroke.role == Role::VariableStem)
        .map(|stroke| stroke.rectangle.bottom)
        .expect("a variable has its own line")
}

/// The top edge of the line across that the line down `line` of `tree`
/// meets first, from its top down: the link of the innermost application
/// that takes it as function or argument, which a variable's line reaches
/// through what that application lengthens it by, and which the foot of a
/// copy may be on. None if it meets none, as the line of a term's root
/// does not.
fn meets(tree: &Tree, line: Segment) -> Option<f64> {
    let Segment::Down { column, top, bottom } = line else {
        panic!("a variable's line runs down");
    };
    tree.strokes()
        .iter()
        .filter(|stroke| stroke.role == Role::ApplicationLink)
        .map(|stroke| stroke.rectangle)
        .filter(|link| link.left < column && column < link.right)
        .filter(|link| top <= link.top && link.bottom <= bottom)
        .map(|link| link.top)
        .reduce(f64::min)
}

/// The lengthenings of the variables' lines that the applications of
/// `tree` draw, column by column, the left edge of the column as the key:
/// where each starts, and the application it is drawn for.
fn lengthenings(tree: &Tree) -> HashMap<i64, Vec<(f64, Position)>> {
    let mut columns: HashMap<i64, Vec<(f64, Position)>> = HashMap::new();
    for stroke in tree.strokes() {
        if matches!(stroke.role, Role::FunctionStemExtension | Role::ArgumentStemExtension) {
            let column = columns.entry(stroke.rectangle.left as i64).or_default();
            column.push((stroke.rectangle.top, stroke.position));
        }
    }
    columns
}

/// Where the line down `line`, the leftmost of the subterm at `root` of
/// `tree`, starts to be lengthened by applications outside the subterm,
/// if any do; `lengthenings` are those of `tree`.
fn lengthened_from(
    tree: &Tree,
    lengthenings: &HashMap<i64, Vec<(f64, Position)>>,
    root: Position,
    line: Segment,
) -> Option<f64> {
    let inside = root.index()..tree.place(root).end.index();
    let left = line.rectangle().left as i64;
    lengthenings
        .get(&left)?
        .iter()
        .filter(|(_, position)| !inside.contains(&position.index()))
        .map(|&(top, _)| top)
        .reduce(f64::min)
}

/// Where an occurrence ends after a step, on `lower`, the line of the
/// leftmost variable of the copy at `root` of `after` that takes its place,
/// below the copy's foot: on the top edge of the line across that line
/// meets, or, meeting none, a unit above where what lengthens it from
/// outside the copy begins, or at its bottom; never above its top.
fn red_end(
    after: &Tree,
    lengthenings: &HashMap<i64, Vec<(f64, Position)>>,
    root: Position,
    lower: Segment,
) -> f64 {
    let Segment::Down { top, bottom, .. } = lower else {
        panic!("a variable's line runs down");
    };
    meets(after, lower)
        .unwrap_or_else(|| {
            lengthened_from(after, lengthenings, root, lower).unwrap_or(bottom) - 1.0
        })
        .max(top)
        .min(bottom)
}

/// What the step `provenance` describes makes of every segment, from the
/// diagram of `before`, whose node segments are `from`, to that of
/// `after`, whose node segments are `to`.
///
/// Every node after the step is the end of exactly one pair that is
/// [`Same`](Pairing::Same) or [`Copied`](Pairing::Copied), which ends on
/// its segment, but for the leftmost variable of each copy: that ends at
/// the copy's foot, a unit below its lowest line across, or, for a copy
/// that is a bare variable, where the occurrence it replaces ends, and the
/// [`Occurrence`](Pairing::Occurrence) the copy replaced ends on the rest
/// of its line, below, with its [`Extension`](Pairing::Extension) below
/// that if it has one. Every segment before the step is the start of
/// exactly one pair, but for an occurrence with an extension, the two of
/// which share its line, the variable's above, and for those of an
/// argument that is copied, each of which starts one pair a copy; the
/// leftmost line of such an argument starts them from its top down to the
/// redex's link, whose row is the link's. Every pair keeps its segment's
/// direction.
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
    let lengthenings = lengthenings(after);
    // The root of each copy, its leftmost variable and the foot of its
    // root. A copy that is a bare variable, with no line across to hang a
    // foot under, reaches down as far as the occurrence it takes the place
    // of is red, so that the copies keep the lengths of their occurrences.
    let mut feet = vec![(Position::ROOT, Position::ROOT, 0.0); provenance.copies() as usize];
    for (index, origin) in provenance.origins().iter().enumerate() {
        if let Arrival::Copy { copy } = origin.arrival
            && origin.position == provenance.argument()
        {
            let root = Position(index as u32);
            let (leftmost, mut foot) = root_foot(after, to, root);
            if matches!(after.place(root).shape, Shape::Var(_)) {
                foot = red_end(after, &lengthenings, root, cut_at(to[leftmost.index()], foot).1);
            }
            feet[copy as usize] = (root, leftmost, foot);
        }
    }
    // The line of a copy's leftmost variable down to the copy's foot, and
    // the rest of it, which the occurrence becomes.
    let cut = |copy: u32| {
        let (_, leftmost, foot) = feet[copy as usize];
        let (upper, lower) = cut_at(to[leftmost.index()], foot);
        (leftmost, upper, lower)
    };
    // The argument's root, its leftmost line down to the redex's link, but
    // for the link's row, which is the link's, is what every copy carries.
    // An argument no copy is made of fades whole.
    let (leftmost, _) = root_foot(before, from, provenance.argument());
    let link = match from[provenance.redex().index()] {
        Segment::Across { row, .. } if provenance.copies() > 0 => row - 0.5,
        _ => f64::INFINITY,
    };
    let (root, _) = cut_at(from[leftmost.index()], link);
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
    let from_of =
        |position: Position| if position == leftmost { root } else { from[position.index()] };
    let mut pairs = Vec::with_capacity(to.len() + 2 + provenance.copies() as usize);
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
    for (index, departure) in provenance.departures().iter().enumerate() {
        let position = Position(index as u32);
        let segment = from_of(position);
        let (target, pairing, after) = match *departure {
            Departure::Context | Departure::Body => continue,
            Departure::Argument if provenance.copies() > 0 => continue,
            Departure::Argument => (segment.moved_right(dropped), Pairing::FadesOut, None),
            Departure::Occurrence { copy } => {
                let (leftmost, _, lower) = cut(copy);
                let Segment::Down { top, bottom, .. } = segment else {
                    panic!("a variable's line runs down");
                };
                // The variable ends on the top edge of the line across it
                // meets, through what the applications below it lengthen
                // it by on the way, or, meeting none, a unit above its own
                // foot; a unit long at least.
                let own_end = meets(before, segment)
                    .unwrap_or_else(|| own_foot(before, position) - 1.0)
                    .max(top + 1.0)
                    .min(bottom);
                if own_end < bottom {
                    // It goes to the copy's line below its foot, down to
                    // where the occurrence ends after the step, and the
                    // rest of its line below to the rest.
                    let ends = red_end(after, &lengthenings, feet[copy as usize].0, lower);
                    let (own, rest) = cut_at(segment, own_end);
                    let (own_target, rest_target) = cut_at(lower, ends);
                    pairs.push(Pair {
                        from: rest,
                        to: rest_target,
                        pairing: Pairing::Extension,
                        before: position,
                        after: Some(leftmost),
                    });
                    pairs.push(Pair {
                        from: own,
                        to: own_target,
                        pairing: Pairing::Occurrence,
                        before: position,
                        after: Some(leftmost),
                    });
                    continue;
                }
                (lower, Pairing::Occurrence, Some(leftmost))
            }
            Departure::Redex if position != provenance.redex() && provenance.copies() > 0 => {
                pairs.extend(caps(segment, position, provenance, from_of, cut));
                continue;
            }
            Departure::Redex if position == provenance.redex() => {
                // It slides with an argument no copy is made of; where it
                // goes with a copy is known once the lines it stays on are
                // paired.
                let drawn = beside_its_line(before, from, position);
                pairs.push(Pair {
                    from: drawn,
                    to: drawn.moved_right(dropped),
                    pairing: Pairing::Link,
                    before: position,
                    after: None,
                });
                continue;
            }
            Departure::Redex => (segment.shrunk_to_start(), Pairing::Shrinks, None),
        };
        pairs.push(Pair { from: segment, to: target, pairing, before: position, after });
    }
    if provenance.copies() > 0
        && let Some(link) = pairs.iter().position(|pair| pair.pairing == Pairing::Link)
        && let Some(to) = attached_link(before, from, provenance, (&pairs, leftmost))
    {
        pairs[link].to = to;
    }
    pairs
}

/// Where the redex's link of the step `provenance` describes, from the
/// diagram of `before`, whose node segments are `from`, ends, given the
/// `pairs` of the step and the argument's `leftmost` variable: with its
/// right end on the foot of the copy that takes the place of the leftmost
/// occurrence, on the row under it, and its left end as far right of the
/// line its function hangs from as it starts, wherever those go. Each end
/// is a fixed distance from a line that goes on the step's one easing, so
/// that the link stays on both all the way. None if there is no such link.
fn attached_link(
    before: &Tree,
    from: &[Segment],
    provenance: &Provenance,
    (pairs, leftmost): (&[Pair], Position),
) -> Option<Segment> {
    let redex = provenance.redex();
    let Segment::Across { row, left, right } = beside_its_line(before, from, redex) else {
        return None;
    };
    // The line the function hangs from, and where it goes.
    let hung = leftmost_variable(before, Position(redex.0 + 1));
    let Segment::Down { column: bar, .. } = from[hung.index()] else { return None };
    let goes = pairs.iter().find(|pair| {
        pair.before == hung && matches!(pair.pairing, Pairing::Same | Pairing::Occurrence)
    })?;
    let Segment::Down { column: bar_to, .. } = goes.to else { return None };
    // The root of the copy that takes the place of the leftmost
    // occurrence, the first counted from the left, which the argument's
    // goes to.
    let root = pairs
        .iter()
        .find(|pair| pair.before == leftmost && pair.pairing == Pairing::Copied { copy: 0 })?;
    let (
        Segment::Down { column: foot, bottom, .. },
        Segment::Down { column: foot_to, bottom: bottom_to, .. },
    ) = (root.from, root.to)
    else {
        return None;
    };
    let right_to = foot_to + (right - foot);
    Some(Segment::Across {
        row: bottom_to + (row - bottom),
        left: (bar_to + (left - bar)).min(right_to),
        right: right_to,
    })
}

/// The pieces the line `bar` of the redex's abstraction, at `position`, is
/// cut into, one over each occurrence of its variable: cut half way
/// between the occurrences' lines, the outer pieces to its ends, each going
/// with the top of its occurrence's line as a T and shrinking onto the
/// line, to the unit over it, a unit above the copy's foot.
/// `line` is the line of a position before the step and `cut` the copy's
/// leftmost variable, and its line above and below the copy's foot.
fn caps(
    bar: Segment,
    position: Position,
    provenance: &Provenance,
    line: impl Fn(Position) -> Segment,
    cut: impl Fn(u32) -> (Position, Segment, Segment),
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
            let (_, _, lower) = cut(copy);
            let Segment::Down { column: to, top: foot, .. } = lower else {
                panic!("a variable's line runs down");
            };
            Pair {
                from: Segment::Across { row, left: from_left, right: from_right },
                to: Segment::Across { row: foot - 0.5, left: to - 0.5, right: to + 0.5 },
                pairing: Pairing::Cap { copy },
                before: position,
                after: None,
            }
        })
        .collect()
}

/// The redex's link at `redex`, from the diagram `before` whose node
/// segments are `from`, as its step draws it: from the right edge of the
/// line its function hangs from, or from where it starts if that is
/// further right, so that it never covers that line, which is drawn over
/// that unit at rest.
pub(super) fn beside_its_line(before: &Tree, from: &[Segment], redex: Position) -> Segment {
    let hung = leftmost_variable(before, Position(redex.0 + 1));
    match (from[redex.index()], from[hung.index()]) {
        // A line takes the half unit either side of its column.
        (Segment::Across { row, left, right }, Segment::Down { column, .. }) => {
            Segment::Across { row, left: left.max(column + 0.5).min(right), right }
        }
        (link, _) => link,
    }
}
