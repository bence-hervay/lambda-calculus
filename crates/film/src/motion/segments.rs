//! The lines of a diagram as one segment a node, and what a beta-step
//! turns each segment into.
//!
//! A diagram draws an abstraction as its line, an application as its link,
//! and a variable as the line that hangs down from its binder, which the
//! applications below it lengthen in its own column. Taken so, every node
//! has exactly one segment, and a step, which keeps every node of the
//! context, the body and the argument (in each copy of it), says for every
//! segment after it which segment before it it is. What has no place after
//! the step becomes something that has one: an occurrence of the bound
//! variable becomes the copy of the argument that takes its place, and the
//! redex's abstraction line and application link shrink onto the
//! contractum. Only an argument that no copy is made of has nothing to
//! become, and fades.

use std::collections::HashMap;

use lambda_diagram::Role;

use super::provenance::{Arrival, Departure, Provenance};
use super::tree::{Position, Shape, Tree};
use crate::picture::PictureBox;

/// A line of a diagram one picture pixel thick, as the segment along its
/// middle, from one end to the other, in picture pixels.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Segment {
    /// One end: the top of a line that runs down, the left of one across.
    pub start: (f64, f64),
    /// The other end.
    pub end: (f64, f64),
}

impl Segment {
    /// The segment along the middle of the pixels `rectangle` covers, a
    /// line that runs down or across.
    #[must_use]
    pub fn of(rectangle: PictureBox, vertical: bool) -> Self {
        if vertical {
            let middle = (rectangle.left + rectangle.right) / 2.0;
            Self { start: (middle, rectangle.top), end: (middle, rectangle.bottom) }
        } else {
            let middle = (rectangle.top + rectangle.bottom) / 2.0;
            Self { start: (rectangle.left, middle), end: (rectangle.right, middle) }
        }
    }

    /// A segment of no length at `point`.
    #[must_use]
    pub const fn point(point: (f64, f64)) -> Self {
        Self { start: point, end: point }
    }

    /// The pixels the line covers, if it runs straight down or across; a
    /// line of no length covers none.
    #[must_use]
    pub fn rectangle(self) -> Option<PictureBox> {
        let ((x0, y0), (x1, y1)) = (self.start, self.end);
        if x0 == x1 {
            Some(PictureBox {
                left: x0 - 0.5,
                top: y0.min(y1),
                right: x0 + 0.5,
                bottom: y0.max(y1),
            })
        } else if y0 == y1 {
            Some(PictureBox {
                left: x0.min(x1),
                top: y0 - 0.5,
                right: x0.max(x1),
                bottom: y0 + 0.5,
            })
        } else {
            None
        }
    }

    /// Whether it runs down: straight down, or more down than across.
    #[must_use]
    pub fn vertical(self) -> bool {
        (self.end.1 - self.start.1).abs() >= (self.end.0 - self.start.0).abs()
            && self.start != self.end
    }

    /// How long it is.
    #[must_use]
    pub fn length(self) -> f64 {
        (self.end.0 - self.start.0).hypot(self.end.1 - self.start.1)
    }

    /// Everything the line covers, half a pixel around its middle.
    #[must_use]
    pub fn bounds(self) -> PictureBox {
        PictureBox {
            left: self.start.0.min(self.end.0) - 0.5,
            top: self.start.1.min(self.end.1) - 0.5,
            right: self.start.0.max(self.end.0) + 0.5,
            bottom: self.start.1.max(self.end.1) + 0.5,
        }
    }

    /// The segment `amount` of the way from `self` to `other`, from 0 to
    /// 1: each end on the straight line between theirs.
    #[must_use]
    pub fn mixed(self, other: Self, amount: f64) -> Self {
        let mix = |from: (f64, f64), to: (f64, f64)| {
            (from.0 + (to.0 - from.0) * amount, from.1 + (to.1 - from.1) * amount)
        };
        Self { start: mix(self.start, other.start), end: mix(self.end, other.end) }
    }

    /// How far it goes on its way to `other`: how far its middle goes,
    /// and then, between two that go as far, how far the end that goes
    /// furthest does.
    #[must_use]
    pub fn travel(self, other: Self) -> (f64, f64) {
        let distance = |from: (f64, f64), to: (f64, f64)| (to.0 - from.0).hypot(to.1 - from.1);
        let middle = |segment: Self| {
            ((segment.start.0 + segment.end.0) / 2.0, (segment.start.1 + segment.end.1) / 2.0)
        };
        (
            distance(middle(self), middle(other)),
            distance(self.start, other.start).max(distance(self.end, other.end)),
        )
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
    /// The same node after the step: of the context, of the body, or of
    /// the first copy of the argument.
    Same,
    /// A node of another copy of the argument, which splits off the
    /// argument's segment where it was.
    Split,
    /// An occurrence of the bound variable, which becomes the first
    /// segment of the copy of the argument that takes its place.
    Becomes,
    /// The redex's abstraction line or application link, which shrinks to
    /// a point of the contractum: the line to the left end of the
    /// contractum's top row, where it lay, the link to the foot of the
    /// contractum's leftmost line, on which it hung.
    Collapses,
    /// A node of an argument no copy is made of, which has nothing to
    /// become and fades where it is.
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
    /// The node it belongs to, or becomes part of, after the step.
    pub after: Option<Position>,
}

/// What the step `provenance` describes makes of every segment, from the
/// diagram of `before`, whose node segments are `from`, to that of
/// `after`, whose node segments are `to`: every segment after the step is
/// the end of exactly one pair that is [`Same`](Pairing::Same) or
/// [`Split`](Pairing::Split), and every segment before it the start of
/// exactly one that is not [`Split`](Pairing::Split).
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
    let origins = provenance.origins();
    let mut pairs = Vec::with_capacity(to.len() + 4);
    // The root of each copy of the argument, after the step.
    let mut copy_roots: Vec<Option<Position>> = vec![None; provenance.copies() as usize];
    for (index, origin) in origins.iter().enumerate() {
        let position = Position(index as u32);
        let pairing = match origin.arrival {
            Arrival::Context | Arrival::Body | Arrival::Copy { copy: 0 } => Pairing::Same,
            Arrival::Copy { .. } => Pairing::Split,
        };
        if let Arrival::Copy { copy } = origin.arrival
            && origin.position == provenance.argument()
        {
            copy_roots[copy as usize] = Some(position);
        }
        pairs.push(Pair {
            from: from[origin.position.index()],
            to: to[index],
            pairing,
            before: origin.position,
            after: Some(position),
        });
    }
    // Where the redex's line and link shrink to: the contractum stands
    // where the redex stood.
    let contractum = provenance.redex();
    let leftmost = (contractum.index()..after.place(contractum).end.index())
        .find(|&index| matches!(after.places()[index].shape, Shape::Var(_)))
        .expect("a term has a variable");
    // The line of `λx` lies in the contractum's top row: an abstraction
    // has its own line there, and otherwise the contractum's leftmost line
    // passes through it.
    let row = 2.0 * f64::from(after.place(contractum).depth) + 0.5;
    let top_left = match after.place(contractum).shape {
        Shape::Abs => to[contractum.index()].start,
        Shape::Var(_) | Shape::App { .. } => (to[leftmost].start.0, row),
    };
    let foot = to[leftmost].end;
    for (index, departure) in provenance.departures().iter().enumerate() {
        let position = Position(index as u32);
        let segment = from[index];
        let (target, pairing, at) = match *departure {
            Departure::Context | Departure::Body => continue,
            Departure::Argument if provenance.copies() > 0 => continue,
            Departure::Argument => (segment, Pairing::FadesOut, None),
            Departure::Occurrence { copy } => {
                let root = copy_roots[copy as usize].expect("every occurrence has its copy");
                (to[root.index()], Pairing::Becomes, Some(root))
            }
            Departure::Redex if position == provenance.redex() => {
                (Segment::point(foot), Pairing::Collapses, Some(Position(leftmost as u32)))
            }
            Departure::Redex => (Segment::point(top_left), Pairing::Collapses, Some(contractum)),
        };
        pairs.push(Pair { from: segment, to: target, pairing, before: position, after: at });
    }
    pairs
}
