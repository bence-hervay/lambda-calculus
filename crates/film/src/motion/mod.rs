//! Beta-steps shown as motions.
//!
//! A step contracts a redex `(λx. B) A` standing in a context `C`. Shown as
//! a motion, it is one morph, eased as its [`Timing`] says, in which
//! everything happens at once, as a literal substitution. Every node of
//! the diagram has one segment ([`node_segments`]), straight down or
//! across, and every segment keeps its direction through the step: it
//! moves, and lengthens or shortens along itself, every edge on a straight
//! way from where the diagram before the step draws it to where the
//! diagram after draws it. The segments of `C` and `B` glide to their new
//! places. Every occurrence of `x` gets a whole copy of `A`, every copy
//! carried alike from where `A` was, whose place is left empty, in the
//! shape `A` draws itself: its leftmost line ends a band below its lowest
//! line across all the way, and the stub the redex drew below that, down
//! to its link, goes with the link. The occurrence's own line stays in
//! its column, its foot where `B` takes it, and only its top comes down
//! onto the copy's foot, so that the two end as one line. The line of
//! `λx` and the link of the application shrink to their left ends and
//! fade, and an argument that no copy is made of fades where it is
//! ([`pairs`]). Colours turn with the same progress as places. A step is
//! drawn in three layers: the rest of the term, then what the step works
//! on where it stands, then the copies; and near, every pixel shows
//! exactly what is on top in each part of it ([`paint`]).
//!
//! What makes it a motion and not a mix is the [`Provenance`] of the step:
//! for every position of the term after it, the position before it that
//! it comes from, in the context, in the body, or in copy `i` of the
//! argument. The first frame of a step is the diagram before it and the
//! last is the diagram after it, line for line.

mod occlusion;
mod paint;
mod provenance;
mod segments;
mod tree;
mod tween;

#[cfg(test)]
mod tests;

pub use self::paint::{EMPHASISED_THICKNESS, Mapping, paint};
pub use self::provenance::{Arrival, Departure, Origin, Provenance, ProvenanceError};
pub use self::segments::{Pair, Pairing, Segment, node_segments, pairs};
pub use self::tree::{Place, Position, Shape, Stroke, Tree, TreeError, TreeLimit};
pub use self::tween::{Ink, Part, StepColours, Timing, Tween};
