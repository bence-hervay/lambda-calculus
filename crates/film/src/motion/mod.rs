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
//! carried alike from where `A` was, whose place is left empty: `A`'s
//! root, its leftmost line down to the link, but for the link's row,
//! goes whole and only shrinks from below, to a unit under the copy's
//! lowest line across. The occurrence's own line stays in its column, its
//! foot where `B` takes it, and only its top comes down onto the copy's
//! foot, so that the two end as one line, the occurrence a unit at least.
//! The line of `λx` and the link of the application shrink to their left
//! ends and fade; an argument that no copy is made of fades where it is
//! ([`pairs`]). Colours turn with the same progress as places, and may
//! tell the binder, the link, the occurrences and the argument apart
//! ([`StepColours`]). A step is drawn in three layers: the rest of the
//! term, then what the step works on where it stands, then the copies; and
//! near, every pixel shows exactly what is on top in each part of it
//! ([`paint`]). The order is the step's from when its parts light up, in
//! the hold after the step before, to its end, so that no line goes over
//! or under another as colours change.
//!
//! What makes it a motion and not a mix is the [`Provenance`] of the step:
//! for every position of the term after it, the position before it that
//! it comes from, in the context, in the body, or in copy `i` of the
//! argument. The first frame of a step is the diagram before it and the
//! last is the diagram after it, pixel for pixel; a step ends in the
//! pieces, and the colours, the next one starts in.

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
