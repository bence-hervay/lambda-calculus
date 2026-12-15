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
//! foot, so that the two end as one line, the occurrence a unit at least;
//! what the applications below the variable lengthen its line by goes
//! with it, but is not the variable. The line of `λx` shrinks to its left
//! end and fades; the link of the application shrinks into its left end
//! and fades, that end hanging on the line the function hangs from
//! wherever it goes; an argument that no copy is made of fades where it
//! is ([`pairs`]). A step's colours come and go in phases ([`Timing`]):
//! at rest as it starts, plain or in the colours the lines carry, its
//! parts light up while nothing moves, which may tell the binder, the
//! link, the occurrences and the argument apart ([`StepColours`]); they
//! turn as the lines move, the copies landing in their own colour; and
//! they go back to rest while nothing moves, where the step ends. A step
//! is drawn in three layers: the rest of the term, then what the step
//! works on where it stands, then the copies; and near, every pixel shows
//! exactly what is on top in each part of it ([`paint`]). The order is the
//! step's throughout it, and becomes the next step's only where every line
//! of both is at rest, so that no line goes over or under another while
//! anything is lit.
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
