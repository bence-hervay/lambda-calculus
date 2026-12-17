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
//! goes whole to a unit under the copy's lowest line across, only
//! shrinking from below, or, for a copy that is a bare variable, as far
//! down as the occurrence it replaces, whose length it keeps. The
//! occurrence's line stays in its column and its top comes down onto the
//! copy's foot, so that the two end as one line.
//! The variable itself is its line down to the top edge of the line
//! across it meets, where its bottom stays as that line goes, and it
//! shrinks to nothing where the copy's foot comes onto that line; the
//! rest of its line, which that line and the applications below lengthen
//! it by, goes with it, but is not the variable. The line of `λx` is cut
//! half way between the occurrences, and each piece goes with the top of
//! its occurrence as a T, in its colours, its arms shrinking to nothing
//! as the copy lands; if `x` does not occur, the line shrinks to its left
//! end and fades. The link of the application, drawn beside the line the
//! function hangs from, fades as it goes with the copy that takes the
//! place of the leftmost occurrence, its right end on that copy's foot and
//! its left end beside that line; an argument no copy is made of slides
//! right by its width as it fades, and the link with it ([`pairs`]).
//! Every position, length, colour and fade
//! goes by the one easing of the step's [`Timing`], over the same part of
//! the step: a step lasts a fixed time, and everything in it starts and
//! ends together, however far it goes. A step's colours come and go in phases:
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

mod colours;
mod crossings;
mod occlusion;
mod outline;
mod paint;
mod pairs;
mod provenance;
mod segments;
mod timing;
mod tree;
mod tween;

#[cfg(test)]
mod tests;

pub use self::colours::StepColours;
pub use self::outline::{OUTLINE_THICKNESS, outline};
pub use self::paint::{EMPHASISED_THICKNESS, Mapping, paint};
pub use self::pairs::{Pair, Pairing, pairs};
pub use self::provenance::{Arrival, Departure, Origin, Provenance, ProvenanceError};
pub use self::segments::{Segment, node_segments};
pub use self::timing::Timing;
pub use self::tree::{Place, Position, Shape, Stroke, Tree, TreeError, TreeLimit};
pub use self::tween::{Ink, Part, Tween};
