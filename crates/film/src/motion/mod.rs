//! Beta-steps shown as motions.
//!
//! A step contracts a redex `(λx. B) A` standing in a context `C`. Shown as
//! a motion, it is one morph, eased as its [`Timing`] says, in which
//! everything happens at once, as a literal substitution. Every node of
//! the diagram has one segment ([`node_segments`]), straight down or
//! across, and every segment has one role in the step, whose rule says
//! how it moves ([`pairs`], and the list of rules in its module): the
//! binder's line breaks into a piece over each occurrence, which narrows
//! to the unit square over it; each occurrence's line shrinks to nothing
//! under that square; each copy of the argument goes segment by segment to
//! its counterpart after the step; an argument no copy is made of slides
//! away as it fades; the link shrinks into its left end as it fades; and
//! everything else goes from its place to its place. Every position,
//! length, colour and fade goes by the one easing of the step's
//! [`Timing`], over the same part of the step: a step lasts a fixed time,
//! and everything in it starts and ends together, however far it goes. A
//! step's colours come and go in phases:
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

mod crossings;
mod occlusion;
mod outline;
mod paint;
mod provenance;
mod segments;
mod tree;
mod tween;

#[cfg(test)]
mod tests;

pub use self::outline::{OUTLINE_THICKNESS, outline};
pub use self::paint::{EMPHASISED_THICKNESS, Mapping, paint};
pub use self::provenance::{Arrival, Departure, Origin, Provenance, ProvenanceError};
pub use self::segments::{Pair, Pairing, Segment, node_segments, pairs};
pub use self::tree::{Place, Position, Shape, Stroke, Tree, TreeError, TreeLimit};
pub use self::tween::{Ink, Part, StepColours, Timing, Tween};
