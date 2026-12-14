//! Beta-steps shown as motions.
//!
//! A step contracts a redex `(λx. B) A` standing in a context `C`. Shown as
//! a motion, it is one morph, eased as its [`Timing`] says, in which
//! everything happens at once. Every node of the diagram has one segment
//! ([`node_segments`]), and every segment moves from where the diagram
//! before the step draws it to where the diagram after draws it, both its
//! ends on straight lines, so that it lengthens and shortens as it goes.
//! The segments of `C` and `B` glide to their new places; a copy of `A`
//! splits off `A` and fans out to each occurrence of `x`; each occurrence
//! becomes the first segment of the copy that takes its place; the line of
//! `λx` and the link of the application shrink onto the contractum; and an
//! argument that no copy is made of fades where it is ([`pairs`]). Colours
//! turn with the same progress as places, and the segments that go
//! furthest are drawn last, over those that stay put.
//!
//! What makes it a motion and not a mix is the [`Provenance`] of the step:
//! for every position of the term after it, the position before it that
//! it comes from, in the context, in the body, or in copy `i` of the
//! argument. The first frame of a step is the diagram before it and the
//! last is the diagram after it, line for line.

mod paint;
mod provenance;
mod segments;
mod tree;
mod tween;

#[cfg(test)]
mod tests;

pub use self::paint::{Mapping, paint};
pub use self::provenance::{Arrival, Departure, Origin, Provenance, ProvenanceError};
pub use self::segments::{Pair, Pairing, Segment, node_segments, pairs};
pub use self::tree::{Place, Position, Shape, Stroke, Tree, TreeError, TreeLimit};
pub use self::tween::{Ink, Part, StepColours, Timing, Tween};
