//! Beta-steps shown as motions.
//!
//! A step contracts a redex `(λx. B) A` standing in a context `C`. Shown as
//! a motion, it is one morph, eased as its [`Timing`] says, in which
//! everything happens at once: every line moves from where the diagram
//! before the step draws it to where the diagram after draws it,
//! stretching as it goes. The lines of `C` and `B` glide to their new
//! places; a copy of `A` starts on `A` and fans out to each occurrence of
//! `x`; the line of `λx`, the link of the application and the lines of the
//! occurrences, which have no place after, fade where they are, turning
//! in the redex's colour, lit while the state before was held; and lines
//! with nothing before them grow and come in as their position moves.
//! Colours turn with the same progress as places.
//!
//! What makes it a motion and not a mix is the [`Provenance`] of the step:
//! for every position of the term after it, the position before it that
//! it comes from, in the context, in the body, or in copy `i` of the
//! argument. Lines are matched through it, position by position and role
//! by role ([`Tree`] holds the lines of each position). The first frame of
//! a step is the diagram before it and the last is the diagram after it,
//! line for line.

mod paint;
mod provenance;
mod tree;
mod tween;

#[cfg(test)]
mod tests;

pub use self::paint::{Mapping, paint};
pub use self::provenance::{Arrival, Departure, Origin, Provenance, ProvenanceError};
pub use self::tree::{Place, Position, Shape, Stroke, Tree, TreeError, TreeLimit};
pub use self::tween::{Ink, Part, StepColours, Timing, Tween};
