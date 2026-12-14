//! Beta-steps shown as motions.
//!
//! A step contracts a redex `(λx. B) A` standing in a context `C`. Shown as
//! a motion, it goes in phases ([`Phases`]):
//!
//! 1. *Highlight.* The redex lights up: the line of `λx`, the link of the
//!    application, the argument `A` and the occurrences of `x`.
//! 2. *Travel.* `A` lifts off and slides to each occurrence of `x`, a copy
//!    to each, one after another from the left; with no occurrence it
//!    falls away. The line of each occurrence is taken up as its copy
//!    lands.
//! 3. *Dissolve.* The line of `λx` and the link of the application shrink
//!    away.
//! 4. *Reflow.* Every line moves from where it was to where the diagram
//!    after the step draws it: `B` rises into the band `λx` left, `C`
//!    closes up or opens out, and lines that must grow (a copy's free
//!    variables reach binders further up) grow.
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
pub use self::tween::{Ink, Part, Phases, StepColours, Tween};
