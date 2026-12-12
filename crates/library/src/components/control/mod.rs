//! Control: loops, and the forces that keep their memory flat.
//!
//! [`iteration`] has the loops: while a condition holds, a number of times
//! known when the term is written, over the indices below a binary numeral
//! and over the elements of a list, each with a strict form. [`force`] has
//! the forces the strict forms take, one for each data type.

pub mod force;
pub mod iteration;

crate::component_family! {
    /// The groups of the control family.
    pub struct ControlFamily in "control" {
        /// Evaluating a value before going on.
        force: force::Forces,
        /// Loops.
        iteration: iteration::Loops,
    }
}
