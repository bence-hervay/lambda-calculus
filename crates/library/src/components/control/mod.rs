//! Control: loops, the forces that keep their memory flat, the statements
//! and stores programs are made of, and a language to write them in.
//!
//! [`iteration`] has the loops: while a condition holds, a number of times
//! known when the term is written, over the indices below a binary numeral
//! and over the elements of a list, each with a strict form. [`force`] has
//! the forces the strict forms take, one for each data type. [`state`] has
//! statements, functions from a state to the next, and the stores of
//! variables they change; [`escape`] has statements that can leave early.
//! [`imperative`] is a small imperative language over such stores, whose
//! programs are compiled to those statements and run natively as well.

pub mod escape;
pub mod force;
pub mod imperative;
pub mod iteration;
mod memory;
pub mod state;

crate::component_family! {
    /// The groups of the control family.
    pub struct ControlFamily in "control" {
        /// Evaluating a value before going on.
        force: force::Forces,
        /// Loops.
        iteration: iteration::Loops,
        /// Statements and their sequence.
        state: state::Statements,
        /// Statements that can leave early.
        escape: escape::Escapes,
        /// The combinators of a small imperative language.
        imperative: imperative::Imperatives,
    }
}
