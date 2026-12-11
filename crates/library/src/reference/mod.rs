//! Reference semantics: what a term is supposed to compute.
//!
//! A type in this crate is an unchecked assertion, so something else has to
//! justify it. That something is a *reference*: a native Rust value that
//! says what the term means. For data the reference is the value itself
//! (`6` for a numeral six); for a function it is a Rust closure on the
//! values of its argument and result types ([`native`] builds those).
//!
//! [`Specified<T>`] holds a typed term next to its reference. Applying a
//! specified function to a specified argument applies both halves, the term
//! by building an application node and the reference by calling the closure,
//! so however a program is assembled from specified parts, the assembly
//! comes with its expected result. [`Specified::check`] then reduces the
//! term on the machine, decodes the normal form and compares.
//!
//! # Every component has a reference
//!
//! The component groups of this crate hand out their terms *only* as
//! [`Specified`] values, so a component cannot be added without stating
//! what it computes. And because the type of a component says what
//! arguments it takes, the comparison can be driven by the type alone:
//! [`Checkable`] applies a function to every combination of a few
//! representative arguments ([`Sampled`]) and compares each result. The
//! crate's tests run that over every component, so a new component is
//! tested against its reference from the moment it exists. The tests of
//! each group add the interesting edge cases and random inputs of
//! realistic size.
//!
//! # Looking ahead
//!
//! The pairing is deliberately a plain value. A later version of the
//! machine may use the native half as a shortcut (decode the arguments, call
//! the closure, encode the result) wherever that is cheaper than reducing,
//! while keeping the term half so that the state still decodes to an actual
//! lambda term. The checks in this module are what would make such a
//! shortcut trustworthy. Nothing of the kind is implemented yet.

mod agreement;
pub mod native;
mod sampled;
mod specified;
#[cfg(test)]
mod tests;

pub use self::agreement::{Checkable, Disagreement, DisagreementKind};
pub use self::sampled::Sampled;
pub use self::specified::Specified;
