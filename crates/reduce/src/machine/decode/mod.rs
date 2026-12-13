//! Decoding the machine's state into a term.
//!
//! [`Machine::reduct`](super::Machine::reduct) writes the state out by
//! substitution: what the machine shares appears once for every place that
//! uses it. The result is a term the start reduces to, an intermediate term
//! of the beta-reduction in the strict sense.

mod reduct;

pub(crate) use self::reduct::Decoder;
pub use self::reduct::Reduct;
