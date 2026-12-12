//! Truth values and the outcomes of comparisons.

use super::marker::TermType;
use super::signature::Signature;

/// A truth value, as a Church boolean: `λa b. a` is true, `λa b. b` false.
pub struct Boolean(());

/// The result of comparing two things: `λl e g. l` is *less*, `λl e g. e`
/// *equal* and `λl e g. g` *greater*.
pub struct Comparison(());

impl TermType for Boolean {
    type Value = bool;

    fn signature() -> Signature {
        Signature::named("Boolean")
    }
}

impl TermType for Comparison {
    type Value = std::cmp::Ordering;

    fn signature() -> Signature {
        Signature::named("Comparison")
    }
}
