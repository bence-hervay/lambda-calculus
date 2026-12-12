//! Comparisons: the three possible outcomes of comparing two things.

#[cfg(test)]
mod tests;

use std::cmp::Ordering;

use crate::component_group;
use crate::components::Naming;
use crate::reference::native::unary;
use crate::typed::{Boolean, Comparison, Function};

component_group! {
    /// The three comparisons and the questions one can ask of them.
    pub struct Comparisons {
        family: "logic",
        group: "comparison",
        names: Naming::Prelude,
        definitions: include_str!("definitions.lam"),
    }

    /// The first thing is less than the second: `λl e g. l`.
    less = "comparison_less": Comparison => Ordering::Less;

    /// The two things are equal: `λl e g. e`.
    equal = "comparison_equal": Comparison => Ordering::Equal;

    /// The first thing is greater than the second: `λl e g. g`.
    greater = "comparison_greater": Comparison => Ordering::Greater;

    /// The comparison of the same two things in the opposite order.
    reverse = "comparison_reverse": Function<Comparison, Comparison> => unary(Ordering::reverse);

    /// Whether the comparison is *less*.
    is_less = "is_less": Function<Comparison, Boolean> => unary(Ordering::is_lt);

    /// Whether the comparison is *equal*.
    is_equal = "is_equal": Function<Comparison, Boolean> => unary(Ordering::is_eq);

    /// Whether the comparison is *greater*.
    is_greater = "is_greater": Function<Comparison, Boolean> => unary(Ordering::is_gt);

    /// Whether the comparison is *less* or *equal*.
    is_at_most = "is_at_most": Function<Comparison, Boolean> => unary(Ordering::is_le);

    /// Whether the comparison is *greater* or *equal*.
    is_at_least = "is_at_least": Function<Comparison, Boolean> => unary(Ordering::is_ge);
}
