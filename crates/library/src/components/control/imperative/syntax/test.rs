//! Tests: the questions about the store that commands decide by.

use std::fmt;
use std::ops;

use super::super::arithmetic::Arithmetic;
use super::expression::Expression;
use super::operator::Relation;

/// A question about the store that is true or false.
pub enum Test<N: Arithmetic> {
    /// Whether the values of two expressions stand in a relation.
    Compare(Relation, Expression<N>, Expression<N>),
    /// Whether the value of an expression is odd.
    Odd(Expression<N>),
    /// Whether a test fails.
    Not(Box<Test<N>>),
    /// Whether both tests pass; the second is not asked if the first fails.
    And(Box<Test<N>>, Box<Test<N>>),
    /// Whether either test passes; the second is not asked if the first
    /// passes.
    Or(Box<Test<N>>, Box<Test<N>>),
}

impl<N: Arithmetic> Test<N> {
    /// `left = right`.
    #[must_use]
    pub const fn equal(left: Expression<N>, right: Expression<N>) -> Self {
        Self::Compare(Relation::Equal, left, right)
    }

    /// `left ≠ right`.
    #[must_use]
    pub fn not_equal(left: Expression<N>, right: Expression<N>) -> Self {
        !Self::equal(left, right)
    }

    /// `left < right`.
    #[must_use]
    pub const fn less(left: Expression<N>, right: Expression<N>) -> Self {
        Self::Compare(Relation::Less, left, right)
    }

    /// `left ≤ right`.
    #[must_use]
    pub const fn less_or_equal(left: Expression<N>, right: Expression<N>) -> Self {
        Self::Compare(Relation::LessOrEqual, left, right)
    }

    /// `left > right`, which is `right < left`.
    #[must_use]
    pub const fn greater(left: Expression<N>, right: Expression<N>) -> Self {
        Self::less(right, left)
    }

    /// `left ≥ right`, which is `right ≤ left`.
    #[must_use]
    pub const fn greater_or_equal(left: Expression<N>, right: Expression<N>) -> Self {
        Self::less_or_equal(right, left)
    }

    /// Whether the value is odd.
    #[must_use]
    pub const fn odd(value: Expression<N>) -> Self {
        Self::Odd(value)
    }

    /// Whether the value is even.
    #[must_use]
    pub fn even(value: Expression<N>) -> Self {
        !Self::odd(value)
    }

    /// Whether both pass.
    #[must_use]
    pub fn and(first: Self, second: Self) -> Self {
        Self::And(Box::new(first), Box::new(second))
    }

    /// Whether either passes.
    #[must_use]
    pub fn or(first: Self, second: Self) -> Self {
        Self::Or(Box::new(first), Box::new(second))
    }
}

/// Whether the test fails.
impl<N: Arithmetic> ops::Not for Test<N> {
    type Output = Self;

    fn not(self) -> Self {
        Self::Not(Box::new(self))
    }
}

impl<N: Arithmetic> Clone for Test<N> {
    fn clone(&self) -> Self {
        match self {
            Self::Compare(relation, left, right) => {
                Self::Compare(*relation, left.clone(), right.clone())
            }
            Self::Odd(value) => Self::Odd(value.clone()),
            Self::Not(test) => Self::Not(test.clone()),
            Self::And(first, second) => Self::And(first.clone(), second.clone()),
            Self::Or(first, second) => Self::Or(first.clone(), second.clone()),
        }
    }
}

impl<N: Arithmetic> PartialEq for Test<N> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Compare(relation, left, right),
                Self::Compare(other, other_left, other_right),
            ) => relation == other && left == other_left && right == other_right,
            (Self::Odd(value), Self::Odd(other)) => value == other,
            (Self::Not(test), Self::Not(other)) => test == other,
            (Self::And(first, second), Self::And(other_first, other_second))
            | (Self::Or(first, second), Self::Or(other_first, other_second)) => {
                first == other_first && second == other_second
            }
            (Self::Compare(..) | Self::Odd(_) | Self::Not(_) | Self::And(..) | Self::Or(..), _) => {
                false
            }
        }
    }
}

impl<N: Arithmetic> fmt::Debug for Test<N> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compare(relation, left, right) => {
                formatter.debug_tuple("Compare").field(relation).field(left).field(right).finish()
            }
            Self::Odd(value) => formatter.debug_tuple("Odd").field(value).finish(),
            Self::Not(test) => formatter.debug_tuple("Not").field(test).finish(),
            Self::And(first, second) => {
                formatter.debug_tuple("And").field(first).field(second).finish()
            }
            Self::Or(first, second) => {
                formatter.debug_tuple("Or").field(first).field(second).finish()
            }
        }
    }
}
