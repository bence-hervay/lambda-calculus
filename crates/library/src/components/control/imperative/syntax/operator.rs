//! The operations and relations of expressions and tests.

/// An operation on two numbers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Operator {
    /// The sum.
    Add,
    /// The difference, which for natural numbers stops at zero.
    Subtract,
    /// The product.
    Multiply,
    /// The quotient: rounded towards zero, and zero for a divisor of zero.
    Quotient,
    /// The remainder, with the sign of the dividend; the dividend for a
    /// divisor of zero.
    Remainder,
}

/// An operation on one number.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum UnaryOperator {
    /// Half the number, rounded down: a negative odd number goes away from
    /// zero, so that halving -3 gives -2.
    Halve,
    /// Twice the number.
    Double,
}

/// A relation between two numbers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Relation {
    /// The two are equal.
    Equal,
    /// The first is smaller.
    Less,
    /// The first is not larger.
    LessOrEqual,
}

impl Relation {
    /// Whether `left` stands in the relation to `right`.
    #[must_use]
    pub fn holds<V: Ord>(self, left: &V, right: &V) -> bool {
        match self {
            Self::Equal => left == right,
            Self::Less => left < right,
            Self::LessOrEqual => left <= right,
        }
    }
}
