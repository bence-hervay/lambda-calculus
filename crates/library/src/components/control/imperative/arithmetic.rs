//! The numbers a program computes with: natural numbers as binary
//! numerals, or integers in sign and magnitude.

use std::fmt::Debug;

use super::syntax::{Operator, Relation};
use crate::components::{BinaryArithmetic, BinaryNumerals, ComponentGroup, Forces, SignedIntegers};
use crate::encoding::Encoding;
use crate::library::{Library, LoadError};
use crate::number::{Integer, Natural};
use crate::reference::Specified;
use crate::typed::control::Force;
use crate::typed::number::{Binary, Signed};
use crate::typed::{Boolean, Function2};

/// A kind of number that the variables of a program hold: the native
/// meaning of each [`Operator`], and the components that compute the
/// operators and decide the relations as terms.
///
/// Implemented for [`Binary`] numerals, whose subtraction stops at zero,
/// and for [`Signed`] integers, whose quotient and remainder are those of
/// the truncated division. Division by zero gives a quotient of zero and
/// leaves the dividend as the remainder in both.
pub trait Arithmetic: Encoding<Value: Clone + Ord + Debug + From<Natural>> {
    /// The value of `left operator right`.
    fn operate(operator: Operator, left: &Self::Value, right: &Self::Value) -> Self::Value;

    /// The components of the arithmetic in `library`.
    ///
    /// # Errors
    ///
    /// Fails if the library lacks one of them; a library that has loaded
    /// every definition of the standard library has them all.
    fn operations(library: &Library) -> Result<Operations<Self>, LoadError>;
}

/// A binary operation on numbers of type `N`.
pub type Operation<N> = Specified<Function2<N, N, N>>;

/// The component that decides a relation between numbers of type `N`.
pub type Decision<N> = Specified<Function2<N, N, Boolean>>;

/// The components of an [`Arithmetic`]: one for each [`Operator`] and
/// [`Relation`], and the force that evaluates a number in full.
pub struct Operations<N: Arithmetic> {
    /// [`Operator::Add`].
    pub add: Operation<N>,
    /// [`Operator::Subtract`].
    pub subtract: Operation<N>,
    /// [`Operator::Multiply`].
    pub multiply: Operation<N>,
    /// [`Operator::Quotient`].
    pub quotient: Operation<N>,
    /// [`Operator::Remainder`].
    pub remainder: Operation<N>,
    /// [`Relation::Equal`].
    pub equal: Decision<N>,
    /// [`Relation::Less`].
    pub less: Decision<N>,
    /// [`Relation::LessOrEqual`].
    pub less_or_equal: Decision<N>,
    /// The force of the numbers, which a strict assignment applies.
    pub force: Specified<Force<N>>,
}

impl<N: Arithmetic> Operations<N> {
    /// The component of `operator`.
    #[must_use]
    pub const fn operation(&self, operator: Operator) -> &Operation<N> {
        match operator {
            Operator::Add => &self.add,
            Operator::Subtract => &self.subtract,
            Operator::Multiply => &self.multiply,
            Operator::Quotient => &self.quotient,
            Operator::Remainder => &self.remainder,
        }
    }

    /// The component of `relation`.
    #[must_use]
    pub const fn relation(&self, relation: Relation) -> &Decision<N> {
        match relation {
            Relation::Equal => &self.equal,
            Relation::Less => &self.less,
            Relation::LessOrEqual => &self.less_or_equal,
        }
    }
}

impl Arithmetic for Binary {
    fn operate(operator: Operator, left: &Natural, right: &Natural) -> Natural {
        match operator {
            Operator::Add => {
                let mut sum = left.clone();
                sum += right;
                sum
            }
            Operator::Subtract => left.saturating_subtract(right),
            Operator::Multiply => {
                let mut product = left.clone();
                product *= right;
                product
            }
            Operator::Quotient => {
                left.divide(right).map_or_else(Natural::zero, |(quotient, _)| quotient)
            }
            Operator::Remainder => {
                left.divide(right).map_or_else(|| left.clone(), |(_, remainder)| remainder)
            }
        }
    }

    fn operations(library: &Library) -> Result<Operations<Self>, LoadError> {
        let numerals = BinaryNumerals::bind(library)?;
        let arithmetic = BinaryArithmetic::bind(library)?;
        Ok(Operations {
            add: numerals.add(),
            subtract: arithmetic.subtract(),
            multiply: numerals.multiply(),
            quotient: arithmetic.quotient(),
            remainder: arithmetic.remainder(),
            equal: numerals.equal(),
            less: numerals.less(),
            less_or_equal: numerals.less_or_equal(),
            force: Forces::bind(library)?.binary(),
        })
    }
}

impl Arithmetic for Signed {
    fn operate(operator: Operator, left: &Integer, right: &Integer) -> Integer {
        match operator {
            Operator::Add => left + right,
            Operator::Subtract => left - right,
            Operator::Multiply => left * right,
            Operator::Quotient => {
                left.divide_truncated(right).map_or_else(Integer::zero, |(quotient, _)| quotient)
            }
            Operator::Remainder => left
                .divide_truncated(right)
                .map_or_else(|| left.clone(), |(_, remainder)| remainder),
        }
    }

    fn operations(library: &Library) -> Result<Operations<Self>, LoadError> {
        let integers = SignedIntegers::bind(library)?;
        Ok(Operations {
            add: integers.add(),
            subtract: integers.subtract(),
            multiply: integers.multiply(),
            quotient: integers.quotient_truncated(),
            remainder: integers.remainder_truncated(),
            equal: integers.equal(),
            less: integers.less(),
            less_or_equal: integers.less_or_equal(),
            force: Forces::bind(library)?.integer(),
        })
    }
}
