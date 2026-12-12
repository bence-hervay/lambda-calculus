//! The numbers a program computes with: natural numbers as binary
//! numerals, or integers in sign and magnitude.

use std::fmt::Debug;

use lambda_term::{Index, TermId};

use super::syntax::{Operator, Relation, UnaryOperator};
use crate::components::{
    BinaryArithmetic, BinaryNumerals, Booleans, ComponentGroup, Forces, Optionals, SignedIntegers,
};
use crate::encoding::Encoding;
use crate::library::{Library, LoadError};
use crate::number::{Integer, Natural};
use crate::reference::Specified;
use crate::reference::native::unary;
use crate::typed::control::Force;
use crate::typed::number::{Binary, Signed};
use crate::typed::{Boolean, Church, Function, Function2, Optional, Typed};

/// A kind of number that the variables of a program hold: the native
/// meaning of each [`Operator`] and [`UnaryOperator`] and of parity, and
/// the components that compute them and decide the relations as terms.
///
/// Implemented for [`Binary`] numerals, whose subtraction stops at zero,
/// and for [`Signed`] integers, whose quotient and remainder are those of
/// the truncated division and whose halving rounds down. Division by zero
/// gives a quotient of zero and leaves the dividend as the remainder in
/// both.
pub trait Arithmetic: Encoding<Value: Clone + Ord + Debug + From<Natural>> {
    /// The value of `left operator right`.
    fn operate(operator: Operator, left: &Self::Value, right: &Self::Value) -> Self::Value;

    /// The value of `operator value`.
    fn operate_on_one(operator: UnaryOperator, value: &Self::Value) -> Self::Value;

    /// Whether `value` is odd.
    fn is_odd(value: &Self::Value) -> bool;

    /// The number with this sign and magnitude, as a number is written:
    /// `None` if the arithmetic has no such number, a negative natural
    /// number.
    fn from_sign_and_magnitude(negative: bool, magnitude: Natural) -> Option<Self::Value>;

    /// Whether the number is negative, and its magnitude: how it is written.
    fn sign_and_magnitude(value: &Self::Value) -> (bool, Natural);

    /// The components of the arithmetic in `library`, with the terms that
    /// put some of them together built in its store.
    ///
    /// # Errors
    ///
    /// Fails if the library lacks one of them; a library that has loaded
    /// every definition of the standard library has them all.
    fn operations(library: &mut Library) -> Result<Operations<Self>, LoadError>;
}

/// A binary operation on numbers of type `N`.
pub type Operation<N> = Specified<Function2<N, N, N>>;

/// The component that decides a relation between numbers of type `N`.
pub type Decision<N> = Specified<Function2<N, N, Boolean>>;

/// An operation on one number of type `N`.
pub type UnaryOperation<N> = Specified<Function<N, N>>;

/// The components of an [`Arithmetic`]: one for each [`Operator`] and
/// [`Relation`], the force that evaluates a number in full, and the key of
/// a trie at an index of an array.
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
    /// [`UnaryOperator::Halve`].
    pub halve: UnaryOperation<N>,
    /// [`UnaryOperator::Double`].
    pub double: UnaryOperation<N>,
    /// Whether a number is odd.
    pub is_odd: Specified<Function<N, Boolean>>,
    /// Whether a number is zero.
    pub is_zero: Specified<Function<N, Boolean>>,
    /// The force of the numbers, which a strict assignment applies.
    pub force: Specified<Force<N>>,
    /// The key of the trie of an array at an index: the index as a
    /// natural number, or nothing for an index below zero.
    pub key: Specified<Function<N, Optional<Binary>>>,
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

    /// The component of a unary `operator`.
    #[must_use]
    pub const fn unary(&self, operator: UnaryOperator) -> &UnaryOperation<N> {
        match operator {
            UnaryOperator::Halve => &self.halve,
            UnaryOperator::Double => &self.double,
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

    fn operate_on_one(operator: UnaryOperator, value: &Natural) -> Natural {
        match operator {
            UnaryOperator::Halve => value >> 1,
            UnaryOperator::Double => value << 1,
        }
    }

    fn is_odd(value: &Natural) -> bool {
        value.is_odd()
    }

    fn from_sign_and_magnitude(negative: bool, magnitude: Natural) -> Option<Natural> {
        (!negative).then_some(magnitude)
    }

    fn sign_and_magnitude(value: &Natural) -> (bool, Natural) {
        (false, value.clone())
    }

    fn operations(library: &mut Library) -> Result<Operations<Self>, LoadError> {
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
            halve: numerals.halve(),
            double: numerals.double(),
            is_odd: numerals.is_odd(),
            is_zero: numerals.is_zero(),
            force: Forces::bind(library)?.binary(),
            key: Optionals::bind(library)?.some(),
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

    fn operate_on_one(operator: UnaryOperator, value: &Integer) -> Integer {
        match operator {
            UnaryOperator::Halve => value.shift_right_floored(1),
            UnaryOperator::Double => value.shift_left(1),
        }
    }

    fn is_odd(value: &Integer) -> bool {
        value.magnitude().is_odd()
    }

    fn from_sign_and_magnitude(negative: bool, magnitude: Natural) -> Option<Integer> {
        Some(Integer::from_sign_and_magnitude(negative, magnitude))
    }

    fn sign_and_magnitude(value: &Integer) -> (bool, Natural) {
        (value.is_negative(), value.magnitude())
    }

    fn operations(library: &mut Library) -> Result<Operations<Self>, LoadError> {
        let integers = SignedIntegers::bind(library)?;
        let numerals = BinaryNumerals::bind(library)?;
        let booleans = Booleans::bind(library)?;
        let (truth, falsity) = (booleans.truth().term().term(), booleans.falsity().term().term());
        let one = library.encode::<Church>(&1).term();
        let store = library.store_mut();
        // `λi. shift i 1`, a shift by one place.
        let mut by_one = |shift: TermId| {
            let integer = store.var(Index::ZERO);
            let shifted = store.app_many(shift, [integer, one]);
            Typed::assume(store.abs(shifted))
        };
        let halve = by_one(integers.shift_right_floored().term().term());
        let double = by_one(integers.shift_left().term().term());
        // `λi. binary_is_odd (integer_magnitude i)`.
        let integer = store.var(Index::ZERO);
        let magnitude = store.app(integers.magnitude().term().term(), integer);
        let odd = store.app(numerals.is_odd().term().term(), magnitude);
        let is_odd = Typed::assume(store.abs(odd));
        // `λi. i true (λm. false) (λm. false)`: zero is the first of the
        // three constructors.
        let integer = store.var(Index::ZERO);
        let not_zero = store.abs(falsity);
        let zero = store.app_many(integer, [truth, not_zero, not_zero]);
        let is_zero = Typed::assume(store.abs(zero));
        Ok(Operations {
            add: integers.add(),
            subtract: integers.subtract(),
            multiply: integers.multiply(),
            quotient: integers.quotient_truncated(),
            remainder: integers.remainder_truncated(),
            equal: integers.equal(),
            less: integers.less(),
            less_or_equal: integers.less_or_equal(),
            halve: Specified::new(halve, unary(|value: Integer| value.shift_right_floored(1))),
            double: Specified::new(double, unary(|value: Integer| value.shift_left(1))),
            is_odd: Specified::new(is_odd, unary(|value: Integer| value.magnitude().is_odd())),
            is_zero: Specified::new(is_zero, unary(|value: Integer| value.is_zero())),
            force: Forces::bind(library)?.integer(),
            key: integers.to_natural(),
        })
    }
}
