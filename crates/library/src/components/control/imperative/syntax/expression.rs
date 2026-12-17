//! Expressions: what a value is computed from.

use std::fmt;
use std::ops;

use super::super::arithmetic::Arithmetic;
use super::operator::{Operator, UnaryOperator};
use crate::components::control::state::store::Variable;
use crate::number::Natural;

/// What a value is computed from: numbers, variables, elements of arrays
/// and operations.
pub enum Expression<N: Arithmetic> {
    /// A number.
    Constant(N::Value),
    /// The value a variable holds.
    Read(Variable),
    /// The element of an array at the index the expression computes: zero
    /// at or past the array's length, and below zero.
    Element(Variable, Box<Expression<N>>),
    /// An operation on the values of two expressions.
    Operation(Operator, Box<Expression<N>>, Box<Expression<N>>),
    /// An operation on the value of one expression.
    Unary(UnaryOperator, Box<Expression<N>>),
}

impl<N: Arithmetic> Expression<N> {
    /// The number `value`.
    #[must_use]
    pub fn constant(value: impl Into<N::Value>) -> Self {
        Self::Constant(value.into())
    }

    /// The natural number `value`, as a number of the arithmetic.
    #[must_use]
    pub fn natural(value: Natural) -> Self {
        Self::Constant(value.into())
    }

    /// The value of `variable`.
    #[must_use]
    pub const fn read(variable: Variable) -> Self {
        Self::Read(variable)
    }

    /// `array[index]`.
    #[must_use]
    pub fn element(array: Variable, index: Self) -> Self {
        Self::Element(array, Box::new(index))
    }

    /// `left operator right`.
    #[must_use]
    pub fn operation(operator: Operator, left: Self, right: Self) -> Self {
        Self::Operation(operator, Box::new(left), Box::new(right))
    }

    /// Half the value, rounded down.
    #[must_use]
    pub fn halve(self) -> Self {
        Self::Unary(UnaryOperator::Halve, Box::new(self))
    }

    /// Twice the value.
    #[must_use]
    pub fn double(self) -> Self {
        Self::Unary(UnaryOperator::Double, Box::new(self))
    }
}

impl<N: Arithmetic> Clone for Expression<N> {
    fn clone(&self) -> Self {
        match self {
            Self::Constant(value) => Self::Constant(value.clone()),
            Self::Read(variable) => Self::Read(*variable),
            Self::Element(array, index) => Self::Element(*array, index.clone()),
            Self::Operation(operator, left, right) => {
                Self::Operation(*operator, left.clone(), right.clone())
            }
            Self::Unary(operator, operand) => Self::Unary(*operator, operand.clone()),
        }
    }
}

impl<N: Arithmetic> PartialEq for Expression<N> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Constant(value), Self::Constant(other)) => value == other,
            (Self::Read(variable), Self::Read(other)) => variable == other,
            (Self::Element(array, index), Self::Element(other, other_index)) => {
                array == other && index == other_index
            }
            (
                Self::Operation(operator, left, right),
                Self::Operation(other, other_left, other_right),
            ) => operator == other && left == other_left && right == other_right,
            (Self::Unary(operator, operand), Self::Unary(other, other_operand)) => {
                operator == other && operand == other_operand
            }
            (
                Self::Constant(_)
                | Self::Read(_)
                | Self::Element(..)
                | Self::Operation(..)
                | Self::Unary(..),
                _,
            ) => false,
        }
    }
}

impl<N: Arithmetic> fmt::Debug for Expression<N> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Constant(value) => formatter.debug_tuple("Constant").field(value).finish(),
            Self::Read(variable) => formatter.debug_tuple("Read").field(variable).finish(),
            Self::Element(array, index) => {
                formatter.debug_tuple("Element").field(array).field(index).finish()
            }
            Self::Operation(operator, left, right) => {
                formatter.debug_tuple("Operation").field(operator).field(left).field(right).finish()
            }
            Self::Unary(operator, operand) => {
                formatter.debug_tuple("Unary").field(operator).field(operand).finish()
            }
        }
    }
}

/// The arithmetic operators of Rust on expressions, each the expression of
/// its [`Operator`].
macro_rules! operators {
    ($($Trait:ident $method:ident $operator:ident),+ $(,)?) => {$(
        impl<N: Arithmetic> ops::$Trait for Expression<N> {
            type Output = Self;

            fn $method(self, right: Self) -> Self {
                Self::operation(Operator::$operator, self, right)
            }
        }
    )+};
}

operators! {
    Add add Add,
    Sub sub Subtract,
    Mul mul Multiply,
    Div div Quotient,
    Rem rem Remainder,
}
