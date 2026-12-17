//! Commands: what a program does to the store, and the blocks it leaves.

use std::fmt;

use super::super::arithmetic::Arithmetic;
use super::expression::Expression;
use super::test::Test;
use crate::components::control::state::store::Variable;

/// Which of the blocks around a [`Command::Leave`] it leaves: the number of
/// blocks between the two, so that the innermost is the
/// [`INNERMOST`](Self::INNERMOST).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct BlockIndex(pub(super) u32);

impl BlockIndex {
    /// The innermost block around the leave.
    pub const INNERMOST: Self = Self(0);

    /// The block with `blocks` blocks between it and the leave.
    #[must_use]
    pub const fn new(blocks: u32) -> Self {
        Self(blocks)
    }

    /// The number of blocks between the leave and its block.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for BlockIndex {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "block {}", self.0)
    }
}

/// What a program does to the store.
///
/// A step of a program, which its running time is counted in, is an
/// assignment, to a variable or to an element of an array, a test of an
/// `if` or a `while`, or a leave.
pub enum Command<N: Arithmetic> {
    /// Nothing.
    Skip,
    /// The variable takes the value of the expression.
    Assign(Variable, Expression<N>),
    /// The element of the array at the index the first expression computes
    /// takes the value of the second, and the array grows to hold it; an
    /// index below zero changes nothing.
    AssignElement(Variable, Expression<N>, Expression<N>),
    /// The commands one after the other.
    Sequence(Vec<Command<N>>),
    /// The first command if the test passes, and the second if it fails.
    If(Test<N>, Box<Command<N>>, Box<Command<N>>),
    /// The command again and again for as long as the test passes.
    While(Test<N>, Box<Command<N>>),
    /// The command, which a [`Leave`](Self::Leave) inside can end early.
    Block(Box<Command<N>>),
    /// Goes on after the end of the block it names, leaving everything
    /// inside that block, loops included.
    Leave(BlockIndex),
}

impl<N: Arithmetic> Command<N> {
    /// `variable := expression`.
    #[must_use]
    pub const fn assign(variable: Variable, expression: Expression<N>) -> Self {
        Self::Assign(variable, expression)
    }

    /// `array[index] := expression`.
    #[must_use]
    pub const fn assign_element(
        array: Variable,
        index: Expression<N>,
        expression: Expression<N>,
    ) -> Self {
        Self::AssignElement(array, index, expression)
    }

    /// The commands one after the other.
    #[must_use]
    pub fn sequence(commands: impl IntoIterator<Item = Self>) -> Self {
        Self::Sequence(commands.into_iter().collect())
    }

    /// `if test { then } else { otherwise }`.
    #[must_use]
    pub fn if_else(test: Test<N>, then: Self, otherwise: Self) -> Self {
        Self::If(test, Box::new(then), Box::new(otherwise))
    }

    /// `if test { then }`.
    #[must_use]
    pub fn when(test: Test<N>, then: Self) -> Self {
        Self::if_else(test, then, Self::Skip)
    }

    /// `while test { body }`.
    #[must_use]
    pub fn while_loop(test: Test<N>, body: Self) -> Self {
        Self::While(test, Box::new(body))
    }

    /// A block around `body`.
    #[must_use]
    pub fn block(body: Self) -> Self {
        Self::Block(Box::new(body))
    }

    /// Leaves the block `block`.
    #[must_use]
    pub const fn leave(block: BlockIndex) -> Self {
        Self::Leave(block)
    }

    /// How many of the blocks around the command it can leave: one more
    /// than the largest [`BlockIndex`] it leaves past its own blocks, or
    /// zero if it leaves none of them.
    pub(in crate::components::control::imperative) fn reach(&self) -> u32 {
        match self {
            Self::Skip | Self::Assign(..) | Self::AssignElement(..) => 0,
            Self::Sequence(commands) => commands.iter().map(Self::reach).max().unwrap_or(0),
            Self::If(_, then, otherwise) => then.reach().max(otherwise.reach()),
            Self::While(_, body) => body.reach(),
            Self::Block(body) => body.reach().saturating_sub(1),
            Self::Leave(block) => block.0.saturating_add(1),
        }
    }
}

impl<N: Arithmetic> Clone for Command<N> {
    fn clone(&self) -> Self {
        match self {
            Self::Skip => Self::Skip,
            Self::Assign(variable, expression) => Self::Assign(*variable, expression.clone()),
            Self::AssignElement(array, index, expression) => {
                Self::AssignElement(*array, index.clone(), expression.clone())
            }
            Self::Sequence(commands) => Self::Sequence(commands.clone()),
            Self::If(test, then, otherwise) => {
                Self::If(test.clone(), then.clone(), otherwise.clone())
            }
            Self::While(test, body) => Self::While(test.clone(), body.clone()),
            Self::Block(body) => Self::Block(body.clone()),
            Self::Leave(block) => Self::Leave(*block),
        }
    }
}

impl<N: Arithmetic> PartialEq for Command<N> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Skip, Self::Skip) => true,
            (Self::Assign(variable, expression), Self::Assign(other, other_expression)) => {
                variable == other && expression == other_expression
            }
            (
                Self::AssignElement(array, index, expression),
                Self::AssignElement(other, other_index, other_expression),
            ) => array == other && index == other_index && expression == other_expression,
            (Self::Sequence(commands), Self::Sequence(other)) => commands == other,
            (Self::If(test, then, otherwise), Self::If(other, other_then, other_otherwise)) => {
                test == other && then == other_then && otherwise == other_otherwise
            }
            (Self::While(test, body), Self::While(other, other_body)) => {
                test == other && body == other_body
            }
            (Self::Block(body), Self::Block(other)) => body == other,
            (Self::Leave(block), Self::Leave(other)) => block == other,
            (
                Self::Skip
                | Self::Assign(..)
                | Self::AssignElement(..)
                | Self::Sequence(_)
                | Self::If(..)
                | Self::While(..)
                | Self::Block(_)
                | Self::Leave(_),
                _,
            ) => false,
        }
    }
}

impl<N: Arithmetic> fmt::Debug for Command<N> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Skip => formatter.write_str("Skip"),
            Self::Assign(variable, expression) => {
                formatter.debug_tuple("Assign").field(variable).field(expression).finish()
            }
            Self::AssignElement(array, index, expression) => formatter
                .debug_tuple("AssignElement")
                .field(array)
                .field(index)
                .field(expression)
                .finish(),
            Self::Sequence(commands) => formatter.debug_tuple("Sequence").field(commands).finish(),
            Self::If(test, then, otherwise) => {
                formatter.debug_tuple("If").field(test).field(then).field(otherwise).finish()
            }
            Self::While(test, body) => {
                formatter.debug_tuple("While").field(test).field(body).finish()
            }
            Self::Block(body) => formatter.debug_tuple("Block").field(body).finish(),
            Self::Leave(block) => formatter.debug_tuple("Leave").field(block).finish(),
        }
    }
}
