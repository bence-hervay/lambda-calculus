//! The syntax of a program: commands over a store of variables, and the
//! expressions and tests inside them.
//!
//! The tree is plain data, built with the functions of each type or the
//! operators of Rust (`+`, `-`, `*`, `/`, `%` on expressions, `!` on
//! tests).
//! A [`Program`] checks it once against its store, and keeps it as it is.
//!
//! The walks over a tree recurse on how deeply its commands, tests and
//! expressions nest, which a program written by hand keeps small, as the
//! `Drop` of the boxed tree does anyway; they do not recurse on how long
//! a program runs.

use std::fmt;
use std::ops;

use super::arithmetic::Arithmetic;
use crate::components::control::state::store::{NoSuchVariable, StoreLayout, Variable};
use crate::number::Natural;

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

/// What a value is computed from: numbers, variables and operations.
pub enum Expression<N: Arithmetic> {
    /// A number.
    Constant(N::Value),
    /// The value a variable holds.
    Read(Variable),
    /// An operation on the values of two expressions.
    Operation(Operator, Box<Expression<N>>, Box<Expression<N>>),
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

    /// `left operator right`.
    #[must_use]
    pub fn operation(operator: Operator, left: Self, right: Self) -> Self {
        Self::Operation(operator, Box::new(left), Box::new(right))
    }
}

impl<N: Arithmetic> Clone for Expression<N> {
    fn clone(&self) -> Self {
        match self {
            Self::Constant(value) => Self::Constant(value.clone()),
            Self::Read(variable) => Self::Read(*variable),
            Self::Operation(operator, left, right) => {
                Self::Operation(*operator, left.clone(), right.clone())
            }
        }
    }
}

impl<N: Arithmetic> PartialEq for Expression<N> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Constant(value), Self::Constant(other)) => value == other,
            (Self::Read(variable), Self::Read(other)) => variable == other,
            (
                Self::Operation(operator, left, right),
                Self::Operation(other, other_left, other_right),
            ) => operator == other && left == other_left && right == other_right,
            (Self::Constant(_) | Self::Read(_) | Self::Operation(..), _) => false,
        }
    }
}

impl<N: Arithmetic> fmt::Debug for Expression<N> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Constant(value) => formatter.debug_tuple("Constant").field(value).finish(),
            Self::Read(variable) => formatter.debug_tuple("Read").field(variable).finish(),
            Self::Operation(operator, left, right) => {
                formatter.debug_tuple("Operation").field(operator).field(left).field(right).finish()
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

/// A question about the store that is true or false.
pub enum Test<N: Arithmetic> {
    /// Whether the values of two expressions stand in a relation.
    Compare(Relation, Expression<N>, Expression<N>),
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
            (Self::Not(test), Self::Not(other)) => test == other,
            (Self::And(first, second), Self::And(other_first, other_second))
            | (Self::Or(first, second), Self::Or(other_first, other_second)) => {
                first == other_first && second == other_second
            }
            (Self::Compare(..) | Self::Not(_) | Self::And(..) | Self::Or(..), _) => false,
        }
    }
}

impl<N: Arithmetic> fmt::Debug for Test<N> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compare(relation, left, right) => {
                formatter.debug_tuple("Compare").field(relation).field(left).field(right).finish()
            }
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

/// Which of the blocks around a [`Command::Leave`] it leaves: the number of
/// blocks between the two, so that the innermost is the
/// [`INNERMOST`](Self::INNERMOST).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct BlockIndex(u32);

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
/// assignment, a test of an `if` or a `while`, or a leave.
pub enum Command<N: Arithmetic> {
    /// Nothing.
    Skip,
    /// The variable takes the value of the expression.
    Assign(Variable, Expression<N>),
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
    pub(super) fn reach(&self) -> u32 {
        match self {
            Self::Skip | Self::Assign(..) => 0,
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

/// A command over a store of a given layout, in which every variable is
/// one of the store's and every leave leaves a block of the program.
pub struct Program<N: Arithmetic, L: StoreLayout> {
    layout: L,
    body: Command<N>,
}

impl<N: Arithmetic, L: StoreLayout> Program<N, L> {
    /// The program that runs `body` on stores of `layout`.
    ///
    /// # Errors
    ///
    /// Fails if `body` reads or assigns a variable the layout does not
    /// have, or leaves a block it is not inside: a program that would jump
    /// outside itself.
    pub fn new(layout: L, body: Command<N>) -> Result<Self, ProgramError> {
        check_command(&body, layout.variables(), 0)?;
        Ok(Self { layout, body })
    }

    /// The layout of the stores the program runs on.
    #[must_use]
    pub const fn layout(&self) -> &L {
        &self.layout
    }

    /// The command the program runs.
    #[must_use]
    pub const fn body(&self) -> &Command<N> {
        &self.body
    }
}

impl<N: Arithmetic, L: StoreLayout> Clone for Program<N, L> {
    fn clone(&self) -> Self {
        Self { layout: self.layout.clone(), body: self.body.clone() }
    }
}

impl<N: Arithmetic, L: StoreLayout> PartialEq for Program<N, L> {
    fn eq(&self, other: &Self) -> bool {
        self.layout == other.layout && self.body == other.body
    }
}

impl<N: Arithmetic, L: StoreLayout> fmt::Debug for Program<N, L> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Program")
            .field("layout", &self.layout)
            .field("body", &self.body)
            .finish()
    }
}

/// Why a command is no program over a store.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ProgramError {
    /// The command reads or assigns a variable the store does not have.
    NoSuchVariable(NoSuchVariable),
    /// The command leaves a block it is not inside.
    LeavesOutside {
        /// The block the leave names.
        block: BlockIndex,
        /// The number of blocks around the leave.
        blocks: u32,
    },
}

impl fmt::Display for ProgramError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSuchVariable(error) => error.fmt(formatter),
            Self::LeavesOutside { block, blocks } => write!(
                formatter,
                "a leave of {block} inside {blocks} block(s) would jump outside the program \
                 (blocks count from zero, the innermost first)"
            ),
        }
    }
}

impl std::error::Error for ProgramError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NoSuchVariable(error) => Some(error),
            Self::LeavesOutside { .. } => None,
        }
    }
}

impl From<NoSuchVariable> for ProgramError {
    fn from(error: NoSuchVariable) -> Self {
        Self::NoSuchVariable(error)
    }
}

/// Checks that `variable` is one of `variables`.
fn check_variable(variable: Variable, variables: usize) -> Result<(), ProgramError> {
    if variable.position() < variables {
        Ok(())
    } else {
        Err(ProgramError::NoSuchVariable(NoSuchVariable { variable, variables }))
    }
}

/// Checks the variables of an expression.
fn check_expression<N: Arithmetic>(
    expression: &Expression<N>,
    variables: usize,
) -> Result<(), ProgramError> {
    match expression {
        Expression::Constant(_) => Ok(()),
        Expression::Read(variable) => check_variable(*variable, variables),
        Expression::Operation(_, left, right) => {
            check_expression(left, variables)?;
            check_expression(right, variables)
        }
    }
}

/// Checks the variables of a test.
fn check_test<N: Arithmetic>(test: &Test<N>, variables: usize) -> Result<(), ProgramError> {
    match test {
        Test::Compare(_, left, right) => {
            check_expression(left, variables)?;
            check_expression(right, variables)
        }
        Test::Not(test) => check_test(test, variables),
        Test::And(first, second) | Test::Or(first, second) => {
            check_test(first, variables)?;
            check_test(second, variables)
        }
    }
}

/// Checks the variables of a command inside `blocks` blocks, and that it
/// leaves none but those.
fn check_command<N: Arithmetic>(
    command: &Command<N>,
    variables: usize,
    blocks: u32,
) -> Result<(), ProgramError> {
    match command {
        Command::Skip => Ok(()),
        Command::Assign(variable, expression) => {
            check_variable(*variable, variables)?;
            check_expression(expression, variables)
        }
        Command::Sequence(commands) => {
            commands.iter().try_for_each(|command| check_command(command, variables, blocks))
        }
        Command::If(test, then, otherwise) => {
            check_test(test, variables)?;
            check_command(then, variables, blocks)?;
            check_command(otherwise, variables, blocks)
        }
        Command::While(test, body) => {
            check_test(test, variables)?;
            check_command(body, variables, blocks)
        }
        Command::Block(body) => check_command(body, variables, blocks.saturating_add(1)),
        Command::Leave(block) => {
            if block.0 < blocks {
                Ok(())
            } else {
                Err(ProgramError::LeavesOutside { block: *block, blocks })
            }
        }
    }
}
