//! The syntax of a program: commands over a store of variables, and the
//! expressions and tests inside them.
//!
//! The tree is plain data, built with the functions of each type or the
//! operators of Rust (`+`, `-`, `*`, `/`, `%` on expressions, `!` on
//! tests).
//! A [`Program`] checks it once against its store, and keeps it as it is.
//!
//! The walks over a program (compiling it, running it natively) recurse on
//! how deeply its commands, tests and expressions nest, as the `Drop` of
//! the boxed tree does anyway, and never on how long it runs. A program is
//! refused if it nests deeper than [`MAXIMUM_NESTING`], which its check
//! measures with a stack of its own, so the walks recurse at most that
//! deep.

use std::fmt;
use std::ops;

use super::arithmetic::Arithmetic;
use super::value::Kind;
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
    pub(super) fn reach(&self) -> u32 {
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

/// The deepest that the commands, tests and expressions of a program may
/// nest, each of them a level. The walks over a program (checking,
/// compiling, running natively) recurse on its nesting, so they recurse no
/// deeper than this; a program written by hand stays far below it.
pub const MAXIMUM_NESTING: usize = 256;

/// A command over a store of a given layout, in which every variable is
/// one of the store's and is used as what it holds, a number or an array,
/// every leave leaves a block of the program, and nothing nests deeper
/// than [`MAXIMUM_NESTING`].
pub struct Program<N: Arithmetic, L: StoreLayout> {
    layout: L,
    /// What each variable holds, in order.
    kinds: Vec<Kind>,
    body: Command<N>,
}

impl<N: Arithmetic, L: StoreLayout> Program<N, L> {
    /// The program that runs `body` on stores of `layout`, every variable
    /// of which holds a number.
    ///
    /// # Errors
    ///
    /// Fails if `body` nests deeper than [`MAXIMUM_NESTING`], reads or
    /// assigns a variable the layout does not have, indexes a variable, or
    /// leaves a block it is not inside: a program that would jump outside
    /// itself.
    pub fn new(layout: L, body: Command<N>) -> Result<Self, ProgramError> {
        Self::with_arrays(layout, [], body)
    }

    /// The program that runs `body` on stores of `layout`, in which the
    /// variables `arrays` hold arrays and the others numbers.
    ///
    /// # Errors
    ///
    /// Fails where [`new`](Self::new) does, if an array is not a variable
    /// of the layout, and if `body` uses an array as a number or a number
    /// as an array.
    pub fn with_arrays(
        layout: L,
        arrays: impl IntoIterator<Item = Variable>,
        body: Command<N>,
    ) -> Result<Self, ProgramError> {
        let variables = layout.variables();
        let mut kinds = vec![Kind::Number; variables];
        for array in arrays {
            check_variable(array, variables)?;
            kinds[array.position()] = Kind::Array;
        }
        check(&body, &kinds)?;
        Ok(Self { layout, kinds, body })
    }

    /// The program of a body that its reader has checked as
    /// [`with_arrays`](Self::with_arrays) does, with positions to report
    /// what is wrong: the parser of the text form. The check is made again
    /// in a build with debug assertions.
    pub(super) fn checked(layout: L, kinds: Vec<Kind>, body: Command<N>) -> Self {
        debug_assert_eq!(kinds.len(), layout.variables(), "a kind for every variable");
        debug_assert_eq!(check(&body, &kinds), Ok(()), "a checked program");
        Self { layout, kinds, body }
    }

    /// The layout of the stores the program runs on.
    #[must_use]
    pub const fn layout(&self) -> &L {
        &self.layout
    }

    /// What each variable holds, in order.
    #[must_use]
    pub fn kinds(&self) -> &[Kind] {
        &self.kinds
    }

    /// The variables that hold arrays, in order.
    pub fn arrays(&self) -> impl Iterator<Item = Variable> + '_ {
        self.kinds
            .iter()
            .enumerate()
            .filter(|(_, kind)| **kind == Kind::Array)
            .map(|(position, _)| Variable::new(position))
    }

    /// The command the program runs.
    #[must_use]
    pub const fn body(&self) -> &Command<N> {
        &self.body
    }
}

impl<N: Arithmetic, L: StoreLayout> Clone for Program<N, L> {
    fn clone(&self) -> Self {
        Self { layout: self.layout.clone(), kinds: self.kinds.clone(), body: self.body.clone() }
    }
}

impl<N: Arithmetic, L: StoreLayout> PartialEq for Program<N, L> {
    fn eq(&self, other: &Self) -> bool {
        self.layout == other.layout && self.kinds == other.kinds && self.body == other.body
    }
}

impl<N: Arithmetic, L: StoreLayout> fmt::Debug for Program<N, L> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Program")
            .field("layout", &self.layout)
            .field("kinds", &self.kinds)
            .field("body", &self.body)
            .finish()
    }
}

/// Why a command is no program over a store.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ProgramError {
    /// The command reads or assigns a variable the store does not have.
    NoSuchVariable(NoSuchVariable),
    /// The command uses an array as a number, or a number as an array.
    WrongKind {
        /// The variable.
        variable: Variable,
        /// What it holds.
        holds: Kind,
        /// What the command uses it as.
        used_as: Kind,
    },
    /// The commands, tests and expressions nest deeper than
    /// [`MAXIMUM_NESTING`].
    TooDeep {
        /// How deep they nest.
        depth: usize,
        /// The deepest they may.
        maximum: usize,
    },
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
            Self::WrongKind { variable, holds, used_as } => write!(
                formatter,
                "variable {} holds {}, and is used as {}",
                variable.position(),
                holds.described(),
                used_as.described()
            ),
            Self::TooDeep { depth, maximum } => write!(
                formatter,
                "the program nests {depth} deep, and its walks recurse no deeper than {maximum} \
                 (every command, test and expression is a level)"
            ),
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
            Self::WrongKind { .. } | Self::TooDeep { .. } | Self::LeavesOutside { .. } => None,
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

/// Checks that `variable` is one of the variables whose kinds are `kinds`,
/// and holds what it is used as.
fn check_use(variable: Variable, kinds: &[Kind], used_as: Kind) -> Result<(), ProgramError> {
    check_variable(variable, kinds.len())?;
    let holds = kinds[variable.position()];
    if holds == used_as {
        Ok(())
    } else {
        Err(ProgramError::WrongKind { variable, holds, used_as })
    }
}

/// A node of a program: a command, a test or an expression.
enum Node<'program, N: Arithmetic> {
    Command(&'program Command<N>),
    Test(&'program Test<N>),
    Expression(&'program Expression<N>),
}

/// Checks that every variable of `body` is one of those whose kinds are
/// `kinds` and is used as what it holds, that every leave leaves a block
/// around it, and that it nests no deeper than [`MAXIMUM_NESTING`]. The
/// walk keeps its own stack, so that it measures a tree of any depth.
fn check<N: Arithmetic>(body: &Command<N>, kinds: &[Kind]) -> Result<(), ProgramError> {
    // The nodes still to visit, each with its depth (the body is at one)
    // and the number of blocks around it.
    let mut stack = vec![(Node::Command(body), 1_usize, 0_u32)];
    let mut deepest = 0;
    let mut first_error = None;
    while let Some((node, depth, blocks)) = stack.pop() {
        deepest = deepest.max(depth);
        let below = depth.saturating_add(1);
        let mut found = Ok(());
        match node {
            Node::Expression(expression) => match expression {
                Expression::Constant(_) => {}
                Expression::Read(variable) => found = check_use(*variable, kinds, Kind::Number),
                Expression::Element(array, index) => {
                    found = check_use(*array, kinds, Kind::Array);
                    stack.push((Node::Expression(index), below, blocks));
                }
                Expression::Operation(_, left, right) => {
                    stack.push((Node::Expression(right), below, blocks));
                    stack.push((Node::Expression(left), below, blocks));
                }
                Expression::Unary(_, operand) => {
                    stack.push((Node::Expression(operand), below, blocks));
                }
            },
            Node::Test(test) => match test {
                Test::Compare(_, left, right) => {
                    stack.push((Node::Expression(right), below, blocks));
                    stack.push((Node::Expression(left), below, blocks));
                }
                Test::Odd(value) => stack.push((Node::Expression(value), below, blocks)),
                Test::Not(test) => stack.push((Node::Test(test), below, blocks)),
                Test::And(first, second) | Test::Or(first, second) => {
                    stack.push((Node::Test(second), below, blocks));
                    stack.push((Node::Test(first), below, blocks));
                }
            },
            Node::Command(command) => match command {
                Command::Skip => {}
                Command::Assign(variable, expression) => {
                    found = check_use(*variable, kinds, Kind::Number);
                    stack.push((Node::Expression(expression), below, blocks));
                }
                Command::AssignElement(array, index, expression) => {
                    found = check_use(*array, kinds, Kind::Array);
                    stack.push((Node::Expression(expression), below, blocks));
                    stack.push((Node::Expression(index), below, blocks));
                }
                Command::Sequence(commands) => {
                    for command in commands.iter().rev() {
                        stack.push((Node::Command(command), below, blocks));
                    }
                }
                Command::If(test, then, otherwise) => {
                    stack.push((Node::Command(otherwise), below, blocks));
                    stack.push((Node::Command(then), below, blocks));
                    stack.push((Node::Test(test), below, blocks));
                }
                Command::While(test, body) => {
                    stack.push((Node::Command(body), below, blocks));
                    stack.push((Node::Test(test), below, blocks));
                }
                Command::Block(body) => {
                    stack.push((Node::Command(body), below, blocks.saturating_add(1)));
                }
                Command::Leave(block) => {
                    if block.0 >= blocks {
                        found = Err(ProgramError::LeavesOutside { block: *block, blocks });
                    }
                }
            },
        }
        if first_error.is_none() {
            first_error = found.err();
        }
    }
    if deepest > MAXIMUM_NESTING {
        return Err(ProgramError::TooDeep { depth: deepest, maximum: MAXIMUM_NESTING });
    }
    first_error.map_or(Ok(()), Err)
}
