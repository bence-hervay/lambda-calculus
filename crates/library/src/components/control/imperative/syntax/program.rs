//! A program: a command checked once against the store it runs on.

use std::fmt;

use super::super::arithmetic::Arithmetic;
use super::super::value::Kind;
use super::command::{BlockIndex, Command};
use super::expression::Expression;
use super::test::Test;
use crate::components::control::state::store::{NoSuchVariable, StoreLayout, Variable};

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
    pub(in crate::components::control::imperative) fn checked(
        layout: L,
        kinds: Vec<Kind>,
        body: Command<N>,
    ) -> Self {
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
