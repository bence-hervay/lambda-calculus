//! The instructions of a stack machine and its programs.

use std::fmt;

use super::super::address::Address;
use super::super::error::{ProgramError, check_address, check_length, check_variable};
use crate::components::control::imperative::{Arithmetic, Expression, Operator, UnaryOperator};
use crate::components::control::state::store::{StoreLayout, Variable};

/// An instruction of a stack machine over numbers of the arithmetic `N`,
/// whose memory is the variables of a store.
pub enum Instruction<N: Arithmetic> {
    /// Pushes a number.
    Push(N::Value),
    /// Pushes the value of a variable.
    Load(Variable),
    /// Pops a value into a variable.
    Store(Variable),
    /// Pops `b` and then `a`, and pushes `a operator b`.
    Operate(Operator),
    /// Pops `a`, and pushes `operator a`.
    Apply(UnaryOperator),
    /// Pops a value, and goes on at the address if it is zero.
    JumpIfZero(Address),
    /// Goes on at the address.
    Jump(Address),
    /// Ends the run.
    Halt,
}

impl<N: Arithmetic> Clone for Instruction<N> {
    fn clone(&self) -> Self {
        match self {
            Self::Push(value) => Self::Push(value.clone()),
            Self::Load(variable) => Self::Load(*variable),
            Self::Store(variable) => Self::Store(*variable),
            Self::Operate(operator) => Self::Operate(*operator),
            Self::Apply(operator) => Self::Apply(*operator),
            Self::JumpIfZero(target) => Self::JumpIfZero(*target),
            Self::Jump(target) => Self::Jump(*target),
            Self::Halt => Self::Halt,
        }
    }
}

impl<N: Arithmetic> PartialEq for Instruction<N> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Push(a), Self::Push(b)) => a == b,
            (Self::Load(a), Self::Load(b)) | (Self::Store(a), Self::Store(b)) => a == b,
            (Self::Operate(a), Self::Operate(b)) => a == b,
            (Self::Apply(a), Self::Apply(b)) => a == b,
            (Self::JumpIfZero(a), Self::JumpIfZero(b)) | (Self::Jump(a), Self::Jump(b)) => a == b,
            (Self::Halt, Self::Halt) => true,
            _ => false,
        }
    }
}

impl<N: Arithmetic> fmt::Debug for Instruction<N> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Push(value) => formatter.debug_tuple("Push").field(value).finish(),
            Self::Load(variable) => formatter.debug_tuple("Load").field(variable).finish(),
            Self::Store(variable) => formatter.debug_tuple("Store").field(variable).finish(),
            Self::Operate(operator) => formatter.debug_tuple("Operate").field(operator).finish(),
            Self::Apply(operator) => formatter.debug_tuple("Apply").field(operator).finish(),
            Self::JumpIfZero(target) => formatter.debug_tuple("JumpIfZero").field(target).finish(),
            Self::Jump(target) => formatter.debug_tuple("Jump").field(target).finish(),
            Self::Halt => formatter.write_str("Halt"),
        }
    }
}

/// The instructions of a stack machine over a memory of a given layout,
/// each of whose variables and targets exists. A run starts at the first
/// instruction with an empty stack, and ends at a halt, at an instruction
/// that finds fewer values on the stack than it takes, or past the last
/// instruction.
pub struct Program<N: Arithmetic, L: StoreLayout> {
    layout: L,
    instructions: Vec<Instruction<N>>,
}

impl<N: Arithmetic, L: StoreLayout> Program<N, L> {
    /// The program of `instructions` over a memory of `layout`.
    ///
    /// # Errors
    ///
    /// Fails if there are no instructions or more than
    /// [`MAXIMUM_INSTRUCTIONS`](super::super::MAXIMUM_INSTRUCTIONS), or if
    /// an instruction names a variable the layout does not have or jumps
    /// past the last instruction.
    pub fn new(layout: L, instructions: Vec<Instruction<N>>) -> Result<Self, ProgramError> {
        check_length(instructions.len())?;
        let count = instructions.len();
        let variables = layout.variables();
        for (at, instruction) in (0..).map(Address::new).zip(&instructions) {
            match instruction {
                Instruction::Load(variable) | Instruction::Store(variable) => {
                    check_variable(at, *variable, variables)?;
                }
                Instruction::JumpIfZero(target) | Instruction::Jump(target) => {
                    check_address(at, *target, count)?;
                }
                Instruction::Push(_)
                | Instruction::Operate(_)
                | Instruction::Apply(_)
                | Instruction::Halt => {}
            }
        }
        Ok(Self { layout, instructions })
    }

    /// The program that evaluates `expression` on the stack, pops its value
    /// into `result` and halts: the expression in postfix, a push or a load
    /// for every number and variable and an operation after its operands.
    ///
    /// An element of an array is refused because the memory holds numbers
    /// only. Reading one would take a memory of slots, as the store of the
    /// imperative language is, and an instruction that pops an index and
    /// pushes the element: natively a look-up in the array, and as a term
    /// `imperative_element` with the arithmetic's key, in a
    /// `stack_load_element` beside `stack_load`, with a constructor of its
    /// own in the listed form and a case in the threaded one. Checking a
    /// program would check that it loads elements only from arrays, as the
    /// imperative language does; writing an element would be the same
    /// again with `imperative_write_strict`. The trie and the arithmetic
    /// would stay as they are.
    ///
    /// # Errors
    ///
    /// Fails if the expression reads a variable the layout does not have
    /// or an element of an array, if `result` is not one of its variables,
    /// or if the program would be longer than
    /// [`MAXIMUM_INSTRUCTIONS`](super::super::MAXIMUM_INSTRUCTIONS).
    pub fn evaluating(
        layout: L,
        expression: &Expression<N>,
        result: Variable,
    ) -> Result<Self, ProgramError> {
        let mut instructions = postfix(expression)?;
        instructions.extend([Instruction::Store(result), Instruction::Halt]);
        Self::new(layout, instructions)
    }

    /// The layout of the memory.
    #[must_use]
    pub const fn layout(&self) -> &L {
        &self.layout
    }

    /// The instructions, the first first.
    #[must_use]
    pub fn instructions(&self) -> &[Instruction<N>] {
        &self.instructions
    }
}

impl<N: Arithmetic, L: StoreLayout> Clone for Program<N, L> {
    fn clone(&self) -> Self {
        Self { layout: self.layout.clone(), instructions: self.instructions.clone() }
    }
}

impl<N: Arithmetic, L: StoreLayout> PartialEq for Program<N, L> {
    fn eq(&self, other: &Self) -> bool {
        self.layout == other.layout && self.instructions == other.instructions
    }
}

impl<N: Arithmetic, L: StoreLayout> fmt::Debug for Program<N, L> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Program")
            .field("layout", &self.layout)
            .field("instructions", &self.instructions)
            .finish()
    }
}

/// The instructions that push the value of `expression`, or the first
/// element of an array it reads. The walk keeps its own stack, so that an
/// expression of any depth is compiled.
fn postfix<N: Arithmetic>(expression: &Expression<N>) -> Result<Vec<Instruction<N>>, ProgramError> {
    /// An expression still to compile, or an instruction to emit once the
    /// operands before it are.
    enum Visit<'expression, N: Arithmetic> {
        Expression(&'expression Expression<N>),
        Emit(Instruction<N>),
    }
    let mut instructions = Vec::new();
    let mut visits = vec![Visit::Expression(expression)];
    while let Some(visit) = visits.pop() {
        match visit {
            Visit::Emit(instruction) => instructions.push(instruction),
            Visit::Expression(Expression::Constant(value)) => {
                instructions.push(Instruction::Push(value.clone()));
            }
            Visit::Expression(Expression::Read(variable)) => {
                instructions.push(Instruction::Load(*variable));
            }
            Visit::Expression(Expression::Element(array, _)) => {
                return Err(ProgramError::ReadsArray { array: *array });
            }
            Visit::Expression(Expression::Operation(operator, left, right)) => {
                visits.push(Visit::Emit(Instruction::Operate(*operator)));
                visits.push(Visit::Expression(right));
                visits.push(Visit::Expression(left));
            }
            Visit::Expression(Expression::Unary(operator, operand)) => {
                visits.push(Visit::Emit(Instruction::Apply(*operator)));
                visits.push(Visit::Expression(operand));
            }
        }
    }
    Ok(instructions)
}
