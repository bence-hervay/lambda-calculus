//! Programs: terms translated into the machine's instructions.

mod compile;
mod instruction;

use lambda_term::TermId;

pub(crate) use self::compile::compile;
pub(crate) use self::instruction::{CodeId, GlobalId, Instruction};

/// A compiled term.
///
/// Every instruction remembers the subterm it was compiled from, so a machine
/// state can always be turned back into a term.
#[derive(Debug, Default)]
pub(crate) struct Code {
    instructions: Vec<Instruction>,
    /// The subterm each instruction evaluates.
    sources: Vec<TermId>,
    /// The code of each closed subterm that exists once for the whole program.
    globals: Vec<CodeId>,
    /// For each instruction, whether running it can ever reach a shared
    /// computation: a global that is not simply a closed abstraction.
    reaches_computation: Vec<bool>,
}

impl Code {
    pub(crate) fn instruction(&self, code: CodeId) -> Instruction {
        self.instructions[code.position()]
    }

    /// The subterm that `code` evaluates.
    pub(crate) fn source(&self, code: CodeId) -> TermId {
        self.sources[code.position()]
    }

    /// The code of a program-wide closed subterm.
    pub(crate) fn global_body(&self, global: GlobalId) -> CodeId {
        self.globals[global.position()]
    }

    pub(crate) fn global_count(&self) -> usize {
        self.globals.len()
    }

    /// The number of instructions.
    pub(crate) fn len(&self) -> usize {
        self.instructions.len()
    }

    /// Whether a global is a computation, to be run at most once, as opposed
    /// to a closed abstraction, which is a constant.
    pub(crate) fn is_computation(&self, global: GlobalId) -> bool {
        !matches!(self.instruction(self.global_body(global)), Instruction::ClosedAbstraction { .. })
    }

    /// Whether running `code` can ever reach a shared computation. The
    /// collector uses this to skip code that cannot keep one alive.
    pub(crate) fn reaches_computation(&self, code: CodeId) -> bool {
        self.reaches_computation[code.position()]
    }

    fn emit(&mut self, instruction: Instruction, source: TermId) -> CodeId {
        let reaches = |code: CodeId| self.reaches_computation[code.position()];
        let reaches_global =
            |global: GlobalId| self.is_computation(global) || reaches(self.global_body(global));
        let reaches_computation = match instruction {
            Instruction::Variable(_) => false,
            Instruction::Global(global) => reaches_global(global),
            Instruction::Abstraction { body } | Instruction::ClosedAbstraction { body } => {
                reaches(body)
            }
            Instruction::Apply { function, argument } => reaches(function) || reaches(argument),
            Instruction::ApplyVariable { function, .. } => reaches(function),
            Instruction::ApplyGlobal { function, argument } => {
                reaches(function) || reaches_global(argument)
            }
            Instruction::ApplyAbstraction { function, body } => reaches(function) || reaches(body),
        };
        let code = CodeId::new(self.instructions.len());
        self.instructions.push(instruction);
        self.sources.push(source);
        self.reaches_computation.push(reaches_computation);
        code
    }

    fn declare_global(&mut self, body: CodeId) -> GlobalId {
        let global = GlobalId::new(self.globals.len());
        self.globals.push(body);
        global
    }
}
