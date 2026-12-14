//! Programs: terms translated into the machine's instructions.

mod compact;
mod compile;
mod free_variables;
mod instruction;
pub(crate) mod reach;

use lambda_term::TermId;

pub(crate) use self::compact::Liveness;
#[cfg(test)]
pub(crate) use self::compile::compile;
pub(crate) use self::compile::{Compiler, Program};
#[cfg(test)]
pub(crate) use self::free_variables::FarVariables;
pub(crate) use self::free_variables::{FreeVariableTable, FreeVariables, Uses};
pub(crate) use self::instruction::{CodeId, GlobalId, Head, HeadKind, Instruction};
pub(crate) use self::reach::{Reach, ReachTable};

/// What a global is to the collector, which decides how it is kept alive.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GlobalKind {
    /// A closed abstraction whose code reaches no shared computation. Its
    /// thunk holds on to nothing; it is kept while it is in use or carries
    /// the normal form found for it, and made again, at no cost in
    /// beta-steps, when it is mentioned after that.
    PlainConstant,
    /// A closed abstraction whose code can reach a shared computation. Its
    /// thunk is kept as a plain constant's is; the shared computations its
    /// code can reach are kept while code that can still run mentions it.
    ConstantReachingComputation,
    /// A closed application: a computation that runs at most once. It is
    /// kept while code that can still run mentions it.
    SharedComputation,
}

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
    /// What each of them is to the collector.
    global_kinds: Vec<GlobalKind>,
    /// For each instruction, whether running it can ever reach a shared
    /// computation: a global that is not simply a closed abstraction.
    reaches_computation: Vec<bool>,
    /// The number of instructions the term needs beyond those the program
    /// had room for. A program that is missing any is never run.
    missing: u64,
}

impl Code {
    /// Forgets the program and keeps the memory it took, for the next.
    fn clear(&mut self) {
        let Self { instructions, sources, globals, global_kinds, reaches_computation, missing } =
            self;
        instructions.clear();
        sources.clear();
        globals.clear();
        global_kinds.clear();
        reaches_computation.clear();
        *missing = 0;
    }

    /// Forgets the instructions from `instructions` on and the globals from
    /// `globals` on, which nothing kept refers to: those of a term that did
    /// not fit beside the program.
    fn truncate(&mut self, instructions: usize, globals: usize) {
        self.instructions.truncate(instructions);
        self.sources.truncate(instructions);
        self.reaches_computation.truncate(instructions);
        self.globals.truncate(globals);
        self.global_kinds.truncate(globals);
        self.missing = 0;
    }

    /// Where the arrays of the program are and how much each can hold.
    #[cfg(test)]
    pub(crate) fn arenas(&self) -> [(usize, usize); 5] {
        use crate::machine::arena;
        [
            arena(&self.instructions),
            arena(&self.sources),
            arena(&self.globals),
            arena(&self.global_kinds),
            arena(&self.reaches_computation),
        ]
    }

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

    /// What a global is to the collector.
    pub(crate) fn global_kind(&self, global: GlobalId) -> GlobalKind {
        self.global_kinds[global.position()]
    }

    /// Whether running `code` can ever reach a shared computation. The
    /// collector uses this to skip code that cannot keep one alive.
    pub(crate) fn reaches_computation(&self, code: CodeId) -> bool {
        self.reaches_computation[code.position()]
    }

    /// Whether `needed` more instructions fit in a program of at most
    /// `limit`. Once something did not fit, nothing does: what is emitted
    /// may refer to anything emitted before it.
    fn has_room_for(&self, needed: u32, limit: u32) -> bool {
        self.missing == 0 && self.instructions.len() as u64 + u64::from(needed) <= u64::from(limit)
    }

    fn emit(&mut self, instruction: Instruction, source: TermId) -> CodeId {
        let reaches = |code: CodeId| self.reaches_computation[code.position()];
        let reaches_global = |global: GlobalId| match self.global_kind(global) {
            GlobalKind::PlainConstant => false,
            GlobalKind::ConstantReachingComputation | GlobalKind::SharedComputation => true,
        };
        let reaches_head = |head: Head| match head.kind() {
            HeadKind::Code(function) => reaches(function),
            HeadKind::Variable(_) => false,
        };
        let reaches_computation = match instruction {
            Instruction::Variable(_) => false,
            Instruction::Global(global) => reaches_global(global),
            Instruction::Abstraction { body } | Instruction::ClosedAbstraction { body } => {
                reaches(body)
            }
            Instruction::Apply { function, argument } => {
                reaches_head(function) || reaches(argument)
            }
            Instruction::ApplyVariable { function, .. } => reaches_head(function),
            Instruction::ApplyGlobal { function, argument } => {
                reaches_head(function) || reaches_global(argument)
            }
            Instruction::ApplyAbstraction { function, body } => {
                reaches_head(function) || reaches(body)
            }
        };
        let code = CodeId::new(self.instructions.len());
        self.instructions.push(instruction);
        self.sources.push(source);
        self.reaches_computation.push(reaches_computation);
        code
    }

    fn declare_global(&mut self, body: CodeId) -> GlobalId {
        let kind = match self.instruction(body) {
            Instruction::ClosedAbstraction { .. } if self.reaches_computation(body) => {
                GlobalKind::ConstantReachingComputation
            }
            Instruction::ClosedAbstraction { .. } => GlobalKind::PlainConstant,
            Instruction::Variable(_)
            | Instruction::Global(_)
            | Instruction::Abstraction { .. }
            | Instruction::Apply { .. }
            | Instruction::ApplyVariable { .. }
            | Instruction::ApplyGlobal { .. }
            | Instruction::ApplyAbstraction { .. } => GlobalKind::SharedComputation,
        };
        let global = GlobalId::new(self.globals.len());
        self.globals.push(body);
        self.global_kinds.push(kind);
        global
    }
}
