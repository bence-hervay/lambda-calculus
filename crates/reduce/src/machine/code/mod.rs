//! Programs: terms translated into the machine's instructions.

mod compile;
mod free_variables;
mod instruction;

use lambda_term::TermId;

pub(crate) use self::compile::compile;
pub(crate) use self::free_variables::FreeVariables;
pub(crate) use self::instruction::{CodeId, GlobalId, Head, HeadKind, Instruction};

/// What a global is to the collector, which decides how it is kept alive.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GlobalKind {
    /// A closed abstraction whose code reaches no shared computation. Its
    /// thunk holds on to nothing, so it is kept for as long as the machine
    /// runs, and no code is followed to find out whether it is mentioned.
    PlainConstant,
    /// A closed abstraction whose code can reach a shared computation. It
    /// is kept while code that can still run mentions it, and its own code
    /// is then followed in turn.
    ConstantReachingComputation,
    /// A closed application: a computation that runs at most once. It is
    /// kept while code that can still run mentions it.
    SharedComputation,
}

/// What the collector needs to know of an instruction: what running it
/// can reach.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Reach {
    /// The bindings of its environment it can look up.
    pub(crate) free_variables: FreeVariables,
    /// Whether it can ever reach a shared computation: a global that is not
    /// simply a closed abstraction.
    pub(crate) computation: bool,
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
    /// For each instruction, what running it can reach. One table rather
    /// than one for each fact, because the machine reads the others while
    /// it runs and runs measurably slower when this struct grows.
    reach: Vec<Reach>,
    /// The number of instructions the term needs beyond those the program
    /// had room for. A program that is missing any is never run.
    missing: u64,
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

    /// What a global is to the collector.
    pub(crate) fn global_kind(&self, global: GlobalId) -> GlobalKind {
        self.global_kinds[global.position()]
    }

    /// What every instruction can reach, by position.
    pub(crate) fn reach(&self) -> &[Reach] {
        &self.reach
    }

    /// Whether running `code` can ever reach a shared computation. The
    /// collector uses this to skip code that cannot keep one alive.
    pub(crate) fn reaches_computation(&self, code: CodeId) -> bool {
        self.reach[code.position()].computation
    }

    /// Whether `needed` more instructions fit in a program of at most
    /// `limit`. Once something did not fit, nothing does: what is emitted
    /// may refer to anything emitted before it.
    fn has_room_for(&self, needed: u32, limit: u32) -> bool {
        self.missing == 0 && self.instructions.len() as u64 + u64::from(needed) <= u64::from(limit)
    }

    fn emit(&mut self, instruction: Instruction, source: TermId) -> CodeId {
        let reaches = |code: CodeId| self.reach[code.position()].computation;
        let reaches_global = |global: GlobalId| match self.global_kind(global) {
            GlobalKind::PlainConstant => false,
            GlobalKind::ConstantReachingComputation | GlobalKind::SharedComputation => true,
        };
        let reaches_head = |head: Head| match head.kind() {
            HeadKind::Code(function) => reaches(function),
            HeadKind::Variable(_) => false,
        };
        let computation = match instruction {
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
        let free_variables = self.free_variables_of(instruction);
        let code = CodeId::new(self.instructions.len());
        self.instructions.push(instruction);
        self.sources.push(source);
        self.reach.push(Reach { free_variables, computation });
        code
    }

    /// The free variables of an instruction about to be emitted, from those
    /// of the code it refers to.
    fn free_variables_of(&self, instruction: Instruction) -> FreeVariables {
        let of = |code: CodeId| self.reach[code.position()].free_variables;
        let of_head = |head: Head| match head.kind() {
            HeadKind::Code(function) => of(function),
            HeadKind::Variable(index) => FreeVariables::variable(index),
        };
        match instruction {
            Instruction::Variable(index) => FreeVariables::variable(index),
            Instruction::Global(_) | Instruction::ClosedAbstraction { .. } => FreeVariables::NONE,
            Instruction::Abstraction { body } => of(body).under_binder(),
            Instruction::Apply { function, argument } => of_head(function).union(of(argument)),
            Instruction::ApplyVariable { function, argument } => {
                of_head(function).union(FreeVariables::variable(argument))
            }
            Instruction::ApplyGlobal { function, .. } => of_head(function),
            Instruction::ApplyAbstraction { function, body } => {
                of_head(function).union(of(body).under_binder())
            }
        }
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
