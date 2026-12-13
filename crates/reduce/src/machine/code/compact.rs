//! Keeping only the part of a program that can still run.

use lambda_term::TermId;

use super::{Code, CodeId, GlobalId, GlobalKind, Head, HeadKind, Instruction};

/// The instructions and globals of a program that something still running
/// can reach, found by marking from what holds code.
///
/// A live instruction has live children and live globals, so the program of
/// the live ones alone is complete. Two more things are kept beside what
/// is reached, so that the compiler's table rebuilt from the program gives
/// what compiling the same subterm again would: a closed abstraction keeps
/// its global, and a shared computation keeps the instruction that
/// evaluates it through its global.
pub(crate) struct Liveness {
    instructions: Vec<bool>,
    globals: Vec<bool>,
    /// The global of each closed abstraction, by its instruction.
    constant_of: Vec<Option<GlobalId>>,
    /// Instructions marked whose children are still to be marked.
    pending: Vec<CodeId>,
}

impl Liveness {
    /// Nothing marked yet in `program`.
    pub(crate) fn new(program: &Code) -> Self {
        let mut constant_of = vec![None; program.len()];
        for (position, (&body, &kind)) in
            program.globals.iter().zip(&program.global_kinds).enumerate()
        {
            match kind {
                GlobalKind::PlainConstant | GlobalKind::ConstantReachingComputation => {
                    constant_of[body.position()] = Some(GlobalId::new(position));
                }
                GlobalKind::SharedComputation => {}
            }
        }
        Self {
            instructions: vec![false; program.len()],
            globals: vec![false; program.global_count()],
            constant_of,
            pending: Vec::new(),
        }
    }

    /// Marks `code` live, and everything it can run; each global newly
    /// marked is pushed onto `found`.
    pub(crate) fn code(&mut self, program: &Code, code: CodeId, found: &mut Vec<GlobalId>) {
        self.instruction(code);
        self.run(program, found);
    }

    /// Marks `global` live, and everything its code can run; each global
    /// newly marked, `global` among them, is pushed onto `found`.
    pub(crate) fn global(&mut self, program: &Code, global: GlobalId, found: &mut Vec<GlobalId>) {
        self.mark_global(program, global, found);
        self.run(program, found);
    }

    /// Whether `global` is marked.
    pub(crate) fn has_global(&self, global: GlobalId) -> bool {
        self.globals[global.position()]
    }

    fn instruction(&mut self, code: CodeId) {
        if !std::mem::replace(&mut self.instructions[code.position()], true) {
            self.pending.push(code);
        }
    }

    fn head(&mut self, head: Head) {
        match head.kind() {
            HeadKind::Code(code) => self.instruction(code),
            HeadKind::Variable(_) => {}
        }
    }

    fn mark_global(&mut self, program: &Code, global: GlobalId, found: &mut Vec<GlobalId>) {
        if std::mem::replace(&mut self.globals[global.position()], true) {
            return;
        }
        found.push(global);
        let body = program.global_body(global);
        self.instruction(body);
        match program.global_kind(global) {
            GlobalKind::PlainConstant | GlobalKind::ConstantReachingComputation => {}
            GlobalKind::SharedComputation => {
                // The compiler emits the instruction that evaluates a shared
                // computation through its global right after its body.
                let through = CodeId::new(body.position() + 1);
                debug_assert_eq!(program.instruction(through), Instruction::Global(global));
                self.instruction(through);
            }
        }
    }

    fn run(&mut self, program: &Code, found: &mut Vec<GlobalId>) {
        while let Some(code) = self.pending.pop() {
            match program.instruction(code) {
                Instruction::Variable(_) => {}
                Instruction::Global(global) => self.mark_global(program, global, found),
                Instruction::Abstraction { body } => self.instruction(body),
                Instruction::ClosedAbstraction { body } => {
                    self.instruction(body);
                    if let Some(global) = self.constant_of[code.position()] {
                        self.mark_global(program, global, found);
                    }
                }
                Instruction::Apply { function, argument } => {
                    self.head(function);
                    self.instruction(argument);
                }
                Instruction::ApplyVariable { function, .. } => self.head(function),
                Instruction::ApplyGlobal { function, argument } => {
                    self.head(function);
                    self.mark_global(program, argument, found);
                }
                Instruction::ApplyAbstraction { function, body } => {
                    self.head(function);
                    self.instruction(body);
                }
            }
        }
    }
}

/// Where the live instructions and globals of a program went when it was
/// compacted.
pub(crate) struct Renumbering {
    /// The new position of each instruction, or [`Self::GONE`].
    instructions: Vec<u32>,
    /// The new position of each global, or [`Self::GONE`].
    globals: Vec<u32>,
}

impl Renumbering {
    const GONE: u32 = u32::MAX;

    /// Where `code`, which must be live, went.
    pub(crate) fn code(&self, code: CodeId) -> CodeId {
        let position = self.instructions[code.position()];
        assert_ne!(position, Self::GONE, "live code refers only to live code");
        CodeId::from_raw(position)
    }

    /// Where `code` went, if it was live.
    pub(crate) fn kept_code(&self, code: CodeId) -> Option<CodeId> {
        let position = self.instructions[code.position()];
        (position != Self::GONE).then(|| CodeId::from_raw(position))
    }

    /// Where `global` went, if it was live.
    pub(crate) fn global(&self, global: GlobalId) -> Option<GlobalId> {
        let position = self.globals[global.position()];
        (position != Self::GONE).then(|| GlobalId::new(position as usize))
    }
}

impl Code {
    /// The program of the instructions and globals that `live` marks, in
    /// the order they had, with `source` giving the subterm of each
    /// instruction in the store the program moves to, and where each went.
    ///
    /// Costs a pass over this program and one over the program kept.
    pub(crate) fn compacted(
        &self,
        live: &Liveness,
        mut source: impl FnMut(TermId) -> TermId,
    ) -> (Code, Renumbering) {
        let number = |marks: &[bool]| -> Vec<u32> {
            let mut next = 0;
            marks
                .iter()
                .map(|&marked| {
                    if marked {
                        next += 1;
                        next - 1
                    } else {
                        Renumbering::GONE
                    }
                })
                .collect()
        };
        let renumbering = Renumbering {
            instructions: number(&live.instructions),
            globals: number(&live.globals),
        };
        let global = |global: GlobalId| {
            renumbering.global(global).expect("live code refers only to live globals")
        };
        let head = |head: Head| match head.kind() {
            HeadKind::Code(code) => Head::code(renumbering.code(code)),
            HeadKind::Variable(_) => head,
        };
        let mut compacted = Code::default();
        for (position, _) in live.instructions.iter().enumerate().filter(|&(_, &marked)| marked) {
            let instruction = match self.instructions[position] {
                Instruction::Variable(index) => Instruction::Variable(index),
                Instruction::Global(old) => Instruction::Global(global(old)),
                Instruction::Abstraction { body } => {
                    Instruction::Abstraction { body: renumbering.code(body) }
                }
                Instruction::ClosedAbstraction { body } => {
                    Instruction::ClosedAbstraction { body: renumbering.code(body) }
                }
                Instruction::Apply { function, argument } => Instruction::Apply {
                    function: head(function),
                    argument: renumbering.code(argument),
                },
                Instruction::ApplyVariable { function, argument } => {
                    Instruction::ApplyVariable { function: head(function), argument }
                }
                Instruction::ApplyGlobal { function, argument } => Instruction::ApplyGlobal {
                    function: head(function),
                    argument: global(argument),
                },
                Instruction::ApplyAbstraction { function, body } => Instruction::ApplyAbstraction {
                    function: head(function),
                    body: renumbering.code(body),
                },
            };
            compacted.instructions.push(instruction);
            compacted.sources.push(source(self.sources[position]));
            compacted.reaches_computation.push(self.reaches_computation[position]);
        }
        for (position, _) in live.globals.iter().enumerate().filter(|&(_, &marked)| marked) {
            compacted.globals.push(renumbering.code(self.globals[position]));
            compacted.global_kinds.push(self.global_kinds[position]);
        }
        (compacted, renumbering)
    }
}
