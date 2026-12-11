//! The machine's instruction set.

use lambda_term::Index;

/// Position of an instruction in a program.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct CodeId(u32);

impl CodeId {
    /// Instruction positions share a word with a tag on the heap.
    pub(crate) const LIMIT: u32 = 1 << (32 - crate::machine::heap::TAG_BITS);

    pub(crate) fn new(position: usize) -> Self {
        let raw = u32::try_from(position).ok().filter(|&raw| raw < Self::LIMIT);
        Self(raw.expect("program exceeds 2^29 instructions"))
    }

    pub(crate) const fn position(self) -> usize {
        self.0 as usize
    }

    pub(crate) const fn to_raw(self) -> u32 {
        self.0
    }

    pub(crate) const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }
}

/// Identifies a closed subterm that exists once for the whole program: all of
/// its occurrences refer to the same thunk.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct GlobalId(u32);

impl GlobalId {
    pub(crate) fn new(position: usize) -> Self {
        Self(u32::try_from(position).expect("program exceeds 2^32 shared subterms"))
    }

    pub(crate) const fn position(self) -> usize {
        self.0 as usize
    }
}

/// One instruction: how to evaluate one node of the term.
///
/// There is one instruction per shape of node, plus variants that record
/// what the compiler already knows: an application says what kind of argument
/// it has, so the machine need not suspend a computation when the argument is
/// already available, and an abstraction says whether it is closed, so the
/// machine need not keep an environment alive that the body cannot use.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Instruction {
    /// Evaluate a variable: look it up in the environment.
    Variable(Index),
    /// Evaluate a closed application that the whole program shares.
    Global(GlobalId),
    /// An abstraction with free variables: take an argument from the stack,
    /// or become a closure over the current environment.
    Abstraction { body: CodeId },
    /// An abstraction without free variables: as above, but the current
    /// environment is dropped, because the body cannot refer to it.
    ClosedAbstraction { body: CodeId },
    /// Apply to an argument that must be suspended.
    Apply { function: CodeId, argument: CodeId },
    /// Apply to a variable: pass on what the variable is bound to.
    ApplyVariable { function: CodeId, argument: Index },
    /// Apply to a closed subterm: pass on the program-wide thunk.
    ApplyGlobal { function: CodeId, argument: GlobalId },
    /// Apply to an abstraction with free variables, which is a value already.
    ApplyAbstraction { function: CodeId, body: CodeId },
}
