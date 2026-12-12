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

/// What an application applies, in one word: the code of its function or,
/// when the function is a variable, the variable's index.
///
/// A variable is what most applications apply (`f x`, `k false`), and
/// evaluating it is one look-up. An application that names its variable
/// does that look-up itself, instead of dispatching to the variable's own
/// instruction to do it: the machine passes through the same states and
/// counts the same instructions, with one dispatch fewer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Head(u32);

/// A [`Head`] taken apart.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum HeadKind {
    /// Evaluate this code.
    Code(CodeId),
    /// Evaluate the variable with this index.
    Variable(Index),
}

impl Head {
    /// Marks a variable. Code positions are below 2^29 and indices below
    /// 2^31, so the top bit is free in both.
    const VARIABLE: u32 = 1 << 31;

    pub(crate) const fn code(code: CodeId) -> Self {
        Self(code.to_raw())
    }

    pub(crate) const fn variable(index: Index) -> Self {
        Self(index.get() | Self::VARIABLE)
    }

    #[inline]
    pub(crate) const fn kind(self) -> HeadKind {
        if self.0 & Self::VARIABLE == 0 {
            HeadKind::Code(CodeId::from_raw(self.0))
        } else {
            HeadKind::Variable(Index::new(self.0 & !Self::VARIABLE))
        }
    }
}

/// One instruction: how to evaluate one node of the term.
///
/// There is one instruction per shape of node, plus variants that record
/// what the compiler already knows: an application says what kind of argument
/// it has, so the machine need not suspend a computation when the argument is
/// already available, and whether its function is a variable (its
/// [`Head`]); an abstraction says whether it is closed, so the machine need
/// not keep an environment alive that the body cannot use.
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
    Apply { function: Head, argument: CodeId },
    /// Apply to a variable: pass on what the variable is bound to.
    ApplyVariable { function: Head, argument: Index },
    /// Apply to a closed subterm: pass on the program-wide thunk.
    ApplyGlobal { function: Head, argument: GlobalId },
    /// Apply to an abstraction with free variables, which is a value already.
    ApplyAbstraction { function: Head, body: CodeId },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_head_is_a_code_position_or_an_index_and_never_both() {
        for position in [0, 1, CodeId::LIMIT - 1] {
            let code = CodeId::from_raw(position);
            assert_eq!(Head::code(code).kind(), HeadKind::Code(code));
        }
        for index in [Index::ZERO, Index::new(1), Index::MAX] {
            assert_eq!(Head::variable(index).kind(), HeadKind::Variable(index));
        }
    }

    #[test]
    fn an_instruction_is_twelve_bytes() {
        assert_eq!(size_of::<Instruction>(), 12);
    }
}
