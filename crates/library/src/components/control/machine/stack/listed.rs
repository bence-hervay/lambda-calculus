//! The listed form: a stack program as a list of instructions, and what
//! such a list and the instructions of the threaded form mean natively.

use std::marker::PhantomData;

use lambda_term::{TermId, TermStore};

use crate::encoding::scott::Constructors;
use crate::reference::{ReferenceOverflow, Specified};
use crate::typed::{
    Boolean, Function, Function2, List, NativeFunction, Signature, TermType, Typed,
};

/// Code of a stack machine over numbers `N` and a memory `S`: a function
/// of the stack and the memory that is the memory at the end of the run.
pub type Code<N, S> = Function2<List<N>, S, S>;

/// A stack program in the listed form: the list of its instructions.
pub type ListedProgram<N, S> = List<ListedInstruction<N, S>>;

/// An instruction of a stack machine in the listed form, over numbers of
/// type `N` and a memory of type `S`: one of eight constructors, `push
/// value`, `load get`, `store set`, `operate operation`, `apply
/// operation`, `jump_if test target`, `jump target` and `halt`, in this
/// order, with the targets as Church numerals.
///
/// Its native meaning is a [`ListedValue`]. The instructions of a program
/// are made by [`list`](super::list), which knows the meaning of each.
pub struct ListedInstruction<N, S>(PhantomData<fn(N, S) -> S>);

impl<N: TermType, S: TermType> TermType for ListedInstruction<N, S> {
    type Value = ListedValue<N, S>;

    fn signature() -> Signature {
        Signature::data("StackInstruction", [N::signature().into(), S::signature().into()])
    }
}

/// What an instruction of the listed form means: the instruction, with the
/// native meaning of the terms it holds.
pub enum ListedValue<N: TermType, S: TermType> {
    /// Pushes the number.
    Push(N::Value),
    /// Pushes what the getter reads from the memory.
    Load(NativeFunction<S, N>),
    /// Pops a value into the memory with the setter.
    Store(NativeFunction<N, Function<S, S>>),
    /// Pops `b` and then `a`, and pushes `operation a b`.
    Operate(NativeFunction<N, Function<N, N>>),
    /// Pops `a`, and pushes `operation a`.
    Apply(NativeFunction<N, N>),
    /// Pops a value, and goes on at the target if the test holds of it.
    JumpIf {
        /// The test.
        test: NativeFunction<N, Boolean>,
        /// The target, counted from the start of the program.
        target: u64,
    },
    /// Goes on at the target.
    Jump(u64),
    /// The end of the run.
    Halt,
}

impl<N: TermType, S: TermType> Clone for ListedValue<N, S> {
    fn clone(&self) -> Self {
        match self {
            Self::Push(value) => Self::Push(value.clone()),
            Self::Load(get) => Self::Load(get.clone()),
            Self::Store(set) => Self::Store(set.clone()),
            Self::Operate(operation) => Self::Operate(operation.clone()),
            Self::Apply(operation) => Self::Apply(operation.clone()),
            Self::JumpIf { test, target } => Self::JumpIf { test: test.clone(), target: *target },
            Self::Jump(target) => Self::Jump(*target),
            Self::Halt => Self::Halt,
        }
    }
}

/// The constructors of an instruction, in the order of [`ListedValue`].
const CONSTRUCTORS: Constructors<'static> = Constructors::new(&[1, 1, 1, 1, 1, 2, 1, 0]);

/// Which constructor builds an instruction.
#[derive(Clone, Copy)]
pub(in super::super) enum Constructor {
    Push,
    Load,
    Store,
    Operate,
    Apply,
    JumpIf,
    Jump,
    Halt,
}

/// The instruction of `constructor` with `fields`, meaning `meaning`.
pub(in super::super) fn construct<N: TermType, S: TermType>(
    constructor: Constructor,
    fields: &[TermId],
    meaning: Result<ListedValue<N, S>, ReferenceOverflow>,
    store: &mut TermStore,
) -> Specified<ListedInstruction<N, S>> {
    let term = CONSTRUCTORS.construct(constructor as u32, fields, store);
    Specified::from_parts(Typed::assume(term), meaning)
}

/// What `stack_run program code stack memory` is: the instructions of
/// `code` run in turn, a jump going on with `program` from its target,
/// until a halt, an instruction that finds too few values on the stack, or
/// the end of the list. Like the term, it runs for ever if the program
/// does. The stack has its top first, as a list does.
pub(crate) fn run_listed<N: TermType, S: TermType>(
    program: &[ListedValue<N, S>],
    code: &[ListedValue<N, S>],
    stack: Vec<N::Value>,
    memory: S::Value,
) -> Result<S::Value, ReferenceOverflow> {
    // The stack with its top last, where a vector pushes and pops.
    let mut stack: Vec<N::Value> = stack.into_iter().rev().collect();
    let mut memory = memory;
    let mut code = code;
    let from = |target: u64| -> &[ListedValue<N, S>] {
        usize::try_from(target).ok().and_then(|target| program.get(target..)).unwrap_or(&[])
    };
    while let Some((instruction, following)) = code.split_first() {
        code = following;
        match instruction {
            ListedValue::Push(value) => stack.push(value.clone()),
            ListedValue::Load(get) => stack.push(get(memory.clone())?),
            ListedValue::Store(set) => {
                let Some(value) = stack.pop() else { break };
                memory = set(value)?(memory)?;
            }
            ListedValue::Operate(operation) => {
                if stack.len() < 2 {
                    break;
                }
                let right = stack.pop().expect("two values");
                let left = stack.pop().expect("two values");
                stack.push(operation(left)?(right)?);
            }
            ListedValue::Apply(operation) => {
                let Some(value) = stack.pop() else { break };
                stack.push(operation(value)?);
            }
            ListedValue::JumpIf { test, target } => {
                let Some(value) = stack.pop() else { break };
                if test(value)? {
                    code = from(*target);
                }
            }
            ListedValue::Jump(target) => code = from(*target),
            ListedValue::Halt => break,
        }
    }
    Ok(memory)
}

/// The stack after pushing `value` onto it, as a list: the value first.
pub(crate) fn pushed<V>(value: V, stack: Vec<V>) -> Vec<V> {
    std::iter::once(value).chain(stack).collect()
}
