//! The listed form: a counter program as a list of instructions, and what
//! such a list means natively.

use std::marker::PhantomData;

use lambda_term::TermStore;

use crate::encoding::Encoding;
use crate::encoding::scott::Constructors;
use crate::reference::{ReferenceOverflow, Specified};
use crate::typed::{
    Church, Function, Function2, List, NativeFunction, Signature, TermType, Typed, Unary,
};

/// An instruction of a counter machine in the listed form, over registers
/// that are a state of type `S`: one of three constructors, `λi d h. i get
/// set next` for an increment, `λi d h. d get set next otherwise` for a
/// decrement and `λi d h. h` for a halt, with the getter and the setter of
/// the register and the addresses as Church numerals.
///
/// Its native meaning is a [`ListedValue`]. The instructions of a program
/// are made by [`list`](super::list), which knows the meaning of each.
pub struct ListedInstruction<S>(PhantomData<fn(S) -> S>);

impl<S: TermType> TermType for ListedInstruction<S> {
    type Value = ListedValue<S>;

    fn signature() -> Signature {
        Signature::data("CounterInstruction", [S::signature().into()])
    }
}

/// A counter program in the listed form: the list of its instructions.
pub type ListedProgram<S> = List<ListedInstruction<S>>;

/// The getter of a register of the registers `S`.
pub type Get<S> = Function<S, Unary>;

/// The setter of a register of the registers `S`.
pub type Set<S> = Function2<Unary, S, S>;

/// What an instruction of the listed form means: the instruction, with the
/// native meaning of the getter and the setter of its register.
pub enum ListedValue<S: TermType> {
    /// `register := register + 1`, then `next`.
    Increment {
        /// Reads the register.
        get: NativeFunction<S, Unary>,
        /// Replaces the register.
        set: NativeFunction<Unary, Function<S, S>>,
        /// Where the run goes on.
        next: u64,
    },
    /// If the register is zero, `otherwise`; else `register := register −
    /// 1`, then `next`.
    Decrement {
        /// Reads the register.
        get: NativeFunction<S, Unary>,
        /// Replaces the register.
        set: NativeFunction<Unary, Function<S, S>>,
        /// Where the run goes on after taking one away.
        next: u64,
        /// Where the run goes on if the register is zero.
        otherwise: u64,
    },
    /// The end of the run.
    Halt,
}

impl<S: TermType> Clone for ListedValue<S> {
    fn clone(&self) -> Self {
        match self {
            Self::Increment { get, set, next } => {
                Self::Increment { get: get.clone(), set: set.clone(), next: *next }
            }
            Self::Decrement { get, set, next, otherwise } => Self::Decrement {
                get: get.clone(),
                set: set.clone(),
                next: *next,
                otherwise: *otherwise,
            },
            Self::Halt => Self::Halt,
        }
    }
}

/// The constructors of an instruction: increment, decrement and halt.
const CONSTRUCTORS: Constructors<'static> = Constructors::new(&[3, 4, 0]);

/// The increment of the register with these accessors, going on at `next`.
pub(in super::super) fn increment<S: TermType>(
    get: &Specified<Get<S>>,
    set: &Specified<Set<S>>,
    next: u64,
    store: &mut TermStore,
) -> Specified<ListedInstruction<S>> {
    let address = Church::encode(&next, store).term();
    let term = CONSTRUCTORS.construct(0, &[get.term().term(), set.term().term(), address], store);
    let meaning = get.reference().and_then(|get| {
        let set = set.reference()?;
        Ok(ListedValue::Increment { get: get.clone(), set: set.clone(), next })
    });
    Specified::from_parts(Typed::assume(term), meaning)
}

/// The decrement of the register with these accessors.
pub(in super::super) fn decrement<S: TermType>(
    get: &Specified<Get<S>>,
    set: &Specified<Set<S>>,
    next: u64,
    otherwise: u64,
    store: &mut TermStore,
) -> Specified<ListedInstruction<S>> {
    let next_address = Church::encode(&next, store).term();
    let otherwise_address = Church::encode(&otherwise, store).term();
    let fields = [get.term().term(), set.term().term(), next_address, otherwise_address];
    let term = CONSTRUCTORS.construct(1, &fields, store);
    let meaning = get.reference().and_then(|get| {
        let set = set.reference()?;
        Ok(ListedValue::Decrement { get: get.clone(), set: set.clone(), next, otherwise })
    });
    Specified::from_parts(Typed::assume(term), meaning)
}

/// The halt.
pub(in super::super) fn halt<S: TermType>(
    store: &mut TermStore,
) -> Specified<ListedInstruction<S>> {
    let term = CONSTRUCTORS.construct(2, &[], store);
    Specified::new(Typed::assume(term), ListedValue::Halt)
}

/// What `counter_run program address registers` is: the run from the
/// instruction at `address` to a halt, or to an address past the end. Like
/// the term, it runs for ever if the program does.
pub(crate) fn run_listed<S: TermType>(
    program: &[ListedValue<S>],
    address: u64,
    registers: S::Value,
) -> Result<S::Value, ReferenceOverflow> {
    let mut address = address;
    let mut registers = registers;
    loop {
        let instruction = usize::try_from(address).ok().and_then(|address| program.get(address));
        match instruction {
            None | Some(ListedValue::Halt) => return Ok(registers),
            Some(ListedValue::Increment { get, set, next }) => {
                registers = increment_natively::<S>(get, set, registers)?;
                address = *next;
            }
            Some(ListedValue::Decrement { get, set, next, otherwise }) => {
                match decrement_natively::<S>(get, set, registers.clone())? {
                    Some(decremented) => {
                        registers = decremented;
                        address = *next;
                    }
                    None => address = *otherwise,
                }
            }
        }
    }
}

/// The registers with one more in the register of `get` and `set`.
pub(crate) fn increment_natively<S: TermType>(
    get: &NativeFunction<S, Unary>,
    set: &NativeFunction<Unary, Function<S, S>>,
    registers: S::Value,
) -> Result<S::Value, ReferenceOverflow> {
    let value = get(registers.clone())?;
    let value = value.checked_add(1).ok_or(ReferenceOverflow { native_type: "u64" })?;
    set(value)?(registers)
}

/// The registers with one less in the register of `get` and `set`, or
/// `None` if it is zero.
pub(crate) fn decrement_natively<S: TermType>(
    get: &NativeFunction<S, Unary>,
    set: &NativeFunction<Unary, Function<S, S>>,
    registers: S::Value,
) -> Result<Option<S::Value>, ReferenceOverflow> {
    match get(registers.clone())? {
        0 => Ok(None),
        value => Ok(Some(set(value - 1)?(registers)?)),
    }
}
