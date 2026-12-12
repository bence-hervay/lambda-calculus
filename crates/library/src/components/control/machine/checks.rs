//! What the components of the group are checked with.
//!
//! The counter machine is checked on registers that are a single unary
//! numeral, and the stack machine on a memory that is a single binary
//! numeral, each with accessors, statements and code whose results tell
//! them apart. The runs are checked with small programs that end on every
//! sample: a countdown, additions, a choice, and a loop with jumps.

use lambda_term::TermStore;

use super::counter::ListedProgram as CounterProgram;
use super::counter::listed as counter_listed;
use super::form::list_of;
use super::stack::listed::{
    Code, Constructor, ListedInstruction, ListedProgram, ListedValue, construct,
};
use crate::components::control::state::as_statement;
use crate::components::{BinaryArithmetic, BinaryNumerals, ComponentGroup};
use crate::encoding::Encoding;
use crate::library::{Library, LoadError};
use crate::number::Natural;
use crate::reference::Specified;
use crate::reference::native::{binary, unary};
use crate::typed::control::Statement;
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, Function, Function2, Typed, Unary};

/// The arguments a check supplies, one tuple for each application, or why
/// the library could not supply them.
type Supply<Arguments> = Result<Vec<Arguments>, LoadError>;

/// The term of `text`, which is closed and well-formed.
fn parse(text: &str, store: &mut TermStore) -> lambda_term::TermId {
    lambda_syntax::named::parse(text, store).expect("a term of the checks")
}

// ------------------------------------------------------------- counter

/// A getter of registers that are one unary numeral.
type UnaryGet = Specified<Function<Unary, Unary>>;

/// A setter of registers that are one unary numeral.
type UnarySet = Specified<Function2<Unary, Unary, Unary>>;

/// A statement on registers that are one unary numeral.
type UnaryStatement = Specified<Statement<Unary>>;

/// The register itself, and one more than it.
fn getters(store: &mut TermStore) -> [UnaryGet; 2] {
    [
        Specified::new(Typed::assume(parse("λs. s", store)), unary(|value: u64| value)),
        Specified::new(
            Typed::assume(parse("λs z t. t s", store)),
            unary(|value: u64| value.checked_add(1)),
        ),
    ]
}

/// The setter that replaces the register, and one that keeps it.
fn setters(store: &mut TermStore) -> [UnarySet; 2] {
    [
        Specified::new(Typed::assume(parse("λv s. v", store)), binary(|value: u64, _: u64| value)),
        Specified::new(Typed::assume(parse("λv s. s", store)), binary(|_: u64, kept: u64| kept)),
    ]
}

/// Doing nothing, adding one, and setting to zero.
fn unary_statements(store: &mut TermStore) -> [UnaryStatement; 3] {
    let changes: [Specified<Function<Unary, Unary>>; 3] = [
        Specified::new(Typed::assume(parse("λs. s", store)), unary(|value: u64| value)),
        Specified::new(
            Typed::assume(parse("λs z t. t s", store)),
            unary(|value: u64| value.checked_add(1)),
        ),
        Specified::new(Typed::assume(parse("λs z t. z", store)), unary(|_: u64| 0_u64)),
    ];
    changes.map(|change| as_statement(&change))
}

/// Every getter, setter and statement.
pub(super) fn increments(library: &mut Library) -> Supply<(UnaryGet, UnarySet, UnaryStatement)> {
    let store = library.store_mut();
    let (getters, setters, statements) = (getters(store), setters(store), unary_statements(store));
    let mut supply = Vec::new();
    for get in &getters {
        for set in &setters {
            for next in &statements {
                supply.push((get.clone(), set.clone(), next.clone()));
            }
        }
    }
    Ok(supply)
}

/// Every getter, setter and two statements.
pub(super) fn decrements(
    library: &mut Library,
) -> Supply<(UnaryGet, UnarySet, UnaryStatement, UnaryStatement)> {
    let statements = unary_statements(library.store_mut());
    Ok(increments(library)?
        .into_iter()
        .flat_map(|(get, set, next)| {
            statements
                .iter()
                .map(move |otherwise| (get.clone(), set.clone(), next.clone(), otherwise.clone()))
        })
        .collect())
}

/// Programs on one register with the addresses to start them at, past
/// the end included: a countdown; two increments; and a choice that adds
/// one to zero and takes one from anything else.
pub(super) fn counter_programs(
    library: &mut Library,
) -> Supply<(Specified<CounterProgram<Unary>>, Specified<Church>)> {
    use counter_listed::{decrement, halt, increment};
    let store = library.store_mut();
    let [get, _] = getters(store);
    let [set, _] = setters(store);
    let programs = [
        vec![decrement(&get, &set, 0, 1, store), halt(store)],
        vec![increment(&get, &set, 1, store), increment(&get, &set, 2, store), halt(store)],
        vec![decrement(&get, &set, 1, 2, store), halt(store), increment(&get, &set, 1, store)],
    ];
    let mut supply = Vec::new();
    for program in &programs {
        let program = list_of(program, store);
        for address in [0, 1, 2, 5] {
            supply.push((program.clone(), Specified::value(address, store)));
        }
    }
    Ok(supply)
}

// --------------------------------------------------------------- stack

/// Code of a machine over binary numerals whose memory is one numeral.
type BinaryCode = Specified<Code<Binary, Binary>>;

/// A function of one numeral.
type BinaryUnary = Specified<Function<Binary, Binary>>;

/// A function of two numerals.
type BinaryBinary = Specified<Function2<Binary, Binary, Binary>>;

/// A test of a numeral.
type BinaryTest = Specified<Function<Binary, Boolean>>;

/// Code that ends with the memory, with the top of the stack, and with the
/// value below the top less the top: it shows the memory, the top, and
/// the order of the two values at the top.
fn codes(library: &mut Library) -> Result<[BinaryCode; 3], LoadError> {
    let subtract = BinaryArithmetic::bind(library)?.subtract().term().term();
    let store = library.store_mut();
    let difference =
        parse("λsubtract stack memory. stack memory (λh t. t h (λg u. subtract g h))", store);
    let difference = store.app(difference, subtract);
    Ok([
        Specified::new(
            Typed::assume(parse("λstack memory. memory", store)),
            binary(|_: Vec<Natural>, memory: Natural| memory),
        ),
        Specified::new(
            Typed::assume(parse("λstack memory. stack memory (λh t. h)", store)),
            binary(|stack: Vec<Natural>, memory: Natural| stack.first().cloned().unwrap_or(memory)),
        ),
        Specified::new(
            Typed::assume(difference),
            binary(|stack: Vec<Natural>, memory: Natural| match stack.as_slice() {
                [] => memory,
                [top] => top.clone(),
                [top, below, ..] => below.saturating_subtract(top),
            }),
        ),
    ])
}

/// The successor, doubling and halving.
fn numeral_functions(library: &Library) -> Result<[BinaryUnary; 3], LoadError> {
    let numerals = BinaryNumerals::bind(library)?;
    Ok([numerals.successor(), numerals.double(), numerals.halve()])
}

/// Subtraction, which shows the order of its arguments, and addition.
fn numeral_operations(library: &Library) -> Result<[BinaryBinary; 2], LoadError> {
    Ok([BinaryArithmetic::bind(library)?.subtract(), BinaryNumerals::bind(library)?.add()])
}

/// Two numbers with every code.
pub(super) fn values_and_followings(
    library: &mut Library,
) -> Supply<(Specified<Binary>, BinaryCode)> {
    let codes = codes(library)?;
    let store = library.store_mut();
    let values = [0_u64, 6].map(|value| Specified::value(Natural::from(value), store));
    Ok(values
        .iter()
        .flat_map(|value| codes.iter().map(move |code| (value.clone(), code.clone())))
        .collect())
}

/// Every function of one numeral, as a getter or an operation, with every
/// code.
pub(super) fn unary_and_followings(library: &mut Library) -> Supply<(BinaryUnary, BinaryCode)> {
    let codes = codes(library)?;
    let functions = numeral_functions(library)?;
    Ok(functions
        .iter()
        .flat_map(|function| codes.iter().map(move |code| (function.clone(), code.clone())))
        .collect())
}

/// Every function of two numerals, as a setter or an operation, with
/// every code.
pub(super) fn binary_and_followings(library: &mut Library) -> Supply<(BinaryBinary, BinaryCode)> {
    let codes = codes(library)?;
    let operations = numeral_operations(library)?;
    Ok(operations
        .iter()
        .flat_map(|operation| codes.iter().map(move |code| (operation.clone(), code.clone())))
        .collect())
}

/// Both tests of a numeral with every two different codes.
pub(super) fn tests_and_codes(
    library: &mut Library,
) -> Supply<(BinaryTest, BinaryCode, BinaryCode)> {
    let codes = codes(library)?;
    let numerals = BinaryNumerals::bind(library)?;
    let mut supply = Vec::new();
    for test in [numerals.is_zero(), numerals.is_odd()] {
        for (position, target) in codes.iter().enumerate() {
            for following in codes.iter().skip(position + 1) {
                supply.push((test.clone(), target.clone(), following.clone()));
                supply.push((test.clone(), following.clone(), target.clone()));
            }
        }
    }
    Ok(supply)
}

/// A program of the checks over binary numerals.
type StackProgram = ListedProgram<Binary, Binary>;

/// An instruction of the checks' programs.
type BinaryInstruction = Specified<ListedInstruction<Binary, Binary>>;

/// Programs over a memory of one numeral, each with the code to run from:
/// all of it, all but its first instruction, and nothing.
///
/// * `3 − m` into the memory, by push, load, operate and store;
/// * twice the memory, by apply;
/// * a countdown to zero, with both jumps.
pub(super) fn stack_programs(
    library: &mut Library,
) -> Supply<(Specified<StackProgram>, Specified<StackProgram>)> {
    let numerals = BinaryNumerals::bind(library)?;
    let subtract = BinaryArithmetic::bind(library)?.subtract();
    let (double, is_zero) = (numerals.double(), numerals.is_zero());
    let store = library.store_mut();
    let get: BinaryUnary =
        Specified::new(Typed::assume(parse("λm. m", store)), unary(|memory: Natural| memory));
    let set: BinaryBinary = Specified::new(
        Typed::assume(parse("λv m. v", store)),
        binary(|value: Natural, _: Natural| value),
    );
    let push = |value: u64, store: &mut TermStore| -> BinaryInstruction {
        let value = Natural::from(value);
        let number = Binary::encode(&value, store).term();
        construct(Constructor::Push, &[number], Ok(ListedValue::Push(value)), store)
    };
    let held = |constructor, function: lambda_term::TermId, meaning, store: &mut TermStore| {
        construct(constructor, &[function], meaning, store)
    };
    let load = held(
        Constructor::Load,
        get.term().term(),
        get.reference().cloned().map(ListedValue::Load),
        store,
    );
    let save = held(
        Constructor::Store,
        set.term().term(),
        set.reference().cloned().map(ListedValue::Store),
        store,
    );
    let minus = held(
        Constructor::Operate,
        subtract.term().term(),
        subtract.reference().cloned().map(ListedValue::Operate),
        store,
    );
    let twice = held(
        Constructor::Apply,
        double.term().term(),
        double.reference().cloned().map(ListedValue::Apply),
        store,
    );
    let address = |target: u64, store: &mut TermStore| Church::encode(&target, store).term();
    let target = address(7, store);
    let exit = construct(
        Constructor::JumpIf,
        &[is_zero.term().term(), target],
        is_zero.reference().cloned().map(|test| ListedValue::JumpIf { test, target: 7 }),
        store,
    );
    let start = address(0, store);
    let again = construct(Constructor::Jump, &[start], Ok(ListedValue::Jump(0)), store);
    let halt = construct(Constructor::Halt, &[], Ok(ListedValue::Halt), store);
    let three = push(3, store);
    let one = push(1, store);
    let programs = [
        vec![three, load.clone(), minus.clone(), save.clone(), halt.clone()],
        vec![load.clone(), twice, save.clone(), halt.clone()],
        vec![load.clone(), exit, load, one, minus, save, again, halt],
    ];
    let mut supply = Vec::new();
    for program in &programs {
        let listed = list_of(program, store);
        for skipped in [0, 1, program.len()] {
            supply.push((listed.clone(), list_of(&program[skipped..], store)));
        }
    }
    Ok(supply)
}
