//! How the cost of a program grows with the steps it takes.
//!
//! The laws in beta-steps run programs whose expressions cost a fixed
//! number of beta-steps, or a few on average, so that the slope of a law is
//! what interpreting a step costs: the store has four variables, laid out
//! as one tuple. The laws of memory are stated as the
//! [family's](super::super::memory) are: `64k` rounds, on a machine that
//! collects at every chance.
//!
//! The laws of arrays write an element and read it back at an index of `k`
//! bits, all ones, whose successor carries through every bit, in an array
//! of no elements; and run the sieve of Eratosthenes, whose array grows
//! with its bound.

use lambda_reduce::MachineOptions;
use lambda_term::TermId;

use super::Imperatives;
use super::compile::{Assignment, CompileOptions, compile_with};
use super::execute::applied_with;
use super::programs;
use super::syntax::{BlockIndex, Command, Expression, Program, Test};
use super::value::{ArrayValue, SlotValue};
use crate::components::control::memory::{COLLECTING, ROUNDS_PER_SIZE};
use crate::components::control::state::store::{StoreLayout, StoreValue, TupleTree, Variable};
use crate::cost::law::{Growth, Input, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::typed::number::Binary;

/// A pattern whose bits do not matter: only the size does.
const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// The number `value`.
fn number(value: u64) -> Expression<Binary> {
    Expression::natural(Natural::from(value))
}

/// The value of the variable at `position`.
fn read(position: usize) -> Expression<Binary> {
    Expression::read(Variable::new(position))
}

/// `variable := expression`, for the variable at `position`.
fn assign(position: usize, expression: Expression<Binary>) -> Command<Binary> {
    Command::assign(Variable::new(position), expression)
}

/// The term that runs `body` compiled as `assignment` says on a store of
/// four variables, the first holding `first` and the others zero.
fn run(library: &mut Library, body: Command<Binary>, assignment: Assignment, first: u64) -> TermId {
    let layout = TupleTree::new(4);
    let program = Program::new(layout, body).expect("the commands of the laws are programs");
    let compiled = compile_with(&program, library, CompileOptions { assignment })
        .expect("the standard library has every part of a program");
    let values: Vec<TermId> = [first, 0, 0, 0]
        .iter()
        .map(|value| Binary::encode(&Natural::from(*value), library.store_mut()).term())
        .collect();
    let store = layout.construct_terms(&values, library.store_mut()).expect("four values");
    library.store_mut().app(compiled.term(), store)
}

/// The rounds of a loop for each unit of size: enough that a round of a
/// law costs what a round costs on average.
const ROUNDS: u64 = 16;

/// A law in beta-steps of the program `body(k)`.
fn steps(
    name: &'static str,
    body: fn(u64) -> (Command<Binary>, u64),
    assignment: Assignment,
    shape: Shape,
) -> Growth {
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input: Input| {
            let (body, first) = body(input.size);
            run(library, body, assignment, first)
        }),
        patterns: SIZE_ONLY.to_vec(),
        sizes: 2..=12,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape,
    }
}

/// A law in peak survivors of the program `body(64k)`.
fn memory(
    name: &'static str,
    body: fn(u64) -> (Command<Binary>, u64),
    assignment: Assignment,
    shape: Shape,
) -> Growth {
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input: Input| {
            let (body, first) = body(ROUNDS_PER_SIZE * input.size);
            run(library, body, assignment, first)
        }),
        patterns: SIZE_ONLY.to_vec(),
        sizes: 2..=16,
        unit: Unit::PeakSurvivors,
        machine: COLLECTING,
        shape,
    }
}

/// `k` copies of `v1 := v0` in sequence.
fn copies(k: u64) -> (Command<Binary>, u64) {
    (Command::sequence((0..k).map(|_| assign(1, read(0)))), 0)
}

/// `k` copies of `if v0 = 0 { v1 := v0 } else { }` in sequence.
fn choices(k: u64) -> (Command<Binary>, u64) {
    let choice = Command::when(Test::equal(read(0), number(0)), assign(1, read(0)));
    (Command::sequence((0..k).map(|_| choice.clone())), 0)
}

/// `while v0 ≠ 0 { v0 := v0 − 1 }` from `16k`.
fn countdown(k: u64) -> (Command<Binary>, u64) {
    let k = ROUNDS * k;
    let body = assign(0, read(0) - number(1));
    (Command::while_loop(Test::not_equal(read(0), number(0)), body), k)
}

/// `while v0 ≠ 0 { block { leave }; v0 := v0 − 1 }` from `16k`: a round
/// that enters a block and leaves it.
fn leaving(k: u64) -> (Command<Binary>, u64) {
    let k = ROUNDS * k;
    let body = Command::sequence([
        Command::block(Command::leave(BlockIndex::INNERMOST)),
        assign(0, read(0) - number(1)),
    ]);
    (Command::while_loop(Test::not_equal(read(0), number(0)), body), k)
}

/// `while v0 ≠ 0 { v0 := v0 − 1; v1 := v1 }` from `k`: a loop whose count
/// the test reads every round, beside a variable that is assigned every
/// round and read only at the end.
fn keeping(k: u64) -> (Command<Binary>, u64) {
    let body = Command::sequence([assign(0, read(0) - number(1)), assign(1, read(1))]);
    (Command::while_loop(Test::not_equal(read(0), number(0)), body), k)
}

/// The index of all ones, whose successor carries through every bit.
const ONES: [Pattern; 1] = [Pattern::Ones];

/// The term that reads `variable` of the store `program` ends with, run
/// from `start` compiled as `assignment` says.
fn read_after(
    library: &mut Library,
    program: &Program<Binary, TupleTree>,
    start: Vec<SlotValue<Natural>>,
    assignment: Assignment,
    variable: Variable,
) -> TermId {
    let start = StoreValue::new(*program.layout(), start).expect("a value for every variable");
    let run = applied_with(program, library, &start, CompileOptions { assignment })
        .expect("the standard library has every part of a program");
    let store = library.store_mut();
    let getter = program.layout().getter(variable, store).expect("a variable of the program");
    store.app(getter, run)
}

/// A law in beta-steps of `a[i] := 1; x := a[i]`, for `i` in `v0` and `x`
/// in `v1` of a store whose `v3` holds an array of no elements, read back
/// through `x`.
fn write_and_read(name: &'static str, assignment: Assignment, shape: Shape) -> Growth {
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input: Input| {
            let array = Variable::new(3);
            let body = Command::sequence([
                Command::assign_element(array, read(0), number(1)),
                assign(1, Expression::element(array, read(0))),
            ]);
            let program = Program::with_arrays(TupleTree::new(4), [array], body)
                .expect("the commands of the laws are programs");
            let index = Natural::from_bits(input.bits());
            let zero = || SlotValue::Number(Natural::zero());
            let start =
                vec![SlotValue::Number(index), zero(), zero(), SlotValue::Array(ArrayValue::new())];
            read_after(library, &program, start, assignment, Variable::new(1))
        }),
        patterns: ONES.to_vec(),
        sizes: 2..=12,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape,
    }
}

/// A law in peak survivors of the primes below `16k` counted by the sieve,
/// compiled as `assignment` says, read back through the count. The sizes
/// start at four, past those at which what the library keeps anyway
/// outweighs the array.
fn sieve_memory(name: &'static str, assignment: Assignment, shape: Shape) -> Growth {
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input: Input| {
            let program = programs::sieve::<Binary>();
            let zero = || SlotValue::Number(Natural::zero());
            let bound = SlotValue::Number(Natural::from(SIEVE_BOUND_PER_SIZE * input.size));
            let start = vec![bound, zero(), zero(), zero(), SlotValue::Array(ArrayValue::new())];
            read_after(library, &program, start, assignment, Variable::new(1))
        }),
        patterns: SIZE_ONLY.to_vec(),
        sizes: 4..=12,
        unit: Unit::PeakSurvivors,
        machine: COLLECTING,
        shape,
    }
}

/// The bound of the sieve for each unit of size.
const SIEVE_BOUND_PER_SIZE: u64 = 16;

/// The laws of the group.
pub(super) fn laws(_imperatives: &Imperatives) -> Vec<Growth> {
    let exactly = |leading| Shape::Polynomial { degree: 1, leading };
    let bounded = |degree, leading| Shape::Bounded { degree, leading };
    vec![
        // An assignment that copies a variable and is sequenced after the
        // rest; the closed forms are pinned, and without closed sharing a
        // copy takes a few beta-steps more. The value is read once, at the
        // end, for the last copy only.
        steps("k copies of v1 := v0, lazy", copies, Assignment::Lazy, exactly(8..=14)),
        // Strictly, every copy reads the variable and forces the zero in
        // it.
        steps("k copies of v1 := v0, strict", copies, Assignment::Strict, exactly(20..=36)),
        // A choice whose test compares with zero, and the copy it chooses;
        // without closed sharing, the test takes a third more.
        steps(
            "k copies of if v0 = 0 { v1 := v0 }, lazy",
            choices,
            Assignment::Lazy,
            exactly(22..=42),
        ),
        // A round, its test and its subtraction included: two steps, whose
        // cost varies with the bits the subtraction borrows through.
        steps(
            "while v0 ≠ 0 { v0 := v0 − 1 } from 16k, lazy",
            countdown,
            Assignment::Lazy,
            bounded(1, 1100..=1900),
        ),
        // Strictly, the count is forced every round, which walks its bits.
        steps(
            "while v0 ≠ 0 { v0 := v0 − 1 } from 16k, strict",
            countdown,
            Assignment::Strict,
            bounded(1, 1450..=2700),
        ),
        // Entering a block and leaving it: two beta-steps a round more.
        steps(
            "while v0 ≠ 0 { block { leave }; v0 := v0 − 1 } from 16k, lazy",
            leaving,
            Assignment::Lazy,
            bounded(1, 1100..=1900),
        ),
        // Lazily, every assignment of v1 keeps the store before it: about
        // a dozen objects a round, on either machine.
        memory(
            "while v0 ≠ 0 { v0 := v0 − 1; v1 := v1 } from 64k, lazy",
            keeping,
            Assignment::Lazy,
            bounded(1, 520..=900),
        ),
        // Strictly, the same objects however many rounds, somewhat fewer
        // without closed sharing.
        memory(
            "while v0 ≠ 0 { v0 := v0 − 1; v1 := v1 } from 64k, strict",
            keeping,
            Assignment::Strict,
            bounded(0, 90..=200),
        ),
        // A write and a read walk the trie down the bits of the index, and
        // the write compares the index with the length and takes its
        // successor; strictly, the write also builds the trie it leaves
        // and forces the value and the length. The closed forms are
        // pinned, and closed sharing saves nothing here.
        write_and_read(
            "a[i] := 1; x := a[i] for i of k bits, strict",
            Assignment::Strict,
            exactly(25..=41),
        ),
        write_and_read(
            "a[i] := 1; x := a[i] for i of k bits, lazy",
            Assignment::Lazy,
            exactly(16..=26),
        ),
        // The trie of the composites holds a node or two an index, and a
        // strict write leaves no thunk behind: a dozen objects or so for
        // every number below the bound.
        sieve_memory("the sieve below 16k, strict", Assignment::Strict, bounded(1, 165..=275)),
    ]
}
