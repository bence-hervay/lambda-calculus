//! Tests of the machines: every program means the same natively and
//! compiled in either form, and what is no program is refused.

use lambda_reduce::Fuel;
use lambda_term::TermId;

use super::*;
use crate::StandardLibrary;
use crate::components::control::imperative::{
    self, Arithmetic, Expression, Operator, OutOfSteps, SlotValue, StepLimit, UnaryOperator,
};
use crate::components::control::state::store::{
    NoSuchVariable, Store, StoreLayout, StoreValue, TupleTree, Variable,
};
use crate::components::{ComponentGroup, Lists};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::reference::Specified;
use crate::typed::number::{Binary, Signed};
use crate::typed::{Church, Typed, Unary};

/// Enough beta-steps for every program the tests compile.
const FUEL: Fuel = Fuel::steps(50_000_000);

/// The store of `layout` holding `values`, as a term.
fn store_term<A: Encoding>(
    library: &mut Library,
    layout: &TupleTree,
    values: &[A::Value],
) -> TermId {
    let values: Vec<TermId> =
        values.iter().map(|value| A::encode(value, library.store_mut()).term()).collect();
    layout.construct_terms(&values, library.store_mut()).expect("one value for every variable")
}

/// Runs a counter program natively on `values` and, compiled in each
/// form, on the machine; checks that all agree, and that the native meaning
/// of the listed program does too, and returns the native run.
fn run_counter(
    library: &mut Library,
    program: &counter::Program<TupleTree>,
    values: Vec<u64>,
) -> counter::Run<TupleTree> {
    let layout = *program.layout();
    let start = StoreValue::new(layout, values).expect("a value for every register");
    let native = counter::run(program, &start, StepLimit::DEFAULT).expect("the program halts");
    let expected = store_term::<Unary>(library, &layout, native.registers.values());
    for form in Form::ALL {
        let compiled = counter::compile_with(program, library, CompileOptions { form })
            .expect("the standard library has the machine");
        let registers = store_term::<Unary>(library, &layout, start.values());
        let run = library.store_mut().app(compiled.term(), registers);
        let result = library.normalize(run, FUEL).expect("the compiled program halts");
        assert_eq!(result.term, expected, "{form} on {:?}", start.values());
    }
    // `counter_run` means what `run` does.
    let machines = Machines::bind(library).expect("standard");
    let store = library.store_mut();
    let listed = counter::list(program, store);
    let address: Specified<Church> = Specified::value(0, store);
    let registers: Specified<Store<Unary, TupleTree>> =
        Specified::new(Typed::assume(store_term_in(store, &layout, start.values())), start.clone());
    let ran = machines
        .counter_run::<Store<Unary, TupleTree>>()
        .apply(&listed, store)
        .apply(&address, store)
        .representation()
        .apply(&registers, store);
    assert_eq!(ran.reference(), Ok(&native.registers));
    native
}

/// The store of unary numerals `values`, built in `store`.
fn store_term_in(store: &mut lambda_term::TermStore, layout: &TupleTree, values: &[u64]) -> TermId {
    let values: Vec<TermId> =
        values.iter().map(|value| Unary::encode(value, store).term()).collect();
    layout.construct_terms(&values, store).expect("one value for every variable")
}

#[test]
fn the_counter_machine_adds_and_multiplies_natively_and_in_both_forms() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let add = counter::programs::add();
    for (a, b) in [(0, 0), (0, 3), (4, 0), (5, 7)] {
        let run = run_counter(&mut library, &add, vec![a, b]);
        assert_eq!(run.registers.values(), [0, a + b]);
        assert_eq!(run.executed, 2 * a + 2);
    }
    let multiply = counter::programs::multiply();
    for (a, b) in [(0, 0), (0, 4), (3, 0), (1, 1), (3, 4), (6, 7)] {
        let run = run_counter(&mut library, &multiply, vec![a, b, 0, 0]);
        assert_eq!(run.registers.values(), [0, b, a * b, 0]);
        assert_eq!(run.executed, a * (5 * b + 3) + 2);
    }
    // Multiplication adds to what the product register holds.
    let run = run_counter(&mut library, &multiply, vec![2, 3, 10, 0]);
    assert_eq!(run.registers.values(), [0, 3, 16, 0]);
}

#[test]
fn a_counter_program_that_does_not_halt_runs_out_of_steps_natively() {
    let program =
        counter::Program::new(TupleTree::new(1), vec![counter::Instruction::increment(0, 0)])
            .expect("a program");
    let start = StoreValue::new(TupleTree::new(1), vec![0]).expect("one register");
    let limit = StepLimit::steps(1_000);
    assert_eq!(counter::run(&program, &start, limit), Err(OutOfSteps { limit }));
    // The term runs for ever too: it has no normal form within the fuel.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let compiled = counter::compile(&program, &mut library).expect("standard");
    let registers = store_term::<Unary>(&mut library, &TupleTree::new(1), &[0]);
    let run = library.store_mut().app(compiled.term(), registers);
    assert!(library.normalize(run, Fuel::steps(100_000)).is_err());
}

#[test]
fn what_is_no_counter_program_is_refused_with_where_and_why() {
    use counter::{Instruction, Program};
    let layout = TupleTree::new(2);
    assert_eq!(Program::new(layout, vec![]), Err(ProgramError::Empty));
    let error = Program::new(layout, vec![Instruction::increment(2, 0)]).unwrap_err();
    assert_eq!(
        error,
        ProgramError::NoSuchVariable {
            at: Address::START,
            error: NoSuchVariable { variable: Variable::new(2), variables: 2 },
        }
    );
    assert_eq!(
        error.to_string(),
        "instruction 0: a store of 2 variable(s) has no variable 2 (positions count from zero)"
    );
    let error =
        Program::new(layout, vec![Instruction::Halt, Instruction::decrement(0, 0, 2)]).unwrap_err();
    assert_eq!(
        error,
        ProgramError::NoSuchAddress {
            at: Address::new(1),
            target: Address::new(2),
            instructions: 2
        }
    );
    assert_eq!(
        error.to_string(),
        "instruction 1 goes on at 2, and the program has 2 instructions (addresses count from zero)"
    );
}

#[test]
fn a_program_has_at_most_the_maximum_of_instructions() {
    use counter::{Instruction, Program};
    let layout = TupleTree::new(1);
    let longest = vec![Instruction::Halt; MAXIMUM_INSTRUCTIONS];
    assert!(Program::new(layout, longest).is_ok());
    let error =
        Program::new(layout, vec![Instruction::Halt; MAXIMUM_INSTRUCTIONS + 1]).unwrap_err();
    assert_eq!(error, ProgramError::TooLong { instructions: 1025, maximum: 1024 });
    assert_eq!(
        error.to_string(),
        "the program has 1025 instructions, and a program may have at most 1024"
    );
    // An expression too wide to evaluate within the maximum.
    let mut sum: Expression<Binary> = Expression::natural(Natural::from(1_u64));
    for _ in 0..MAXIMUM_INSTRUCTIONS {
        sum = sum + Expression::natural(Natural::from(1_u64));
    }
    let error = stack::Program::evaluating(layout, &sum, Variable::new(0)).unwrap_err();
    assert!(matches!(error, ProgramError::TooLong { maximum: 1024, .. }), "{error}");
}

/// Runs a stack program natively on `values` and, compiled in each form,
/// on the machine; checks that all agree, and that the native meaning of
/// the listed program does too, and returns the native run.
fn run_stack<N: Arithmetic>(
    library: &mut Library,
    program: &stack::Program<N, TupleTree>,
    values: Vec<N::Value>,
) -> stack::Run<N::Value, TupleTree> {
    let layout = *program.layout();
    let start = StoreValue::new(layout, values).expect("a value for every variable");
    let native = stack::run(program, &start, StepLimit::DEFAULT).expect("the program ends");
    let expected = store_term::<N>(library, &layout, native.memory.values());
    for form in Form::ALL {
        let compiled = stack::compile_with(program, library, CompileOptions { form })
            .expect("the standard library has the machine");
        let memory = store_term::<N>(library, &layout, start.values());
        let run = library.store_mut().app(compiled.term(), memory);
        let result = library.normalize(run, FUEL).expect("the compiled program ends");
        assert_eq!(result.term, expected, "{form} {program:?} on {:?}", start.values());
    }
    // `stack_run` means what `run` does.
    let machines = Machines::bind(library).expect("standard");
    let empty = Lists::bind(library).expect("standard").nil::<N>();
    let listed = stack::list(program, library).expect("standard");
    let memory_term = store_term::<N>(library, &layout, start.values());
    let store = library.store_mut();
    let memory: Specified<Store<N, TupleTree>> =
        Specified::new(Typed::assume(memory_term), start.clone());
    let ran = machines
        .stack_run::<N, Store<N, TupleTree>>()
        .apply(&listed, store)
        .apply(&listed, store)
        .apply(&empty, store)
        .apply(&memory, store);
    assert_eq!(ran.reference(), Ok(&native.memory));
    native
}

#[test]
fn the_stack_machine_counts_down_and_computes_factorials_in_both_arithmetics() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    for n in [0_u64, 1, 5] {
        let run = run_stack(&mut library, &stack::programs::countdown::<Binary>(), vec![n.into()]);
        assert_eq!(run.memory.values(), [Natural::zero()]);
        assert_eq!(run.executed, 7 * n + 3);
        let run = run_stack(
            &mut library,
            &stack::programs::countdown::<Signed>(),
            vec![Integer::from(Natural::from(n))],
        );
        assert_eq!(run.memory.values(), [Integer::zero()]);
    }
    let factorials = [1_u64, 1, 2, 6, 24, 120, 720];
    for (n, factorial) in (0_u64..).zip(factorials) {
        let program = stack::programs::factorial::<Binary>();
        let run = run_stack(&mut library, &program, vec![n.into(), 0_u64.into()]);
        assert_eq!(run.memory.values(), [Natural::zero(), Natural::from(factorial)]);
        assert_eq!(run.executed, 11 * n + 5);
        assert!(run.stack.is_empty());
    }
    let program = stack::programs::factorial::<Signed>();
    let run = run_stack(&mut library, &program, vec![Integer::from(5), Integer::from(-9)]);
    assert_eq!(run.memory.values(), [Integer::zero(), Integer::from(120)]);
}

/// `(v0 + 7) · (v1 − 2) / 3`, then its remainder by 5, halved, less twice
/// `v0`: every operator and both unary ones.
fn expression<N: Arithmetic>() -> Expression<N> {
    let read = |position| Expression::<N>::read(Variable::new(position));
    let number = |value: u64| Expression::<N>::natural(Natural::from(value));
    let quotient = Expression::operation(
        Operator::Quotient,
        (read(0) + number(7)) * (read(1) - number(2)),
        number(3),
    );
    let remainder = Expression::operation(Operator::Remainder, quotient, number(5));
    remainder.halve() - read(0).double()
}

#[test]
fn the_stack_machine_evaluates_an_expression_as_the_imperative_language_does() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let layout = TupleTree::new(3);
    let result = Variable::new(2);
    fn assign<N: Arithmetic>(
        layout: TupleTree,
        result: Variable,
    ) -> imperative::Program<N, TupleTree> {
        imperative::Program::new(layout, imperative::Command::assign(result, expression::<N>()))
            .expect("a program")
    }
    let program =
        stack::Program::evaluating(layout, &expression::<Binary>(), result).expect("a program");
    // The expression in postfix, then the store and the halt.
    assert_eq!(program.instructions().len(), 17);
    assert!(matches!(program.instructions()[16], stack::Instruction::Halt));
    let assignment = assign::<Binary>(layout, result);
    for (v0, v1) in [(0_u64, 0_u64), (1, 9), (3, 40), (8, 100)] {
        let values = vec![Natural::from(v0), Natural::from(v1), Natural::from(77_u64)];
        let run = run_stack(&mut library, &program, values.clone());
        let start = StoreValue::new(layout, values.into_iter().map(SlotValue::Number).collect())
            .expect("three values");
        let interpreted =
            imperative::interpret(&assignment, &start, StepLimit::DEFAULT).expect("it ends");
        let numbers = interpreted.store.values().iter().map(SlotValue::number);
        assert!(run.memory.values().iter().map(Some).eq(numbers), "v0 = {v0}, v1 = {v1}");
    }
    let program =
        stack::Program::evaluating(layout, &expression::<Signed>(), result).expect("a program");
    let assignment = assign::<Signed>(layout, result);
    for (v0, v1) in [(-5_i64, 0_i64), (2, -9), (-3, 40)] {
        let values = vec![Integer::from(v0), Integer::from(v1), Integer::from(77)];
        let run = run_stack(&mut library, &program, values.clone());
        let start = StoreValue::new(layout, values.into_iter().map(SlotValue::Number).collect())
            .expect("three values");
        let interpreted =
            imperative::interpret(&assignment, &start, StepLimit::DEFAULT).expect("it ends");
        let numbers = interpreted.store.values().iter().map(SlotValue::number);
        assert!(run.memory.values().iter().map(Some).eq(numbers), "v0 = {v0}, v1 = {v1}");
    }
}

#[test]
fn an_instruction_that_finds_too_few_values_ends_the_run_as_a_halt_does() {
    use stack::Instruction;
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let v0 = Variable::new(0);
    let one = || Instruction::<Binary>::Push(Natural::from(1_u64));
    let short = [
        vec![Instruction::Store(v0), one(), Instruction::Store(v0)],
        vec![one(), Instruction::Operate(Operator::Add), one(), Instruction::Store(v0)],
        vec![Instruction::Apply(UnaryOperator::Double), one(), Instruction::Store(v0)],
        vec![Instruction::JumpIfZero(Address::START), one(), Instruction::Store(v0)],
    ];
    for instructions in short {
        let program = stack::Program::new(TupleTree::new(1), instructions).expect("a program");
        let run = run_stack(&mut library, &program, vec![Natural::from(5_u64)]);
        assert_eq!(run.memory.values(), [Natural::from(5_u64)], "{program:?}");
    }
    // Running past the last instruction ends the run too, with whatever
    // is left on the stack.
    let program = stack::Program::new(TupleTree::new(1), vec![one(), one()]).expect("a program");
    let run = run_stack(&mut library, &program, vec![Natural::from(5_u64)]);
    assert_eq!(run.stack, [Natural::from(1_u64), Natural::from(1_u64)]);
    assert_eq!(run.executed, 2);
}

#[test]
fn a_stack_program_jumps_into_the_middle_and_skips_what_it_never_reaches() {
    use stack::Instruction;
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let v0 = Variable::new(0);
    let push = |value: u64| Instruction::<Binary>::Push(Natural::from(value));
    // Jumps over a store that never runs, into the middle of a straight
    // run of code, and back to before it once.
    let instructions = vec![
        Instruction::Jump(Address::new(3)),
        push(100),
        Instruction::Store(v0),
        Instruction::Load(v0),
        push(1),
        Instruction::Operate(Operator::Add),
        Instruction::Store(v0),
        Instruction::Load(v0),
        push(7),
        Instruction::Operate(Operator::Subtract),
        Instruction::JumpIfZero(Address::new(3)),
        Instruction::Halt,
        push(99),
    ];
    let program = stack::Program::new(TupleTree::new(1), instructions).expect("a program");
    let run = run_stack(&mut library, &program, vec![Natural::from(2_u64)]);
    // v0 counts up, and the jump back is taken while v0 ≤ 7.
    assert_eq!(run.memory.values(), [Natural::from(8_u64)]);
}

#[test]
fn what_is_no_stack_program_is_refused_with_where_and_why() {
    use stack::{Instruction, Program};
    let layout = TupleTree::new(1);
    let error =
        Program::<Binary, _>::new(layout, vec![Instruction::Load(Variable::new(1))]).unwrap_err();
    assert!(matches!(error, ProgramError::NoSuchVariable { at: Address::START, .. }), "{error}");
    let error = Program::<Binary, _>::new(
        layout,
        vec![Instruction::Halt, Instruction::JumpIfZero(Address::new(9))],
    )
    .unwrap_err();
    assert_eq!(
        error,
        ProgramError::NoSuchAddress {
            at: Address::new(1),
            target: Address::new(9),
            instructions: 2
        }
    );
    let read_missing = Expression::<Binary>::read(Variable::new(3));
    assert!(Program::evaluating(layout, &read_missing, Variable::new(0)).is_err());
    let number = Expression::<Binary>::natural(Natural::from(1_u64));
    assert!(Program::evaluating(layout, &number, Variable::new(1)).is_err());
}

#[test]
fn the_forms_have_names() {
    assert_eq!(Form::ALL.map(Form::name), ["threaded", "listed"]);
    assert_eq!("listed".parse::<Form>(), Ok(Form::Listed));
    assert_eq!(CompileOptions::DEFAULT.form, Form::Threaded);
}
