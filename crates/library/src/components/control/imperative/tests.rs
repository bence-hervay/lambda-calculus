//! Tests of the imperative language: every program means the same compiled
//! and run natively, and what is no program is refused.

use lambda_reduce::Fuel;
use lambda_term::TermId;

use super::interpret::{Evaluate, interpret_evaluating};
use super::*;
use crate::StandardLibrary;
use crate::components::control::state::store::{StoreLayout, StoreValue, TupleTree, Variable};
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::reference::Specified;
use crate::testing::assert_agrees;
use crate::typed::number::{Binary, Signed};

/// Enough beta-steps for every program the tests compile.
const FUEL: Fuel = Fuel::steps(50_000_000);

/// The store of `layout` holding `values`, as a term.
fn store_term<N: Arithmetic>(
    library: &mut Library,
    layout: &TupleTree,
    values: &[N::Value],
) -> TermId {
    let values: Vec<TermId> =
        values.iter().map(|value| N::encode(value, library.store_mut()).term()).collect();
    layout.construct_terms(&values, library.store_mut()).expect("one value for every variable")
}

/// The value of the variable at `position`.
fn read<N: Arithmetic>(position: usize) -> Expression<N> {
    Expression::read(Variable::new(position))
}

/// The natural number `value`, as a number of the arithmetic.
fn number<N: Arithmetic>(value: u64) -> Expression<N> {
    Expression::natural(Natural::from(value))
}

/// `variable := expression`, for the variable at `position`.
fn assign<N: Arithmetic>(position: usize, expression: Expression<N>) -> Command<N> {
    Command::assign(Variable::new(position), expression)
}

/// Runs `program` on `values` natively and, compiled each way, on the
/// machine; checks that all agree and returns the values at the end.
fn run<N: Arithmetic>(
    library: &mut Library,
    program: &Program<N, TupleTree>,
    values: Vec<N::Value>,
) -> Vec<N::Value> {
    let start = StoreValue::new(*program.layout(), values).expect("a value for every variable");
    let native = interpret(program, &start, StepLimit::DEFAULT).expect("the program ends");
    let expected = store_term::<N>(library, program.layout(), native.store.values());
    for assignment in Assignment::ALL {
        let compiled =
            compile_with(program, library, CompileOptions { assignment }).expect("standard");
        let store = store_term::<N>(library, program.layout(), start.values());
        let run = library.store_mut().app(compiled.term(), store);
        let result = library.normalize(run, FUEL).expect("the compiled program ends");
        assert_eq!(
            result.term,
            expected,
            "{assignment} {program:?} on {:?}: natively {:?}",
            start.values(),
            native.store.values()
        );
    }
    native.store.values().to_vec()
}

#[test]
fn the_programs_compute_what_they_say_natively_and_compiled_both_ways() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let n = Natural::from;
    let library = &mut library;
    for (input, result) in [(0, 1), (1, 1), (5, 120), (12, 479_001_600)] {
        let end = run(library, &programs::factorial::<Binary>(), vec![n(input), n(7)]);
        assert_eq!(end[1], n(result), "{input}!");
    }
    for (a, b, divisor) in [(0, 0, 0), (0, 5, 5), (5, 0, 5), (12, 18, 6), (1071, 462, 21)] {
        let end =
            run(library, &programs::greatest_common_divisor::<Binary>(), vec![n(a), n(b), n(9)]);
        assert_eq!(end[0], n(divisor), "gcd({a}, {b})");
    }
    for (input, steps) in [(0, 0), (1, 0), (2, 1), (3, 7), (27, 111)] {
        let end = run(library, &programs::collatz_steps::<Binary>(), vec![n(input), n(3)]);
        assert_eq!(end[1], n(steps), "Collatz from {input}");
    }
    for (input, sum) in [(0, 0), (1, 1), (5, 55), (20, 2870)] {
        let end = run(library, &programs::sum_of_squares::<Binary>(), vec![n(input), n(4), n(4)]);
        assert_eq!(end[2], n(sum), "squares to {input}");
    }
    for (input, count) in [(0, 0), (2, 0), (3, 1), (10, 4), (30, 10)] {
        let end =
            run(library, &programs::primes_below::<Binary>(), vec![n(input), n(1), n(1), n(1)]);
        assert_eq!(end[1], n(count), "primes below {input}");
    }
}

#[test]
fn the_programs_run_on_integers_and_on_negative_inputs() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let i = Integer::from;
    let library = &mut library;
    let end = run(library, &programs::factorial::<Signed>(), vec![i(6), i(0)]);
    assert_eq!(end[1], i(720));
    // The remainder of the truncated division has the sign of the
    // dividend, so the divisor found can be negative.
    for (a, b, divisor) in [(-12, 18, 6), (12, -18, -6), (-7, 0, -7), (1071, 462, 21)] {
        let end =
            run(library, &programs::greatest_common_divisor::<Signed>(), vec![i(a), i(b), i(0)]);
        assert_eq!(end[0], i(divisor), "gcd({a}, {b})");
    }
    for (input, steps) in [(-5, 0), (27, 111)] {
        let end = run(library, &programs::collatz_steps::<Signed>(), vec![i(input), i(0)]);
        assert_eq!(end[1], i(steps));
    }
    let end = run(library, &programs::sum_of_squares::<Signed>(), vec![i(-3), i(0), i(0)]);
    assert_eq!(end[2], i(0));
    let end = run(library, &programs::primes_below::<Signed>(), vec![i(20), i(0), i(0), i(0)]);
    assert_eq!(end[1], i(8));
}

#[test]
fn natural_subtraction_stops_at_zero_and_integer_subtraction_goes_below_it() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let layout = TupleTree::new(2);
    let naturals = Program::new(layout, assign::<Binary>(0, read(0) - read(1))).unwrap();
    let end = run(&mut library, &naturals, vec![Natural::from(3), Natural::from(5)]);
    assert_eq!(end, [Natural::zero(), Natural::from(5)]);
    let integers = Program::new(layout, assign::<Signed>(0, read(0) - read(1))).unwrap();
    let end = run(&mut library, &integers, vec![Integer::from(3), Integer::from(5)]);
    assert_eq!(end, [Integer::from(-2), Integer::from(5)]);
}

/// Checks that `N::operate` and `Relation::holds` agree with the
/// references of the components on every pair of `values`.
fn assert_arithmetic_agrees<N: Arithmetic>(library: &mut Library, values: &[N::Value]) {
    let operations = N::operations(library).expect("standard");
    let operators = [
        Operator::Add,
        Operator::Subtract,
        Operator::Multiply,
        Operator::Quotient,
        Operator::Remainder,
    ];
    for value in values {
        for operator in [UnaryOperator::Halve, UnaryOperator::Double] {
            let reference = operations.unary(operator).reference().expect("a component");
            assert_eq!(
                Ok(N::operate_on_one(operator, value)),
                reference(value.clone()),
                "{operator:?} {value:?}"
            );
            let argument = Specified::value(value.clone(), library.store_mut());
            let applied = operations.unary(operator).apply(&argument, library.store_mut());
            assert_agrees(library, &applied);
        }
        let reference = operations.is_odd.reference().expect("a component");
        assert_eq!(Ok(N::is_odd(value)), reference(value.clone()), "odd {value:?}");
        let argument = Specified::value(value.clone(), library.store_mut());
        let applied = operations.is_odd.apply(&argument, library.store_mut());
        assert_agrees(library, &applied);
        let reference = operations.is_zero.reference().expect("a component");
        let zero = N::Value::from(Natural::zero());
        assert_eq!(Ok(*value == zero), reference(value.clone()), "zero {value:?}");
        let applied = operations.is_zero.apply(&argument, library.store_mut());
        assert_agrees(library, &applied);
    }
    for left in values {
        for right in values {
            for operator in operators {
                let reference = operations.operation(operator).reference().expect("a component");
                let expected = reference(left.clone()).and_then(|partial| partial(right.clone()));
                assert_eq!(
                    Ok(N::operate(operator, left, right)),
                    expected,
                    "{left:?} {operator:?} {right:?}"
                );
            }
            for relation in [Relation::Equal, Relation::Less, Relation::LessOrEqual] {
                let reference = operations.relation(relation).reference().expect("a component");
                let expected = reference(left.clone()).and_then(|partial| partial(right.clone()));
                assert_eq!(
                    Ok(relation.holds(left, right)),
                    expected,
                    "{left:?} {relation:?} {right:?}"
                );
            }
        }
    }
}

#[test]
fn the_native_arithmetic_is_that_of_the_components() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let naturals: Vec<Natural> = [0, 1, 2, 3, 6, 13].map(Natural::from).to_vec();
    assert_arithmetic_agrees::<Binary>(&mut library, &naturals);
    let integers: Vec<Integer> =
        [-13, -6, -3, -2, -1, 0, 1, 2, 3, 6, 13].map(Integer::from).to_vec();
    assert_arithmetic_agrees::<Signed>(&mut library, &integers);
    // Halving rounds down, away from zero for a negative odd number.
    assert_eq!(Signed::operate_on_one(UnaryOperator::Halve, &Integer::from(-3)), Integer::from(-2));
    assert_eq!(Signed::operate_on_one(UnaryOperator::Halve, &Integer::from(3)), Integer::from(1));
    assert!(Signed::is_odd(&Integer::from(-3)));
}

#[test]
fn a_leave_goes_on_after_the_block_it_names() {
    // block { block { v0 := 1; leave b; v1 := 1 }; v2 := 1 }; v3 := 1
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let program = |block| {
        let inner = Command::block(Command::sequence([
            assign::<Binary>(0, number(1)),
            Command::leave(BlockIndex::new(block)),
            assign(1, number(1)),
        ]));
        let outer = Command::block(Command::sequence([inner, assign(2, number(1))]));
        Program::new(TupleTree::new(4), Command::sequence([outer, assign(3, number(1))])).unwrap()
    };
    let zeros = || vec![Natural::zero(); 4];
    let [zero, one] = [Natural::zero(), Natural::one()];
    let end = run(&mut library, &program(0), zeros());
    assert_eq!(end, [one.clone(), zero.clone(), one.clone(), one.clone()]);
    let end = run(&mut library, &program(1), zeros());
    assert_eq!(end, [one.clone(), zero.clone(), zero, one]);
    let start = StoreValue::new(TupleTree::new(4), zeros()).unwrap();
    let metrics = interpret(&program(1), &start, StepLimit::DEFAULT).unwrap().metrics;
    assert_eq!(metrics, ProgramMetrics { assignments: 2, tests: 0, leaves: 1 });
}

#[test]
fn a_leave_breaks_out_of_the_loops_inside_its_block() {
    // block { while v0 < 100 { while 0 = 0 { if v0 = 5 { leave 1 }; v0 := v0 + 1 } } }
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let forever = Command::while_loop(
        Test::equal(number(0), number(0)),
        Command::sequence([
            Command::when(Test::equal(read(0), number(5)), Command::leave(BlockIndex::new(0))),
            assign::<Binary>(0, read(0) + number(1)),
        ]),
    );
    let program = Program::new(
        TupleTree::new(1),
        Command::block(Command::while_loop(Test::less(read(0), number(100)), forever)),
    )
    .unwrap();
    let end = run(&mut library, &program, vec![Natural::zero()]);
    assert_eq!(end, [Natural::from(5)]);
}

#[test]
fn a_block_that_nothing_leaves_is_compiled_as_its_body() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let body = Command::sequence([assign::<Binary>(0, read(1)), assign(1, read(0) + number(1))]);
    let layout = TupleTree::new(2);
    let plain = Program::new(layout, body.clone()).unwrap();
    let blocked = Program::new(layout, Command::block(Command::block(body))).unwrap();
    assert_eq!(
        compile(&plain, &mut library).unwrap().term(),
        compile(&blocked, &mut library).unwrap().term()
    );
}

#[test]
fn a_program_that_reads_or_assigns_a_missing_variable_is_refused() {
    let layout = TupleTree::new(2);
    let missing =
        ProgramError::NoSuchVariable(crate::components::control::state::store::NoSuchVariable {
            variable: Variable::new(2),
            variables: 2,
        });
    let reads = assign::<Binary>(0, read(1) + read(2));
    assert_eq!(Program::new(layout, reads).unwrap_err(), missing);
    let assigns = assign::<Binary>(2, number(0));
    assert_eq!(Program::new(layout, assigns).unwrap_err(), missing);
    let tests = Command::while_loop(Test::less(read::<Binary>(2), number(0)), Command::Skip);
    let error = Program::new(layout, tests).unwrap_err();
    assert_eq!(error, missing);
    assert_eq!(
        error.to_string(),
        "a store of 2 variable(s) has no variable 2 (positions count from zero)"
    );
}

#[test]
fn a_program_that_jumps_outside_itself_is_refused() {
    let layout = TupleTree::new(1);
    let error = Program::new(layout, Command::<Binary>::leave(BlockIndex::INNERMOST)).unwrap_err();
    assert_eq!(error, ProgramError::LeavesOutside { block: BlockIndex::INNERMOST, blocks: 0 });
    let nested = Command::block(Command::sequence([
        assign::<Binary>(0, number(1)),
        Command::block(Command::leave(BlockIndex::new(2))),
    ]));
    let error = Program::new(layout, nested).unwrap_err();
    assert_eq!(error, ProgramError::LeavesOutside { block: BlockIndex::new(2), blocks: 2 });
    assert_eq!(
        error.to_string(),
        "a leave of block 2 inside 2 block(s) would jump outside the program (blocks count from \
         zero, the innermost first)"
    );
    // The blocks around a leave are those it is inside, not those before it.
    let after =
        Command::sequence([Command::block(Command::Skip), Command::leave(BlockIndex::INNERMOST)]);
    assert!(Program::<Binary, _>::new(layout, after).is_err());
}

#[test]
fn a_native_run_stops_at_its_limit_and_a_compiled_one_runs_out_of_fuel() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let layout = TupleTree::new(1);
    let forever = Command::while_loop(
        Test::equal(number(0), number(0)),
        assign::<Binary>(0, read(0) + number(1)),
    );
    let program = Program::new(layout, forever).unwrap();
    let start = StoreValue::new(layout, vec![Natural::zero()]).unwrap();
    let error = interpret(&program, &start, StepLimit::steps(1000)).unwrap_err();
    assert_eq!(error, OutOfSteps { limit: StepLimit::steps(1000) });
    assert_eq!(error.to_string(), "the program did not end within 1000 steps");
    let compiled = compile(&program, &mut library).unwrap();
    let store = store_term::<Binary>(&mut library, &layout, start.values());
    let run = library.store_mut().app(compiled.term(), store);
    let error = library.normalize(run, Fuel::steps(10_000)).unwrap_err();
    assert_eq!(error.to_string(), "no normal form within 10000 beta-steps");
    // A run of three steps takes three, and no fewer.
    let three = Program::new(
        layout,
        Command::sequence([
            assign::<Binary>(0, number(1)),
            Command::when(Test::equal(read(0), number(1)), assign(0, number(2))),
        ]),
    )
    .unwrap();
    let end = interpret(&three, &start, StepLimit::steps(3)).unwrap();
    assert_eq!(end.metrics, ProgramMetrics { assignments: 2, tests: 1, leaves: 0 });
    assert_eq!(end.metrics.steps(), 3);
    assert!(interpret(&three, &start, StepLimit::steps(2)).is_err());
}

#[test]
#[should_panic(expected = "a store of the program's layout")]
fn a_store_of_another_layout_is_a_broken_contract() {
    let program = Program::new(TupleTree::new(2), assign::<Binary>(0, number(1))).unwrap();
    let store = StoreValue::new(TupleTree::new(3), vec![Natural::zero(); 3]).unwrap();
    let _ = interpret(&program, &store, StepLimit::DEFAULT);
}

/// Computes each operation and relation natively and on the machine, and
/// adds up the beta-steps of the machine: the arithmetic of a run on its
/// own, every result evaluated in full.
struct Measured<'library, N: Arithmetic> {
    library: &'library mut Library,
    operations: Operations<N>,
    beta_steps: u64,
}

impl<N: Arithmetic> Measured<'_, N> {
    /// Adds the beta-steps of `function left right`.
    fn measure(&mut self, function: TermId, left: &N::Value, right: &N::Value) {
        let store = self.library.store_mut();
        let left = N::encode(left, store).term();
        let right = N::encode(right, store).term();
        let term = store.app_many(function, [left, right]);
        self.beta_steps += self.library.normalize(term, FUEL).expect("ends").metrics.beta_steps;
    }

    /// Adds the beta-steps of `function value`.
    fn measure_one(&mut self, function: TermId, value: &N::Value) {
        let store = self.library.store_mut();
        let value = N::encode(value, store).term();
        let term = store.app(function, value);
        self.beta_steps += self.library.normalize(term, FUEL).expect("ends").metrics.beta_steps;
    }
}

impl<N: Arithmetic> Evaluate<N> for Measured<'_, N> {
    fn operate(&mut self, operator: Operator, left: &N::Value, right: &N::Value) -> N::Value {
        self.measure(self.operations.operation(operator).term().term(), left, right);
        N::operate(operator, left, right)
    }

    fn decide(&mut self, relation: Relation, left: &N::Value, right: &N::Value) -> bool {
        self.measure(self.operations.relation(relation).term().term(), left, right);
        relation.holds(left, right)
    }

    fn operate_on_one(&mut self, operator: UnaryOperator, value: &N::Value) -> N::Value {
        self.measure_one(self.operations.unary(operator).term().term(), value);
        N::operate_on_one(operator, value)
    }

    fn is_odd(&mut self, value: &N::Value) -> bool {
        self.measure_one(self.operations.is_odd.term().term(), value);
        N::is_odd(value)
    }
}

/// The beta-steps of the program, compiled with lazy assignment, and of its
/// arithmetic on its own, with the steps it takes.
fn costs<N: Arithmetic>(
    library: &mut Library,
    program: &Program<N, TupleTree>,
    values: Vec<N::Value>,
) -> (u64, u64, u64) {
    let start = StoreValue::new(*program.layout(), values).expect("a value for every variable");
    let operations = N::operations(library).expect("standard");
    let mut measured = Measured { library, operations, beta_steps: 0 };
    let native =
        interpret_evaluating(program, &start, StepLimit::DEFAULT, &mut measured).expect("ends");
    let arithmetic = measured.beta_steps;
    let options = CompileOptions { assignment: Assignment::Lazy };
    let compiled = compile_with(program, library, options).expect("standard");
    let store = store_term::<N>(library, program.layout(), start.values());
    let run = library.store_mut().app(compiled.term(), store);
    let total = library.normalize(run, FUEL).expect("ends").metrics.beta_steps;
    (total, arithmetic, native.metrics.steps())
}

#[test]
fn a_lazy_program_costs_at_most_its_arithmetic_and_twenty_one_beta_steps_a_step() {
    // The arithmetic on its own is evaluated in full, which a lazy program
    // need not do: the bits that no test looks at are evaluated only at the
    // end, once, and a multiplication by a numeral that a test has already
    // looked at finds its bits there. So the cost over the arithmetic is a
    // lower bound of what interpreting costs, and falls below zero where
    // the numbers are large: from 20 beta-steps a step (gcd of 200 and 1)
    // to -20 (the sum of the squares up to 1000). The research figure of
    // 12 to 20 was measured in the same way on an earlier machine.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let n = Natural::from;
    let cases: Vec<(Program<Binary, TupleTree>, Vec<Natural>)> = vec![
        (programs::factorial(), vec![n(20), n(0)]),
        (programs::greatest_common_divisor(), vec![n(832_040), n(514_229), n(0)]),
        (programs::greatest_common_divisor(), vec![n(200), n(1), n(0)]),
        (programs::collatz_steps(), vec![n(27), n(0)]),
        (programs::sum_of_squares(), vec![n(100), n(0), n(0)]),
        (programs::primes_below(), vec![n(100), n(0), n(0), n(0)]),
    ];
    for (program, values) in cases {
        let (total, arithmetic, steps) = costs(&mut library, &program, values.clone());
        assert!(
            total <= arithmetic + 21 * steps,
            "{program:?} on {values:?}: {total} > {arithmetic} + 21 · {steps}"
        );
    }
}

#[test]
fn collatz_by_parity_and_halving_costs_a_fifth_of_collatz_by_division() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let start = vec![Natural::from(27), Natural::zero()];
    let by_halving = programs::collatz_steps::<Binary>();
    let by_division = programs::collatz_steps_by_division::<Binary>();
    assert_eq!(run(&mut library, &by_halving, start.clone())[1], Natural::from(111));
    assert_eq!(run(&mut library, &by_division, start.clone())[1], Natural::from(111));
    let (halving, _, steps) = costs(&mut library, &by_halving, start.clone());
    let (division, _, same_steps) = costs(&mut library, &by_division, start);
    assert_eq!((steps, same_steps), (446, 446));
    assert!(5 * halving < division, "{halving} against {division}");
}

/// `v0 := v0 · 2 · 2 ⋯`, `doublings` times: a program that nests
/// `doublings + 2` deep.
fn doubled(doublings: usize) -> Command<Binary> {
    let mut expression = read(0);
    for _ in 0..doublings {
        expression = expression.double();
    }
    assign(0, expression)
}

#[test]
fn a_program_nests_no_deeper_than_the_maximum_and_runs_at_it() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let layout = TupleTree::new(1);
    let deepest = Program::new(layout, doubled(MAXIMUM_NESTING - 2)).unwrap();
    let end = run(&mut library, &deepest, vec![Natural::one()]);
    assert_eq!(end, [Natural::one() << 254]);
    let error = Program::new(layout, doubled(MAXIMUM_NESTING - 1)).unwrap_err();
    assert_eq!(error, ProgramError::TooDeep { depth: 257, maximum: 256 });
    assert_eq!(
        error.to_string(),
        "the program nests 257 deep, and its walks recurse no deeper than 256 (every command, \
         test and expression is a level)"
    );
    // Commands count as well, blocks inside blocks; and the depth is the
    // program's, not where the walk first passed the maximum.
    let mut blocks = Command::<Binary>::Skip;
    for _ in 0..299 {
        blocks = Command::block(blocks);
    }
    let error = Program::new(layout, blocks).unwrap_err();
    assert_eq!(error, ProgramError::TooDeep { depth: 300, maximum: 256 });
}
