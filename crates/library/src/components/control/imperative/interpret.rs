//! The native meaning of a program: what it does to the values of a
//! store, step by step. It is the specification that a compiled program
//! is checked against.

use std::fmt;

use super::arithmetic::Arithmetic;
use super::syntax::{Command, Expression, Operator, Program, Relation, Test, UnaryOperator};
use super::value::{ArrayValue, SlotValue};
use crate::components::control::state::store::{StoreLayout, StoreValue, Variable};
use crate::number::Natural;

/// The number of steps a native run is allowed to take: assignments,
/// tests and leaves.
///
/// A program need not end, so its native run takes a limit as reduction
/// takes [`Fuel`](lambda_reduce::Fuel).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct StepLimit(u64);

impl StepLimit {
    /// Ten million steps: far more than a program that is run on the
    /// machine as well can take in a test.
    pub const DEFAULT: Self = Self(10_000_000);

    /// Enough steps to never run out in practice.
    pub const UNLIMITED: Self = Self(u64::MAX);

    /// A limit of exactly `steps` steps.
    #[must_use]
    pub const fn steps(steps: u64) -> Self {
        Self(steps)
    }

    /// The number of steps allowed.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// The [default](Self::DEFAULT) limit.
impl Default for StepLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The number of steps, or `unlimited` for [`StepLimit::UNLIMITED`].
impl fmt::Display for StepLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::UNLIMITED { formatter.pad("unlimited") } else { self.0.fmt(formatter) }
    }
}

/// What a native run took, step by step.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ProgramMetrics {
    /// The assignments carried out.
    pub assignments: u64,
    /// The tests of `if` and `while` asked, the last test of every loop
    /// included.
    pub tests: u64,
    /// The leaves taken.
    pub leaves: u64,
}

impl ProgramMetrics {
    /// The steps: assignments, tests and leaves together.
    #[must_use]
    pub const fn steps(self) -> u64 {
        self.assignments.saturating_add(self.tests).saturating_add(self.leaves)
    }
}

/// The end of a native run: the store as the program left it, and what the
/// run took.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Interpretation<V, L> {
    /// What the variables hold at the end.
    pub store: StoreValue<SlotValue<V>, L>,
    /// The steps the program took.
    pub metrics: ProgramMetrics,
}

/// A native run did not end within its limit.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct OutOfSteps {
    /// The limit that was reached.
    pub limit: StepLimit,
}

impl fmt::Display for OutOfSteps {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "the program did not end within {} steps", self.limit)
    }
}

impl std::error::Error for OutOfSteps {}

/// Runs `program` natively on `store`.
///
/// # Errors
///
/// Fails if the program takes more than `limit` steps.
///
/// # Panics
///
/// Panics if the store is of another layout than the program's, or a
/// variable holds a number where the program declares an array or the
/// reverse.
pub fn interpret<N: Arithmetic, L: StoreLayout>(
    program: &Program<N, L>,
    store: &StoreValue<SlotValue<N::Value>, L>,
    limit: StepLimit,
) -> Result<Interpretation<N::Value, L>, OutOfSteps> {
    interpret_evaluating(program, store, limit, &mut Natively)
}

/// How a run computes the operations and relations of its expressions and
/// tests.
pub(super) trait Evaluate<N: Arithmetic> {
    /// The value of `left operator right`.
    fn operate(&mut self, operator: Operator, left: &N::Value, right: &N::Value) -> N::Value;

    /// Whether `left` and `right` stand in `relation`.
    fn decide(&mut self, relation: Relation, left: &N::Value, right: &N::Value) -> bool;

    /// The value of `operator value`.
    fn operate_on_one(&mut self, operator: UnaryOperator, value: &N::Value) -> N::Value;

    /// Whether `value` is odd.
    fn is_odd(&mut self, value: &N::Value) -> bool;
}

/// Computing natively, as the [`Arithmetic`] says.
struct Natively;

impl<N: Arithmetic> Evaluate<N> for Natively {
    fn operate(&mut self, operator: Operator, left: &N::Value, right: &N::Value) -> N::Value {
        N::operate(operator, left, right)
    }

    fn decide(&mut self, relation: Relation, left: &N::Value, right: &N::Value) -> bool {
        relation.holds(left, right)
    }

    fn operate_on_one(&mut self, operator: UnaryOperator, value: &N::Value) -> N::Value {
        N::operate_on_one(operator, value)
    }

    fn is_odd(&mut self, value: &N::Value) -> bool {
        N::is_odd(value)
    }
}

/// [`interpret`] with the operations and relations computed by `evaluate`.
pub(super) fn interpret_evaluating<N: Arithmetic, L: StoreLayout>(
    program: &Program<N, L>,
    store: &StoreValue<SlotValue<N::Value>, L>,
    limit: StepLimit,
    evaluate: &mut impl Evaluate<N>,
) -> Result<Interpretation<N::Value, L>, OutOfSteps> {
    assert!(store.layout() == program.layout(), "a store of the program's layout");
    assert!(
        store.values().iter().map(SlotValue::kind).eq(program.kinds().iter().copied()),
        "a store whose variables hold what the program declares"
    );
    let mut run = Run {
        values: store.values().to_vec(),
        metrics: ProgramMetrics::default(),
        limit,
        evaluate,
    };
    match run.execute(program.body())? {
        Flow::Next => {}
        Flow::Leaving(_) => unreachable!("a program leaves only its own blocks"),
    }
    let store = StoreValue::new(program.layout().clone(), run.values)
        .expect("the run keeps one value for every variable");
    Ok(Interpretation { store, metrics: run.metrics })
}

/// How a command ended.
enum Flow {
    /// It ran to its end, and the next command follows.
    Next,
    /// It left; the number is the blocks still to leave before going on.
    Leaving(u32),
}

/// A native run in progress.
struct Run<'evaluate, N: Arithmetic, E> {
    values: Vec<SlotValue<N::Value>>,
    metrics: ProgramMetrics,
    limit: StepLimit,
    evaluate: &'evaluate mut E,
}

impl<N: Arithmetic, E: Evaluate<N>> Run<'_, N, E> {
    /// Counts a step in `count`, unless the limit is reached.
    fn step(&mut self, count: fn(&mut ProgramMetrics) -> &mut u64) -> Result<(), OutOfSteps> {
        if self.metrics.steps() >= self.limit.get() {
            return Err(OutOfSteps { limit: self.limit });
        }
        *count(&mut self.metrics) += 1;
        Ok(())
    }

    /// The number `variable` holds.
    fn number(&self, variable: Variable) -> &N::Value {
        match &self.values[variable.position()] {
            SlotValue::Number(value) => value,
            SlotValue::Array(_) => unreachable!("a checked program reads a number as a number"),
        }
    }

    /// The array `variable` holds.
    fn array(&mut self, variable: Variable) -> &mut ArrayValue<N::Value> {
        match &mut self.values[variable.position()] {
            SlotValue::Array(array) => array,
            SlotValue::Number(_) => unreachable!("a checked program indexes an array"),
        }
    }

    /// The value of an expression.
    fn value(&mut self, expression: &Expression<N>) -> N::Value {
        match expression {
            Expression::Constant(value) => value.clone(),
            Expression::Read(variable) => self.number(*variable).clone(),
            Expression::Element(array, index) => {
                let index = self.value(index);
                match key::<N>(&index) {
                    Some(key) => self.array(*array).get(&key),
                    None => N::Value::from(Natural::zero()),
                }
            }
            Expression::Operation(operator, left, right) => {
                let left = self.value(left);
                let right = self.value(right);
                self.evaluate.operate(*operator, &left, &right)
            }
            Expression::Unary(operator, operand) => {
                let value = self.value(operand);
                self.evaluate.operate_on_one(*operator, &value)
            }
        }
    }

    /// Whether a test passes.
    fn passes(&mut self, test: &Test<N>) -> bool {
        match test {
            Test::Compare(relation, left, right) => {
                let left = self.value(left);
                let right = self.value(right);
                self.evaluate.decide(*relation, &left, &right)
            }
            Test::Odd(value) => {
                let value = self.value(value);
                self.evaluate.is_odd(&value)
            }
            Test::Not(test) => !self.passes(test),
            Test::And(first, second) => self.passes(first) && self.passes(second),
            Test::Or(first, second) => self.passes(first) || self.passes(second),
        }
    }

    /// Runs a command.
    fn execute(&mut self, command: &Command<N>) -> Result<Flow, OutOfSteps> {
        match command {
            Command::Skip => Ok(Flow::Next),
            Command::Assign(variable, expression) => {
                self.step(|metrics| &mut metrics.assignments)?;
                let value = self.value(expression);
                self.values[variable.position()] = SlotValue::Number(value);
                Ok(Flow::Next)
            }
            Command::AssignElement(array, index, expression) => {
                self.step(|metrics| &mut metrics.assignments)?;
                let index = self.value(index);
                let value = self.value(expression);
                if let Some(key) = key::<N>(&index) {
                    self.array(*array).set(key, value);
                }
                Ok(Flow::Next)
            }
            Command::Sequence(commands) => {
                for command in commands {
                    if let Flow::Leaving(blocks) = self.execute(command)? {
                        return Ok(Flow::Leaving(blocks));
                    }
                }
                Ok(Flow::Next)
            }
            Command::If(test, then, otherwise) => {
                self.step(|metrics| &mut metrics.tests)?;
                let branch = if self.passes(test) { then } else { otherwise };
                self.execute(branch)
            }
            Command::While(test, body) => loop {
                self.step(|metrics| &mut metrics.tests)?;
                if !self.passes(test) {
                    return Ok(Flow::Next);
                }
                if let Flow::Leaving(blocks) = self.execute(body)? {
                    return Ok(Flow::Leaving(blocks));
                }
            },
            Command::Block(body) => Ok(match self.execute(body)? {
                Flow::Next | Flow::Leaving(0) => Flow::Next,
                Flow::Leaving(blocks) => Flow::Leaving(blocks - 1),
            }),
            Command::Leave(block) => {
                self.step(|metrics| &mut metrics.leaves)?;
                Ok(Flow::Leaving(block.get()))
            }
        }
    }
}

/// The index of an array that a number is: the number itself, or nothing
/// for a number below zero, which is outside every array.
fn key<N: Arithmetic>(index: &N::Value) -> Option<Natural> {
    let (negative, magnitude) = N::sign_and_magnitude(index);
    (!negative).then_some(magnitude)
}
