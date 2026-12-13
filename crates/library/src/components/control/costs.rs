//! What the programs of the family cost, as its documentation tables them.

use std::fmt;

use lambda_reduce::{Fuel, MachineOptions};
use lambda_term::TermId;

use super::generate::tiny;
use super::imperative::{
    self, Arithmetic, ArrayValue, Assignment, CompileOptions, ExecuteError, ExecuteOptions, Kind,
    SlotValue, StepLimit,
};
use super::machine::{self, Form, counter, stack};
use super::memory::COLLECTING;
use super::state::store::{StoreLayout, StoreValue, TupleTree};
use crate::StandardLibrary;
use crate::components::text::token::TokenId;
use crate::cost::CostError;
use crate::encoding::Encoding;
use crate::library::{Library, NormalizeError};
use crate::number::Natural;
use crate::typed::number::{Binary, Signed};
use crate::typed::{List, Optional, Token, Unary};

/// What one run of a program as a term costs.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RunCost {
    /// Its beta-steps, on the default machine.
    pub beta_steps: u64,
    /// The most objects that survive a collection, on a machine that
    /// collects whenever its heap has doubled: the memory the run keeps.
    pub peak_survivors: usize,
}

/// What a program of the imperative language costs, run natively and as
/// a term compiled either way.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ProgramCost {
    /// The program and what it is started on.
    pub program: &'static str,
    /// The steps of its native run: assignments, tests and leaves.
    pub steps: u64,
    /// The run as a term, compiled with lazy assignment.
    pub lazy: RunCost,
    /// The run as a term, compiled with strict assignment.
    pub strict: RunCost,
}

/// What a program of one of the machines costs, run natively and as a
/// term in either form.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MachineCost {
    /// The program and what it is started on.
    pub program: &'static str,
    /// The instructions its native run carries out.
    pub instructions: u64,
    /// The run as a term, in the threaded form.
    pub threaded: RunCost,
    /// The run as a term, in the listed form.
    pub listed: RunCost,
}

/// What a run of a model's loop costs, natively and as a term with its
/// state forced every round or never.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GenerationCost {
    /// The model and the run.
    pub run: &'static str,
    /// The tokens its native loop generates.
    pub tokens: u64,
    /// The run as a term, its state forced every round.
    pub strict: RunCost,
    /// The run as a term, its state never forced.
    pub lazy: RunCost,
}

/// What the programs of the control family cost: those of the imperative
/// language, on natural numbers and on integers, those of the machines,
/// and runs of the loop of made-up models. The documentation of the family
/// includes them as tables, and a test holds the tables to what the
/// library measures.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ProgramCosts {
    /// The programs of the imperative language on binary numerals.
    pub natural: Vec<ProgramCost>,
    /// The same programs on signed integers.
    pub integer: Vec<ProgramCost>,
    /// The programs of the counter and the stack machine.
    pub machines: Vec<MachineCost>,
    /// Runs of the loop of made-up models.
    pub generations: Vec<GenerationCost>,
}

impl ProgramCosts {
    /// Measures every program of the tables.
    ///
    /// # Errors
    ///
    /// Fails if a run needs more than [`Fuel::DEFAULT`], or does not fit
    /// the machine.
    ///
    /// # Panics
    ///
    /// Panics if a program ends with another store as a term than
    /// natively, which the tests of the family rule out.
    pub fn standard() -> Result<Self, CostError> {
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let natural = imperative_costs::<Binary>(&mut library)?;
        let integer = imperative_costs::<Signed>(&mut library)?;
        let machines = machine_costs(&mut library)?;
        let generations = generation_costs(&mut library)?;
        Ok(Self { natural, integer, machines, generations })
    }
}

/// The values of a start store, as natural numbers.
fn values<V: From<Natural>>(values: &[u64]) -> Vec<V> {
    values.iter().map(|&value| V::from(Natural::from(value))).collect()
}

/// Every program of the imperative language in the tables, on the numbers
/// of `N`.
fn imperative_costs<N: Arithmetic>(library: &mut Library) -> Result<Vec<ProgramCost>, CostError> {
    use imperative::programs;
    let cases: [(&'static str, imperative::Program<N, TupleTree>, &[u64]); 7] = [
        ("factorial of 20", programs::factorial(), &[20, 0]),
        ("gcd of 832040 and 514229", programs::greatest_common_divisor(), &[832_040, 514_229, 0]),
        ("Collatz steps of 27", programs::collatz_steps(), &[27, 0]),
        ("Collatz steps of 27, by division", programs::collatz_steps_by_division(), &[27, 0]),
        ("sum of squares to 1000", programs::sum_of_squares(), &[1000, 0, 0]),
        ("primes below 100", programs::primes_below(), &[100, 0, 0, 0]),
        ("primes below 1000, by the sieve", programs::sieve(), &[1000, 0, 0, 0]),
    ];
    let mut costs = Vec::with_capacity(cases.len());
    for (name, program, start) in cases {
        // The numbers in order, and every array without elements.
        let mut numbers = values(start).into_iter();
        let start = program
            .kinds()
            .iter()
            .map(|kind| match kind {
                Kind::Number => SlotValue::Number(numbers.next().expect("a value a number")),
                Kind::Array => SlotValue::Array(ArrayValue::new()),
            })
            .collect();
        let start = StoreValue::new(*program.layout(), start).expect("a value a variable");
        let native = imperative::interpret(&program, &start, StepLimit::DEFAULT)
            .expect("the programs of the tables end");
        // A run as a term, and again on a machine that collects at every
        // chance, which sees the most objects that survive: both read the
        // arrays of the end store out.
        let mut execute = |assignment, machine| -> Result<_, CostError> {
            let options = ExecuteOptions { compile: CompileOptions { assignment }, machine };
            match imperative::execute_with(&program, library, &start, Fuel::DEFAULT, options) {
                Ok(execution) => Ok(execution),
                Err(ExecuteError::Run(error)) => Err(cost_error(error)),
                Err(error) => panic!("{name}: {error}"),
            }
        };
        let mut cost = |assignment| -> Result<RunCost, CostError> {
            let execution = execute(assignment, MachineOptions::DEFAULT)?;
            assert_eq!(execution.store, native.store, "{name} ends alike either way");
            let peak_survivors = execute(assignment, COLLECTING)?.metrics.peak_survivors;
            Ok(RunCost { beta_steps: execution.metrics.beta_steps, peak_survivors })
        };
        let lazy = cost(Assignment::Lazy)?;
        let strict = cost(Assignment::Strict)?;
        costs.push(ProgramCost { program: name, steps: native.metrics.steps(), lazy, strict });
    }
    Ok(costs)
}

/// Every program of the machines in the tables.
fn machine_costs(library: &mut Library) -> Result<Vec<MachineCost>, CostError> {
    let mut costs = Vec::new();
    let counters: [(&'static str, counter::Program<TupleTree>, &[u64]); 2] = [
        ("counter: add 300 to 0", counter::programs::add(), &[300, 0]),
        ("counter: multiply 30 by 30", counter::programs::multiply(), &[30, 30, 0, 0]),
    ];
    for (name, program, start) in counters {
        let start = StoreValue::new(*program.layout(), start.to_vec()).expect("a register each");
        let native = counter::run(&program, &start, StepLimit::DEFAULT).expect("it halts");
        let mut cost = |form| -> Result<RunCost, CostError> {
            let options = machine::CompileOptions { form };
            let compiled = counter::compile_with(&program, library, options)
                .expect("the standard library has every component");
            let term = applied::<Unary, _>(library, compiled.term(), &start);
            run_cost(library, term)
        };
        let threaded = cost(Form::Threaded)?;
        let listed = cost(Form::Listed)?;
        costs.push(MachineCost { program: name, instructions: native.executed, threaded, listed });
    }
    let stacks: [(&'static str, stack::Program<Binary, TupleTree>, &[u64]); 2] = [
        ("stack: count down from 3000", stack::programs::countdown(), &[3000]),
        ("stack: the factorial of 20", stack::programs::factorial(), &[20, 0]),
    ];
    for (name, program, start) in stacks {
        let start = StoreValue::new(*program.layout(), values(start)).expect("a value a variable");
        let native = stack::run(&program, &start, StepLimit::DEFAULT).expect("it halts");
        let mut cost = |form| -> Result<RunCost, CostError> {
            let options = machine::CompileOptions { form };
            let compiled = stack::compile_with(&program, library, options)
                .expect("the standard library has every component");
            let term = applied::<Binary, _>(library, compiled.term(), &start);
            run_cost(library, term)
        };
        let threaded = cost(Form::Threaded)?;
        let listed = cost(Form::Listed)?;
        costs.push(MachineCost { program: name, instructions: native.executed, threaded, listed });
    }
    Ok(costs)
}

/// The runs of the loop in the tables: a flag negated every round, whose
/// unforced state is a chain of negations, and the tiny model of the
/// tests, to its count and to its end.
fn generation_costs(library: &mut Library) -> Result<Vec<GenerationCost>, CostError> {
    let table = tiny::table();
    let tiny_step = tiny::step(library);
    let table_term = tiny::Table::encode(&table, library.store_mut()).term();
    let tiny_step = library.store_mut().app(tiny_step, table_term);
    let negate = parsed(library, "λstate token. pair (not state) token");
    let [zero, one, three] = [0, 1, 3].map(TokenId::new);
    let tiny_run = |name, end| GenerationRun {
        name,
        forces: ["force_binary", "force_nothing"],
        step: tiny_step,
        choose: "model_llama_choose",
        count: 300,
        end,
        state: "binary_zero",
        token: one,
        native: tiny::generated(&table, 300, end, (zero, one)),
    };
    let runs = [
        GenerationRun {
            name: "a flag negated every round, 1000 tokens",
            forces: ["force_boolean", "force_nothing"],
            step: negate,
            choose: "λscores. scores",
            count: 1000,
            end: None,
            state: "true",
            token: zero,
            native: vec![zero; 1000],
        },
        tiny_run("the tiny model, 300 tokens", None),
        tiny_run("the tiny model, to its first token 3", Some(three)),
    ];
    let mut costs = Vec::with_capacity(runs.len());
    for run in runs {
        let mut cost = |force| -> Result<RunCost, CostError> {
            let term = run.term(library, force);
            let normal = library.normalize(term, Fuel::DEFAULT).map_err(cost_error)?;
            let tokens = <List<Token>>::decode(library.store(), normal.term);
            assert_eq!(tokens.as_ref(), Ok(&run.native), "{} generates alike either way", run.name);
            let peak_survivors = memory(library, term)?;
            Ok(RunCost { beta_steps: normal.metrics.beta_steps, peak_survivors })
        };
        let strict = cost(run.forces[0])?;
        let lazy = cost(run.forces[1])?;
        let tokens = u64::try_from(run.native.len()).expect("a small count");
        costs.push(GenerationCost { run: run.name, tokens, strict, lazy });
    }
    Ok(costs)
}

/// A run of the loop in the tables: its parts, the source of each but the
/// step's, and what its native loop generates.
struct GenerationRun {
    /// The model and the run.
    name: &'static str,
    /// The force of its state, and the force that forces nothing.
    forces: [&'static str; 2],
    /// The step.
    step: TermId,
    /// The choice.
    choose: &'static str,
    /// The most tokens it generates.
    count: u64,
    /// The token it ends at, if any.
    end: Option<TokenId>,
    /// The state it starts from.
    state: &'static str,
    /// The token it starts from.
    token: TokenId,
    /// The tokens it generates natively.
    native: Vec<TokenId>,
}

impl GenerationRun {
    /// The run as a term, its state under `force`.
    fn term(&self, library: &mut Library, force: &str) -> TermId {
        let generate = parsed(library, "generate_tokens");
        let [force, choose, state] =
            [force, self.choose, self.state].map(|source| parsed(library, source));
        let store = library.store_mut();
        let count = Binary::encode(&Natural::from(self.count), store).term();
        let end = <Optional<Token>>::encode(&self.end, store).term();
        let token = Token::encode(&self.token, store).term();
        store.app_many(generate, [force, self.step, choose, count, end, state, token])
    }
}

/// The term of `source`, which is written for the tables and parses.
fn parsed(library: &mut Library, source: &str) -> TermId {
    library.parse(source).unwrap_or_else(|error| panic!("{source}: {error}"))
}

/// `compiled` applied to the store of `start`, its values encoded as `E`.
fn applied<E: Encoding, L: StoreLayout>(
    library: &mut Library,
    compiled: TermId,
    start: &StoreValue<E::Value, L>,
) -> TermId {
    let store = library.store_mut();
    let values: Vec<_> =
        start.values().iter().map(|value| E::encode(value, store).term()).collect();
    let before = start.layout().construct_terms(&values, store).expect("a value a variable");
    store.app(compiled, before)
}

/// The beta-steps and the memory of reducing `term`.
fn run_cost(library: &mut Library, term: TermId) -> Result<RunCost, CostError> {
    let beta_steps = library.normalize(term, Fuel::DEFAULT).map_err(cost_error)?.metrics.beta_steps;
    Ok(RunCost { beta_steps, peak_survivors: memory(library, term)? })
}

/// The most objects that survive a collection while `term` is reduced.
fn memory(library: &mut Library, term: TermId) -> Result<usize, CostError> {
    let normalized = library.normalize_with(term, Fuel::DEFAULT, COLLECTING);
    Ok(normalized.map_err(cost_error)?.metrics.peak_survivors)
}

fn cost_error(error: NormalizeError) -> CostError {
    match error {
        NormalizeError::OutOfFuel(out_of_fuel) => CostError::OutOfFuel { fuel: out_of_fuel.fuel },
        NormalizeError::Machine(error) => CostError::Reduce(error.into()),
    }
}

/// The tables in Markdown, each after a sentence that says what it holds.
impl fmt::Display for ProgramCosts {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let languages = [("natural numbers", &self.natural), ("integers", &self.integer)];
        for (numbers, costs) in languages {
            writeln!(
                formatter,
                "The programs of the imperative language on {numbers}, in steps natively, and \
                 as terms in beta-steps and in objects kept:\n"
            )?;
            writeln!(
                formatter,
                "| program | steps | beta-steps, lazy | beta-steps, strict | memory, lazy | \
                 memory, strict |"
            )?;
            writeln!(formatter, "|---------|------:|-----:|-----:|-----:|-----:|")?;
            for cost in costs {
                writeln!(
                    formatter,
                    "| {} | {} | {} | {} | {} | {} |",
                    cost.program,
                    cost.steps,
                    cost.lazy.beta_steps,
                    cost.strict.beta_steps,
                    cost.lazy.peak_survivors,
                    cost.strict.peak_survivors
                )?;
            }
            writeln!(formatter)?;
        }
        writeln!(
            formatter,
            "The programs of the machines, natively in instructions carried out, and as terms \
             in beta-steps, with the beta-steps an instruction after them, and in objects \
             kept:\n"
        )?;
        writeln!(
            formatter,
            "| program | instructions | threaded | listed | memory, threaded | memory, listed |"
        )?;
        writeln!(formatter, "|---------|-------------:|-----:|-----:|-----:|-----:|")?;
        for cost in &self.machines {
            let per_instruction = |run: RunCost| run.beta_steps as f64 / cost.instructions as f64;
            writeln!(
                formatter,
                "| {} | {} | {} ({:.1}) | {} ({:.1}) | {} | {} |",
                cost.program,
                cost.instructions,
                cost.threaded.beta_steps,
                per_instruction(cost.threaded),
                cost.listed.beta_steps,
                per_instruction(cost.listed),
                cost.threaded.peak_survivors,
                cost.listed.peak_survivors
            )?;
        }
        writeln!(
            formatter,
            "\nThe loop of a model, on made-up models, natively in tokens generated, and as \
             terms in beta-steps, with the beta-steps a token after them, and in objects kept, \
             the state forced every round or never:\n"
        )?;
        writeln!(
            formatter,
            "| run | tokens | beta-steps, strict | beta-steps, lazy | memory, strict | memory, \
             lazy |"
        )?;
        writeln!(formatter, "|-----|-------:|-----:|-----:|-----:|-----:|")?;
        for cost in &self.generations {
            let per_token = |run: RunCost| run.beta_steps as f64 / cost.tokens as f64;
            writeln!(
                formatter,
                "| {} | {} | {} ({:.1}) | {} ({:.1}) | {} | {} |",
                cost.run,
                cost.tokens,
                cost.strict.beta_steps,
                per_token(cost.strict),
                cost.lazy.beta_steps,
                per_token(cost.lazy),
                cost.strict.peak_survivors,
                cost.lazy.peak_survivors
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_costs_of_the_programs_are_those_in_the_documentation() {
        assert_eq!(
            ProgramCosts::standard().unwrap().to_string(),
            include_str!("costs.md"),
            "regenerate with `cargo run -p lambda-library --example cost_table control-programs > \
             crates/library/src/components/control/costs.md` and say why the numbers moved"
        );
    }
}
