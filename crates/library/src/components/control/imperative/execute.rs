//! A program run as a term on the machine, from a store of values to a
//! store of values.

use std::fmt;

use lambda_reduce::{Fuel, MachineMetrics, MachineOptions};

use super::arithmetic::Arithmetic;
use super::compile::{CompileOptions, compile_with};
use super::syntax::Program;
use crate::components::control::state::store::{StoreLayout, StoreValue, Variable};
use crate::library::{EvaluateError, Library, LoadError, NormalizeError};
use crate::typed::Typed;

/// How a program is executed: how it is compiled, and the machine it runs
/// on.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ExecuteOptions {
    /// How the program is compiled.
    pub compile: CompileOptions,
    /// How the machine runs it.
    pub machine: MachineOptions,
}

impl ExecuteOptions {
    /// The default compilation on the default machine.
    pub const DEFAULT: Self =
        Self { compile: CompileOptions::DEFAULT, machine: MachineOptions::DEFAULT };
}

/// What a program ended with as a term, and what the machine spent on it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Execution<V, L> {
    /// The store the program ended with, read back from its normal form.
    pub store: StoreValue<V, L>,
    /// What the machine spent on the run, the reading back left out.
    pub metrics: MachineMetrics,
}

/// [`execute_with`] with the [default options](ExecuteOptions::DEFAULT).
///
/// # Errors
///
/// Fails where [`execute_with`] does.
///
/// # Panics
///
/// Panics if the store is of another layout than the program's.
pub fn execute<N: Arithmetic, L: StoreLayout>(
    program: &Program<N, L>,
    library: &mut Library,
    start: &StoreValue<N::Value, L>,
    fuel: Fuel,
) -> Result<Execution<N::Value, L>, ExecuteError> {
    execute_with(program, library, start, fuel, ExecuteOptions::DEFAULT)
}

/// The program [compiled](compile_with), applied to the store of `start`
/// and reduced to its normal form on the machine, and that store read back
/// a variable at a time: what [`interpret`](super::interpret) computes
/// natively, computed by the term.
///
/// # Errors
///
/// Fails if `library` lacks a component of the program, if the run needs
/// more than `fuel` beta-steps, and if a variable of the end store, read
/// with as much fuel again, is no value of the arithmetic, which a
/// compiled program never leaves.
///
/// # Panics
///
/// Panics if the store is of another layout than the program's.
pub fn execute_with<N: Arithmetic, L: StoreLayout>(
    program: &Program<N, L>,
    library: &mut Library,
    start: &StoreValue<N::Value, L>,
    fuel: Fuel,
    options: ExecuteOptions,
) -> Result<Execution<N::Value, L>, ExecuteError> {
    let layout = program.layout();
    assert_eq!(start.layout(), layout, "a store of the program's layout");
    let compiled = compile_with(program, library, options.compile).map_err(ExecuteError::Load)?;
    let store = library.store_mut();
    let values: Vec<_> =
        start.values().iter().map(|value| N::encode(value, store).term()).collect();
    let before = layout.construct_terms(&values, store).expect("a value for every variable");
    let run = store.app(compiled.term(), before);
    let normalized =
        library.normalize_with(run, fuel, options.machine).map_err(ExecuteError::Run)?;
    let mut values = Vec::with_capacity(layout.variables());
    for position in 0..layout.variables() {
        let variable = Variable::new(position);
        let store = library.store_mut();
        let getter = layout.getter(variable, store).expect("a variable of the layout");
        let read = store.app(getter, normalized.term);
        let value = library
            .evaluate::<N>(Typed::assume(read), fuel)
            .map_err(|error| ExecuteError::Read { variable, error })?;
        values.push(value);
    }
    let store = StoreValue::new(layout.clone(), values).expect("a value for every variable");
    Ok(Execution { store, metrics: normalized.metrics })
}

/// Why a program did not run to an end as a term.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ExecuteError {
    /// The library lacks a component the program is built of.
    Load(LoadError),
    /// The machine did not reach the end of the run.
    Run(NormalizeError),
    /// A variable of the end store is no value of the arithmetic.
    Read {
        /// The variable.
        variable: Variable,
        /// What reading it found.
        error: EvaluateError,
    },
}

impl fmt::Display for ExecuteError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Load(error) => write!(formatter, "{error}"),
            Self::Run(error) => write!(formatter, "the program as a term: {error}"),
            Self::Read { variable, error } => {
                write!(
                    formatter,
                    "reading variable {} of the end store: {error}",
                    variable.position()
                )
            }
        }
    }
}

impl std::error::Error for ExecuteError {}
