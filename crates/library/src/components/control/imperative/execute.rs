//! A program run as a term on the machine, from a store of values to a
//! store of values.

use std::fmt;

use lambda_reduce::{Fuel, MachineMetrics, MachineOptions};
use lambda_term::TermId;

use super::Imperatives;
use super::arithmetic::Arithmetic;
use super::compile::{CompileOptions, compile_with};
use super::syntax::Program;
use super::value::{ArrayValue, Kind, SlotValue};
use crate::components::control::state::store::{StoreLayout, StoreValue, Variable};
use crate::components::{ComponentGroup, Pairs, Tries};
use crate::encoding::Encoding;
use crate::library::{EvaluateError, Library, LoadError, NormalizeError};
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{List, Trie, Typed};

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
    pub store: StoreValue<SlotValue<V>, L>,
    /// What the machine spent on the run and on reading out its arrays,
    /// the reading back of the normal form left out.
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
    start: &StoreValue<SlotValue<N::Value>, L>,
    fuel: Fuel,
) -> Result<Execution<N::Value, L>, ExecuteError> {
    execute_with(program, library, start, fuel, ExecuteOptions::DEFAULT)
}

/// The program [compiled](compile_with), applied to the store of `start`
/// and reduced to its normal form on the machine, and that store read back
/// a variable at a time: what [`interpret`](super::interpret) computes
/// natively, computed by the term.
///
/// A store that holds an array has no normal form, since the trie of the
/// array has none, so every array of the end store is first read out to
/// the list of its elements below its length, by the term
/// (`imperative_elements`) and in the same reduction: the metrics count
/// that reading too, as many lookups as the arrays are long.
///
/// # Errors
///
/// Fails if `library` lacks a component of the program, if the run needs
/// more than `fuel` beta-steps, and if a variable of the end store, read
/// with as much fuel again, is not what the program declares it to hold,
/// which a compiled program never leaves.
///
/// # Panics
///
/// Panics if the store is of another layout than the program's, or a
/// variable holds a number where the program declares an array or the
/// reverse.
pub fn execute_with<N: Arithmetic, L: StoreLayout>(
    program: &Program<N, L>,
    library: &mut Library,
    start: &StoreValue<SlotValue<N::Value>, L>,
    fuel: Fuel,
    options: ExecuteOptions,
) -> Result<Execution<N::Value, L>, ExecuteError> {
    let layout = program.layout();
    let run = applied_with(program, library, start, options.compile).map_err(ExecuteError::Load)?;
    let run = read_out(program, library, run).map_err(ExecuteError::Load)?;
    let normalized =
        library.normalize_with(run, fuel, options.machine).map_err(ExecuteError::Run)?;
    let mut values = Vec::with_capacity(layout.variables());
    for (position, kind) in program.kinds().iter().enumerate() {
        let variable = Variable::new(position);
        let store = library.store_mut();
        let getter = layout.getter(variable, store).expect("a variable of the layout");
        let read = store.app(getter, normalized.term);
        let value = match kind {
            Kind::Number => library.evaluate::<N>(Typed::assume(read), fuel).map(SlotValue::Number),
            Kind::Array => library
                .evaluate::<List<N>>(Typed::assume(read), fuel)
                .map(|elements| SlotValue::Array(ArrayValue::from_elements(elements))),
        };
        values.push(value.map_err(|error| ExecuteError::Read { variable, error })?);
    }
    let store = StoreValue::new(layout.clone(), values).expect("a value for every variable");
    Ok(Execution { store, metrics: normalized.metrics })
}

/// `(λend. set_a (imperative_elements (get_a end)) … end) run`, for every
/// array `a` of the program: the end store with every array read out to
/// the list of its elements, or `run` itself if the program has no arrays.
fn read_out<N: Arithmetic, L: StoreLayout>(
    program: &Program<N, L>,
    library: &mut Library,
    run: TermId,
) -> Result<TermId, LoadError> {
    if program.arrays().next().is_none() {
        return Ok(run);
    }
    let elements = Imperatives::bind(library)?.elements::<N>().term().term();
    let layout = program.layout();
    let store = library.store_mut();
    let end = store.var(lambda_term::Index::ZERO);
    let mut read = end;
    for array in program.arrays() {
        let get = layout.getter(array, store).expect("an array of the layout");
        let set = layout.setter(array, store).expect("an array of the layout");
        let array = store.app(get, end);
        let list = store.app(elements, array);
        read = store.app_many(set, [list, read]);
    }
    let read = store.abs(read);
    Ok(store.app(read, run))
}

/// [`applied_with`] with the [default options](CompileOptions::DEFAULT).
///
/// # Errors
///
/// Fails where [`applied_with`] does.
///
/// # Panics
///
/// Panics if the store is of another layout than the program's.
pub fn applied<N: Arithmetic, L: StoreLayout>(
    program: &Program<N, L>,
    library: &mut Library,
    start: &StoreValue<SlotValue<N::Value>, L>,
) -> Result<TermId, LoadError> {
    applied_with(program, library, start, CompileOptions::DEFAULT)
}

/// The program [compiled](compile_with) and applied to the store of
/// `start`: the closed term whose normal form is the store the program
/// ends with, which [`execute_with`] reduces.
///
/// ```
/// use lambda_library::StandardLibrary;
/// use lambda_library::components::control::imperative::{applied, execute, text};
/// use lambda_library::number::Natural;
/// use lambda_library::typed::number::Binary;
/// use lambda_reduce::Fuel;
///
/// let StandardLibrary { mut library, .. } = StandardLibrary::new();
/// let program = text::parse::<Binary>("variables a, b\nb := a * a")?;
/// let start = program.start([("a", Natural::from(7_u64))])?;
/// let run = applied(program.program(), &mut library, &start)?;
/// let normalized = library.normalize(run, Fuel::DEFAULT)?;
/// // Executing the program reduces the same term, and reads its store.
/// let executed = execute(program.program(), &mut library, &start, Fuel::DEFAULT)?;
/// assert_eq!(normalized.metrics, executed.metrics);
/// assert_eq!(executed.store.values(), [Natural::from(7_u64).into(), Natural::from(49_u64).into()]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Fails if `library` lacks a component of the program.
///
/// # Panics
///
/// Panics if the store is of another layout than the program's.
pub fn applied_with<N: Arithmetic, L: StoreLayout>(
    program: &Program<N, L>,
    library: &mut Library,
    start: &StoreValue<SlotValue<N::Value>, L>,
    options: CompileOptions,
) -> Result<TermId, LoadError> {
    let layout = program.layout();
    assert_eq!(start.layout(), layout, "a store of the program's layout");
    assert!(
        start.values().iter().map(SlotValue::kind).eq(program.kinds().iter().copied()),
        "a store whose variables hold what the program declares"
    );
    let compiled = compile_with(program, library, options)?;
    let mut values = Vec::with_capacity(layout.variables());
    for value in start.values() {
        values.push(match value {
            SlotValue::Number(number) => N::encode(number, library.store_mut()).term(),
            SlotValue::Array(array) => encode_array::<N>(array, library)?,
        });
    }
    let store = library.store_mut();
    let before = layout.construct_terms(&values, store).expect("a value for every variable");
    Ok(store.app(compiled.term(), before))
}

/// The most indices past the elements given that the list an array is
/// made from may hold: an array no sparser than this is made from the list
/// of all its elements, which a lookup splits along its way, and a sparser
/// one from its elements written one at a time.
const SPARSE_INDICES: u64 = 64;

/// The term of an array: `pair (trie_from_list zero elements) length`, or
/// with the elements written one at a time into `trie_constant zero` if the
/// array is sparse.
fn encode_array<N: Arithmetic>(
    array: &ArrayValue<N::Value>,
    library: &mut Library,
) -> Result<TermId, LoadError> {
    let tries = Tries::bind(library)?;
    let pair = Pairs::bind(library)?.pair::<Trie<N>, Binary>().term().term();
    let zero = N::Value::from(Natural::zero());
    let written = u64::try_from(array.written().count()).unwrap_or(u64::MAX);
    let span =
        array.written().next_back().map_or_else(Natural::zero, |(index, _)| index.successor());
    let most = written.saturating_mul(2).saturating_add(SPARSE_INDICES);
    let dense = u64::try_from(&span).is_ok_and(|span| span <= most);
    let store = library.store_mut();
    let zero = N::encode(&zero, store).term();
    let trie = if dense {
        let span = usize::try_from(&span).expect("a dense array spans no more than its elements");
        let elements: Vec<N::Value> = array.elements().take(span).collect();
        let list = <List<N>>::encode(&elements, store).term();
        store.app_many(tries.from_list::<N>().term().term(), [zero, list])
    } else {
        let set = tries.set_strict::<N>().term().term();
        let mut trie = store.app(tries.constant::<N>().term().term(), zero);
        for (index, element) in array.written() {
            let key = Binary::encode(index, store).term();
            let element = N::encode(element, store).term();
            trie = store.app_many(set, [key, element, trie]);
        }
        trie
    };
    let length = Binary::encode(array.length(), store).term();
    Ok(store.app_many(pair, [trie, length]))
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
