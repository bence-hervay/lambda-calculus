//! The fast engine: a call-by-need abstract machine that computes full
//! normal forms.
//!
//! # How it works
//!
//! A term is compiled once into a small instruction set. The machine then
//! runs in two alternating modes:
//!
//! * **Evaluation** takes code and an environment to weak head normal form,
//!   in the manner of a lazy Krivine machine. Arguments are not evaluated
//!   when they are passed; they are suspended as *thunks*, evaluated the
//!   first time their value is needed, and overwritten with the result, so
//!   that every argument is evaluated at most once however often it is used.
//! * **Read-back** turns a weak head normal form into a full normal form. An
//!   abstraction is entered by binding its variable to a fresh *neutral*
//!   value, one that can never be replaced, and evaluating the body; a
//!   neutral value applied to arguments is read back argument by argument.
//!   The normal form is written straight into the term store.
//!
//! Both modes keep their pending work on an explicit stack, so the host
//! stack stays flat, and memory is reclaimed by a copying collector. A
//! closure or suspended computation refers to every binding in scope where
//! it was made, but keeps through a collection only those its code can
//! look up: a value that has been replaced, or a counter a loop has passed
//! on, is not held by what was made beside it.
//!
//! Closed subterms mean the same thing wherever they occur, so the machine
//! keeps one thunk for each: a closed abstraction is a constant that is never
//! copied, and a closed application is a computation that runs at most once
//! (if [`MachineOptions::share_closed_subterms`] is on). Such a shared
//! computation is kept only for as long as code that can still run refers to
//! it, so that a finished loop does not hold on to everything it unfolded.
//! A constant that leads to no computation is kept only while its thunk is
//! in use or carries the normal form found for it; otherwise its thunk is
//! made again, at no cost in beta-steps, when it is next mentioned. A list
//! written out in the program is thus dropped cell by cell as a walk passes
//! it, like a list the program builds.
//!
//! # Guarantees
//!
//! * The result is the beta-normal form, for every term that has one: the
//!   machine reduces in an order that, like normal order, never evaluates
//!   something that is not needed.
//! * No beta-step is ever performed twice on a shared argument.
//! * At any moment the machine's state decodes to the term it has reached
//!   ([`Machine::snapshot`]), so a run can be paused, inspected and resumed.

mod capacity;
mod chunked;
mod code;
mod collection;
mod error;
mod frame;
mod heap;
mod metrics;
mod options;
mod run;
mod snapshot;
#[cfg(test)]
mod tests;

use std::fmt;

use lambda_term::operations::Shifter;
use lambda_term::{Depth, Index, StoreId, TermId, TermStore};

use self::capacity::Capacity;
use self::code::{Code, CodeId, FreeVariableTable, GlobalId};
use self::collection::Tracing;
pub use self::error::MachineError;
use self::frame::Frame;
use self::heap::{Environment, Heap, Spine, ThunkId, Value};
pub use self::metrics::MachineMetrics;
pub use self::options::{CollectionPolicy, MachineOptions};
use self::snapshot::Decoder;
pub use self::snapshot::Snapshot;
use crate::error::Error;
use crate::fuel::Fuel;
use crate::reduction::{Outcome, Reducer, Reduction};

/// What the machine is doing right now.
#[derive(Clone, Copy, Debug)]
enum Control {
    /// Evaluating code to weak head normal form.
    Evaluate { code: CodeId, environment: Environment },
    /// Holding a weak head normal form; the stack says what to do with it.
    Continue(Value),
    /// Reading a weak head normal form back into a full normal form.
    Normalize(Value),
    /// Holding a finished normal form; the stack says where it belongs.
    Rebuild(TermId),
    /// Done: this is the normal form of the whole term.
    Halted(TermId),
}

/// A machine loaded with one term.
pub struct Machine {
    /// The store the term came from, in which the normal form is built.
    store: StoreId,
    code: Code,
    heap: Heap,
    stack: Vec<Frame>,
    control: Control,
    /// The number of binders outside the term that its free variables
    /// refer to. Nothing in the machine stands for them: a variable that an
    /// environment does not bind is one of them, and which one follows from
    /// how far past the environment its index reaches.
    free_depth: Depth,
    /// The number of binders the machine is currently reading back under,
    /// those outside the term included.
    depth: Depth,
    /// The thunk of each shared closed subterm, once it has been referenced.
    globals: Vec<Option<ThunkId>>,
    /// The shared closed subterms that have a thunk, in no particular
    /// order: what a collection has to go through, instead of all there are.
    created_globals: Vec<GlobalId>,
    /// What the collector's tracing of globals keeps between collections.
    tracing: Tracing,
    /// The free variables of the code, as far as collections have needed
    /// them.
    free_variables: FreeVariableTable,
    shifter: Shifter,
    /// What decoding a snapshot keeps between snapshots.
    decoder: Decoder,
    options: MachineOptions,
    capacity: Capacity,
    /// The heap size at which the next collection happens.
    collection_threshold: usize,
    metrics: MachineMetrics,
}

impl Machine {
    /// Compiles `term` and prepares to normalise it.
    ///
    /// The term may have free variables; they are treated like variables
    /// bound outside the term and come out unchanged in the normal form.
    /// The binders they refer to cost the machine nothing, however far out
    /// they are: its memory is in proportion to the size of the term as a
    /// graph, and then to what the run allocates.
    ///
    /// # Errors
    ///
    /// Returns [`MachineError::TooManyBinders`] if the free depth of the term
    /// is more than 2^29, and [`MachineError::ProgramTooLarge`] if it
    /// compiles to more than 2^29 instructions (one for every distinct
    /// subterm, and one more for every closed application that is shared).
    /// Both are found by measuring the term as a graph, before anything is
    /// built in proportion to what was measured. The machine numbers the
    /// binders it works under, those outside the term and those it enters
    /// while reading back, in 29 bits; [`run`](Self::run) reports it if
    /// reading back takes it past that number.
    pub fn new(
        store: &TermStore,
        term: TermId,
        options: MachineOptions,
    ) -> Result<Self, MachineError> {
        Self::with_capacity(store, term, options, Capacity::REPRESENTABLE)
    }

    /// [`new`](Self::new), for a machine that has room for `capacity` only:
    /// the limits of the errors are those of the capacity.
    pub(crate) fn with_capacity(
        store: &TermStore,
        term: TermId,
        options: MachineOptions,
        capacity: Capacity,
    ) -> Result<Self, MachineError> {
        let free_depth = store.free_depth(term);
        if free_depth.get() > capacity.levels {
            return Err(MachineError::TooManyBinders {
                free: free_depth,
                entered: Depth::ZERO,
                limit: Depth::new(capacity.levels),
            });
        }
        let (code, entry) =
            code::compile(store, term, options.share_closed_subterms, capacity.instructions)?;
        Ok(Self {
            store: store.identity(),
            globals: vec![None; code.global_count()],
            created_globals: Vec::new(),
            tracing: Tracing::default(),
            free_variables: FreeVariableTable::default(),
            code,
            heap: Heap::new(),
            stack: Vec::new(),
            control: Control::Evaluate { code: entry, environment: Environment::EMPTY },
            free_depth,
            depth: free_depth,
            shifter: Shifter::new(),
            decoder: Decoder::default(),
            options,
            capacity,
            collection_threshold: options.collection.next_threshold(0),
            metrics: MachineMetrics::default(),
        })
    }

    /// The normal form, once [`run`](Self::run) has returned
    /// [`Outcome::Finished`].
    #[must_use]
    pub fn result(&self) -> Option<TermId> {
        match self.control {
            Control::Halted(term) => Some(term),
            _ => None,
        }
    }

    /// What the machine has done so far, over all calls of
    /// [`run`](Self::run).
    #[must_use]
    pub fn metrics(&self) -> &MachineMetrics {
        &self.metrics
    }

    /// The value of a variable that no environment binds: one of the
    /// binders outside the term, `index` counted from the innermost of
    /// them. It is a head that nothing will ever be substituted for.
    fn free_variable(&self, index: Index) -> Value {
        let level = index
            .level_at(self.free_depth)
            .expect("the free variables of a term are within its free depth");
        Value::Neutral { level, spine: Spine::EMPTY }
    }

    /// The error for a binder that there is no number left for.
    fn too_many_binders(&self, depth: Depth) -> MachineError {
        MachineError::TooManyBinders {
            free: self.free_depth,
            entered: Depth::new(depth.get() - self.free_depth.get()),
            limit: Depth::new(self.capacity.levels),
        }
    }

    /// Checks that `store` is the store this machine was loaded from. The
    /// machine holds handles to terms of that store, which mean something
    /// else, or nothing, in any other.
    #[track_caller]
    fn assert_store(&self, store: &TermStore) {
        assert!(
            store.identity() == self.store,
            "a machine works in the store that its term came from"
        );
    }
}

/// A short account of where the machine stands: what it is doing, how far
/// it is into the normal form and what it has done. The code, heap and
/// stack can be millions of entries and are left out.
impl fmt::Debug for Machine {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let control = match self.control {
            Control::Evaluate { .. } => "Evaluate",
            Control::Continue(_) => "Continue",
            Control::Normalize(_) => "Normalize",
            Control::Rebuild(_) => "Rebuild",
            Control::Halted(_) => "Halted",
        };
        formatter
            .debug_struct("Machine")
            .field("control", &format_args!("{control}"))
            .field("free_depth", &self.free_depth)
            .field("depth", &self.depth)
            .field("stack", &self.stack.len())
            .field("heap", &self.heap.objects())
            .field("options", &self.options)
            .field("metrics", &self.metrics)
            .finish_non_exhaustive()
    }
}

/// Normalises terms with a fresh [`Machine`] each.
///
/// A run that runs out of fuel hands back the machine, paused: its
/// [`snapshot`](Machine::snapshot) is the term it reached, and
/// [`run`](Machine::run) goes on from there. Nothing is spent on either
/// unless the caller asks.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Normalizer {
    /// The options every machine is created with.
    pub options: MachineOptions,
}

impl Normalizer {
    /// A normalizer whose machines are created with `options`.
    #[must_use]
    pub const fn new(options: MachineOptions) -> Self {
        Self { options }
    }
}

impl Reducer for Normalizer {
    type Metrics = MachineMetrics;
    type Paused = Machine;

    fn reduce(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        fuel: Fuel,
    ) -> Result<Reduction<MachineMetrics, Machine>, Error> {
        Ok(normalize_with(store, term, fuel, self.options)?)
    }
}

/// Normalises `term` with the [default options](MachineOptions::DEFAULT).
///
/// # Errors
///
/// Returns a [`MachineError`] where [`Machine::new`] and [`Machine::run`]
/// do.
pub fn normalize(
    store: &mut TermStore,
    term: TermId,
    fuel: Fuel,
) -> Result<Reduction<MachineMetrics, Machine>, MachineError> {
    normalize_with(store, term, fuel, MachineOptions::DEFAULT)
}

/// Normalises `term` with a machine made with `options`.
///
/// # Errors
///
/// Returns a [`MachineError`] where [`Machine::new`] and [`Machine::run`]
/// do.
pub fn normalize_with(
    store: &mut TermStore,
    term: TermId,
    fuel: Fuel,
    options: MachineOptions,
) -> Result<Reduction<MachineMetrics, Machine>, MachineError> {
    let mut machine = Machine::new(store, term, options)?;
    let ran = machine.run(store, fuel)?;
    let metrics = *machine.metrics();
    let outcome = match ran {
        Outcome::Finished(term) => Outcome::Finished(term),
        Outcome::OutOfFuel(()) => Outcome::OutOfFuel(machine),
    };
    Ok(Reduction { outcome, metrics })
}
