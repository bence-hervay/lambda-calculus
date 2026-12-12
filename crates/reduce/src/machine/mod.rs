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
//! stack stays flat, and memory is reclaimed by a copying collector.
//!
//! Closed subterms mean the same thing wherever they occur, so the machine
//! keeps one thunk for each: a closed abstraction is a constant that is never
//! copied, and a closed application is a computation that runs at most once
//! (if [`MachineConfig::share_closed_subterms`] is on). Such a shared
//! computation is kept only for as long as code that can still run refers to
//! it, so that a finished loop does not hold on to everything it unfolded.
//!
//! # Guarantees
//!
//! * The result is the beta-normal form, for every term that has one: the
//!   machine reduces in an order that, like normal order, never evaluates
//!   something that is not needed.
//! * No beta-step is ever performed twice on a shared argument.
//! * At any moment the machine's state decodes to the term it has reached
//!   ([`Machine::snapshot`]), so a run can be paused, inspected and resumed.

mod code;
mod collection;
mod config;
mod frame;
mod heap;
mod metrics;
mod run;
mod snapshot;
#[cfg(test)]
mod tests;

use lambda_term::operations::Shifter;
use lambda_term::{Depth, TermId, TermStore};

use self::code::{Code, CodeId, GlobalId};
use self::collection::Tracing;
pub use self::config::{CollectionPolicy, MachineConfig};
use self::frame::Frame;
use self::heap::{Environment, Heap, Spine, ThunkId, ThunkState, Value};
pub use self::metrics::MachineMetrics;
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
    code: Code,
    heap: Heap,
    stack: Vec<Frame>,
    control: Control,
    /// The number of binders the machine is currently reading back under.
    depth: Depth,
    /// The thunk of each shared closed subterm, once it has been referenced.
    globals: Vec<Option<ThunkId>>,
    /// The shared closed subterms that have a thunk, in no particular
    /// order: what a collection has to go through, instead of all there are.
    created_globals: Vec<GlobalId>,
    /// What the collector's tracing of globals keeps between collections.
    tracing: Tracing,
    shifter: Shifter,
    config: MachineConfig,
    /// The heap size at which the next collection happens.
    collection_threshold: usize,
    metrics: MachineMetrics,
}

impl Machine {
    /// Compiles `term` and prepares to normalise it.
    ///
    /// The term may have free variables; they are treated like variables
    /// bound outside the term and come out unchanged in the normal form.
    ///
    /// The machine represents every binder the term is taken to stand
    /// under, used or not: a machine costs memory in proportion to the free
    /// depth of its term, 24 bytes a binder, as well as to the term's size.
    /// A lone variable with a large index is a small term and an expensive
    /// one.
    ///
    /// # Panics
    ///
    /// Panics if the free depth of the term is 2^29 or more. The machine
    /// numbers the binders it works under, those outside the term and those
    /// it enters while reading back, in 29 bits; [`run`](Self::run) panics
    /// if reading back takes it past that number.
    #[must_use]
    pub fn new(store: &TermStore, term: TermId, config: MachineConfig) -> Self {
        let depth = store.free_depth(term);
        assert!(
            depth.get() < CodeId::LIMIT,
            "the machine numbers at most 2^29 binders, and the term's free variables refer to {}",
            depth.get()
        );
        let (code, entry) = code::compile(store, term, config.share_closed_subterms);
        let mut heap = Heap::new();
        let mut environment = Environment::EMPTY;
        for level in 0..depth.get() {
            let level = Depth::new(level).next_level();
            let free = Value::Neutral { level, spine: Spine::EMPTY };
            let free = heap.allocate(ThunkState::Evaluated(free));
            environment = heap.bind(environment, free);
        }
        Self {
            globals: vec![None; code.global_count()],
            created_globals: Vec::new(),
            tracing: Tracing::default(),
            code,
            heap,
            stack: Vec::new(),
            control: Control::Evaluate { code: entry, environment },
            depth,
            shifter: Shifter::new(),
            config,
            collection_threshold: config.collection.next_threshold(0),
            metrics: MachineMetrics::default(),
        }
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
}

/// Normalises terms with a fresh [`Machine`] each, and so panics where
/// [`Machine::new`] does.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Normalizer {
    /// The configuration every machine is created with.
    pub config: MachineConfig,
}

impl Reducer for Normalizer {
    type Metrics = MachineMetrics;

    fn reduce(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        fuel: Fuel,
    ) -> Reduction<MachineMetrics> {
        let mut machine = Machine::new(store, term, self.config);
        let outcome = machine.run(store, fuel);
        let term = match outcome {
            Outcome::Finished => machine.result().expect("a finished machine has a result"),
            Outcome::OutOfFuel => machine.snapshot(store),
        };
        Reduction { term, outcome, metrics: *machine.metrics() }
    }
}

/// Normalises `term` with the default configuration.
///
/// # Panics
///
/// Panics where [`Machine::new`] does.
pub fn normalize(store: &mut TermStore, term: TermId, fuel: Fuel) -> Reduction<MachineMetrics> {
    Normalizer::default().reduce(store, term, fuel)
}
