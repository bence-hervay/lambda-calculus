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
//! A thunk keeps the normal form it was read back to, so a value read back
//! once is not read back again. Wanted under a different number of binders,
//! the normal form is moved there, its variables bound outside it
//! renumbered; and what every subterm became under every number of binders,
//! moved by every amount, is remembered for the rest of the run, so no move
//! is made twice.
//!
//! Fuel bounds evaluation; read-back is bounded on its own. It counts a step
//! for every transition it makes, one more for each argument of a neutral
//! value taken apart, and one for each node a move builds
//! ([`MachineMetrics::read_back_steps`]), and a run is given a
//! [`ReadBackLimit`] on them beside its fuel. Every step builds at most one
//! node, so the limit bounds the time read-back takes and the store's
//! growth together, even where a normal form whose graph is small is a
//! tree too large to ever be written out.
//!
//! Both modes keep their pending work on an explicit stack, so the host
//! stack stays flat, and memory is reclaimed by a copying collector, which
//! can collect, between collections of the whole heap, the objects made
//! since the last collection alone ([`CollectionPolicy`]). A
//! closure or suspended computation refers to every binding in scope where
//! it was made, but keeps through a collection only those its code can
//! look up: a value that has been replaced, or a counter a loop has passed
//! on, is not held by what was made beside it.
//!
//! Closed subterms mean the same thing wherever they occur, so the machine
//! keeps one thunk for each: a closed abstraction is a constant that is never
//! copied, and a closed application is a computation that runs at most once
//! (if [`MachineOptions::share_closed_subterms`] is on). Such a shared
//! computation is kept only for as long as code that can still run can
//! start it, so that a finished loop does not hold on to everything it
//! unfolded; what a piece of code can start is found once, not at every
//! collection, so collecting costs nothing for the program around the code
//! that runs. A constant is kept only while its thunk is in use or carries
//! the normal form found for it; otherwise its thunk is made again, at no
//! cost in beta-steps, when it is next mentioned. A list written out in the
//! program, or the rows of a matrix, are thus dropped one by one as a walk
//! passes them, like a list the program builds.
//!
//! # Guarantees
//!
//! * The result is the beta-normal form, for every term that has one: the
//!   machine reduces in an order that, like normal order, never evaluates
//!   something that is not needed.
//! * No beta-step is ever performed twice on a shared argument.
//! * At any moment the machine's state decodes to the term it has reached
//!   ([`Machine::reduct`]), so a run can be paused, inspected and resumed.
//! * At any moment it also decodes to a term in proportion to the state,
//!   with the sharing kept as redexes ([`Machine::shared_form`]): the
//!   reduct once exactly those redexes are contracted. Without shared
//!   closed subterms, a machine resumed from it takes the beta-steps that
//!   were left and one for each of those redexes, unless it holds an
//!   abstraction as what was read back of it
//!   ([`SharedForm::abstractions_read_back`]). Taking either form changes
//!   nothing the machine counts.
//! * A run stopped by its fuel or by its limit on reading back, and resumed,
//!   ends with the term and the metrics of a run that was not stopped.
//! * A run adds no more nodes to the store than it counts steps of reading
//!   back, and a rerun in the same store counts the same and adds nothing.

mod capacity;
mod chunked;
mod code;
mod collection;
mod decode;
mod error;
mod frame;
mod heap;
mod metrics;
mod node_limit;
mod options;
mod read_back_limit;
mod reindex;
mod run;
mod session;
#[cfg(test)]
mod tests;

use std::fmt;

use lambda_term::{Depth, Index, NodeLimit, StoreId, TermId, TermStore};

use self::capacity::Capacity;
use self::code::{Code, CodeId, Compiler, FreeVariableTable, GlobalId, Program};
use self::collection::{Schedule, Tracing};
pub use self::decode::{
    BindingKind, Bindings, Contractor, CopiedValues, DecodingMemory, Reduct, SharedForm,
    SharedFormOptions,
};
use self::decode::{Decoder, Sharing};
pub use self::error::MachineError;
use self::frame::Frame;
use self::heap::{Environment, Heap, Spine, ThunkId, Value};
pub use self::metrics::MachineMetrics;
pub use self::node_limit::{DEFAULT_NODE_LIMIT, TooManyNodes};
pub use self::options::{CollectionPolicy, MachineOptions};
pub use self::read_back_limit::ReadBackLimit;
use self::reindex::Reindexer;
pub use self::session::{
    CompactionMetrics, CompactionPolicy, EnteringMetrics, RootId, Session, SessionError,
    SessionForm, SessionOptions, SessionSize,
};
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
    /// What compiling a term keeps for the next.
    compiler: Compiler,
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
    /// The thunks a [`Session`] holds on to between its runs, by root, and
    /// `None` for a root released; none in a machine of one term.
    roots: Vec<Option<ThunkId>>,
    /// The free variables of the code, as far as collections have needed
    /// them.
    free_variables: FreeVariableTable,
    /// What reusing normal forms at other depths has moved so far.
    reindexer: Reindexer,
    /// What decoding the machine's state keeps from one decoding to the next.
    decoder: Decoder,
    /// What decoding the shared form keeps from one decoding to the next.
    sharing: Sharing,
    options: MachineOptions,
    capacity: Capacity,
    /// When the next collection happens, and of what.
    schedule: Schedule,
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
        let mut machine = Self::blank(store, options, capacity);
        machine.load(store, term)?;
        Ok(machine)
    }

    /// A machine with no term, for `store`: the program is empty, and so are
    /// the heap and the stack.
    fn blank(store: &TermStore, options: MachineOptions, capacity: Capacity) -> Self {
        Self {
            store: store.identity(),
            code: Code::default(),
            compiler: Compiler::default(),
            heap: Heap::new(),
            stack: Vec::new(),
            // Set by `load`, like everything that is about the term, or
            // by a session for each run.
            control: Control::Evaluate {
                code: CodeId::from_raw(0),
                environment: Environment::EMPTY,
            },
            free_depth: Depth::ZERO,
            depth: Depth::ZERO,
            globals: Vec::new(),
            created_globals: Vec::new(),
            tracing: Tracing::default(),
            roots: Vec::new(),
            free_variables: FreeVariableTable::default(),
            reindexer: Reindexer::default(),
            decoder: Decoder::default(),
            sharing: Sharing::default(),
            options,
            capacity,
            schedule: Schedule::new(options.collection),
            metrics: MachineMetrics::default(),
        }
    }

    /// Loads `term`, of `store`, in place of what the machine held, and
    /// prepares to normalise it as [`new`](Self::new) does, with the same
    /// options and capacity. The run is the one a new machine makes.
    ///
    /// Nothing about the last run is kept, only the memory it took: the
    /// arenas of the heap and the stack, and the tables of the globals and
    /// of the collector's marks. The program is kept when the term is of
    /// the same store as the terms before it: the term is compiled into it,
    /// which costs only the subterms not compiled before, and what was
    /// found out about the program's code, its free variables and what it
    /// can start, holds on. A term of another store, or one too large to
    /// fit beside the program, replaces the program, in the memory it took.
    ///
    /// # Errors
    ///
    /// Those of [`new`](Self::new). If the term has too many free
    /// variables, nothing has changed; if its program is too large, the
    /// machine holds part of it and has to be loaded again before it runs.
    pub(crate) fn load(&mut self, store: &TermStore, term: TermId) -> Result<(), MachineError> {
        let outside = store.free_depth(term);
        if outside.get() > self.capacity.levels {
            return Err(MachineError::TooManyBinders {
                free: outside,
                entered: Depth::ZERO,
                limit: Depth::new(self.capacity.levels),
            });
        }
        let (entry, program) = self.compiler.compile_into(
            &mut self.code,
            store,
            term,
            self.options.share_closed_subterms,
            self.capacity.instructions,
        )?;
        // Every field is named, so that one added later has to be decided
        // on here too.
        let Self {
            store: identity,
            code,
            // Empties its table itself.
            compiler: _,
            heap,
            stack,
            control,
            free_depth,
            depth,
            globals,
            created_globals,
            tracing,
            roots,
            free_variables,
            reindexer,
            // Start over at every decoding.
            decoder: _,
            sharing: _,
            // Fixed when the machine was made.
            options: _,
            capacity: _,
            schedule,
            metrics,
        } = self;
        *identity = store.identity();
        heap.clear();
        stack.clear();
        *control = Control::Evaluate { code: entry, environment: Environment::EMPTY };
        *free_depth = outside;
        *depth = outside;
        match program {
            Program::Extended => {
                // Only the globals on the list have a thunk.
                for global in created_globals.iter() {
                    globals[global.position()] = None;
                }
                tracing.keep();
            }
            Program::Replaced => {
                globals.clear();
                tracing.forget();
                free_variables.forget();
            }
        }
        globals.resize(code.global_count(), None);
        created_globals.clear();
        roots.clear();
        reindexer.forget();
        *schedule = Schedule::new(self.options.collection);
        *metrics = MachineMetrics::default();
        Ok(())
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

    /// Where the arrays of the machine are and how much each can hold, to
    /// tell whether a run allocated any of them anew.
    #[cfg(test)]
    fn memory(&self) -> Vec<(usize, usize)> {
        let mut memory = self.heap.arenas().to_vec();
        memory.extend(self.code.arenas());
        memory.extend([arena(&self.stack), arena(&self.globals), arena(&self.created_globals)]);
        memory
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

/// Where `vector` keeps its elements, and how many it has room for.
#[cfg(test)]
pub(crate) fn arena<T>(vector: &Vec<T>) -> (usize, usize) {
    (vector.as_ptr().addr(), vector.capacity())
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

/// Normalises terms one after another in the same memory: the worker that
/// [`normalize_with`] makes for a single term.
///
/// A normalizer is made once with its options and loads every term into
/// the same [`Machine`]. Before each run it forgets all that the last one
/// left: the contents of the heap and of the stack, the thunks of the
/// shared closed subterms, the collector's marks, the metrics and the size
/// at which it collects next. It keeps the memory they took. So a run gives
/// the normal form, and the metrics, a fresh machine would give, whatever
/// ran before it and in whatever store, and it allocates in memory the
/// process has already been given instead of having every page of its heap
/// made afresh by the system.
///
/// It keeps the program too, for the terms of one store: a term is
/// compiled into the program of the terms before it, so that compiling
/// costs only the subterms no earlier term had. A term that shares a large
/// constant with the terms before it, such as a vocabulary or a matrix of
/// weights, starts at once, where a fresh machine compiles the constant
/// whole before its first step. What the collector found out about the
/// program's code holds on with it, so the first collection beside such a
/// constant, which finds what the constant's code can start, is paid once
/// for the program and not at every run. A term of another store replaces
/// the program, as does one too large to fit beside it.
///
/// A normalizer holds on to as much memory as the largest run it has made
/// needed, and to the program of every term of the store it last ran in,
/// at most two instructions a node of the store, until it is dropped.
///
/// A run that stops at a limit, of fuel or of reading back, hands back the
/// machine, paused: its [`reduct`](Machine::reduct) is the term it
/// reached, and [`run`](Machine::run) goes on from there. Nothing is spent
/// on either unless the caller asks. The machine takes its memory, and its
/// program, with it, and the normalizer's next run starts in new memory.
#[derive(Debug, Default)]
pub struct Normalizer {
    options: MachineOptions,
    /// The machine of the last run, unless it was handed back paused.
    machine: Option<Machine>,
}

impl Normalizer {
    /// A normalizer whose machine is made with `options`.
    #[must_use]
    pub const fn new(options: MachineOptions) -> Self {
        Self { options, machine: None }
    }

    /// The options of the machine.
    #[must_use]
    pub const fn options(&self) -> MachineOptions {
        self.options
    }

    /// Normalises `term`, as [`normalize_with`] does with this normalizer's
    /// options, in the memory of the runs before.
    ///
    /// # Errors
    ///
    /// Returns a [`MachineError`] where [`Machine::new`] and [`Machine::run`]
    /// do. The normalizer can go on with another term.
    pub fn normalize(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        fuel: Fuel,
        read_back: ReadBackLimit,
    ) -> Result<Reduction<MachineMetrics, Machine>, MachineError> {
        let mut machine = match self.machine.take() {
            Some(mut machine) => match machine.load(store, term) {
                Ok(()) => machine,
                Err(error) => {
                    self.machine = Some(machine);
                    return Err(error);
                }
            },
            None => Machine::new(store, term, self.options)?,
        };
        let ran = machine.run(store, fuel, read_back);
        let metrics = *machine.metrics();
        match ran {
            Ok(Outcome::Finished(term)) => {
                self.machine = Some(machine);
                Ok(Reduction { outcome: Outcome::Finished(term), metrics })
            }
            Ok(Outcome::OutOfFuel(())) => {
                Ok(Reduction { outcome: Outcome::OutOfFuel(machine), metrics })
            }
            Ok(Outcome::OutOfReadBack(())) => {
                Ok(Reduction { outcome: Outcome::OutOfReadBack(machine), metrics })
            }
            Err(error) => {
                self.machine = Some(machine);
                Err(error)
            }
        }
    }
}

/// A reducer is given fuel only: the normalizer reads back within the
/// [default limit](ReadBackLimit::DEFAULT), and stops with
/// [`Outcome::OutOfReadBack`] past it. [`Normalizer::normalize`] takes
/// another.
impl Reducer for Normalizer {
    type Metrics = MachineMetrics;
    type Paused = Machine;

    fn reduce(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        fuel: Fuel,
    ) -> Result<Reduction<MachineMetrics, Machine>, Error> {
        Ok(self.normalize(store, term, fuel, ReadBackLimit::DEFAULT)?)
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
    read_back: ReadBackLimit,
) -> Result<Reduction<MachineMetrics, Machine>, MachineError> {
    normalize_with(store, term, fuel, read_back, MachineOptions::DEFAULT)
}

/// Normalises `term` with a machine made with `options`: a
/// [`Normalizer`] used once.
///
/// # Errors
///
/// Returns a [`MachineError`] where [`Machine::new`] and [`Machine::run`]
/// do.
pub fn normalize_with(
    store: &mut TermStore,
    term: TermId,
    fuel: Fuel,
    read_back: ReadBackLimit,
    options: MachineOptions,
) -> Result<Reduction<MachineMetrics, Machine>, MachineError> {
    Normalizer::new(options).normalize(store, term, fuel, read_back)
}

/// The term the machine with the [default options](MachineOptions::DEFAULT)
/// has reached on `term` after `fuel` beta-steps, as its [`SharedForm`].
///
/// # Errors
///
/// Returns a [`MachineError`] where [`Machine::new`], [`Machine::run`] and
/// [`Machine::shared_form`] do.
pub fn shared_form_after(
    store: &mut TermStore,
    term: TermId,
    fuel: Fuel,
    read_back: ReadBackLimit,
    nodes: NodeLimit,
) -> Result<Outcome<SharedForm>, MachineError> {
    shared_form_after_with(store, term, fuel, read_back, nodes, MachineOptions::DEFAULT)
}

/// The term a machine made with `options` has reached on `term` after
/// `fuel` beta-steps: the normal form if it finished, and otherwise the
/// [`SharedForm`] of the state it paused in. A machine used once; to take
/// the shared forms of many pauses of one run, run a [`Machine`] and ask it
/// at each, which costs the forms and no run again.
///
/// # Errors
///
/// Returns a [`MachineError`] where [`Machine::new`], [`Machine::run`] and
/// [`Machine::shared_form`] do.
pub fn shared_form_after_with(
    store: &mut TermStore,
    term: TermId,
    fuel: Fuel,
    read_back: ReadBackLimit,
    nodes: NodeLimit,
    options: MachineOptions,
) -> Result<Outcome<SharedForm>, MachineError> {
    let mut machine = Machine::new(store, term, options)?;
    Ok(match machine.run(store, fuel, read_back)? {
        Outcome::Finished(term) => Outcome::Finished(term),
        Outcome::OutOfFuel(()) => Outcome::OutOfFuel(machine.shared_form(store, nodes)?),
        Outcome::OutOfReadBack(()) => Outcome::OutOfReadBack(machine.shared_form(store, nodes)?),
    })
}
