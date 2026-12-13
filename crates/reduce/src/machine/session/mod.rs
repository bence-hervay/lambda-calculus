//! A machine that holds terms between its runs: the [`Session`].

mod abandon;

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use lambda_term::{Depth, Importer, Index, TermId, TermStore};

use super::capacity::Capacity;
use super::code::{CodeId, Instruction};
use super::heap::{Environment, ThunkId, ThunkState, Value};
use super::{Machine, MachineError, MachineMetrics, MachineOptions, ReadBackLimit};
use crate::fuel::Fuel;
use crate::reduction::{Outcome, Reduction};

/// Which session a root belongs to: every session has an identity of its
/// own.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct SessionIdentity(u64);

impl SessionIdentity {
    fn fresh() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// A term a [`Session`] holds: one entered, or an application of others.
///
/// A root knows its session, which is the only one that takes it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RootId {
    session: SessionIdentity,
    number: u32,
}

impl RootId {
    /// The position of the root in its session's chain: the roots are
    /// numbered from zero in the order they were made.
    #[must_use]
    pub const fn number(self) -> u32 {
        self.number
    }
}

impl fmt::Display for RootId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "root {}", self.number)
    }
}

/// Why a [`Session`] did not do what it was asked.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SessionError {
    /// The machine reached one of its limits: when a term was entered or
    /// applied, the program is as it was; in a run, the session gives the
    /// same error for every later run until the run is
    /// [abandoned](Session::abandon).
    Machine(MachineError),
    /// The term entered has free variables, `free` binders' worth: a root
    /// is a closed term.
    Open {
        /// The free depth of the term.
        free: Depth,
    },
    /// A root is being normalised and has not finished: only
    /// [`resume`](Session::resume) goes on with it, and only
    /// [`abandon`](Session::abandon) drops it.
    Busy {
        /// The root being normalised.
        running: RootId,
    },
    /// Nothing is being normalised, so nothing can be resumed or abandoned.
    Idle,
    /// The root was released.
    Released {
        /// The root.
        root: RootId,
    },
}

impl fmt::Display for SessionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Machine(error) => write!(formatter, "{error}"),
            Self::Open { free } => write!(
                formatter,
                "the term has free variables, {} binders' worth, and a root is a closed term",
                free.get()
            ),
            Self::Busy { running } => {
                write!(formatter, "{running} is being normalised and has to be resumed first")
            }
            Self::Idle => write!(formatter, "nothing is being normalised, so nothing resumes"),
            Self::Released { root } => write!(formatter, "{root} was released"),
        }
    }
}

impl std::error::Error for SessionError {}

impl From<MachineError> for SessionError {
    fn from(error: MachineError) -> Self {
        Self::Machine(error)
    }
}

/// A machine that holds terms, its roots, from one run to the next.
///
/// Terms are [entered](Self::enter) from any store, copied into the
/// session's own, and compiled into one program, each distinct subterm
/// once for the session's life; roots are [applied](Self::apply) to
/// roots, and [normalised](Self::normalize) when the caller asks, one at a
/// time. Everything a run forced stays forced for the runs after it, as
/// long as a root that is not [released](Self::release) can reach it.
///
/// A session stands for a chain of bindings, each a term entered or an
/// application of earlier ones,
///
/// ```text
/// (λr₀. (λr₁. … (λf. f r₀ r₁ …) D₁) D₀
/// ```
///
/// and its roots are the variables `r₀ r₁ …`, each bound to the thunk of
/// its definition. The caller normalises them one at a time, in any order,
/// and each run shares what the runs before it forced: a definition
/// applied to a constant and kept as a root of its own is prepared once,
/// however many applications of it follow.
///
/// # Beta-steps
///
/// A run of the session is the run of the machine on that chain, but for
/// the bindings themselves: the term `(λr. B) D` takes one beta-step to
/// bind `r`, which the session does not take. So normalising roots in some
/// order takes the beta-steps of the chain whose tuple holds them in that
/// order, less one a binding: the session's tests check this on every
/// order of several chains, under every option of the machine.
///
/// The order can change the count, in the chain as in the session. The
/// machine shares the weak head normal form of every thunk it evaluates,
/// but keeps a normal form only on a thunk it normalised: a root, or the
/// argument of a variable in a normal form. A root that passes another on
/// as it is, `(λx. x) r`, and is normalised first, becomes `r`'s own thunk
/// and leaves the normal form on it for both; normalised once `r` has been
/// evaluated, it holds `r`'s weak head normal form and reads it back again.
///
/// # A result entered again
///
/// A result that the caller enters again as a term, instead of applying the
/// root that produced it, is a new binding whose definition is that normal
/// form: the session then stands for the chain in which that binding was
/// substituted by its normal form. Both chains have the same normal forms,
/// but not the same costs: the root shares its weak head normal form, which
/// each use applies again, while the normal form entered is a term of its
/// own. A journal whose chain is to be the run's program records which of
/// the two each binding was.
///
/// # What grows
///
/// What grows for as long as the session lives, since nothing compacts it
/// yet: its store, by every term entered and every normal form read back;
/// its program, by the code of every distinct subterm entered; and its
/// table of roots, by one entry a root, released or not, which every
/// collection looks at. The heap does not grow with released roots: what
/// only they held is reclaimed by the next collection, which costs nothing
/// for what it does not keep.
///
/// # Pausing
///
/// A run that stops at a limit, of fuel or of reading back, leaves its root
/// being normalised: roots can still be entered, applied and released, and
/// [`resume`](Self::resume) goes on where it stopped, so that a run stopped
/// and resumed ends with the normal form and the costs of one that was not.
/// Another root is normalised only once it has finished, or once the run
/// has been [abandoned](Self::abandon).
pub struct Session {
    identity: SessionIdentity,
    /// The terms entered, the code's sources and the normal forms read
    /// back.
    store: TermStore,
    /// Copies the terms entered into the session's store.
    entering: Importer,
    /// Copies normal forms out of it.
    reading: Importer,
    /// Runs the roots, which it holds as roots of its collections.
    pub(in crate::machine) machine: Machine,
    /// The code applying the variable `n` to the variables `n - 1` down to
    /// `0`, by `n - 1`, once it has been compiled.
    applications: Vec<Option<CodeId>>,
    /// The root being normalised, if a run stopped before it finished.
    running: Option<RootId>,
    /// The limit a run reached, after which the machine's state is not one
    /// it can go on from.
    failed: Option<MachineError>,
    /// What all the session's runs have cost.
    metrics: MachineMetrics,
}

impl Default for Session {
    fn default() -> Self {
        Self::new(MachineOptions::DEFAULT)
    }
}

impl Session {
    /// A session with nothing in it, whose machine shares closed subterms
    /// and collects garbage as `options` say, for every run.
    #[must_use]
    pub fn new(options: MachineOptions) -> Self {
        Self::with_capacity(options, Capacity::REPRESENTABLE)
    }

    /// [`new`](Self::new), for a machine that has room for `capacity` only.
    pub(crate) fn with_capacity(options: MachineOptions, capacity: Capacity) -> Self {
        let store = TermStore::new();
        let machine = Machine::blank(&store, options, capacity);
        let mut session = Self {
            identity: SessionIdentity::fresh(),
            store,
            entering: Importer::new(),
            reading: Importer::new(),
            machine,
            applications: Vec::new(),
            running: None,
            failed: None,
            metrics: MachineMetrics::default(),
        };
        // Compiled first, so that dropping a run can always use it.
        session.application(1).expect("a program has room for an application");
        session
    }

    /// Whether `root` is of this session, released or not: the roots of
    /// another session make the other methods panic.
    #[must_use]
    pub fn owns(&self, root: RootId) -> bool {
        root.session == self.identity
    }

    /// The session's store: the terms entered, and the normal forms of the
    /// roots normalised.
    #[must_use]
    pub fn store(&self) -> &TermStore {
        &self.store
    }

    /// What all the session's runs have cost: the sum of what each call of
    /// [`normalize`](Self::normalize) and [`resume`](Self::resume)
    /// returned, and the largest of their peaks.
    #[must_use]
    pub fn metrics(&self) -> &MachineMetrics {
        &self.metrics
    }

    /// Enters `term`, of `store`, as a new root: copies it into the
    /// session's store, unless it is there already, and compiles what of it
    /// the program does not hold yet. Nothing is run.
    ///
    /// # Errors
    ///
    /// [`SessionError::Open`] if the term has free variables, and
    /// [`MachineError::ProgramTooLarge`] if the program would have more
    /// instructions than a machine holds; the session is then as it was,
    /// but for the copy of the term in its store.
    pub fn enter(&mut self, store: &TermStore, term: TermId) -> Result<RootId, SessionError> {
        let free = store.free_depth(term);
        if free != Depth::ZERO {
            return Err(SessionError::Open { free });
        }
        let copied = self.entering.import(store, term, &mut self.store);
        let entry = self.compile(copied)?;
        let state = match self.machine.code.instruction(entry) {
            // A closed abstraction is a value from the start.
            Instruction::ClosedAbstraction { body } => {
                ThunkState::Evaluated(Value::Closure { body, environment: Environment::EMPTY })
            }
            _ => ThunkState::Delayed { code: entry, environment: Environment::EMPTY },
        };
        let thunk = self.machine.heap.allocate(state);
        Ok(self.hold(thunk))
    }

    /// Makes the application of `function` to `arguments`, in order, a new
    /// root. Nothing is run. Applied to no arguments, a root is itself, and
    /// the new root is another name for it.
    ///
    /// # Errors
    ///
    /// [`SessionError::Released`] if a root was released, and
    /// [`MachineError::ProgramTooLarge`] if the program has no room for the
    /// code of an application of this many arguments.
    ///
    /// # Panics
    ///
    /// Panics if a root is of another session.
    pub fn apply(
        &mut self,
        function: RootId,
        arguments: &[RootId],
    ) -> Result<RootId, SessionError> {
        let function = self.thunk(function)?;
        let arguments =
            arguments.iter().map(|&root| self.thunk(root)).collect::<Result<Vec<_>, _>>()?;
        if arguments.is_empty() {
            return Ok(self.hold(function));
        }
        let code = self.application(arguments.len())?;
        let heap = &mut self.machine.heap;
        let mut environment = heap.bind(Environment::EMPTY, function);
        for argument in arguments {
            environment = heap.bind(environment, argument);
        }
        let thunk = heap.allocate(ThunkState::Delayed { code, environment });
        Ok(self.hold(thunk))
    }

    /// Lets go of `root`: what nothing else holds is reclaimed at the next
    /// collection. A root being normalised is held by its run until it
    /// finishes.
    ///
    /// # Errors
    ///
    /// [`SessionError::Released`] if it was released already.
    ///
    /// # Panics
    ///
    /// Panics if `root` is of another session.
    pub fn release(&mut self, root: RootId) -> Result<(), SessionError> {
        self.thunk(root)?;
        self.machine.roots[root.number as usize] = None;
        Ok(())
    }

    /// Normalises `root` until it is normal, `fuel` more beta-steps have
    /// been taken or `read_back` more steps of reading back. A root
    /// normalised before is finished at once, with no beta-step.
    ///
    /// Returns how the run ended and what this call cost: its counts, the
    /// most heap objects it held, and the most that survived one of its
    /// collections, which the session makes when its policy says, whichever
    /// run they fall in.
    ///
    /// # Errors
    ///
    /// [`SessionError::Busy`] if another run has not finished,
    /// [`SessionError::Released`] if the root was released, and
    /// [`MachineError::TooManyBinders`] if reading back would go under more
    /// binders than the machine numbers, after which every run gives that
    /// error again until the run is [abandoned](Self::abandon).
    ///
    /// # Panics
    ///
    /// Panics if `root` is of another session.
    pub fn normalize(
        &mut self,
        root: RootId,
        fuel: Fuel,
        read_back: ReadBackLimit,
    ) -> Result<Reduction<MachineMetrics, ()>, SessionError> {
        let thunk = self.thunk(root)?;
        if let Some(error) = self.failed {
            return Err(SessionError::Machine(error));
        }
        if let Some(running) = self.running {
            return Err(SessionError::Busy { running });
        }
        self.begin_call();
        let machine = &mut self.machine;
        machine.stack.clear();
        machine.depth = Depth::ZERO;
        machine.control = match machine.normalize_thunk(&mut self.store, thunk, u64::MAX) {
            Ok(control) => control,
            Err(_) => unreachable!("a normal form found at the depth it is wanted is not moved"),
        };
        self.running = Some(root);
        self.run(fuel, read_back)
    }

    /// Goes on with the run that stopped at a limit, as
    /// [`normalize`](Self::normalize) does.
    ///
    /// # Errors
    ///
    /// [`SessionError::Idle`] if no run has stopped before finishing, and
    /// the machine's errors, as for [`normalize`](Self::normalize).
    pub fn resume(
        &mut self,
        fuel: Fuel,
        read_back: ReadBackLimit,
    ) -> Result<Reduction<MachineMetrics, ()>, SessionError> {
        if let Some(error) = self.failed {
            return Err(SessionError::Machine(error));
        }
        if self.running.is_none() {
            return Err(SessionError::Idle);
        }
        self.begin_call();
        self.run(fuel, read_back)
    }

    /// The normal form of `root`, in the session's [store](Self::store),
    /// once the machine holds it: after the root was normalised, or another
    /// root whose normal form has it as the argument of a variable.
    ///
    /// # Errors
    ///
    /// [`SessionError::Released`] if the root was released.
    ///
    /// # Panics
    ///
    /// Panics if `root` is of another session.
    pub fn normal_form(&mut self, root: RootId) -> Result<Option<TermId>, SessionError> {
        let thunk = self.thunk(root)?;
        let thunk = self.machine.heap.resolve(thunk);
        // A root is closed, so its normal form is the same term under any
        // number of binders it was read back under.
        Ok(self.machine.heap.normal_form(thunk).map(|(_, term)| term))
    }

    /// The normal form of `root`, once the machine
    /// [holds it](Self::normal_form), copied into `into`. Copying costs the subterms not copied into `into` before,
    /// and grows with the normal form as a graph, which the session's store
    /// holds already.
    ///
    /// # Errors
    ///
    /// [`SessionError::Released`] if the root was released.
    ///
    /// # Panics
    ///
    /// Panics if `root` is of another session.
    pub fn read(
        &mut self,
        root: RootId,
        into: &mut TermStore,
    ) -> Result<Option<TermId>, SessionError> {
        Ok(self
            .normal_form(root)?
            .map(|normal_form| self.reading.import(&self.store, normal_form, into)))
    }

    /// The thunk of `root`.
    fn thunk(&self, root: RootId) -> Result<ThunkId, SessionError> {
        assert_eq!(root.session, self.identity, "{root} is of another session");
        self.machine.roots[root.number as usize].ok_or(SessionError::Released { root })
    }

    /// Makes `thunk` a new root.
    fn hold(&mut self, thunk: ThunkId) -> RootId {
        let roots = &mut self.machine.roots;
        let number = u32::try_from(roots.len()).expect("fewer roots than 2^32");
        roots.push(Some(thunk));
        RootId { session: self.identity, number }
    }

    /// Compiles `term`, of the session's store, into the program.
    fn compile(&mut self, term: TermId) -> Result<CodeId, SessionError> {
        let machine = &mut self.machine;
        let entry = machine.compiler.compile_beside(
            &mut machine.code,
            &self.store,
            term,
            machine.options.share_closed_subterms,
            machine.capacity.instructions,
        )?;
        machine.globals.resize(machine.code.global_count(), None);
        Ok(entry)
    }

    /// The code that applies a function to `count` arguments, bound in an
    /// environment after it.
    fn application(&mut self, count: usize) -> Result<CodeId, SessionError> {
        if let Some(Some(code)) = self.applications.get(count - 1) {
            return Ok(*code);
        }
        let last = u32::try_from(count).expect("fewer arguments than 2^32");
        let mut term = self.store.var(Index::new(last));
        for index in (0..last).rev() {
            let argument = self.store.var(Index::new(index));
            term = self.store.app(term, argument);
        }
        let code = self.compile(term)?;
        if self.applications.len() < count {
            self.applications.resize(count, None);
        }
        self.applications[count - 1] = Some(code);
        Ok(code)
    }

    /// Starts counting what a call of the machine costs.
    fn begin_call(&mut self) {
        let objects = self.machine.heap.objects();
        self.machine.metrics =
            MachineMetrics { peak_heap_objects: objects, ..MachineMetrics::default() };
    }

    /// Runs the machine on, and adds what the call cost to the session's.
    fn run(
        &mut self,
        fuel: Fuel,
        read_back: ReadBackLimit,
    ) -> Result<Reduction<MachineMetrics, ()>, SessionError> {
        let outcome = self.machine.run(&mut self.store, fuel, read_back);
        let call = self.machine.metrics;
        add(&mut self.metrics, &call);
        let outcome = outcome.inspect_err(|&error| self.failed = Some(error))?;
        if let Outcome::Finished(_) = outcome {
            self.running = None;
        }
        Ok(Reduction { outcome, metrics: call })
    }
}

/// Adds what one call cost to what the calls before it cost.
fn add(total: &mut MachineMetrics, call: &MachineMetrics) {
    // Every field is named, so that one added later has to be decided on
    // here too.
    let MachineMetrics {
        beta_steps,
        instructions,
        read_back_steps,
        thunks_created,
        thunks_forced,
        collections,
        peak_survivors,
        peak_heap_objects,
    } = *call;
    total.beta_steps += beta_steps;
    total.instructions += instructions;
    total.read_back_steps += read_back_steps;
    total.thunks_created += thunks_created;
    total.thunks_forced += thunks_forced;
    total.collections += collections;
    total.peak_survivors = total.peak_survivors.max(peak_survivors);
    total.peak_heap_objects = total.peak_heap_objects.max(peak_heap_objects);
}
