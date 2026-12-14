//! The reduct: the machine's state decoded by substitution.
//!
//! The decoding undoes the machine's bookkeeping: code in an environment
//! becomes the code's term with the environment substituted in, a thunk
//! becomes the term of whatever it currently holds, and each stack frame puts
//! back the piece of context it stands for. What comes out is an ordinary
//! term that the term the machine started from reduces to, and that reduces
//! to the normal form.

use lambda_term::operations::ScratchMap;
use lambda_term::{Depth, Index, TermId, TermStore};

use crate::machine::code::{CodeId, GlobalId, Head, HeadKind, Instruction};
use crate::machine::error::MachineError;
use crate::machine::frame::Frame;
use crate::machine::heap::{Binding, Environment, Spine, ThunkId, ThunkState, Value};
use crate::machine::reindex::{OutOfSteps, Reindexer};
use crate::machine::{Control, Machine};

/// One piece of pending decoding work.
enum Task {
    Code { code: CodeId, environment: Environment, depth: Depth },
    Closure { body: CodeId, environment: Environment, depth: Depth },
    Thunk { thunk: ThunkId, depth: Depth },
    Value { value: Value, depth: Depth },
    BuildAbstraction,
    BuildApplication,
    RememberCode(CodeKey, Depth),
    RememberClosure(CodeKey, Depth),
    RememberThunk(ThunkId, Depth),
}

/// Code in an environment: what a piece of the state stands for does not
/// depend on anything else. Closed code ignores its environment, so all its
/// uses share the entry with the empty one.
type CodeKey = (CodeId, Environment);

/// A term, and the number of binders it was decoded under.
///
/// The same piece of the state is often needed at several depths: an
/// argument is used under different numbers of binders. The pieces are
/// decoded once and moved, because the free variables of a decoded term are
/// exactly the variables bound outside it, and moving the term to another
/// depth renumbers all of them by the difference. For a closed term, which
/// is the common case, that is no work at all.
#[derive(Clone, Copy)]
struct Decoded {
    term: TermId,
    depth: Depth,
}

/// The term a machine has reached, a reduct of the term it started from,
/// and what it cost to decode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Reduct {
    /// The term the machine has reached: the term it started from reduces
    /// to it.
    pub term: TermId,
    /// The number of decoding tasks performed: about one for every piece
    /// of the machine's state that the term is made of, each decoded once
    /// however often and at however many depths it is used, and one for
    /// every node built to move a decoded piece to a depth it had not been
    /// moved to.
    pub effort: u64,
}

/// The state of one decoding pass. A machine keeps it from one decoding to
/// the next, so that a run watched at every pause does not build five
/// tables each time.
#[derive(Default)]
pub(crate) struct Decoder {
    tasks: Vec<Task>,
    terms: Vec<TermId>,
    decoded_code: ScratchMap<CodeKey, Decoded>,
    /// Abstractions by body and environment, however they are reached: as
    /// code about to run or as a value some thunk holds.
    decoded_closures: ScratchMap<CodeKey, Decoded>,
    decoded_thunks: ScratchMap<ThunkId, Decoded>,
    /// Thunks that are being evaluated right now: the term of the work in
    /// progress. This is more up to date than what the thunk itself still
    /// holds.
    in_progress: ScratchMap<ThunkId, Decoded>,
    /// What moving decoded terms to other depths has moved so far.
    reindexer: Reindexer,
    /// The number of tasks performed: what the decoding cost.
    effort: u64,
}

impl Decoder {
    /// Forgets the last pass. Everything in the tables is about a state of
    /// the heap that no longer exists.
    fn start_over(&mut self) {
        self.tasks.clear();
        self.terms.clear();
        self.decoded_code.start_over();
        self.decoded_closures.start_over();
        self.decoded_thunks.start_over();
        self.in_progress.start_over();
        self.reindexer.forget();
        self.effort = 0;
    }
}

impl Machine {
    /// The term the machine has reached: its [`Reduct`].
    ///
    /// Before the first step this is the term the machine was loaded with;
    /// after it has finished, the normal form; in between, a term that the
    /// original reduces to and that reduces to the normal form.
    ///
    /// The term can be far larger than the machine's state, because the
    /// state shares what the term repeats: as a tree, and in the store too,
    /// where a piece repeated under different numbers of binders is a
    /// different term under each. Its size is that of the contraction of
    /// the [shared form](Self::shared_form), which
    /// [`Contractor::nodes`](crate::Contractor::nodes) counts first.
    ///
    /// # Errors
    ///
    /// Returns [`MachineError::TooManyBinders`] if the term is more than
    /// 2^29 binders deep, those its free variables refer to included. The
    /// machine is as it was before the call, and can run on.
    ///
    /// # Panics
    ///
    /// Panics if `store` is not the store the machine was created from.
    pub fn reduct(&mut self, store: &mut TermStore) -> Result<Reduct, MachineError> {
        self.assert_store(store);
        let mark = self.heap.mark();
        let mut decoder = std::mem::take(&mut self.decoder);
        decoder.start_over();
        let term = self.decode_state(store, &mut decoder);
        // Decoding allocated variables for the binders it went under; nothing
        // in the machine refers to them, whether it came to an end or not.
        self.heap.release(mark);
        let effort = decoder.effort;
        self.decoder = decoder;
        Ok(Reduct { term: term?, effort })
    }

    /// Decodes the control and then the stack around it.
    fn decode_state(
        &mut self,
        store: &mut TermStore,
        decoder: &mut Decoder,
    ) -> Result<TermId, MachineError> {
        let mut depth = self.depth;
        let mut focus = match self.control {
            Control::Evaluate { code, environment } => {
                self.decode(store, decoder, Task::Code { code, environment, depth })?
            }
            Control::Continue(value) | Control::Normalize(value) => {
                self.decode(store, decoder, Task::Value { value, depth })?
            }
            Control::Rebuild(term) | Control::Halted(term) => term,
        };
        for position in (0..self.stack.len()).rev() {
            match self.stack[position] {
                Frame::Argument(thunk) | Frame::SpineArgument(thunk) => {
                    let argument = self.decode(store, decoder, Task::Thunk { thunk, depth })?;
                    focus = store.app(focus, argument);
                }
                Frame::Update(thunk) | Frame::CacheNormalForm(thunk) => {
                    let thunk = self.heap.resolve(thunk);
                    decoder.in_progress.insert(thunk, Decoded { term: focus, depth });
                }
                Frame::Abstraction => {
                    focus = store.abs(focus);
                    depth = depth.outside_binder();
                }
                Frame::SpineFunction(function) => focus = store.app(function, focus),
            }
        }
        Ok(focus)
    }

    /// Runs one decoding task to completion and returns its term.
    fn decode(
        &mut self,
        store: &mut TermStore,
        decoder: &mut Decoder,
        task: Task,
    ) -> Result<TermId, MachineError> {
        decoder.tasks.push(task);
        while let Some(task) = decoder.tasks.pop() {
            decoder.effort += 1;
            match task {
                Task::Code { code, environment, depth } => {
                    self.decode_code(store, decoder, code, environment, depth);
                }
                Task::Closure { body, environment, depth } => {
                    self.decode_closure(store, decoder, body, environment, depth)?;
                }
                Task::Thunk { thunk, depth } => self.decode_thunk(store, decoder, thunk, depth),
                Task::Value { value, depth } => self.decode_value(store, decoder, value, depth),
                Task::BuildAbstraction => {
                    let body = decoder.terms.pop().expect("a body was decoded");
                    decoder.terms.push(store.abs(body));
                }
                Task::BuildApplication => {
                    let argument = decoder.terms.pop().expect("an argument was decoded");
                    let function = decoder.terms.pop().expect("a function was decoded");
                    decoder.terms.push(store.app(function, argument));
                }
                Task::RememberCode(key, depth) => {
                    let term = *decoder.terms.last().expect("the code was decoded");
                    decoder.decoded_code.insert(key, Decoded { term, depth });
                }
                Task::RememberClosure(key, depth) => {
                    let term = *decoder.terms.last().expect("the abstraction was decoded");
                    decoder.decoded_closures.insert(key, Decoded { term, depth });
                }
                Task::RememberThunk(thunk, depth) => {
                    let term = *decoder.terms.last().expect("the thunk was decoded");
                    decoder.decoded_thunks.insert(thunk, Decoded { term, depth });
                }
            }
        }
        Ok(decoder.terms.pop().expect("the task produced a term"))
    }

    fn decode_code(
        &mut self,
        store: &mut TermStore,
        decoder: &mut Decoder,
        code: CodeId,
        environment: Environment,
        depth: Depth,
    ) {
        let key = if store.is_closed(self.code.source(code)) {
            (code, Environment::EMPTY)
        } else {
            (code, environment)
        };
        if let Some(&decoded) = decoder.decoded_code.get(&key) {
            let term = self.at_depth(store, decoder, decoded, depth);
            decoder.terms.push(term);
            return;
        }
        decoder.tasks.push(Task::RememberCode(key, depth));
        match self.code.instruction(code) {
            Instruction::Variable(index) => {
                decoder.tasks.push(self.variable_task(environment, index, depth));
            }
            Instruction::Global(global) => {
                let task = self.global_task(global, depth);
                decoder.tasks.push(task);
            }
            Instruction::Abstraction { body } => {
                decoder.tasks.push(Task::Closure { body, environment, depth });
            }
            Instruction::ClosedAbstraction { body } => {
                let environment = Environment::EMPTY;
                decoder.tasks.push(Task::Closure { body, environment, depth });
            }
            Instruction::Apply { function, argument } => {
                decoder.tasks.push(Task::BuildApplication);
                decoder.tasks.push(Task::Code { code: argument, environment, depth });
                decoder.tasks.push(self.head_task(environment, function, depth));
            }
            Instruction::ApplyVariable { function, argument } => {
                decoder.tasks.push(Task::BuildApplication);
                decoder.tasks.push(self.variable_task(environment, argument, depth));
                decoder.tasks.push(self.head_task(environment, function, depth));
            }
            Instruction::ApplyGlobal { function, argument } => {
                let task = self.global_task(argument, depth);
                decoder.tasks.push(Task::BuildApplication);
                decoder.tasks.push(task);
                decoder.tasks.push(self.head_task(environment, function, depth));
            }
            Instruction::ApplyAbstraction { function, body } => {
                decoder.tasks.push(Task::BuildApplication);
                decoder.tasks.push(Task::Closure { body, environment, depth });
                decoder.tasks.push(self.head_task(environment, function, depth));
            }
        }
    }

    /// The task that decodes the variable with this index.
    fn variable_task(&mut self, environment: Environment, index: Index, depth: Depth) -> Task {
        match self.heap.find(environment, index) {
            Binding::Bound(thunk) => Task::Thunk { thunk, depth },
            Binding::Outside(index) => Task::Value { value: self.free_variable(index), depth },
        }
    }

    /// The task that decodes the function of an application.
    fn head_task(&mut self, environment: Environment, head: Head, depth: Depth) -> Task {
        match head.kind() {
            HeadKind::Code(code) => Task::Code { code, environment, depth },
            HeadKind::Variable(index) => self.variable_task(environment, index, depth),
        }
    }

    fn decode_thunk(
        &mut self,
        store: &mut TermStore,
        decoder: &mut Decoder,
        thunk: ThunkId,
        depth: Depth,
    ) {
        let thunk = self.heap.resolve(thunk);
        let known = decoder.in_progress.get(&thunk).or_else(|| decoder.decoded_thunks.get(&thunk));
        if let Some(&decoded) = known {
            let term = self.at_depth(store, decoder, decoded, depth);
            decoder.terms.push(term);
        } else if let Some((read_back_at, term)) = self.heap.normal_form(thunk) {
            let decoded = Decoded { term, depth: read_back_at };
            let term = self.at_depth(store, decoder, decoded, depth);
            decoder.terms.push(term);
        } else {
            decoder.tasks.push(Task::RememberThunk(thunk, depth));
            decoder.tasks.push(match self.heap.state(thunk) {
                ThunkState::Delayed { code, environment } => {
                    Task::Code { code, environment, depth }
                }
                ThunkState::Evaluated(value) => Task::Value { value, depth },
            });
        }
    }

    fn decode_value(
        &mut self,
        store: &mut TermStore,
        decoder: &mut Decoder,
        value: Value,
        depth: Depth,
    ) {
        match value {
            Value::Closure { body, environment } => {
                decoder.tasks.push(Task::Closure { body, environment, depth });
            }
            Value::Neutral { level, spine } => {
                decoder.terms.push(store.var(level.index_at(depth)));
                // The spine yields its last argument first; pushing in that
                // order leaves the first argument on top, to be applied first.
                let mut remaining = spine;
                while let Some((thunk, before)) = self.heap.last_argument(remaining) {
                    decoder.tasks.push(Task::BuildApplication);
                    decoder.tasks.push(Task::Thunk { thunk, depth });
                    remaining = before;
                }
            }
        }
    }

    /// Decodes the abstraction with the given body and environment: the
    /// body's code, with the abstraction's variable bound to a fresh neutral
    /// value, under one more binder.
    fn decode_closure(
        &mut self,
        store: &mut TermStore,
        decoder: &mut Decoder,
        body: CodeId,
        environment: Environment,
        depth: Depth,
    ) -> Result<(), MachineError> {
        let key = (body, environment);
        if let Some(&decoded) = decoder.decoded_closures.get(&key) {
            let term = self.at_depth(store, decoder, decoded, depth);
            decoder.terms.push(term);
            return Ok(());
        }
        if depth.get() >= self.capacity.levels {
            return Err(self.too_many_binders(depth));
        }
        let variable = Value::Neutral { level: depth.next_level(), spine: Spine::EMPTY };
        let variable = self.heap.allocate(ThunkState::Evaluated(variable));
        let environment = self.heap.bind(environment, variable);
        decoder.tasks.push(Task::RememberClosure(key, depth));
        decoder.tasks.push(Task::BuildAbstraction);
        decoder.tasks.push(Task::Code { code: body, environment, depth: depth.inside_binder() });
        Ok(())
    }

    /// A decoded term as it reads under `depth` binders.
    fn at_depth(
        &mut self,
        store: &mut TermStore,
        decoder: &mut Decoder,
        decoded: Decoded,
        depth: Depth,
    ) -> TermId {
        let depths = (decoded.depth.get(), depth.get());
        // A reduct has no limit on its effort.
        let limit = u64::MAX;
        match decoder.reindexer.reindex(store, decoded.term, depths, &mut decoder.effort, limit) {
            Ok(moved) => moved,
            Err(OutOfSteps) => unreachable!("no decoding takes u64::MAX tasks"),
        }
    }

    /// The task that decodes a shared closed subterm: its thunk if it has
    /// been referenced, otherwise its code.
    fn global_task(&self, global: GlobalId, depth: Depth) -> Task {
        match self.globals[global.position()] {
            Some(thunk) => Task::Thunk { thunk, depth },
            None => Task::Code {
                code: self.code.global_body(global),
                environment: Environment::EMPTY,
                depth,
            },
        }
    }
}
