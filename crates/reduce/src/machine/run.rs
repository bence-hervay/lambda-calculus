//! The machine's transition loop.

use lambda_term::{Index, TermId, TermStore};

use super::code::{CodeId, GlobalId, HeadKind, Instruction};
use super::error::MachineError;
use super::frame::Frame;
use super::heap::{Binding, Environment, Spine, ThunkId, ThunkState, Value};
use super::reindex::OutOfSteps;
use super::{Control, Machine, ReadBackLimit};
use crate::fuel::Fuel;
use crate::reduction::Outcome;

/// What a transition leads to.
enum Transition {
    /// The control of the next transition.
    To(Control),
    /// The end of the run, with the machine left where it can go on from.
    Stop(Result<Outcome, MachineError>),
}

/// Where [`Machine::resume`] has left a value.
enum Resumption {
    /// It was applied: evaluation goes on with this code.
    Evaluate { code: CodeId, environment: Environment },
    /// What waits for it is not evaluation's to handle: a neutral value
    /// applied to an argument, or read-back.
    Elsewhere,
    /// It is to be applied, and there is no fuel left for the beta-step.
    OutOfFuel,
}

impl Machine {
    /// Runs until the term is normal, `fuel` more beta-steps have been
    /// performed or `read_back` more steps of reading back have been
    /// taken.
    ///
    /// After [`Outcome::OutOfFuel`] or [`Outcome::OutOfReadBack`] the
    /// machine is paused, not broken: [`reduct`](Self::reduct) shows
    /// the term it has reached, and calling `run` again continues where it
    /// stopped, so that a run stopped and continued ends with the term and
    /// the metrics of one that was not. The normal form is built in
    /// `store`; a run adds no more nodes to it than it takes steps of
    /// reading back.
    ///
    /// # Errors
    ///
    /// Returns [`MachineError::TooManyBinders`] when reading the normal form
    /// back would take the machine under more than 2^29 binders, those its
    /// free variables refer to included. The machine is then in the state
    /// before the transition that needed the level: its metrics count what
    /// was done, its reduct is the term reached, and running again
    /// returns the same error.
    ///
    /// # Panics
    ///
    /// Panics if `store` is not the store the machine was created from.
    pub fn run(
        &mut self,
        store: &mut TermStore,
        fuel: Fuel,
        read_back: ReadBackLimit,
    ) -> Result<Outcome, MachineError> {
        self.assert_store(store);
        let outcome = self.transitions(store, fuel, read_back);
        // The heap shrinks only in a collection, which notes its size first.
        self.metrics.peak_heap_objects = self.metrics.peak_heap_objects.max(self.heap.objects());
        outcome
    }

    /// The transition loop: one dispatch on the control, and a method for
    /// each kind of control that makes the transition and says what comes
    /// next.
    ///
    /// The methods are inlined, so the loop compiles to one function, as
    /// it did when they were written out inside it. Measured with the
    /// bench's machine workloads (loop, Church, Scott, read-back and
    /// binary) on one core, the loop split this way took the same time as
    /// the loop in one piece, every workload inside the noise and the
    /// geometric mean of the ratios 1.00, and ran 1 to 5% fewer
    /// instructions under cachegrind. Kept out of line, the methods cost a
    /// call and a returned [`Transition`] a step, which reading back takes
    /// one node at a time: `read-back/power-of-two` took 1.9 times as long,
    /// on 13% more instructions. Evaluation goes on inside
    /// [`Self::evaluate`] for as long as it can, so that a function applied
    /// the moment it is evaluated never comes back through the dispatch.
    fn transitions(
        &mut self,
        store: &mut TermStore,
        fuel: Fuel,
        read_back: ReadBackLimit,
    ) -> Result<Outcome, MachineError> {
        let limit = self.metrics.beta_steps.saturating_add(fuel.get());
        let read_back = self.metrics.read_back_steps.saturating_add(read_back.get());
        let mut control = self.control;
        loop {
            let transition = match control {
                Control::Evaluate { code, environment } => self.evaluate(code, environment, limit),
                Control::Continue(value) => self.continue_with(value, limit),
                // Every transition of reading back is one step of it, and a
                // neutral term taken apart one more for each argument: it
                // is checked before it is taken, and a stop leaves the
                // machine as it was before the transition.
                Control::Normalize(_) | Control::Rebuild(_)
                    if self.metrics.read_back_steps >= read_back =>
                {
                    self.control = control;
                    return Ok(Outcome::OutOfReadBack(()));
                }
                Control::Normalize(value) => self.normalize(store, value, read_back),
                Control::Rebuild(term) => self.rebuild(store, term, read_back),
                Control::Halted(term) => {
                    self.control = control;
                    return Ok(Outcome::Finished(term));
                }
            };
            match transition {
                Transition::To(next) => control = next,
                Transition::Stop(outcome) => return outcome,
            }
        }
    }

    /// Evaluates `code` in `environment`, and goes on with the code a
    /// function's body or a forced thunk leads to, until a value has
    /// nowhere to go but [`Control::Continue`] or the fuel ends.
    #[inline(always)]
    fn evaluate(
        &mut self,
        mut code: CodeId,
        mut environment: Environment,
        limit: u64,
    ) -> Transition {
        loop {
            self.metrics.instructions += 1;
            // An instruction either goes on with other code, or
            // ends by evaluating a thunk: a variable's, its own or
            // that of the function it applies, or a global's.
            let binding = match self.code.instruction(code) {
                Instruction::Variable(index) => self.heap.find(environment, index),
                Instruction::Global(global) => Binding::Bound(self.global(global)),
                Instruction::Abstraction { body } => {
                    let Some(&Frame::Argument(argument)) = self.stack.last() else {
                        let value = Value::Closure { body, environment };
                        match self.resume(value, limit) {
                            Resumption::Evaluate { code: next, environment: bound } => {
                                code = next;
                                environment = bound;
                                continue;
                            }
                            Resumption::Elsewhere => {
                                let control = Control::Continue(value);
                                return Transition::To(control);
                            }
                            Resumption::OutOfFuel => {
                                self.control = Control::Continue(value);
                                return Transition::Stop(Ok(Outcome::OutOfFuel(())));
                            }
                        }
                    };
                    if self.metrics.beta_steps == limit {
                        // Not executed: it is counted when the run
                        // comes back to it.
                        self.metrics.instructions -= 1;
                        self.control = Control::Evaluate { code, environment };
                        return Transition::Stop(Ok(Outcome::OutOfFuel(())));
                    }
                    self.stack.pop();
                    environment = self.beta(environment, argument, body);
                    code = body;
                    continue;
                }
                Instruction::ClosedAbstraction { body } => {
                    let Some(&Frame::Argument(argument)) = self.stack.last() else {
                        let value = Value::Closure { body, environment: Environment::EMPTY };
                        match self.resume(value, limit) {
                            Resumption::Evaluate { code: next, environment: bound } => {
                                code = next;
                                environment = bound;
                                continue;
                            }
                            Resumption::Elsewhere => {
                                let control = Control::Continue(value);
                                return Transition::To(control);
                            }
                            Resumption::OutOfFuel => {
                                self.control = Control::Continue(value);
                                return Transition::Stop(Ok(Outcome::OutOfFuel(())));
                            }
                        }
                    };
                    if self.metrics.beta_steps == limit {
                        // Not executed, as above.
                        self.metrics.instructions -= 1;
                        self.control = Control::Evaluate { code, environment };
                        return Transition::Stop(Ok(Outcome::OutOfFuel(())));
                    }
                    self.stack.pop();
                    environment = self.beta(Environment::EMPTY, argument, body);
                    code = body;
                    continue;
                }
                Instruction::Apply { function, argument } => {
                    let delayed = ThunkState::Delayed { code: argument, environment };
                    let thunk = self.heap.allocate(delayed);
                    self.metrics.thunks_created += 1;
                    self.stack.push(Frame::Argument(thunk));
                    match function.kind() {
                        HeadKind::Code(function) => {
                            code = function;
                            continue;
                        }
                        HeadKind::Variable(index) => self.head(environment, index),
                    }
                }
                Instruction::ApplyVariable { function, argument } => {
                    let thunk = match self.heap.find(environment, argument) {
                        Binding::Bound(thunk) => thunk,
                        Binding::Outside(index) => self.free_variable_thunk(index),
                    };
                    self.stack.push(Frame::Argument(thunk));
                    match function.kind() {
                        HeadKind::Code(function) => {
                            code = function;
                            continue;
                        }
                        HeadKind::Variable(index) => self.head(environment, index),
                    }
                }
                Instruction::ApplyGlobal { function, argument } => {
                    let thunk = self.global(argument);
                    self.stack.push(Frame::Argument(thunk));
                    match function.kind() {
                        HeadKind::Code(function) => {
                            code = function;
                            continue;
                        }
                        HeadKind::Variable(index) => self.head(environment, index),
                    }
                }
                Instruction::ApplyAbstraction { function, body } => {
                    let closure = Value::Closure { body, environment };
                    let thunk = self.heap.allocate(ThunkState::Evaluated(closure));
                    self.stack.push(Frame::Argument(thunk));
                    match function.kind() {
                        HeadKind::Code(function) => {
                            code = function;
                            continue;
                        }
                        HeadKind::Variable(index) => self.head(environment, index),
                    }
                }
            };
            let thunk = match binding {
                Binding::Bound(thunk) => thunk,
                Binding::Outside(index) => {
                    let control = Control::Continue(self.free_variable(index));
                    return Transition::To(control);
                }
            };
            match self.enter(thunk) {
                ThunkState::Delayed { code: delayed, environment: captured } => {
                    code = delayed;
                    environment = captured;
                }
                ThunkState::Evaluated(value) => match self.resume(value, limit) {
                    Resumption::Evaluate { code: body, environment: bound } => {
                        code = body;
                        environment = bound;
                    }
                    Resumption::Elsewhere => {
                        let control = Control::Continue(value);
                        return Transition::To(control);
                    }
                    Resumption::OutOfFuel => {
                        self.control = Control::Continue(value);
                        return Transition::Stop(Ok(Outcome::OutOfFuel(())));
                    }
                },
            }
        }
    }

    /// Hands `value` to what waits for it: a function to its argument, a
    /// neutral term to the argument it is applied to, or read-back.
    #[inline(always)]
    fn continue_with(&mut self, value: Value, limit: u64) -> Transition {
        match self.resume(value, limit) {
            Resumption::Evaluate { code, environment } => {
                Transition::To(Control::Evaluate { code, environment })
            }
            Resumption::OutOfFuel => {
                self.control = Control::Continue(value);
                Transition::Stop(Ok(Outcome::OutOfFuel(())))
            }
            Resumption::Elsewhere => match (self.stack.last().copied(), value) {
                (Some(Frame::Argument(argument)), Value::Neutral { level, spine }) => {
                    self.stack.pop();
                    let spine = self.heap.push_argument(spine, argument);
                    Transition::To(Control::Continue(Value::Neutral { level, spine }))
                }
                (
                    Some(Frame::Abstraction | Frame::SpineFunction(_) | Frame::CacheNormalForm(_))
                    | None,
                    _,
                ) => Transition::To(Control::Normalize(value)),
                (Some(Frame::Argument(_) | Frame::Update(_)), _) => {
                    unreachable!("a closure is applied and an update made by resuming")
                }
                (Some(Frame::SpineArgument(_)), _) => {
                    unreachable!("spine arguments are consumed before evaluation resumes")
                }
            },
        }
    }

    /// Reads a value back: under the binder of a closure, or into the head
    /// of a neutral term and the arguments still to be read.
    #[inline(always)]
    fn normalize(&mut self, store: &mut TermStore, value: Value, read_back: u64) -> Transition {
        match value {
            Value::Closure { body, environment } => {
                if self.depth.get() >= self.capacity.levels {
                    // Nothing has been changed for this transition:
                    // the machine stays where it was before it.
                    self.control = Control::Normalize(value);
                    return Transition::Stop(Err(self.too_many_binders(self.depth)));
                }
                let variable =
                    Value::Neutral { level: self.depth.next_level(), spine: Spine::EMPTY };
                let variable = self.heap.allocate(ThunkState::Evaluated(variable));
                let mut environment = self.heap.bind(environment, variable);
                self.depth = self.depth.inside_binder();
                self.stack.push(Frame::Abstraction);
                self.metrics.read_back_steps += 1;
                self.collect_if_due(body, &mut environment);
                Transition::To(Control::Evaluate { code: body, environment })
            }
            Value::Neutral { level, spine } => {
                // The head, and then the arguments as long as there
                // are steps for them.
                let available = read_back - self.metrics.read_back_steps;
                let frames = self.stack.len();
                let mut steps = 1;
                let mut remaining = spine;
                while let Some((argument, before)) = self.heap.last_argument(remaining) {
                    if steps == available {
                        self.stack.truncate(frames);
                        self.control = Control::Normalize(value);
                        return Transition::Stop(Ok(Outcome::OutOfReadBack(())));
                    }
                    self.stack.push(Frame::SpineArgument(argument));
                    steps += 1;
                    remaining = before;
                }
                self.metrics.read_back_steps += steps;
                Transition::To(Control::Rebuild(store.var(level.index_at(self.depth))))
            }
        }
    }

    /// Puts `term`, read back, into the frame it was read for.
    #[inline(always)]
    fn rebuild(&mut self, store: &mut TermStore, term: TermId, read_back: u64) -> Transition {
        let mut control = Control::Rebuild(term);
        match self.stack.pop() {
            None => control = Control::Halted(term),
            Some(Frame::SpineArgument(thunk)) => {
                self.stack.push(Frame::SpineFunction(term));
                match self.normalize_thunk(store, thunk, read_back) {
                    Ok(next) => control = next,
                    Err(OutOfSteps) => {
                        // Nothing has changed but what moving a
                        // normal form remembers.
                        self.stack.pop();
                        self.stack.push(Frame::SpineArgument(thunk));
                        self.control = Control::Rebuild(term);
                        return Transition::Stop(Ok(Outcome::OutOfReadBack(())));
                    }
                }
            }
            Some(Frame::SpineFunction(function)) => {
                control = Control::Rebuild(store.app(function, term));
            }
            Some(Frame::Abstraction) => {
                self.depth = self.depth.outside_binder();
                control = Control::Rebuild(store.abs(term));
            }
            Some(Frame::CacheNormalForm(thunk)) => {
                let thunk = self.heap.resolve(thunk);
                self.heap.record_normal_form(thunk, self.depth, term);
            }
            Some(Frame::Argument(_) | Frame::Update(_)) => {
                unreachable!("evaluation frames are consumed before read-back resumes")
            }
        }
        self.metrics.read_back_steps += 1;
        Transition::To(control)
    }

    /// Looks up the variable an application applies. This is the
    /// variable's own instruction, run without a dispatch of its own, and
    /// it is counted as one.
    #[inline(always)]
    fn head(&mut self, environment: Environment, index: Index) -> Binding {
        self.metrics.instructions += 1;
        self.heap.find(environment, index)
    }

    /// Hands a weak head normal form to the frames of evaluation that wait
    /// for it: stores it in every thunk whose update is on top of the stack
    /// and, if it is a closure and an argument comes next, performs the
    /// beta-step. Anything else is left on the stack for the caller to
    /// handle, with the value.
    ///
    /// This is what [`Control::Continue`] does to these frames, done
    /// without leaving evaluation: a variable bound to a function, or a
    /// function that has just been built, goes straight on to its body. It
    /// changes no state that the long way round would not change, in the
    /// same order, so a run that stops for fuel here stops where the other
    /// would have.
    #[inline(always)]
    fn resume(&mut self, value: Value, limit: u64) -> Resumption {
        loop {
            match self.stack.last().copied() {
                Some(Frame::Update(thunk)) => {
                    self.stack.pop();
                    self.heap.update(thunk, value);
                }
                Some(Frame::Argument(argument)) => {
                    let Value::Closure { body, environment } = value else {
                        return Resumption::Elsewhere;
                    };
                    if self.metrics.beta_steps == limit {
                        return Resumption::OutOfFuel;
                    }
                    self.stack.pop();
                    let environment = self.beta(environment, argument, body);
                    return Resumption::Evaluate { code: body, environment };
                }
                Some(_) | None => return Resumption::Elsewhere,
            }
        }
    }

    /// Performs a beta-step: binds the abstraction's variable to `argument`
    /// and returns the environment in which `body` runs next.
    #[inline]
    fn beta(&mut self, environment: Environment, argument: ThunkId, body: CodeId) -> Environment {
        self.metrics.beta_steps += 1;
        let mut environment = self.heap.bind(environment, argument);
        self.collect_if_due(body, &mut environment);
        environment
    }

    /// Starts using the value of a thunk. Returns the value if the thunk has
    /// been evaluated; otherwise returns the delayed computation, having
    /// arranged for its result to be stored once the caller has run it.
    ///
    /// If the result is going straight into another thunk anyway, because an
    /// update for that thunk is on top of the stack, the two thunks will have
    /// the same value. The waiting thunk is then made an indirection to this
    /// one and its update is reused, instead of stacking a second update.
    /// This is what keeps the stack flat across tail calls: without it, a
    /// loop that selects its continuation through a thunk would push one
    /// update per iteration.
    ///
    /// Always inlined: left to itself the compiler keeps this as a function
    /// that the two hottest instructions call, and the benchmarks that
    /// compute run 4 to 12% longer for it.
    #[inline(always)]
    fn enter(&mut self, thunk: ThunkId) -> ThunkState {
        let (thunk, state) = self.heap.resolve_state(thunk);
        if let ThunkState::Delayed { .. } = state {
            self.metrics.thunks_forced += 1;
            if let Some(Frame::Update(waiting)) = self.stack.last_mut() {
                self.heap.redirect(*waiting, thunk);
                *waiting = thunk;
            } else {
                self.stack.push(Frame::Update(thunk));
            }
        }
        state
    }

    /// A thunk for a variable bound outside the term, to pass as an
    /// argument. Such a variable has no thunk of its own: one is made where
    /// one is needed, and it is garbage as soon as the argument is.
    fn free_variable_thunk(&mut self, index: Index) -> ThunkId {
        let free = self.free_variable(index);
        self.heap.allocate(ThunkState::Evaluated(free))
    }

    /// The thunk shared by all occurrences of a closed subterm.
    #[inline]
    fn global(&mut self, global: GlobalId) -> ThunkId {
        match self.globals[global.position()] {
            Some(thunk) => thunk,
            None => self.create_global(global),
        }
    }

    #[cold]
    fn create_global(&mut self, global: GlobalId) -> ThunkId {
        let code = self.code.global_body(global);
        let environment = Environment::EMPTY;
        let state = match self.code.instruction(code) {
            // A closed abstraction is a value from the start.
            Instruction::ClosedAbstraction { body } => {
                ThunkState::Evaluated(Value::Closure { body, environment })
            }
            _ => {
                self.metrics.thunks_created += 1;
                ThunkState::Delayed { code, environment }
            }
        };
        let thunk = self.heap.allocate(state);
        self.globals[global.position()] = Some(thunk);
        self.created_globals.push(global);
        thunk
    }

    /// Starts normalising a thunk, or reuses its normal form if it has been
    /// normalised before, moved to the depth it is wanted at.
    ///
    /// Moving a normal form takes steps of reading back, and the
    /// transition this is part of takes one more. If they would take the
    /// count past `read_back`, nothing changes but what the moving
    /// remembers, so that the run, continued, pays only for the rest: the
    /// moving first, so that a run continued with a single step more still
    /// gets on.
    pub(super) fn normalize_thunk(
        &mut self,
        store: &mut TermStore,
        thunk: ThunkId,
        read_back: u64,
    ) -> Result<Control, OutOfSteps> {
        let thunk = self.heap.resolve(thunk);
        if let Some((depth, term)) = self.heap.normal_form(thunk) {
            let depths = (depth.get(), self.depth.get());
            let steps = &mut self.metrics.read_back_steps;
            let moved = self.reindexer.reindex(store, term, depths, steps, read_back)?;
            if *steps >= read_back {
                return Err(OutOfSteps);
            }
            return Ok(Control::Rebuild(moved));
        }
        self.stack.push(Frame::CacheNormalForm(thunk));
        Ok(match self.heap.state(thunk) {
            ThunkState::Delayed { code, environment } => {
                self.metrics.thunks_forced += 1;
                self.stack.push(Frame::Update(thunk));
                Control::Evaluate { code, environment }
            }
            ThunkState::Evaluated(value) => Control::Normalize(value),
        })
    }
}
