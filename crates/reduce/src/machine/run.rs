//! The machine's transition loop.

use lambda_term::{Index, TermId, TermStore};

use super::code::{CodeId, GlobalId, Instruction};
use super::error::MachineError;
use super::frame::Frame;
use super::heap::{Binding, Environment, Spine, ThunkId, ThunkState, Value};
use super::{Control, Machine};
use crate::fuel::Fuel;
use crate::reduction::Outcome;

impl Machine {
    /// Runs until the term is normal or `fuel` more beta-steps have been
    /// performed.
    ///
    /// After [`Outcome::OutOfFuel`] the machine is paused, not broken:
    /// [`snapshot`](Self::snapshot) shows the term it has reached, and calling
    /// `run` again continues where it stopped. The normal form is built in
    /// `store`.
    ///
    /// # Panics
    ///
    /// Panics if `store` is not the store the machine was created from, and
    /// if reading the normal form back takes the machine under more than
    /// 2^29 binders, those its free variables refer to included.
    pub fn run(&mut self, store: &mut TermStore, fuel: Fuel) -> Outcome {
        self.advance(store, fuel).unwrap_or_else(|error| panic!("{error}"))
    }

    /// [`run`](Self::run), reporting a limit of the machine instead of
    /// panicking.
    ///
    /// # Errors
    ///
    /// Returns [`MachineError::TooManyBinders`] when reading the normal form
    /// back would take the machine under more binders than it has levels
    /// for. The machine is then in the state before the transition that
    /// needed the level: its metrics count what was done, a snapshot shows
    /// the term reached, and running again returns the same error.
    pub(crate) fn advance(
        &mut self,
        store: &mut TermStore,
        fuel: Fuel,
    ) -> Result<Outcome, MachineError> {
        self.assert_store(store);
        let outcome = self.transitions(store, fuel);
        // The heap shrinks only in a collection, which notes its size first.
        self.metrics.peak_heap_objects = self.metrics.peak_heap_objects.max(self.heap.objects());
        outcome
    }

    /// The transition loop.
    fn transitions(&mut self, store: &mut TermStore, fuel: Fuel) -> Result<Outcome, MachineError> {
        let limit = self.metrics.beta_steps.saturating_add(fuel.get());
        let mut control = self.control;
        'machine: loop {
            match control {
                Control::Evaluate { mut code, mut environment } => loop {
                    self.metrics.instructions += 1;
                    match self.code.instruction(code) {
                        Instruction::Variable(index) => {
                            let thunk = match self.heap.lookup(environment, index) {
                                Binding::Bound(thunk) => thunk,
                                Binding::Outside(index) => {
                                    control = Control::Continue(self.free_variable(index));
                                    continue 'machine;
                                }
                            };
                            match self.enter(thunk) {
                                ThunkState::Delayed { code: delayed, environment: captured } => {
                                    code = delayed;
                                    environment = captured;
                                }
                                ThunkState::Evaluated(value) => {
                                    control = Control::Continue(value);
                                    continue 'machine;
                                }
                            }
                        }
                        Instruction::Global(global) => {
                            let thunk = self.global(global);
                            match self.enter(thunk) {
                                ThunkState::Delayed { code: delayed, environment: captured } => {
                                    code = delayed;
                                    environment = captured;
                                }
                                ThunkState::Evaluated(value) => {
                                    control = Control::Continue(value);
                                    continue 'machine;
                                }
                            }
                        }
                        Instruction::Abstraction { body } => {
                            let Some(&Frame::Argument(argument)) = self.stack.last() else {
                                control = Control::Continue(Value::Closure { body, environment });
                                continue 'machine;
                            };
                            if self.metrics.beta_steps == limit {
                                // Not executed: it is counted when the run
                                // comes back to it.
                                self.metrics.instructions -= 1;
                                self.control = Control::Evaluate { code, environment };
                                return Ok(Outcome::OutOfFuel);
                            }
                            self.stack.pop();
                            environment = self.beta(environment, argument, body);
                            code = body;
                        }
                        Instruction::ClosedAbstraction { body } => {
                            let Some(&Frame::Argument(argument)) = self.stack.last() else {
                                let environment = Environment::EMPTY;
                                control = Control::Continue(Value::Closure { body, environment });
                                continue 'machine;
                            };
                            if self.metrics.beta_steps == limit {
                                // Not executed, as above.
                                self.metrics.instructions -= 1;
                                self.control = Control::Evaluate { code, environment };
                                return Ok(Outcome::OutOfFuel);
                            }
                            self.stack.pop();
                            environment = self.beta(Environment::EMPTY, argument, body);
                            code = body;
                        }
                        Instruction::Apply { function, argument } => {
                            let delayed = ThunkState::Delayed { code: argument, environment };
                            let thunk = self.heap.allocate(delayed);
                            self.metrics.thunks_created += 1;
                            self.stack.push(Frame::Argument(thunk));
                            code = function;
                        }
                        Instruction::ApplyVariable { function, argument } => {
                            let thunk = match self.heap.lookup(environment, argument) {
                                Binding::Bound(thunk) => thunk,
                                Binding::Outside(index) => self.free_variable_thunk(index),
                            };
                            self.stack.push(Frame::Argument(thunk));
                            code = function;
                        }
                        Instruction::ApplyGlobal { function, argument } => {
                            let thunk = self.global(argument);
                            self.stack.push(Frame::Argument(thunk));
                            code = function;
                        }
                        Instruction::ApplyAbstraction { function, body } => {
                            let closure = Value::Closure { body, environment };
                            let thunk = self.heap.allocate(ThunkState::Evaluated(closure));
                            self.stack.push(Frame::Argument(thunk));
                            code = function;
                        }
                    }
                },
                Control::Continue(value) => match self.stack.last().copied() {
                    Some(Frame::Update(thunk)) => {
                        self.stack.pop();
                        self.heap.update(thunk, value);
                    }
                    Some(Frame::Argument(argument)) => match value {
                        Value::Closure { body, environment } => {
                            if self.metrics.beta_steps == limit {
                                self.control = control;
                                return Ok(Outcome::OutOfFuel);
                            }
                            self.stack.pop();
                            let environment = self.beta(environment, argument, body);
                            control = Control::Evaluate { code: body, environment };
                        }
                        Value::Neutral { level, spine } => {
                            self.stack.pop();
                            let spine = self.heap.push_argument(spine, argument);
                            control = Control::Continue(Value::Neutral { level, spine });
                        }
                    },
                    Some(
                        Frame::Abstraction | Frame::SpineFunction(_) | Frame::CacheNormalForm(_),
                    )
                    | None => control = Control::Normalize(value),
                    Some(Frame::SpineArgument(_)) => {
                        unreachable!("spine arguments are consumed before evaluation resumes")
                    }
                },
                Control::Normalize(value) => match value {
                    Value::Closure { body, environment } => {
                        if self.depth.get() >= self.capacity.levels {
                            // Nothing has been changed for this transition:
                            // the machine stays where it was before it.
                            self.control = control;
                            return Err(self.too_many_binders(self.depth));
                        }
                        let variable =
                            Value::Neutral { level: self.depth.next_level(), spine: Spine::EMPTY };
                        let variable = self.heap.allocate(ThunkState::Evaluated(variable));
                        let mut environment = self.heap.bind(environment, variable);
                        self.depth = self.depth.inside_binder();
                        self.stack.push(Frame::Abstraction);
                        self.collect_if_due(body, &mut environment);
                        control = Control::Evaluate { code: body, environment };
                    }
                    Value::Neutral { level, spine } => {
                        let head = store.var(level.index_at(self.depth));
                        let mut remaining = spine;
                        while let Some((argument, before)) = self.heap.last_argument(remaining) {
                            self.stack.push(Frame::SpineArgument(argument));
                            remaining = before;
                        }
                        control = Control::Rebuild(head);
                    }
                },
                Control::Rebuild(term) => match self.stack.pop() {
                    None => control = Control::Halted(term),
                    Some(Frame::SpineArgument(thunk)) => {
                        self.stack.push(Frame::SpineFunction(term));
                        control = self.normalize_thunk(store, thunk);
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
                },
                Control::Halted(_) => {
                    self.control = control;
                    return Ok(Outcome::Finished);
                }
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
        let thunk = self.heap.resolve(thunk);
        let state = self.heap.state(thunk);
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
    /// normalised before.
    fn normalize_thunk(&mut self, store: &mut TermStore, thunk: ThunkId) -> Control {
        let thunk = self.heap.resolve(thunk);
        if let Some((depth, term)) = self.heap.normal_form(thunk) {
            return Control::Rebuild(self.reindex(store, term, depth.get(), self.depth.get()));
        }
        self.stack.push(Frame::CacheNormalForm(thunk));
        match self.heap.state(thunk) {
            ThunkState::Delayed { code, environment } => {
                self.metrics.thunks_forced += 1;
                self.stack.push(Frame::Update(thunk));
                Control::Evaluate { code, environment }
            }
            ThunkState::Evaluated(value) => Control::Normalize(value),
        }
    }

    /// Moves a term that was read back under `from` binders to a position
    /// under `to` binders.
    pub(super) fn reindex(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        from: u32,
        to: u32,
    ) -> TermId {
        if from == to || store.is_closed(term) {
            return term;
        }
        self.shifter
            .shift(store, term, i64::from(to) - i64::from(from))
            .expect("a normal form only refers to binders that are still in scope")
    }
}
