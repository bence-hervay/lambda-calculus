//! Decoding a machine state into the term it stands for.
//!
//! The decoding undoes the machine's bookkeeping: code in an environment
//! becomes the code's term with the environment substituted in, a thunk
//! becomes the term of whatever it currently holds, and each stack frame puts
//! back the piece of context it stands for. What comes out is an ordinary
//! term, beta-equal to the term the machine started from and reflecting all
//! the work done so far.

use lambda_term::{Depth, TermId, TermStore};
use rustc_hash::FxHashMap;

use super::code::{CodeId, GlobalId, Instruction};
use super::frame::Frame;
use super::heap::{Environment, Spine, ThunkId, ThunkState, Value};
use super::{Control, Machine};

/// One piece of pending decoding work.
enum Task {
    Code { code: CodeId, environment: Environment, depth: Depth },
    Thunk { thunk: ThunkId, depth: Depth },
    Value { value: Value, depth: Depth },
    BuildAbstraction,
    BuildApplication,
    RememberCode(CodeKey),
    RememberThunk(ThunkId, Depth),
}

/// Code decodes to the same term whenever it runs in the same environment at
/// the same depth. Closed code ignores both, so all its uses share one entry.
type CodeKey = (CodeId, Environment, Depth);

/// The state of one decoding pass.
#[derive(Default)]
struct Decoder {
    tasks: Vec<Task>,
    terms: Vec<TermId>,
    decoded_code: FxHashMap<CodeKey, TermId>,
    decoded_thunks: FxHashMap<(ThunkId, Depth), TermId>,
    /// Thunks that are being evaluated right now: the term of the work in
    /// progress, and the depth it was decoded at. This is more up to date
    /// than what the thunk itself still holds.
    in_progress: FxHashMap<ThunkId, (TermId, Depth)>,
}

impl Machine {
    /// The term the machine has reached.
    ///
    /// Before the first step this is the term the machine was loaded with;
    /// after it has finished, the normal form; in between, a term that the
    /// original reduces to and that reduces to the normal form.
    ///
    /// Written out as a tree the term can be much larger than the machine's
    /// state, because the state shares what the tree repeats; in the store it
    /// stays shared.
    pub fn snapshot(&mut self, store: &mut TermStore) -> TermId {
        let mark = self.heap.mark();
        let mut decoder = Decoder::default();
        let mut depth = self.depth;
        let mut focus = match self.control {
            Control::Evaluate { code, environment } => {
                self.decode(store, &mut decoder, Task::Code { code, environment, depth })
            }
            Control::Continue(value) | Control::Normalize(value) => {
                self.decode(store, &mut decoder, Task::Value { value, depth })
            }
            Control::Rebuild(term) | Control::Halted(term) => term,
        };
        for position in (0..self.stack.len()).rev() {
            match self.stack[position] {
                Frame::Argument(thunk) | Frame::SpineArgument(thunk) => {
                    let argument = self.decode(store, &mut decoder, Task::Thunk { thunk, depth });
                    focus = store.app(focus, argument);
                }
                Frame::Update(thunk) | Frame::CacheNormalForm(thunk) => {
                    let thunk = self.heap.resolve(thunk);
                    decoder.in_progress.insert(thunk, (focus, depth));
                }
                Frame::Abstraction => {
                    focus = store.abs(focus);
                    depth = depth.outside_binder();
                }
                Frame::SpineFunction(function) => focus = store.app(function, focus),
            }
        }
        // Decoding allocated variables for the binders it went under; nothing
        // in the machine refers to them.
        self.heap.release(mark);
        focus
    }

    /// Runs one decoding task to completion and returns its term.
    fn decode(&mut self, store: &mut TermStore, decoder: &mut Decoder, task: Task) -> TermId {
        decoder.tasks.push(task);
        while let Some(task) = decoder.tasks.pop() {
            match task {
                Task::Code { code, environment, depth } => {
                    self.decode_code(store, decoder, code, environment, depth);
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
                Task::RememberCode(key) => {
                    let term = *decoder.terms.last().expect("the code was decoded");
                    decoder.decoded_code.insert(key, term);
                }
                Task::RememberThunk(thunk, depth) => {
                    let term = *decoder.terms.last().expect("the thunk was decoded");
                    decoder.decoded_thunks.insert((thunk, depth), term);
                }
            }
        }
        decoder.terms.pop().expect("the task produced a term")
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
            (code, Environment::EMPTY, Depth::ZERO)
        } else {
            (code, environment, depth)
        };
        if let Some(&term) = decoder.decoded_code.get(&key) {
            decoder.terms.push(term);
            return;
        }
        decoder.tasks.push(Task::RememberCode(key));
        match self.code.instruction(code) {
            Instruction::Variable(index) => {
                let thunk = self.heap.lookup(environment, index);
                decoder.tasks.push(Task::Thunk { thunk, depth });
            }
            Instruction::Global(global) => {
                let task = self.global_task(global, depth);
                decoder.tasks.push(task);
            }
            Instruction::Abstraction { body } => {
                let task = self.abstraction_task(body, environment, depth);
                decoder.tasks.push(Task::BuildAbstraction);
                decoder.tasks.push(task);
            }
            Instruction::ClosedAbstraction { body } => {
                let task = self.abstraction_task(body, Environment::EMPTY, depth);
                decoder.tasks.push(Task::BuildAbstraction);
                decoder.tasks.push(task);
            }
            Instruction::Apply { function, argument } => {
                decoder.tasks.push(Task::BuildApplication);
                decoder.tasks.push(Task::Code { code: argument, environment, depth });
                decoder.tasks.push(Task::Code { code: function, environment, depth });
            }
            Instruction::ApplyVariable { function, argument } => {
                let thunk = self.heap.lookup(environment, argument);
                decoder.tasks.push(Task::BuildApplication);
                decoder.tasks.push(Task::Thunk { thunk, depth });
                decoder.tasks.push(Task::Code { code: function, environment, depth });
            }
            Instruction::ApplyGlobal { function, argument } => {
                let task = self.global_task(argument, depth);
                decoder.tasks.push(Task::BuildApplication);
                decoder.tasks.push(task);
                decoder.tasks.push(Task::Code { code: function, environment, depth });
            }
            Instruction::ApplyAbstraction { function, body } => {
                let task = self.abstraction_task(body, environment, depth);
                decoder.tasks.push(Task::BuildApplication);
                decoder.tasks.push(Task::BuildAbstraction);
                decoder.tasks.push(task);
                decoder.tasks.push(Task::Code { code: function, environment, depth });
            }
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
        if let Some(&(term, decoded_at)) = decoder.in_progress.get(&thunk) {
            let term = self.reindex(store, term, decoded_at.get(), depth.get());
            decoder.terms.push(term);
        } else if let Some(&term) = decoder.decoded_thunks.get(&(thunk, depth)) {
            decoder.terms.push(term);
        } else if let Some((read_back_at, term)) = self.heap.normal_form(thunk) {
            let term = self.reindex(store, term, read_back_at.get(), depth.get());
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
                let task = self.abstraction_task(body, environment, depth);
                decoder.tasks.push(Task::BuildAbstraction);
                decoder.tasks.push(task);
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

    /// The task that decodes the body of an abstraction: the body's code,
    /// with the abstraction's variable bound to a fresh neutral value.
    fn abstraction_task(&mut self, body: CodeId, environment: Environment, depth: Depth) -> Task {
        let variable = Value::Neutral { level: depth.next_level(), spine: Spine::EMPTY };
        let variable = self.heap.allocate(ThunkState::Evaluated(variable));
        let environment = self.heap.bind(environment, variable);
        Task::Code { code: body, environment, depth: depth.inside_binder() }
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
