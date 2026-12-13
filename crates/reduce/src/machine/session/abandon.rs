//! Dropping a run before it has finished.

use lambda_term::Depth;

use super::{RootId, Session, SessionError};
use crate::machine::code::CodeId;
use crate::machine::frame::Frame;
use crate::machine::heap::{Environment, ThunkId, ThunkState, Value};
use crate::machine::{Control, Machine};

/// What a computation under way has reached, innermost first: what a
/// thunk being evaluated is left as when its run is dropped.
#[derive(Clone, Copy)]
enum Work {
    /// Code to run, in an environment.
    Computation { code: CodeId, environment: Environment },
    /// A value reached, about to be stored or applied.
    Value(Value),
    /// What a thunk being evaluated stands for.
    Thunk(ThunkId),
}

impl Session {
    /// Drops the run of the root being normalised, which stopped at a limit
    /// or failed at the binders the machine numbers, and returns that root:
    /// the session runs again, with all its roots.
    ///
    /// The root is still a root, not normalised: it can be normalised
    /// again, applied or released. What its run did is left where
    /// evaluation left it. A value found stays found, and a normal form
    /// recorded for a thunk stays recorded. A computation under way, the
    /// root's own or that of a thunk it forced, shared with other roots or
    /// not, is left as what it had reached: a delayed computation that,
    /// when forced again, takes only the beta-steps it had still to take.
    /// What reading back had built of the root's normal form is dropped,
    /// and normalising the root again reads it back from the start: the
    /// beta-steps reading back had taken under binders, on thunks made
    /// there, are taken again. The beta-steps already taken are those the
    /// calls of [`normalize`](Self::normalize) and [`resume`](Self::resume)
    /// returned; dropping costs a step back down the stack and at most one
    /// thunk for each argument a computation under way was still to be
    /// applied to.
    ///
    /// # Errors
    ///
    /// [`SessionError::Idle`] if nothing is being normalised.
    pub fn abandon(&mut self) -> Result<RootId, SessionError> {
        let Some(root) = self.running else { return Err(SessionError::Idle) };
        let apply =
            self.applications[0].expect("the application to one argument is compiled first");
        self.machine.abandon(apply);
        self.running = None;
        self.failed = None;
        Ok(root)
    }
}

impl Machine {
    /// Empties the stack, leaving every thunk being evaluated as what its
    /// evaluation has reached; `apply` is the code applying the variable
    /// `1` to the variable `0`.
    fn abandon(&mut self, apply: CodeId) {
        // Evaluation's frames are above those of reading back: from the
        // top down, the arguments a computation is to be applied to and the
        // thunks waiting for its value.
        let mut work = match self.control {
            Control::Evaluate { code, environment } => {
                Some(Work::Computation { code, environment })
            }
            Control::Continue(value) => Some(Work::Value(value)),
            Control::Normalize(_) | Control::Rebuild(_) | Control::Halted(_) => None,
        };
        let mut arguments = Vec::new();
        while let Some(frame) = self.stack.pop() {
            match frame {
                Frame::Argument(argument) => arguments.push(argument),
                Frame::Update(thunk) => {
                    let reached = work.expect("a thunk is updated with what evaluation reaches");
                    self.leave(thunk, reached, &arguments, apply);
                    arguments.clear();
                    work = Some(Work::Thunk(thunk));
                }
                // The arguments gathered since the last update are those of
                // a body being evaluated under the binders of reading back,
                // which no thunk stands for: they go with reading back.
                Frame::Abstraction
                | Frame::SpineArgument(_)
                | Frame::SpineFunction(_)
                | Frame::CacheNormalForm(_) => {
                    debug_assert!(
                        self.stack
                            .iter()
                            .all(|frame| !matches!(frame, Frame::Argument(_) | Frame::Update(_))),
                        "evaluation's frames are above those of reading back"
                    );
                    break;
                }
            }
        }
        self.stack.clear();
        self.depth = Depth::ZERO;
    }

    /// Leaves `thunk` as `reached` applied to `arguments`, the first first.
    fn leave(&mut self, thunk: ThunkId, reached: Work, arguments: &[ThunkId], apply: CodeId) {
        let heap = &mut self.heap;
        let Some((&last, before)) = arguments.split_last() else {
            match reached {
                Work::Computation { code, environment } => heap.suspend(thunk, code, environment),
                Work::Value(value) => heap.update(thunk, value),
                Work::Thunk(inner) => {
                    // A thunk whose evaluation needs its own value has
                    // none: left as it is, it is evaluated again, as
                    // endlessly.
                    let inner = heap.resolve(inner);
                    if inner != thunk {
                        heap.redirect(thunk, inner);
                    }
                }
            }
            return;
        };
        let mut function = match reached {
            Work::Computation { code, environment } => {
                heap.allocate(ThunkState::Delayed { code, environment })
            }
            Work::Value(value) => heap.allocate(ThunkState::Evaluated(value)),
            Work::Thunk(inner) => inner,
        };
        for &argument in before {
            let environment = heap.bind(Environment::EMPTY, function);
            let environment = heap.bind(environment, argument);
            function = heap.allocate(ThunkState::Delayed { code: apply, environment });
        }
        let environment = heap.bind(Environment::EMPTY, function);
        let environment = heap.bind(environment, last);
        heap.suspend(thunk, apply, environment);
    }
}
