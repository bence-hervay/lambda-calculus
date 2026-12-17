//! What the decoding asks of the machine's state while it analyses and
//! writes it: which thunks are written as their normal forms, which
//! abstractions are being read back, which subterms are computations.

use lambda_term::Level;

use crate::machine::Machine;
use crate::machine::code::{GlobalId, Instruction};
use crate::machine::frame::Frame;
use crate::machine::heap::{Spine, ThunkId, ThunkState, Value};

use super::{Analysis, Cut, Key};

impl Machine {
    /// The values that the frames from `start` to `end` holding the
    /// function of a spine stand for, by position, where the machine is
    /// reading back the arguments of a thunk's value: the variable applied
    /// to the arguments read back so far. The frames are those above the
    /// cut `first`, if any.
    ///
    /// Reading back a variable applied to arguments, the machine keeps the
    /// arguments still to read as frames and the variable applied to the
    /// normal forms of the others as a term. The arguments are those of the
    /// thunk's value, so the term is the value with fewer arguments: as
    /// many fewer as there are frames of arguments below it, and one more
    /// for the argument it is reading.
    pub(in crate::machine::decode::shared) fn spine_values(
        &mut self,
        analysis: &Analysis,
        (start, end): (usize, usize),
        first: Option<usize>,
        values: &mut Vec<(usize, Value)>,
    ) {
        values.clear();
        let neutral = |machine: &Self, cut: usize| {
            // A thunk being evaluated holds nothing to read.
            let Cut { thunk, evaluating, .. } = analysis.cuts[cut];
            if evaluating {
                return None;
            }
            match machine.heap.state(thunk) {
                ThunkState::Evaluated(Value::Neutral { level, spine }) => {
                    Some((level, spine, 0u32))
                }
                ThunkState::Evaluated(Value::Closure { .. }) | ThunkState::Delayed { .. } => None,
            }
        };
        let mut reading = first.and_then(|cut| neutral(self, cut));
        for position in start..end {
            match self.stack[position] {
                Frame::Update(thunk) | Frame::CacheNormalForm(thunk) => {
                    let thunk = self.heap.resolve(thunk);
                    if let Some(cut) = analysis.cut_of(thunk)
                        && analysis.cuts[cut].position == position
                    {
                        reading = neutral(self, cut);
                    }
                }
                Frame::SpineArgument(_) => {
                    if let Some((_, _, below)) = &mut reading {
                        *below += 1;
                    }
                }
                Frame::SpineFunction(_) => {
                    if let Some((level, mut spine, below)) = reading.take() {
                        for _ in 0..=below {
                            let (_, before) =
                                self.heap.last_argument(spine).expect("the spine has the argument");
                            spine = before;
                        }
                        values.push((position, Value::Neutral { level, spine }));
                    }
                }
                Frame::Abstraction => reading = None,
                Frame::Argument(_) => {}
            }
        }
    }

    /// Whether a thunk not in progress is written as the normal form the
    /// machine read back from it, rather than as its state.
    ///
    /// Only an abstraction is: the normal form of a variable applied to
    /// arguments is the variable applied to theirs, which were read back
    /// and remembered on the way, so the state says the same with the
    /// sharing of the arguments kept. The normal form of an abstraction was
    /// read back under a binder of its own, from thunks that may be gone.
    pub(in crate::machine::decode::shared) fn written_as_normal_form(
        &self,
        thunk: ThunkId,
    ) -> bool {
        self.heap.normal_form(thunk).is_some()
            && matches!(self.heap.state(thunk), ThunkState::Evaluated(Value::Closure { .. }))
    }

    /// The number of abstractions being read back that something besides
    /// their reading back uses: their binding is defined as the reading
    /// back in progress, where the machine would apply the closure. A root
    /// of a session used only by the tuple is applied nowhere.
    pub(in crate::machine::decode::shared) fn readings_in_progress(
        &self,
        analysis: &Analysis,
    ) -> u64 {
        let bound = |thunk| {
            analysis.element(Key::Thunk(thunk)).is_some_and(|element| {
                let element = &analysis.elements[element.position()];
                element.bound && !element.is_only_in_the_tuple()
            })
        };
        let readings = analysis.cuts.iter().filter(|cut| {
            !cut.evaluating
                && bound(cut.thunk)
                && matches!(
                    self.heap.state(cut.thunk),
                    ThunkState::Evaluated(Value::Closure { .. })
                )
        });
        readings.count() as u64
    }

    /// Whether a shared closed subterm is a computation, an application
    /// the machine runs once, rather than a constant abstraction.
    pub(in crate::machine::decode::shared) fn is_shared_computation(
        &self,
        global: GlobalId,
    ) -> bool {
        let body = self.code.global_body(global);
        !matches!(self.code.instruction(body), Instruction::ClosedAbstraction { .. })
    }

    /// The level of a thunk that holds a bare variable of the state: a
    /// neutral value with no arguments, which is written as itself
    /// wherever it is used. The thunk must not be in evaluation.
    pub(in crate::machine::decode::shared) fn is_bare_variable(
        &self,
        thunk: ThunkId,
    ) -> Option<Level> {
        match self.heap.state(thunk) {
            ThunkState::Evaluated(Value::Neutral { level, spine }) if spine == Spine::EMPTY => {
                Some(level)
            }
            ThunkState::Evaluated(_) | ThunkState::Delayed { .. } => None,
        }
    }
}
