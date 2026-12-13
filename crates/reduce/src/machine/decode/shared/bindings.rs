//! Where the bindings of a shared form are.
//!
//! A binding `(λ. body) definition` looks like any redex, and the program
//! has redexes of its own that it has not reduced yet. So a shared form
//! carries, beside its term, the places of its bindings: the term's
//! skeleton, the nodes on the way from the root to every binding, written
//! in prefix order. Everything off the skeleton is free of bindings.

use lambda_term::Depth;

use super::analysis::{Analysis, Key};
use super::layout::Layout;
use crate::machine::Machine;
use crate::machine::frame::Frame;
use crate::machine::heap::ThunkState;

/// One node of the skeleton of a shared form, read in prefix order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Step {
    /// An abstraction with bindings in its body, whose steps follow.
    Abstraction,
    /// A binding `(λ. body) definition`. The steps of the definition
    /// follow, and those of the body start at this position.
    Binding { body: u32 },
    /// An application with bindings in its function only, whose steps
    /// follow.
    Function,
    /// An application with bindings in its argument only, whose steps
    /// follow.
    Argument,
    /// A term without bindings.
    Plain,
}

/// What a binding of a shared form binds: what the thunk it stands for
/// held when the form was taken.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BindingKind {
    /// A computation that has not started: code in an environment, or a
    /// shared closed subterm that has not been evaluated.
    Computation,
    /// The value of a finished computation, an abstraction or a variable
    /// applied to arguments.
    Value,
    /// The normal form a value was read back to.
    NormalForm,
    /// A computation in progress, evaluation or reading back: the
    /// definition holds the frames of its work so far.
    InProgress,
}

/// The bindings of a [`SharedForm`](super::SharedForm): where they are in
/// its term, and what each binds.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Bindings {
    pub(crate) steps: Vec<Step>,
    kinds: Vec<BindingKind>,
}

impl Bindings {
    /// The number of bindings.
    #[must_use]
    pub fn len(&self) -> usize {
        self.kinds.len()
    }

    /// Whether there are none: the shared form is then the reduct.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    /// What each binding binds, in the order the bindings appear in the
    /// term written out from left to right.
    #[must_use]
    pub fn kinds(&self) -> &[BindingKind] {
        &self.kinds
    }

    /// The number of bindings of each kind.
    #[must_use]
    pub fn count(&self, kind: BindingKind) -> usize {
        self.kinds.iter().filter(|&&each| each == kind).count()
    }
}

/// Pending work of writing the skeleton.
enum Work {
    /// Go on with the frames of the path at `path` from `position`, at the
    /// machine's `depth`. Its steps started at `start`, and none after
    /// `keep` precede a binding.
    Path { path: usize, position: usize, depth: Depth, start: u32, keep: u32, resumed: bool },
    /// Write the bindings at `depth` from the `next`.
    Bindings { depth: Depth, next: usize },
    /// The definition of the binding written at `step` ends here: its body
    /// starts.
    Body { step: u32 },
}

impl Machine {
    /// Writes the skeleton of the laid out shared form.
    pub(super) fn bindings(&self, analysis: &Analysis, layout: &Layout) -> Bindings {
        let mut bindings = Bindings::default();
        let mut path_of_cut = vec![usize::MAX; analysis.cuts.len()];
        let mut main = 0;
        for (index, path) in layout.paths.iter().enumerate() {
            match path.cut {
                Some(cut) => path_of_cut[cut] = index,
                None => main = index,
            }
        }
        let mut work = vec![
            Work::Path {
                path: main,
                position: 0,
                depth: self.free_depth,
                start: 0,
                keep: 0,
                resumed: false,
            },
            Work::Bindings { depth: self.free_depth, next: 0 },
        ];
        // The main path starts after the bindings at the root.
        let mut main_pending = true;
        while let Some(item) = work.pop() {
            match item {
                Work::Bindings { depth, next } => {
                    let Some(&element) = layout.bound_at(depth).get(next) else { continue };
                    let step = to_u32(bindings.steps.len());
                    bindings.steps.push(Step::Binding { body: 0 });
                    let key = analysis.elements[element.position()].key;
                    bindings.kinds.push(self.binding_kind(analysis, key));
                    work.push(Work::Bindings { depth, next: next + 1 });
                    work.push(Work::Body { step });
                    match key {
                        Key::Thunk(thunk) if analysis.cut_of(thunk).is_some() => {
                            let cut = analysis.cut_of(thunk).expect("the thunk is in progress");
                            let path = path_of_cut[cut];
                            let start = to_u32(bindings.steps.len());
                            let depth = layout.paths[path].start_depth;
                            let position = layout.paths[path].frames.0;
                            work.push(Work::Path {
                                path,
                                position,
                                depth,
                                start,
                                keep: start,
                                resumed: false,
                            });
                        }
                        _ => bindings.steps.push(Step::Plain),
                    }
                }
                Work::Body { step } => {
                    let body = to_u32(bindings.steps.len());
                    bindings.steps[step as usize] = Step::Binding { body };
                }
                Work::Path { path, position, depth, start, keep, resumed } => {
                    let (start, keep) = if path == main && main_pending {
                        main_pending = false;
                        let start = to_u32(bindings.steps.len());
                        (start, start)
                    } else if resumed {
                        (start, to_u32(bindings.steps.len()))
                    } else {
                        (start, keep)
                    };
                    let end = layout.paths[path].frames.1;
                    let mut depth = depth;
                    let mut position = position;
                    let mut paused = false;
                    while position < end {
                        let frame = self.stack[position];
                        position += 1;
                        match frame {
                            Frame::Argument(_) | Frame::SpineArgument(_) => {
                                bindings.steps.push(Step::Function);
                            }
                            Frame::SpineFunction(_) => bindings.steps.push(Step::Argument),
                            Frame::Update(_) | Frame::CacheNormalForm(_) => {}
                            Frame::Abstraction => {
                                bindings.steps.push(Step::Abstraction);
                                depth = depth.inside_binder();
                                if !layout.bound_at(depth).is_empty() {
                                    work.push(Work::Path {
                                        path,
                                        position,
                                        depth,
                                        start,
                                        keep,
                                        resumed: true,
                                    });
                                    work.push(Work::Bindings { depth, next: 0 });
                                    paused = true;
                                    break;
                                }
                            }
                        }
                    }
                    if !paused {
                        // What follows the last binding of the path holds
                        // none.
                        bindings.steps.truncate(keep as usize);
                        bindings.steps.push(Step::Plain);
                    }
                }
            }
        }
        bindings
    }

    fn binding_kind(&self, analysis: &Analysis, key: Key) -> BindingKind {
        match key {
            Key::Thunk(thunk) if analysis.cut_of(thunk).is_some() => BindingKind::InProgress,
            Key::Thunk(thunk) if self.written_as_normal_form(thunk) => BindingKind::NormalForm,
            Key::Thunk(thunk) => match self.heap.state(thunk) {
                ThunkState::Delayed { .. } => BindingKind::Computation,
                ThunkState::Evaluated(_) => BindingKind::Value,
            },
            Key::Global(global) if self.is_shared_computation(global) => BindingKind::Computation,
            Key::Global(_) => BindingKind::Value,
            Key::Main | Key::Region(_) | Key::Code(..) | Key::Closure(..) => {
                unreachable!("only thunks and globals are bound")
            }
        }
    }
}

fn to_u32(position: usize) -> u32 {
    u32::try_from(position).expect("a skeleton has fewer than 2^32 steps")
}
