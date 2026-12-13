//! Contracting the bindings of a shared form: its reduct.
//!
//! Every binding is contracted at once, as a complete development of the
//! bindings and of nothing else: each variable of a binding is replaced by
//! the binding's definition, its own bindings contracted, renumbered for
//! the binders above the place it goes to. What comes out is a term
//! without the bindings, the term the machine's state stands for written
//! out by substitution.
//!
//! The walk follows the skeleton down to the bindings and walks the parts
//! off it with what each variable stands for, writing each definition
//! afresh at each depth it is used at. It remembers what it wrote by the
//! part of the shared form, the depth and the bindings in scope, never by
//! what it built, so that it can count the nodes before building them.

use lambda_term::operations::ScratchMap;
use lambda_term::{Node, TermId, TermStore};

use super::SharedForm;
use super::bindings::Step;
use super::sink::{Build, Count, Sink};
use crate::machine::node_limit::{NodeLimit, TooManyNodes};

/// A stretch of the skeleton between bindings that are definitions of
/// their own: its binders, in order.
#[derive(Default)]
struct Branch {
    /// The branch it starts in, and the number of that branch's binders
    /// above its start; `None` for the branch at the root.
    parent: Option<(u32, u32)>,
    /// The depth of the shared form at its start.
    start: u32,
    binders: Vec<Binder>,
}

/// A binder on the skeleton.
#[derive(Clone, Copy)]
enum Binder {
    /// An abstraction, which stays: the number of abstractions of its
    /// branch above it.
    Abstraction(u32),
    /// A binding, which goes.
    Binding(u32),
}

/// A binding: where its definition is.
#[derive(Clone, Copy)]
struct Definition {
    term: TermId,
    /// The step its skeleton starts at, if it has bindings of its own; it
    /// is then the start of the branch `branch`.
    skeleton: Option<(u32, u32)>,
    /// The branch it is in and the number of that branch's binders above
    /// it.
    place: (u32, u32),
}

/// A branch written at one depth: its abstractions are at levels from
/// `base` on, in the branch it was written in.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Instance {
    branch: u32,
    base: u32,
    parent: u32,
}

/// What a level of the shared form stands for at some place.
enum Meaning {
    /// A variable at this level of the result.
    Level(u32),
    /// The definition of a binding, in scope from this instance.
    Definition { binding: u32, instance: u32 },
}

#[derive(Clone, Copy)]
enum Task {
    /// The step at `step` of the skeleton, whose term is `term`, in
    /// `instance` after `binders` of its branch's binders, at `depth` of
    /// the result.
    Skeleton {
        step: u32,
        term: TermId,
        instance: u32,
        binders: u32,
        depth: u32,
    },
    /// A part off the skeleton hanging at `binders` of `instance`, at
    /// `depth` of the result, inside `cutoff` of its own binders.
    Plain {
        term: TermId,
        cutoff: u32,
        instance: u32,
        binders: u32,
        depth: u32,
    },
    /// The definition of a binding in scope from `instance`, at `depth`.
    Definition {
        binding: u32,
        instance: u32,
        depth: u32,
    },
    BuildAbstraction,
    BuildApplication,
    RememberPlain(TermId, u32, u32, u32, u32),
    RememberInstance(u32),
}

/// Contracts the bindings of shared forms, keeping its tables between
/// calls.
pub struct Contractor {
    branches: Vec<Branch>,
    definitions: Vec<Definition>,
    instances: Vec<Instance>,
    instance_ids: ScratchMap<Instance, u32>,
    tasks: Vec<Task>,
    counted: Tables<()>,
    built: Tables<TermId>,
}

/// What one walk remembers.
struct Tables<T> {
    terms: Vec<T>,
    plain: ScratchMap<(TermId, u32, u32, u32, u32), T>,
    instances: ScratchMap<u32, T>,
}

impl<T> Default for Tables<T> {
    fn default() -> Self {
        Self { terms: Vec::new(), plain: ScratchMap::new(), instances: ScratchMap::new() }
    }
}

impl Default for Contractor {
    fn default() -> Self {
        Self::new()
    }
}

impl Contractor {
    /// A contractor with empty tables.
    #[must_use]
    pub fn new() -> Self {
        Self {
            branches: Vec::new(),
            definitions: Vec::new(),
            instances: Vec::new(),
            instance_ids: ScratchMap::new(),
            tasks: Vec::new(),
            counted: Tables::default(),
            built: Tables::default(),
        }
    }

    /// The number of nodes contracting the bindings of `form` builds, each
    /// adding at most one node to the store, if it is within `limit`.
    ///
    /// The count takes time and memory in proportion to the nodes it
    /// counts, which can be far more than the form has: the reduct of a
    /// small state can be exponentially larger. So it stops one node past
    /// the limit.
    ///
    /// # Errors
    ///
    /// Returns [`TooManyNodes`] if the contraction builds more than `limit`
    /// nodes, with the count it stopped at, one more than the limit.
    ///
    /// # Panics
    ///
    /// Panics if `form` is not a shared form of a term of `store`.
    pub fn nodes(
        &mut self,
        store: &TermStore,
        form: &SharedForm,
        limit: NodeLimit,
    ) -> Result<u64, TooManyNodes> {
        let mut sink = Count::up_to(store, limit.get());
        match self.walk(form, &mut sink, Choose::Counted) {
            Some(()) => Ok(sink.nodes),
            None => Err(TooManyNodes { nodes: sink.nodes, limit }),
        }
    }

    /// The term `form` stands for with every binding contracted: the
    /// [`reduct`](crate::Machine::reduct) of the state it was taken from.
    ///
    /// # Errors
    ///
    /// Returns [`TooManyNodes`] if that takes more than `limit` nodes to
    /// build, as [`nodes`](Self::nodes) counts them, with the count it
    /// stopped at. Nothing is built then.
    ///
    /// # Panics
    ///
    /// Panics if `form` is not a shared form of a term of `store`.
    pub fn contract(
        &mut self,
        store: &mut TermStore,
        form: &SharedForm,
        limit: NodeLimit,
    ) -> Result<TermId, TooManyNodes> {
        self.nodes(store, form, limit)?;
        let mut sink = Build { store };
        Ok(self.walk(form, &mut sink, Choose::Built).expect("a store is never full"))
    }

    /// The contraction of `form` written to `sink`, or `None` if the sink
    /// filled up on the way.
    fn walk<S: Sink>(&mut self, form: &SharedForm, sink: &mut S, choose: Choose) -> Option<S::Term>
    where
        Self: Pick<S::Term>,
    {
        let steps = &form.bindings.steps;
        let term = form.term;
        if steps == &[Step::Plain] {
            return Some(sink.existing(term));
        }
        let root = sink.store().free_depth(term).get();
        self.read_skeleton(sink.store(), steps, term, root);
        self.instances.clear();
        self.instance_ids.start_over();
        let instance = Instance { branch: 0, base: root, parent: u32::MAX };
        self.instances.push(instance);
        self.instance_ids.insert(instance, 0);
        let _ = choose;
        let tables = <Self as Pick<S::Term>>::tables(self);
        tables.terms.clear();
        tables.plain.start_over();
        tables.instances.start_over();
        self.tasks.clear();
        self.tasks.push(Task::Skeleton { step: 0, term, instance: 0, binders: 0, depth: root });
        self.run(steps, sink)
    }

    /// Reads the branches and the definitions of the bindings off the
    /// skeleton.
    fn read_skeleton(&mut self, store: &TermStore, steps: &[Step], term: TermId, root: u32) {
        self.branches.clear();
        self.definitions.clear();
        self.branches.push(Branch { parent: None, start: root, binders: Vec::new() });
        // (step, term, branch, binders, abstractions)
        let mut pending: Vec<(u32, TermId, u32, u32, u32)> = vec![(0, term, 0, 0, 0)];
        while let Some((step, term, branch, binders, abstractions)) = pending.pop() {
            match (steps[step as usize], store.node(term)) {
                (Step::Abstraction, Node::Abs(body)) => {
                    self.branches[branch as usize].binders.push(Binder::Abstraction(abstractions));
                    pending.push((step + 1, body, branch, binders + 1, abstractions + 1));
                }
                (Step::Binding { body: next }, Node::App(abstraction, definition)) => {
                    let Node::Abs(body) = store.node(abstraction) else {
                        panic!("a binding of a shared form is a redex")
                    };
                    let binding = to_u32(self.definitions.len());
                    let skeleton = if steps[step as usize + 1] == Step::Plain {
                        None
                    } else {
                        let start = self.branches[branch as usize].start + binders;
                        let own = to_u32(self.branches.len());
                        self.branches.push(Branch {
                            parent: Some((branch, binders)),
                            start,
                            binders: Vec::new(),
                        });
                        pending.push((step + 1, definition, own, 0, 0));
                        Some((step + 1, own))
                    };
                    self.definitions.push(Definition {
                        term: definition,
                        skeleton,
                        place: (branch, binders),
                    });
                    self.branches[branch as usize].binders.push(Binder::Binding(binding));
                    pending.push((next, body, branch, binders + 1, abstractions));
                }
                (Step::Function, Node::App(function, _)) => {
                    pending.push((step + 1, function, branch, binders, abstractions));
                }
                (Step::Argument, Node::App(_, argument)) => {
                    pending.push((step + 1, argument, branch, binders, abstractions));
                }
                (Step::Plain, _) => {}
                _ => panic!("the skeleton of a shared form follows its term"),
            }
        }
    }

    /// What the level `level` of the shared form stands for after
    /// `binders` of the branch of `instance`.
    fn meaning(&self, level: u32, mut instance: u32, mut binders: u32) -> Meaning {
        loop {
            let Instance { branch, base, parent } = self.instances[instance as usize];
            let branch = &self.branches[branch as usize];
            if level >= branch.start {
                let position = level - branch.start;
                debug_assert!(position < binders, "a variable refers to a binder above it");
                return match branch.binders[position as usize] {
                    Binder::Abstraction(offset) => Meaning::Level(base + offset),
                    Binder::Binding(binding) => Meaning::Definition { binding, instance },
                };
            }
            match branch.parent {
                Some((_, above)) => {
                    instance = parent;
                    binders = above;
                }
                // Outside the shared form, where the result is too.
                None => return Meaning::Level(level),
            }
        }
    }

    fn run<S: Sink>(&mut self, steps: &[Step], sink: &mut S) -> Option<S::Term>
    where
        Self: Pick<S::Term>,
    {
        while let Some(task) = self.tasks.pop() {
            if sink.is_full() {
                return None;
            }
            match task {
                Task::Skeleton { step, term, instance, binders, depth } => {
                    let store = sink.store();
                    match (steps[step as usize], store.node(term)) {
                        (Step::Abstraction, Node::Abs(body)) => {
                            self.tasks.push(Task::BuildAbstraction);
                            self.tasks.push(Task::Skeleton {
                                step: step + 1,
                                term: body,
                                instance,
                                binders: binders + 1,
                                depth: depth + 1,
                            });
                        }
                        (Step::Binding { body: next }, Node::App(abstraction, _)) => {
                            let Node::Abs(body) = store.node(abstraction) else {
                                panic!("a binding of a shared form is a redex")
                            };
                            self.tasks.push(Task::Skeleton {
                                step: next,
                                term: body,
                                instance,
                                binders: binders + 1,
                                depth,
                            });
                        }
                        (Step::Function, Node::App(function, argument)) => {
                            self.tasks.push(Task::BuildApplication);
                            let cutoff = 0;
                            self.tasks.push(Task::Plain {
                                term: argument,
                                cutoff,
                                instance,
                                binders,
                                depth,
                            });
                            self.tasks.push(Task::Skeleton {
                                step: step + 1,
                                term: function,
                                instance,
                                binders,
                                depth,
                            });
                        }
                        (Step::Argument, Node::App(function, argument)) => {
                            self.tasks.push(Task::BuildApplication);
                            self.tasks.push(Task::Skeleton {
                                step: step + 1,
                                term: argument,
                                instance,
                                binders,
                                depth,
                            });
                            self.tasks.push(Task::Plain {
                                term: function,
                                cutoff: 0,
                                instance,
                                binders,
                                depth,
                            });
                        }
                        (Step::Plain, _) => {
                            self.tasks.push(Task::Plain {
                                term,
                                cutoff: 0,
                                instance,
                                binders,
                                depth,
                            });
                        }
                        _ => panic!("the skeleton of a shared form follows its term"),
                    }
                }
                Task::Plain { term, cutoff, instance, binders, depth } => {
                    self.plain(sink, term, cutoff, instance, binders, depth);
                }
                Task::Definition { binding, instance, depth } => {
                    let Definition { term, skeleton, place: (_, binders) } =
                        self.definitions[binding as usize];
                    match skeleton {
                        None => {
                            let cutoff = 0;
                            self.tasks.push(Task::Plain { term, cutoff, instance, binders, depth });
                        }
                        Some((step, branch)) => {
                            let key = Instance { branch, base: depth, parent: instance };
                            let next = to_u32(self.instances.len());
                            let own = *self.instance_ids.entry(key).or_insert(next);
                            if own == next {
                                self.instances.push(key);
                            }
                            let tables = <Self as Pick<S::Term>>::tables(self);
                            if let Some(&written) = tables.instances.get(&own) {
                                tables.terms.push(written);
                            } else {
                                self.tasks.push(Task::RememberInstance(own));
                                self.tasks.push(Task::Skeleton {
                                    step,
                                    term,
                                    instance: own,
                                    binders: 0,
                                    depth,
                                });
                            }
                        }
                    }
                }
                Task::BuildAbstraction => {
                    let tables = <Self as Pick<S::Term>>::tables(self);
                    let body = tables.terms.pop().expect("a body was written");
                    let term = sink.abstraction(body);
                    tables.terms.push(term);
                }
                Task::BuildApplication => {
                    let tables = <Self as Pick<S::Term>>::tables(self);
                    let argument = tables.terms.pop().expect("an argument was written");
                    let function = tables.terms.pop().expect("a function was written");
                    let term = sink.application(function, argument);
                    tables.terms.push(term);
                }
                Task::RememberPlain(term, cutoff, instance, binders, depth) => {
                    let tables = <Self as Pick<S::Term>>::tables(self);
                    let written = *tables.terms.last().expect("the part was written");
                    tables.plain.insert((term, cutoff, instance, binders, depth), written);
                }
                Task::RememberInstance(instance) => {
                    let tables = <Self as Pick<S::Term>>::tables(self);
                    let written = *tables.terms.last().expect("the definition was written");
                    tables.instances.insert(instance, written);
                }
            }
        }
        let tables = <Self as Pick<S::Term>>::tables(self);
        if sink.is_full() {
            return None;
        }
        Some(tables.terms.pop().expect("the walk wrote a term"))
    }

    /// Writes a part off the skeleton.
    fn plain<S: Sink>(
        &mut self,
        sink: &mut S,
        term: TermId,
        cutoff: u32,
        instance: u32,
        binders: u32,
        depth: u32,
    ) where
        Self: Pick<S::Term>,
    {
        let store = sink.store();
        if store.free_depth(term).get() <= cutoff {
            let written = sink.existing(term);
            <Self as Pick<S::Term>>::tables(self).terms.push(written);
            return;
        }
        let key = (term, cutoff, instance, binders, depth);
        if let Some(&written) = <Self as Pick<S::Term>>::tables(self).plain.get(&key) {
            <Self as Pick<S::Term>>::tables(self).terms.push(written);
            return;
        }
        match store.node(term) {
            Node::Var(index) => {
                let branch = self.instances[instance as usize].branch;
                let here = self.branches[branch as usize].start + binders;
                let level = here - 1 - (index.get() - cutoff);
                match self.meaning(level, instance, binders) {
                    Meaning::Level(level) => {
                        let written = sink.variable(depth + cutoff - 1 - level);
                        <Self as Pick<S::Term>>::tables(self).terms.push(written);
                    }
                    Meaning::Definition { binding, instance } => {
                        let depth = depth + cutoff;
                        self.tasks.push(Task::Definition { binding, instance, depth });
                    }
                }
            }
            Node::Abs(body) => {
                self.tasks.push(Task::RememberPlain(term, cutoff, instance, binders, depth));
                self.tasks.push(Task::BuildAbstraction);
                let cutoff = cutoff + 1;
                self.tasks.push(Task::Plain { term: body, cutoff, instance, binders, depth });
            }
            Node::App(function, argument) => {
                self.tasks.push(Task::RememberPlain(term, cutoff, instance, binders, depth));
                self.tasks.push(Task::BuildApplication);
                self.tasks.push(Task::Plain { term: argument, cutoff, instance, binders, depth });
                self.tasks.push(Task::Plain { term: function, cutoff, instance, binders, depth });
            }
        }
    }
}

/// Which tables a walk uses.
#[derive(Clone, Copy)]
enum Choose {
    Counted,
    Built,
}

/// The tables of a walk that writes terms of type `T`.
trait Pick<T> {
    fn tables(&mut self) -> &mut Tables<T>;
}

impl Pick<()> for Contractor {
    fn tables(&mut self) -> &mut Tables<()> {
        &mut self.counted
    }
}

impl Pick<TermId> for Contractor {
    fn tables(&mut self) -> &mut Tables<TermId> {
        &mut self.built
    }
}

fn to_u32(position: usize) -> u32 {
    u32::try_from(position).expect("a shared form has fewer than 2^32 bindings")
}
