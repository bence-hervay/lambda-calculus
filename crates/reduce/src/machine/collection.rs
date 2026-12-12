//! Deciding what the machine still needs when memory is reclaimed.
//!
//! Most of the answer is ordinary reachability from the machine's registers
//! and stack, which the heap's collector handles. The exception is the
//! program-wide thunks of closed subterms. Keeping all of them forever would
//! leak: a shared computation such as a loop applied to its first argument
//! holds on to everything the loop has unfolded so far. So a global survives
//! only if code that can still run mentions it, which is found by following
//! the code of everything that survives.
//!
//! Code that cannot reach a shared computation is not followed, which keeps
//! a collection cheap; so the constants only such code mentions are never
//! found. They do not need to be. A constant that reaches no computation
//! holds on to nothing, and making its thunk again at its next mention
//! costs no beta-step: it is kept only while something else keeps its
//! thunk, or while the thunk carries a normal form, which may have taken
//! any number of beta-steps to find. A constant the program mentions once,
//! such as a cell of a list written out in it, is dropped once the run has
//! passed it.

use super::Machine;
use super::code::{Code, CodeId, GlobalId, GlobalKind, Head, HeadKind, Instruction};
use super::frame::Frame;
use super::heap::{Collection, Environment, ThunkId};

/// The number of a collection, to mark what that collection has seen.
/// Marks of earlier collections are simply out of date, so nothing has to
/// be cleared between one collection and the next.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct Epoch(u32);

impl Epoch {
    /// The mark of what no collection has seen yet.
    const NEVER: Self = Self(0);
}

/// What the tracer of globals keeps from one collection to the next.
///
/// The marks are as long as the program, but a collection only reads and
/// writes those of the code it follows. A collection therefore costs time
/// in proportion to what is alive and to the code that can still run, not
/// to the size of the program around it.
#[derive(Default)]
pub(super) struct Tracing {
    /// For each instruction, the last collection that followed it.
    followed: Vec<Epoch>,
    /// For each global, the last collection in which it was kept or live
    /// code mentioned it.
    mentioned: Vec<Epoch>,
    /// The collection in progress, or the last one.
    epoch: Epoch,
    pending: Vec<CodeId>,
    /// How many instructions and globals the collections have looked at.
    #[cfg(test)]
    visited: u64,
}

impl Tracing {
    /// Starts a collection of a machine that runs `code`.
    fn begin(&mut self, code: &Code) {
        if self.followed.len() != code.len() || self.epoch.0 == u32::MAX {
            // The first collection, or the marks have run out of numbers
            // after four thousand million collections: start from none.
            self.followed.clear();
            self.followed.resize(code.len(), Epoch::NEVER);
            self.mentioned.clear();
            self.mentioned.resize(code.global_count(), Epoch::NEVER);
            self.epoch = Epoch::NEVER;
        }
        self.epoch = Epoch(self.epoch.0 + 1);
        self.pending.clear();
    }

    /// Records that this collection looked at one more instruction or
    /// global. Counted in tests only.
    #[inline]
    fn visit(&mut self) {
        #[cfg(test)]
        {
            self.visited += 1;
        }
    }

    /// How many instructions and globals the collections have looked at.
    #[cfg(test)]
    pub(super) fn visited(&self) -> u64 {
        self.visited
    }
}

/// Finds the globals that live code can still reach.
struct GlobalTracer<'machine> {
    code: &'machine Code,
    globals: &'machine mut [Option<ThunkId>],
    /// The globals that have a thunk.
    created: &'machine mut Vec<GlobalId>,
    tracing: &'machine mut Tracing,
}

impl<'machine> GlobalTracer<'machine> {
    fn new(
        code: &'machine Code,
        globals: &'machine mut [Option<ThunkId>],
        created: &'machine mut Vec<GlobalId>,
        tracing: &'machine mut Tracing,
    ) -> Self {
        tracing.begin(code);
        Self { code, globals, created, tracing }
    }

    /// Decides which plain constants to keep, once everything else has been
    /// traced: those whose thunk survives anyway, and those whose thunk
    /// carries a normal form. The others are forgotten, to be made again,
    /// for free, if they are mentioned again.
    ///
    /// Whether live code mentions a plain constant is not known, because no
    /// code that mentions only such constants is ever followed, so marks
    /// left by [`mention`](Self::mention) are overruled here.
    fn keep_plain_constants(&mut self, collection: &mut Collection<'_>) {
        for &global in self.created.iter() {
            self.tracing.visit();
            match self.code.global_kind(global) {
                GlobalKind::PlainConstant => {
                    let thunk = self.globals[global.position()]
                        .as_mut()
                        .expect("a global on the list of created ones has a thunk");
                    let keep =
                        collection.kept(*thunk).is_some() || collection.has_normal_form(*thunk);
                    self.tracing.mentioned[global.position()] = if keep {
                        collection.thunk(thunk);
                        self.tracing.epoch
                    } else {
                        Epoch::NEVER
                    };
                }
                // Kept if live code mentions them: see `mention`.
                GlobalKind::ConstantReachingComputation | GlobalKind::SharedComputation => {}
            }
        }
    }

    /// Follows `code`, which can still run, and keeps every global it
    /// mentions.
    ///
    /// The collector asks this for the code of every thunk it keeps, and
    /// almost always there is nothing to do: the code needs nothing kept,
    /// or it was followed before in this collection. That answer is two
    /// look-ups, made in the collector's own loop.
    #[inline]
    fn follow(&mut self, code: CodeId, collection: &mut Collection<'_>) {
        if self.claim(code) {
            self.follow_claimed(code, collection);
        }
    }

    /// Whether `code` is still to be followed in this collection. If so,
    /// it is marked as followed: the caller has to do it.
    #[inline]
    fn claim(&mut self, code: CodeId) -> bool {
        // Code that cannot reach a shared computation has nothing to keep
        // alive except plain constants, and those are kept in any case.
        if !self.code.reaches_computation(code) {
            return false;
        }
        let followed = &mut self.tracing.followed[code.position()];
        if *followed == self.tracing.epoch {
            return false;
        }
        *followed = self.tracing.epoch;
        true
    }

    /// Leaves `code` to be followed later, if it has to be at all.
    #[inline]
    fn queue(&mut self, code: CodeId) {
        if self.claim(code) {
            self.tracing.pending.push(code);
        }
    }

    /// Leaves the function of an application to be followed later, if it is
    /// code that has to be. A variable leads to no code.
    fn queue_head(&mut self, head: Head) {
        match head.kind() {
            HeadKind::Code(function) => self.queue(function),
            HeadKind::Variable(_) => {}
        }
    }

    /// Follows `code`, which has just been claimed, and all it leads to.
    #[inline(never)]
    fn follow_claimed(&mut self, code: CodeId, collection: &mut Collection<'_>) {
        self.tracing.pending.push(code);
        while let Some(code) = self.tracing.pending.pop() {
            self.tracing.visit();
            match self.code.instruction(code) {
                Instruction::Variable(_) => {}
                Instruction::Global(global) => self.mention(global, collection),
                Instruction::Abstraction { body } | Instruction::ClosedAbstraction { body } => {
                    self.queue(body);
                }
                Instruction::Apply { function, argument } => {
                    self.queue_head(function);
                    self.queue(argument);
                }
                Instruction::ApplyVariable { function, .. } => self.queue_head(function),
                Instruction::ApplyGlobal { function, argument } => {
                    self.queue_head(function);
                    self.mention(argument, collection);
                }
                Instruction::ApplyAbstraction { function, body } => {
                    self.queue_head(function);
                    self.queue(body);
                }
            }
        }
    }

    /// Records that live code mentions `global`.
    fn mention(&mut self, global: GlobalId, collection: &mut Collection<'_>) {
        let mentioned = &mut self.tracing.mentioned[global.position()];
        if std::mem::replace(mentioned, self.tracing.epoch) == self.tracing.epoch {
            return;
        }
        self.tracing.visit();
        let body = self.code.global_body(global);
        match (self.code.global_kind(global), &mut self.globals[global.position()]) {
            // Decided by `keep_plain_constants`, and its code leads to
            // nothing that needs keeping.
            (GlobalKind::PlainConstant, _) => {}
            // The collector will report the code of the thunk it keeps:
            // what the computation has still to run, and no longer what it
            // has finished with.
            (GlobalKind::SharedComputation, Some(thunk)) => collection.thunk(thunk),
            // A constant's code can run again whenever the constant is
            // applied, so it is followed whatever its thunk holds.
            (GlobalKind::ConstantReachingComputation, Some(thunk)) => {
                collection.thunk(thunk);
                self.queue(body);
            }
            // Not created yet, but it may be: its code can still run.
            (GlobalKind::ConstantReachingComputation | GlobalKind::SharedComputation, None) => {
                self.queue(body);
            }
        }
    }

    /// Forgets the thunks of all globals that were not kept: no live code
    /// mentions them, so they cannot be needed again.
    fn forget_unmentioned(self) {
        let Self { globals, created, tracing, .. } = self;
        created.retain(|&global| {
            tracing.visit();
            let mentioned = tracing.mentioned[global.position()] == tracing.epoch;
            if !mentioned {
                globals[global.position()] = None;
            }
            mentioned
        });
    }
}

impl Machine {
    /// Collects garbage if the heap has grown enough. `next` is the code the
    /// caller is about to run and `environment` the environment it will run
    /// in: the two roots that live in the caller's local variables.
    #[inline]
    pub(super) fn collect_if_due(&mut self, next: CodeId, environment: &mut Environment) {
        if self.heap.objects() >= self.collection_threshold {
            self.collect(next, environment);
        }
    }

    #[cold]
    #[inline(never)]
    fn collect(&mut self, next: CodeId, environment: &mut Environment) {
        self.metrics.peak_heap_objects = self.metrics.peak_heap_objects.max(self.heap.objects());
        // A thunk whose update is on the stack is being evaluated, and still
        // holds the code and environment it was delayed with. Kept, they
        // would keep everything they mention for as long as the evaluation
        // runs, which for the program itself is the whole run. The thunks
        // are marked here, before anything is traced, rather than when they
        // are entered: that would cost every evaluation a store, and only a
        // collection can tell the difference.
        for frame in &self.stack {
            match *frame {
                Frame::Update(thunk) => self.heap.start_evaluating(thunk),
                Frame::Argument(_)
                | Frame::SpineArgument(_)
                | Frame::CacheNormalForm(_)
                | Frame::Abstraction
                | Frame::SpineFunction(_) => {}
            }
        }
        let reach = self.code.reach();
        let mut collection = self.heap.collect(reach);
        collection.environment(environment, reach[next.position()].free_variables);
        for frame in &mut self.stack {
            match frame {
                Frame::Argument(thunk)
                | Frame::Update(thunk)
                | Frame::SpineArgument(thunk)
                | Frame::CacheNormalForm(thunk) => collection.thunk(thunk),
                Frame::Abstraction | Frame::SpineFunction(_) => {}
            }
        }
        let mut tracer = GlobalTracer::new(
            &self.code,
            &mut self.globals,
            &mut self.created_globals,
            &mut self.tracing,
        );
        tracer.follow(next, &mut collection);
        collection.trace(|code, collection| tracer.follow(code, collection));
        tracer.keep_plain_constants(&mut collection);
        let live = collection.finish(|code, collection| tracer.follow(code, collection)).objects;
        tracer.forget_unmentioned();

        self.metrics.collections += 1;
        self.metrics.peak_survivors = self.metrics.peak_survivors.max(live);
        self.collection_threshold = self.options.collection.next_threshold(live);
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::{Index, TermStore};

    use super::*;
    use crate::machine::code;

    /// The code of `λ. 0 0`, three instructions and one global.
    fn small_program() -> Code {
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let application = store.app(variable, variable);
        let term = store.abs(application);
        code::compile(&store, term, true, CodeId::LIMIT).unwrap().0
    }

    #[test]
    fn every_collection_has_marks_of_its_own() {
        let program = small_program();
        let mut tracing = Tracing::default();
        tracing.begin(&program);
        assert_eq!(tracing.followed.len(), program.len());
        assert_eq!(tracing.mentioned.len(), program.global_count());
        let first = tracing.epoch;
        assert_ne!(first, Epoch::NEVER);
        assert!(tracing.followed.iter().chain(&tracing.mentioned).all(|&mark| mark != first));

        // What one collection marks, the next does not see as marked.
        tracing.followed[0] = first;
        tracing.mentioned[0] = first;
        tracing.pending.push(CodeId::new(0));
        tracing.begin(&program);
        let second = tracing.epoch;
        assert_ne!(second, first);
        assert!(tracing.followed.iter().chain(&tracing.mentioned).all(|&mark| mark != second));
        assert!(tracing.pending.is_empty());
    }

    #[test]
    fn the_marks_start_over_when_the_numbers_run_out() {
        let program = small_program();
        let mut tracing = Tracing::default();
        tracing.begin(&program);
        // The last collection that has a number of its own marks something.
        tracing.epoch = Epoch(u32::MAX - 1);
        tracing.begin(&program);
        let last = tracing.epoch;
        assert_eq!(last, Epoch(u32::MAX));
        tracing.followed[1] = last;
        tracing.mentioned[0] = last;

        // The one after it must not take a number that is still in the
        // marks: it clears them and counts from the start.
        tracing.begin(&program);
        assert_eq!(tracing.epoch, Epoch(1));
        assert!(
            tracing.followed.iter().chain(&tracing.mentioned).all(|&mark| mark == Epoch::NEVER)
        );
        assert_eq!(tracing.followed.len(), program.len());
    }
}
