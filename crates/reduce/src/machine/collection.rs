//! Deciding what the machine still needs when memory is reclaimed.
//!
//! Most of the answer is ordinary reachability from the machine's registers
//! and stack, which the heap's collector handles. The exception is the
//! program-wide thunks of closed subterms. Keeping all of them forever would
//! leak: a shared computation such as a loop applied to its first argument
//! holds on to everything the loop has unfolded so far. So a shared
//! computation survives only if code that can still run can start it: code
//! that mentions it, or mentions a constant whose code does, and so on. What
//! code can start is its [`Reach`], found once for each instruction (see
//! [`ReachTable`]), so a collection costs what survives and the reaches of
//! its code, not the code itself: a program that never changes is not
//! followed again at every collection.
//!
//! Finding the reaches is paid once for a program, at the collections that
//! first meet its code: for a large constant, such as a vocabulary held as
//! a term, at the first collection, in proportion to the constant's code.
//! A constant written as values reaches few shared computations, and costs
//! the collections after it next to nothing. One written with many
//! distinct closed applications that nothing starts costs every collection
//! a look at each of them, to find those with a thunk beneath.
//!
//! A constant, a closed abstraction, holds on to nothing, and making its
//! thunk again at its next mention costs no beta-step. It is kept only
//! while something else keeps its thunk, or while the thunk carries a
//! normal form, which may have taken any number of beta-steps to find. A
//! constant the program mentions once, such as a cell of a list written out
//! in it or a row of a matrix, is dropped once the run has passed it.

use super::chunked::ChunkedTable;
use super::code::{
    Code, CodeId, GlobalId, GlobalKind, Head, HeadKind, Instruction, Reach, ReachTable,
};
use super::frame::Frame;
use super::heap::{Collection, Environment, ThunkId};
use super::{CollectionPolicy, Machine};

/// When the machine collects next, and what.
#[derive(Clone, Copy, Debug)]
pub(super) struct Schedule {
    /// The heap size at which the next collection happens.
    next: usize,
    /// The heap size from which that collection is of the whole heap.
    whole: usize,
    /// The globals on the machine's list of those with a thunk, from this
    /// position on, were given theirs since the last collection.
    young_globals: usize,
}

impl Schedule {
    /// The schedule of a machine whose heap is empty: its first collection
    /// is of the whole heap, once it holds the policy's minimum.
    pub(super) fn new(policy: CollectionPolicy) -> Self {
        let whole = policy.next_threshold(0);
        Self { next: whole, whole, young_globals: 0 }
    }

    /// The heap size at which the next collection happens.
    pub(super) const fn next(self) -> usize {
        self.next
    }
}

/// How much of the heap a collection between runs looks at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Extent {
    /// The young objects alone, unless the heap is due for a collection of
    /// all of it.
    AsDue,
    /// The whole heap.
    Whole,
}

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
/// A collection reads and writes only the marks of what it meets, so it
/// costs time in proportion to what is alive and to the reaches of the code
/// that can still run, not to the size of the program around it.
pub(super) struct Tracing {
    /// What each instruction can start, found the first time it is asked.
    reach: ReachTable,
    /// For each reach, the last collection that kept what it holds.
    applied: Vec<Epoch>,
    /// For each instruction that can start too many shared computations to
    /// have a reach of its own, the last collection that followed it.
    followed: ChunkedTable<Epoch>,
    /// For each global, the last collection in which it was kept or live
    /// code could start it.
    mentioned: Vec<Epoch>,
    /// The collection in progress, or the last one, or
    /// [`NEVER`](Epoch::NEVER) before the first collection of a program.
    epoch: Epoch,
    pending: Vec<CodeId>,
    /// How many reaches, instructions and globals the collections have
    /// looked at.
    #[cfg(test)]
    visited: u64,
    /// The code the collector asked to have followed in the collection in
    /// progress, if a test is comparing what the reaches keep with what
    /// following the code instruction by instruction would.
    #[cfg(test)]
    pub(super) requests: Option<Vec<CodeId>>,
}

impl Default for Tracing {
    fn default() -> Self {
        Self {
            reach: ReachTable::default(),
            applied: Vec::new(),
            followed: ChunkedTable::new(Epoch::NEVER),
            mentioned: Vec::new(),
            epoch: Epoch::NEVER,
            pending: Vec::new(),
            #[cfg(test)]
            visited: 0,
            #[cfg(test)]
            requests: None,
        }
    }
}

impl Tracing {
    /// Forgets the program the marks and reaches are about, to be about a
    /// new one. The memory is kept for it.
    pub(super) fn forget(&mut self) {
        self.reach.forget();
        self.epoch = Epoch::NEVER;
        self.pending.clear();
    }

    /// Prepares for the run of another term of the same program, which may
    /// have grown: what was found about its code still holds, and the marks
    /// of the last run's collections are out of date already.
    pub(super) fn keep(&mut self) {
        self.pending.clear();
    }

    /// Starts a collection of a machine that runs `code`.
    fn begin(&mut self, code: &Code) {
        if self.epoch == Epoch::NEVER || self.epoch.0 == u32::MAX {
            // The first collection of this program, or the marks have run
            // out of numbers after four thousand million collections: start
            // from none.
            self.applied.clear();
            self.followed.clear();
            self.mentioned.clear();
            self.epoch = Epoch::NEVER;
        }
        // The program may have grown since its first collection.
        self.mentioned.resize(code.global_count(), Epoch::NEVER);
        self.epoch = Epoch(self.epoch.0 + 1);
        self.pending.clear();
        #[cfg(test)]
        if let Some(requests) = &mut self.requests {
            requests.clear();
        }
    }

    /// Records that this collection looked at one more reach, instruction
    /// or global. Counted in tests only.
    #[inline]
    fn visit(&mut self) {
        #[cfg(test)]
        {
            self.visited += 1;
        }
    }

    /// How many reaches, instructions and globals the collections have
    /// looked at.
    #[cfg(test)]
    pub(super) fn visited(&self) -> u64 {
        self.visited
    }

    /// How many instructions have had their reach found.
    #[cfg(test)]
    pub(super) fn reaches_found(&self) -> u64 {
        self.reach.found()
    }
}

/// Finds the shared computations that live code can still start.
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

    /// Decides which constants to keep, once everything else has been
    /// traced: those whose thunk survives anyway, and those whose thunk
    /// carries a normal form. The others are forgotten, to be made again,
    /// for free, if they are mentioned again.
    fn keep_constants(&mut self, collection: &mut Collection<'_>) {
        for &global in self.created.iter() {
            self.tracing.visit();
            match self.code.global_kind(global) {
                GlobalKind::PlainConstant | GlobalKind::ConstantReachingComputation => {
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
                GlobalKind::SharedComputation => {}
            }
        }
    }

    /// Follows `code`, which can still run, and keeps every shared
    /// computation it can start.
    ///
    /// The collector asks this for the code of every thunk it keeps, and
    /// almost always there is nothing to do: the code can start nothing,
    /// or what it can start has been kept already in this collection. That
    /// answer is a few look-ups, made in the collector's own loop.
    #[inline]
    fn follow(&mut self, code: CodeId, collection: &mut Collection<'_>) {
        #[cfg(test)]
        if let Some(requests) = &mut self.tracing.requests {
            requests.push(code);
        }
        if !self.code.reaches_computation(code) {
            return;
        }
        if let Some(reach) = self.tracing.reach.known(code)
            && self.tracing.applied.get(reach.position()) == Some(&self.tracing.epoch)
        {
            return;
        }
        self.follow_all(code, collection);
    }

    /// Follows `code` and everything it leads to.
    #[inline(never)]
    fn follow_all(&mut self, code: CodeId, collection: &mut Collection<'_>) {
        self.tracing.pending.push(code);
        while let Some(code) = self.tracing.pending.pop() {
            let reach = self.tracing.reach.of(self.code, code);
            if reach == Reach::TOO_MANY {
                self.follow_instruction(code, collection);
            } else {
                self.keep_reach(reach, collection);
            }
        }
    }

    /// Keeps the shared computations of `reach`, unless this collection
    /// has already.
    fn keep_reach(&mut self, reach: Reach, collection: &mut Collection<'_>) {
        let Tracing { reach: reaches, applied, mentioned, epoch, pending, .. } = &mut *self.tracing;
        if applied.len() < reaches.count() {
            applied.resize(reaches.count(), Epoch::NEVER);
        }
        if std::mem::replace(&mut applied[reach.position()], *epoch) == *epoch {
            return;
        }
        for &global in reaches.members(reach) {
            keep_computation(
                self.code,
                self.globals,
                global,
                mentioned,
                *epoch,
                pending,
                collection,
            );
        }
        self.tracing.visit();
        // And each of its shared computations.
        #[cfg(test)]
        {
            self.tracing.visited += self.tracing.reach.members(reach).len() as u64;
        }
    }

    /// Follows the instruction at `code`, whose reach is too large to keep:
    /// each instruction it leads to is followed in turn, by its reach if it
    /// has one.
    fn follow_instruction(&mut self, code: CodeId, collection: &mut Collection<'_>) {
        if self.tracing.followed.get(code.position()) == self.tracing.epoch {
            return;
        }
        self.tracing.followed.set(code.position(), self.tracing.epoch);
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

    /// Leaves `code` to be followed, if it can start anything.
    fn queue(&mut self, code: CodeId) {
        if self.code.reaches_computation(code) {
            self.tracing.pending.push(code);
        }
    }

    /// Leaves the function of an application to be followed, if it is code
    /// that can start anything. A variable leads to no code.
    fn queue_head(&mut self, head: Head) {
        match head.kind() {
            HeadKind::Code(function) => self.queue(function),
            HeadKind::Variable(_) => {}
        }
    }

    /// Records that live code mentions `global`.
    fn mention(&mut self, global: GlobalId, collection: &mut Collection<'_>) {
        match self.code.global_kind(global) {
            // Decided by `keep_constants`, and its code leads to nothing
            // that needs keeping.
            GlobalKind::PlainConstant => {}
            // Decided by `keep_constants` too, but its code can start
            // shared computations.
            GlobalKind::ConstantReachingComputation => self.queue(self.code.global_body(global)),
            GlobalKind::SharedComputation => {
                self.tracing.visit();
                let Tracing { mentioned, epoch, pending, .. } = &mut *self.tracing;
                keep_computation(
                    self.code,
                    self.globals,
                    global,
                    mentioned,
                    *epoch,
                    pending,
                    collection,
                );
            }
        }
    }

    /// Checks that the reaches kept every shared computation that following
    /// the code the collector asked about, instruction by instruction, finds
    /// it can start, and nothing else.
    #[cfg(test)]
    fn check_against_following(&self) {
        let Some(requests) = &self.tracing.requests else {
            return;
        };
        let mut followed = vec![false; self.code.len()];
        let mut found = vec![false; self.code.global_count()];
        let mut pending = requests.clone();
        while let Some(code) = pending.pop() {
            if !self.code.reaches_computation(code)
                || std::mem::replace(&mut followed[code.position()], true)
            {
                continue;
            }
            let mut mention =
                |global: GlobalId, pending: &mut Vec<CodeId>| match self.code.global_kind(global) {
                    GlobalKind::PlainConstant => {}
                    GlobalKind::ConstantReachingComputation => {
                        pending.push(self.code.global_body(global));
                    }
                    GlobalKind::SharedComputation => {
                        found[global.position()] = true;
                        if self.globals[global.position()].is_none() {
                            pending.push(self.code.global_body(global));
                        }
                    }
                };
            let head = |head: Head| match head.kind() {
                HeadKind::Code(function) => Some(function),
                HeadKind::Variable(_) => None,
            };
            match self.code.instruction(code) {
                Instruction::Variable(_) => {}
                Instruction::Global(global) => mention(global, &mut pending),
                Instruction::Abstraction { body } | Instruction::ClosedAbstraction { body } => {
                    pending.push(body);
                }
                Instruction::Apply { function, argument } => {
                    pending.extend(head(function));
                    pending.push(argument);
                }
                Instruction::ApplyVariable { function, .. } => pending.extend(head(function)),
                Instruction::ApplyGlobal { function, argument } => {
                    pending.extend(head(function));
                    mention(argument, &mut pending);
                }
                Instruction::ApplyAbstraction { function, body } => {
                    pending.extend(head(function));
                    pending.push(body);
                }
            }
        }
        for (position, &found) in found.iter().enumerate() {
            let global = GlobalId::new(position);
            if self.code.global_kind(global) == GlobalKind::SharedComputation {
                let kept = self.tracing.mentioned[position] == self.tracing.epoch;
                assert_eq!(
                    kept, found,
                    "shared computation {position}: kept {kept}, found {found}"
                );
            }
        }
    }

    /// Forgets the thunks of all globals that were not kept: no live code
    /// can start them, so they cannot be needed again.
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

/// Keeps `global`, a shared computation that live code can start, unless
/// this collection has already: its thunk if it has one, and otherwise
/// what its code can start, which is left on `pending`.
fn keep_computation(
    code: &Code,
    globals: &mut [Option<ThunkId>],
    global: GlobalId,
    mentioned: &mut [Epoch],
    epoch: Epoch,
    pending: &mut Vec<CodeId>,
    collection: &mut Collection<'_>,
) {
    if std::mem::replace(&mut mentioned[global.position()], epoch) == epoch {
        return;
    }
    match &mut globals[global.position()] {
        // The collector will report the code of the thunk it keeps: what
        // the computation has still to run, and no longer what it has
        // finished with.
        Some(thunk) => collection.thunk(thunk),
        // Not started yet, but it may be: its code can still run.
        None => pending.push(code.global_body(global)),
    }
}

impl Machine {
    /// Collects garbage if the heap has grown enough. `next` is the code the
    /// caller is about to run and `environment` the environment it will run
    /// in: the two roots that live in the caller's local variables.
    #[inline]
    pub(super) fn collect_if_due(&mut self, next: CodeId, environment: &mut Environment) {
        if self.heap.objects() >= self.schedule.next {
            self.collect(Some((next, environment)), Extent::AsDue);
        }
    }

    /// Collects garbage while nothing runs: what the machine keeps is what
    /// a session holds and the program-wide thunks that the code of that
    /// can start, or the young objects of that and the old ones.
    pub(super) fn collect_between_runs(&mut self, extent: Extent) {
        debug_assert!(self.stack.is_empty(), "nothing runs between runs");
        self.collect(None, extent);
    }

    /// Collects garbage, the whole heap or, as the policy allows, the young
    /// objects alone. `registers`, if there are any, are the code the
    /// caller is about to run and the environment it will run in.
    #[cold]
    #[inline(never)]
    fn collect(&mut self, registers: Option<(CodeId, &mut Environment)>, extent: Extent) {
        let objects = self.heap.objects();
        self.metrics.peak_heap_objects = self.metrics.peak_heap_objects.max(objects);
        let policy = self.options.collection;
        let whole = extent == Extent::Whole
            || !policy.has_young_collections()
            || objects >= self.schedule.whole;
        if whole {
            self.collect_whole(registers);
        } else {
            self.collect_young(registers);
        }
        let live = self.heap.objects();
        if whole {
            self.schedule.whole = policy.next_threshold(live);
        }
        self.schedule.next = self.schedule.whole.min(live.saturating_add(policy.young_objects));
        self.schedule.young_globals = self.created_globals.len();
        if policy.has_young_collections() {
            self.heap.promote();
        }
        self.metrics.collections += 1;
        // Only a collection of the whole heap finds what is reachable: one
        // of the young objects leaves the old ones as they are, whether
        // they are reachable or not.
        if whole {
            self.metrics.peak_survivors = self.metrics.peak_survivors.max(live);
        }
    }

    /// Collects the young objects: copies those that the machine's roots,
    /// the old thunks written since the last collection and the thunks
    /// given to globals since then reach, and leaves the old ones where
    /// they are. No global is forgotten: what code can start is found only
    /// by a collection of the whole heap.
    fn collect_young(&mut self, registers: Option<(CodeId, &mut Environment)>) {
        let mut collection = self.heap.collect_young(&self.code, &mut self.free_variables);
        if let Some((next, environment)) = registers {
            collection.environment(environment, next);
        }
        for frame in &mut self.stack {
            match frame {
                Frame::Update(thunk) => collection.evaluating(thunk),
                Frame::Argument(thunk)
                | Frame::SpineArgument(thunk)
                | Frame::CacheNormalForm(thunk) => collection.thunk(thunk),
                Frame::Abstraction | Frame::SpineFunction(_) => {}
            }
        }
        for root in self.roots.iter_mut().flatten() {
            collection.thunk(root);
        }
        let young_globals = self.schedule.young_globals.min(self.created_globals.len());
        for &global in &self.created_globals[young_globals..] {
            let thunk = self.globals[global.position()]
                .as_mut()
                .expect("a global on the list of created ones has a thunk");
            collection.thunk(thunk);
        }
        collection.finish(|_, _| {});
    }

    /// Collects the whole heap.
    fn collect_whole(&mut self, registers: Option<(CodeId, &mut Environment)>) {
        let mut collection = self.heap.collect(&self.code, &mut self.free_variables);
        let next = registers.map(|(next, environment)| {
            collection.environment(environment, next);
            next
        });
        // A thunk whose update is on the stack is being evaluated, and still
        // holds the code and environment it was delayed with. The
        // collection is told so here, as the stack is passed before anything
        // is traced, rather than the thunk being marked when it is entered:
        // that would cost every evaluation a store, and only a collection
        // can tell the difference.
        for frame in &mut self.stack {
            match frame {
                Frame::Update(thunk) => collection.evaluating(thunk),
                Frame::Argument(thunk)
                | Frame::SpineArgument(thunk)
                | Frame::CacheNormalForm(thunk) => collection.thunk(thunk),
                Frame::Abstraction | Frame::SpineFunction(_) => {}
            }
        }
        // What a session holds on to between its runs.
        for root in self.roots.iter_mut().flatten() {
            collection.thunk(root);
        }
        let mut tracer = GlobalTracer::new(
            &self.code,
            &mut self.globals,
            &mut self.created_globals,
            &mut self.tracing,
        );
        if let Some(next) = next {
            tracer.follow(next, &mut collection);
        }
        collection.trace(|code, collection| tracer.follow(code, collection));
        tracer.keep_constants(&mut collection);
        collection.finish(|code, collection| tracer.follow(code, collection));
        #[cfg(test)]
        tracer.check_against_following();
        tracer.forget_unmentioned();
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

    /// Whether anything is marked as seen by `epoch`.
    fn marked(tracing: &Tracing, program: &Code, epoch: Epoch) -> bool {
        (0..program.len()).any(|position| tracing.followed.get(position) == epoch)
            || tracing.mentioned.contains(&epoch)
            || tracing.applied.contains(&epoch)
    }

    #[test]
    fn every_collection_has_marks_of_its_own() {
        let program = small_program();
        let mut tracing = Tracing::default();
        tracing.begin(&program);
        assert_eq!(tracing.mentioned.len(), program.global_count());
        let first = tracing.epoch;
        assert_ne!(first, Epoch::NEVER);
        assert!(!marked(&tracing, &program, first));

        // What one collection marks, the next does not see as marked.
        tracing.followed.set(0, first);
        tracing.mentioned[0] = first;
        tracing.applied.push(first);
        tracing.pending.push(CodeId::new(0));
        tracing.begin(&program);
        let second = tracing.epoch;
        assert_ne!(second, first);
        assert!(!marked(&tracing, &program, second));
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
        tracing.followed.set(1, last);
        tracing.mentioned[0] = last;
        tracing.applied.push(last);

        // The one after it must not take a number that is still in the
        // marks: it clears them and counts from the start.
        tracing.begin(&program);
        assert_eq!(tracing.epoch, Epoch(1));
        assert!(!marked(&tracing, &program, last));
        assert_eq!(tracing.mentioned.len(), program.global_count());
    }

    #[test]
    fn a_program_loaded_after_another_starts_with_no_marks() {
        let program = small_program();
        let mut tracing = Tracing::default();
        tracing.begin(&program);
        let first = tracing.epoch;
        tracing.mentioned[0] = first;
        tracing.forget();
        tracing.begin(&program);
        assert_eq!(tracing.epoch, Epoch(1));
        assert_eq!(tracing.mentioned, [Epoch::NEVER]);
    }
}
