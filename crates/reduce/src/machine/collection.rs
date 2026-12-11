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
//! found. They are kept regardless: a constant that reaches no computation
//! holds on to nothing, and its thunk may carry a normal form that took any
//! number of beta-steps to find.

use super::Machine;
use super::code::{Code, CodeId, GlobalId, Instruction};
use super::frame::Frame;
use super::heap::{Collection, Environment, ThunkId};

/// Finds the globals that live code can still reach.
struct GlobalTracer<'machine> {
    code: &'machine Code,
    globals: &'machine mut [Option<ThunkId>],
    /// Which instructions have been followed in this collection.
    followed: Vec<bool>,
    /// Which globals are mentioned by live code.
    mentioned: Vec<bool>,
    pending: Vec<CodeId>,
}

impl<'machine> GlobalTracer<'machine> {
    fn new(code: &'machine Code, globals: &'machine mut [Option<ThunkId>]) -> Self {
        Self {
            followed: vec![false; code.len()],
            mentioned: vec![false; globals.len()],
            pending: Vec::new(),
            code,
            globals,
        }
    }

    /// Keeps every constant whose code reaches no shared computation.
    ///
    /// No code that mentions such a constant is ever followed, so nothing
    /// else would keep it; and keeping it costs one thunk, because its code
    /// has nothing to keep alive in turn. Losing it would lose the normal
    /// form cached on its thunk, to be computed again, beta-step for
    /// beta-step, at the next mention after every collection.
    fn keep_plain_constants(&mut self, collection: &mut Collection<'_>) {
        for (position, thunk) in self.globals.iter_mut().enumerate() {
            let Some(thunk) = thunk else {
                continue;
            };
            let global = GlobalId::new(position);
            let body = self.code.global_body(global);
            if !self.code.is_computation(global) && !self.code.reaches_computation(body) {
                collection.thunk(thunk);
                self.mentioned[position] = true;
            }
        }
    }

    /// Follows `code`, which can still run, and keeps every global it
    /// mentions.
    fn follow(&mut self, code: CodeId, collection: &mut Collection<'_>) {
        self.pending.push(code);
        while let Some(code) = self.pending.pop() {
            // Code that cannot reach a shared computation has nothing to
            // keep alive except constants that cannot either, and those are
            // kept in any case.
            if self.followed[code.position()] || !self.code.reaches_computation(code) {
                continue;
            }
            self.followed[code.position()] = true;
            match self.code.instruction(code) {
                Instruction::Variable(_) => {}
                Instruction::Global(global) => self.mention(global, collection),
                Instruction::Abstraction { body } | Instruction::ClosedAbstraction { body } => {
                    self.pending.push(body);
                }
                Instruction::Apply { function, argument } => {
                    self.pending.push(function);
                    self.pending.push(argument);
                }
                Instruction::ApplyVariable { function, .. } => self.pending.push(function),
                Instruction::ApplyGlobal { function, argument } => {
                    self.pending.push(function);
                    self.mention(argument, collection);
                }
                Instruction::ApplyAbstraction { function, body } => {
                    self.pending.push(function);
                    self.pending.push(body);
                }
            }
        }
    }

    /// Records that live code mentions `global`.
    fn mention(&mut self, global: GlobalId, collection: &mut Collection<'_>) {
        if std::mem::replace(&mut self.mentioned[global.position()], true) {
            return;
        }
        match &mut self.globals[global.position()] {
            // The collector will report the code of the thunk it keeps.
            Some(thunk) if self.code.is_computation(global) => collection.thunk(thunk),
            // A constant's code is followed here, as its thunk need not exist.
            Some(thunk) => {
                collection.thunk(thunk);
                self.pending.push(self.code.global_body(global));
            }
            // Not created yet, but it may be: its code can still run.
            None => self.pending.push(self.code.global_body(global)),
        }
    }

    /// Forgets the thunks of all globals that were not kept: no live code
    /// mentions them, so they cannot be needed again.
    fn forget_unmentioned(self) {
        for (thunk, mentioned) in self.globals.iter_mut().zip(self.mentioned) {
            if !mentioned {
                *thunk = None;
            }
        }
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
        let mut collection = self.heap.collect();
        collection.environment(environment);
        for frame in &mut self.stack {
            match frame {
                Frame::Argument(thunk)
                | Frame::Update(thunk)
                | Frame::SpineArgument(thunk)
                | Frame::CacheNormalForm(thunk) => collection.thunk(thunk),
                Frame::Abstraction | Frame::SpineFunction(_) => {}
            }
        }
        let mut tracer = GlobalTracer::new(&self.code, &mut self.globals);
        tracer.keep_plain_constants(&mut collection);
        tracer.follow(next, &mut collection);
        let live = collection.finish(|code, collection| tracer.follow(code, collection));
        tracer.forget_unmentioned();

        self.metrics.collections += 1;
        self.metrics.peak_live_objects = self.metrics.peak_live_objects.max(live);
        self.collection_threshold = self.config.collection.next_threshold(live);
    }
}
