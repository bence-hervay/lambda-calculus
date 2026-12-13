//! Making a session's store and program again from what its roots reach.

use lambda_term::{Importer, TermStore};

use super::Session;
use crate::machine::code::{CodeId, GlobalId, Liveness};
use crate::machine::collection::Extent;
use crate::machine::{Control, Machine};

/// What a session's compactions have cost.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CompactionMetrics {
    /// The number of compactions.
    pub compactions: u64,
    /// The nodes copied into the new stores, over all compactions: the
    /// terms that the code still held and the normal forms still kept.
    pub nodes_kept: u64,
    /// The nodes the old stores held beyond those.
    pub nodes_dropped: u64,
    /// The instructions kept in the new programs, over all compactions.
    pub instructions_kept: u64,
    /// The instructions dropped.
    pub instructions_dropped: u64,
}

impl Session {
    /// Compacts if the store has grown as far as the policy lets it: the
    /// nodes the last compaction kept and those that entering the roots
    /// still held has added since, taken the policy's factor of times.
    pub(super) fn compact_if_due(&mut self) {
        let held = self.nodes_kept.saturating_add(self.entered_held);
        if self.store.len() >= self.options.compaction.next_threshold(held) {
            self.compact();
        }
    }

    /// Makes the store, the program and the tables about them again from
    /// what the roots can still reach.
    ///
    /// Costs two collections, a walk over the heap they keep, a pass over
    /// the old program and one over the new, and the copy of the terms
    /// kept, in proportion to them as a graph. The collection after it
    /// finds again what the code of the program can start, in proportion
    /// to the program kept.
    fn compact(&mut self) {
        let machine = &mut self.machine;
        let (nodes_before, instructions_before) = (self.store.len(), machine.code.len());
        machine.collect_between_runs(Extent::Whole);
        // The application to one argument is kept, so that a run can
        // always be abandoned.
        let live = machine.live(self.applications[0]);
        // A global nothing live reaches is given up, and the thunk that
        // only its slot held goes in the next collection, which leaves the
        // heap holding only what refers to live code.
        for (position, slot) in machine.globals.iter_mut().enumerate() {
            if !live.has_global(GlobalId::new(position)) {
                *slot = None;
            }
        }
        machine.created_globals.retain(|&global| live.has_global(global));
        machine.collect_between_runs(Extent::Whole);

        let old = &self.store;
        let mut store = TermStore::new();
        let mut importer = Importer::new();
        let (code, renumbering) =
            machine.code.compacted(&live, |term| importer.import(old, term, &mut store));
        machine
            .heap
            .renumber(|code| renumbering.code(code), |term| importer.import(old, term, &mut store));
        let mut globals = vec![None; code.global_count()];
        for (position, &thunk) in machine.globals.iter().enumerate() {
            if let Some(global) = renumbering.global(GlobalId::new(position)) {
                globals[global.position()] = thunk;
            }
        }
        machine.globals = globals;
        for global in &mut machine.created_globals {
            *global = renumbering.global(*global).expect("a global with a thunk is live");
        }
        if let Control::Halted(term) = machine.control {
            machine.control = Control::Halted(importer.import(old, term, &mut store));
        }
        machine.compiler.rebuild(&code, &store, machine.options.share_closed_subterms);
        self.entering.forget();
        machine.code = code;
        machine.store = store.identity();
        machine.tracing.forget();
        machine.free_variables.forget();
        machine.reindexer.forget();
        for application in &mut self.applications {
            *application = application.and_then(|code| renumbering.kept_code(code));
        }
        self.store = store;

        let (nodes, instructions) = (self.store.len(), self.machine.code.len());
        let metrics = &mut self.compaction_metrics;
        metrics.compactions += 1;
        metrics.nodes_kept += nodes as u64;
        metrics.nodes_dropped += nodes_before.saturating_sub(nodes) as u64;
        metrics.instructions_kept += instructions as u64;
        metrics.instructions_dropped += instructions_before.saturating_sub(instructions) as u64;
        self.nodes_kept = nodes;
        self.entered_held = 0;
        self.entered.fill(0);
    }
}

impl Machine {
    /// What the roots a session holds can still run, and `kept` beside
    /// them: the instructions and globals found by walking from the roots
    /// through the heap. A global is live if live code mentions it or a
    /// root reaches its thunk, and the walk goes on from the thunk of every
    /// global found live.
    fn live(&self, kept: impl IntoIterator<Item = CodeId>) -> Liveness {
        let mut live = Liveness::new(&self.code);
        let positions = self.heap.thunk_positions();
        let mut global_of = vec![None; positions];
        for (position, slot) in self.globals.iter().enumerate() {
            if let Some(thunk) = slot {
                global_of[thunk.position()] = Some(GlobalId::new(position));
            }
        }
        let mut seen = vec![false; positions];
        let mut cells_seen = Vec::new();
        let mut pending: Vec<_> = self.roots.iter().flatten().copied().collect();
        let mut found = Vec::new();
        for code in kept {
            live.code(&self.code, code, &mut found);
        }
        loop {
            while let Some(thunk) = pending.pop() {
                if std::mem::replace(&mut seen[thunk.position()], true) {
                    continue;
                }
                let code = self.heap.walk(thunk, &mut cells_seen, |next| pending.push(next));
                if let Some(code) = code {
                    live.code(&self.code, code, &mut found);
                }
                if let Some(global) = global_of[thunk.position()] {
                    live.global(&self.code, global, &mut found);
                }
            }
            pending.extend(found.drain(..).filter_map(|global| self.globals[global.position()]));
            if pending.is_empty() {
                return live;
            }
        }
    }
}
