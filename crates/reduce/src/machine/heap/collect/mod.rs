//! Copying garbage collection.
//!
//! The collector copies everything reachable from the roots into a second
//! set of arenas, packed together. Its cost is proportional to what
//! survives. It follows Cheney's algorithm: the second arena of thunks
//! doubles as the queue of thunks whose references still point into the
//! first one, so no recursion is needed. Cells are copied as the lists they
//! belong to are walked, as below, each beside one word that the walks
//! need, and are moved back to the arena they came from at the end.
//!
//! What becomes of the copied thunks depends on how many there are. If at
//! most half of the heap survived, they are moved back to the start of the
//! arena they came from. That is one sequential copy on top of the
//! scattered one that found them, and it buys that the machine goes on
//! allocating in the same memory: the second arena need only be as large
//! as the survivors, and nothing new is asked of the allocator once the
//! first has reached its working size. If more survived, the two arenas
//! change places instead. Moving that much back would cost more than it
//! saves, since the second arena had to grow to nearly the size of the
//! first in any case.
//!
//! Indirections do not survive a collection: a handle to an indirection is
//! replaced by a handle to the thunk it leads to. A thunk's normal form, if
//! it has one, moves with it.
//!
//! Of an environment, only what the code running in it can look up
//! survives: how the lists of bindings are copied is in [`lists`].
//!
//! A collection of the young objects alone copies only the objects made
//! since the last collection, appended after the old ones, which stay where
//! they are. Its roots are the machine's and the old thunks written since
//! the last collection, the only old objects that can refer to young ones.
//! An old cell ends a walk: it refers only to old objects, and what code can
//! look up through it was kept when it survived. An old thunk being
//! evaluated is emptied where it stands, as a young one's copy is.
//!
//! The heap does not know what code does, only that thunks refer to it and,
//! from a [`FreeVariableTable`], which bindings it can look up. While
//! copying, the collector reports every piece of code a surviving thunk
//! refers to, and whoever owns the code may answer by naming further roots.

use super::Heap;
use super::jumps::Jump;
use super::list::{Cell, Environment, ListId};
use super::thunk::{NormalForm, Thunk, ThunkId, Traced};
use crate::machine::chunked::ChunkedTable;
use crate::machine::code::{Code, CodeId, FreeVariableTable, FreeVariables};

mod lists;
#[cfg(test)]
mod tests;

/// What a collection kept, and what it cost beyond copying it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Collected {
    /// The number of objects that survived.
    pub(crate) objects: usize,
    /// The number of links that walks along lists followed: at most one
    /// for each index below 62 that each surviving cell can be asked for,
    /// one for each cell that code with far indices copied, and a few for
    /// each far index.
    pub(crate) cells_walked: u64,
}

/// A cell copied by a collection, and what has been asked of the list from
/// it on, as the indices that code running in that list uses. Its binding
/// has been traced if the first is asked for, and its link if any other is;
/// a reference not traced still names an object of the old heap. The two
/// are side by side because a walk reads them together.
#[derive(Clone, Copy, Debug)]
pub(super) struct CopiedCell {
    cell: Cell,
    demanded: FreeVariables,
}

impl CopiedCell {
    /// The cell as the heap keeps it once the collection is over: a
    /// reference that was never traced names nothing that survives, a
    /// binding no code can look up or the rest of a list that nothing
    /// reads.
    fn into_cell(self) -> Cell {
        let Self { cell, demanded } = self;
        Cell {
            thunk: if demanded.includes_first() { cell.thunk } else { ThunkId::HOLE.to_raw() },
            next: if demanded.under_binder() == FreeVariables::NONE {
                ListId::EMPTY.to_raw()
            } else {
                cell.next
            },
        }
    }
}

/// A collection in progress. Hand it every root, then call
/// [`finish`](Self::finish); any handle not passed through here is invalid
/// afterwards.
pub(crate) struct Collection<'heap> {
    heap: &'heap mut Heap,
    /// The program the thunks run, and the free variables of its code.
    code: &'heap Code,
    free_variables: &'heap mut FreeVariableTable,
    thunks: Vec<Thunk>,
    cells: Vec<CopiedCell>,
    /// The number of times a walk went on past a cell.
    cells_walked: u64,
    /// The jumps down the copied lists that code with far indices goes
    /// into, by the copy's position.
    far_jumps: ChunkedTable<Jump>,
    /// The copied cells waiting for their jumps, the deepest last.
    waiting: Vec<u32>,
    /// The normal forms of the copied thunks, by their new positions, in a
    /// collection of the whole heap.
    normal_forms: ChunkedTable<NormalForm>,
    /// The copied thunks before this position in `thunks` refer only to
    /// copies and to old objects.
    scanned_thunks: usize,
    /// The positions before these are of old thunks and cells, which stay
    /// where they are; a copy's position is its place in `thunks` or
    /// `cells` after them. None in a collection of the whole heap.
    old_thunks: usize,
    old_cells: usize,
    /// Whether only the young objects are collected.
    young: bool,
    /// The normal forms of the copied thunks, by their new positions, in a
    /// collection of the young objects.
    young_normal_forms: Vec<(usize, NormalForm)>,
    /// Whether the old thunks written since the last collection have been
    /// traced.
    remembered_traced: bool,
}

impl Heap {
    /// Starts a collection of a heap whose thunks run `code`, whose free
    /// variables `free_variables` gives.
    pub(crate) fn collect<'heap>(
        &'heap mut self,
        code: &'heap Code,
        free_variables: &'heap mut FreeVariableTable,
    ) -> Collection<'heap> {
        // Every cell moves.
        self.jumps.clear();
        let mut thunks = std::mem::take(&mut self.spare_thunks);
        let mut cells = std::mem::take(&mut self.spare_cells);
        let normal_forms =
            std::mem::replace(&mut self.spare_normal_forms, ChunkedTable::new(NormalForm::UNKNOWN));
        thunks.clear();
        cells.clear();
        thunks.extend([Thunk::UNUSED, Thunk::HOLE]);
        // Every walk stops at the empty list.
        cells.push(CopiedCell { cell: Cell::EMPTY_LIST, demanded: FreeVariables::ALL });
        // The hole stays where it is.
        self.thunks[ThunkId::HOLE.position()] = Thunk::forward_to(ThunkId::HOLE);
        // The cells left behind are not read as lists again: they are
        // overwritten by the survivors or put aside until the next
        // collection clears them.
        self.cells[0] = Cell::MOVED_EMPTY_LIST;
        Collection {
            heap: self,
            code,
            free_variables,
            thunks,
            cells,
            cells_walked: 0,
            far_jumps: ChunkedTable::new(Jump::UNFILLED),
            waiting: Vec::new(),
            normal_forms,
            scanned_thunks: 2,
            old_thunks: 0,
            old_cells: 0,
            young: false,
            young_normal_forms: Vec::new(),
            remembered_traced: true,
        }
    }

    /// Starts a collection of the young objects of a heap whose thunks run
    /// `code`: those made since the last collection. The old ones stay where
    /// they are.
    pub(crate) fn collect_young<'heap>(
        &'heap mut self,
        code: &'heap Code,
        free_variables: &'heap mut FreeVariableTable,
    ) -> Collection<'heap> {
        // The young cells move. An old cell's jump stays right: it leads
        // down its own list, to cells older still.
        self.jumps.truncate(self.old_cells);
        let mut thunks = std::mem::take(&mut self.spare_thunks);
        let mut cells = std::mem::take(&mut self.spare_cells);
        thunks.clear();
        cells.clear();
        let (old_thunks, old_cells) = (self.old_thunks, self.old_cells);
        Collection {
            heap: self,
            code,
            free_variables,
            thunks,
            cells,
            cells_walked: 0,
            far_jumps: ChunkedTable::new(Jump::UNFILLED),
            waiting: Vec::new(),
            normal_forms: ChunkedTable::new(NormalForm::UNKNOWN),
            scanned_thunks: 0,
            old_thunks,
            old_cells,
            young: true,
            young_normal_forms: Vec::new(),
            remembered_traced: false,
        }
    }
}

impl Collection<'_> {
    /// Keeps a thunk alive and updates the handle to its new place.
    pub(crate) fn thunk(&mut self, thunk: &mut ThunkId) {
        *thunk = self.move_thunk(*thunk);
    }

    /// Keeps a thunk that is being evaluated, and updates the handle to its
    /// new place. Until its evaluation updates it, such a thunk stands for
    /// the work in progress, and the code and environment it was delayed
    /// with are the evaluation's: kept, they would keep everything they
    /// mention for as long as the evaluation runs, which for the program
    /// itself is the whole run. So the copy holds nothing.
    ///
    /// Nothing can need the thunk's value before the update: its evaluation
    /// cannot reach it, because what a thunk's code and environment reach
    /// was all made before the thunk, or by evaluations that start from
    /// there. Every thunk being evaluated must be passed here before
    /// anything is [traced](Self::trace).
    pub(crate) fn evaluating(&mut self, thunk: &mut ThunkId) {
        if thunk.position() < self.old_thunks {
            debug_assert!(!self.remembered_traced, "nothing has been traced yet");
            let old = &mut self.heap.thunks[thunk.position()];
            debug_assert_eq!(old.indirection(), None, "a thunk being evaluated holds its code");
            *old = Thunk::EVALUATING;
            return;
        }
        let copy = self.move_thunk(*thunk);
        let place = copy.position() - self.old_thunks;
        debug_assert!(place >= self.scanned_thunks, "nothing has been traced yet");
        self.thunks[place] = Thunk::EVALUATING;
        *thunk = copy;
    }

    /// Keeps the bindings of an environment that `code` can look up, and
    /// updates the handle to its new place.
    pub(crate) fn environment(&mut self, environment: &mut Environment, code: CodeId) {
        let uses = self.free_variables.of(self.code, code);
        *environment = Environment::from_list(self.demand(environment.list(), uses, code, 0));
    }

    /// Copies everything reachable from the roots given so far.
    ///
    /// `on_code` is called for the code of every surviving thunk, possibly
    /// more than once per piece of code. It may add roots. More roots can
    /// be given afterwards, and traced by calling this again or
    /// [`finish`](Self::finish).
    pub(crate) fn trace(&mut self, mut on_code: impl FnMut(CodeId, &mut Self)) {
        if !self.remembered_traced {
            self.trace_remembered(&mut on_code);
        }
        // Cells are traced as the thunks that need them are, so only the
        // thunks are queued.
        while self.scanned_thunks < self.thunks.len() {
            let position = self.scanned_thunks;
            self.scanned_thunks += 1;
            let (code, free_variables) = (self.code, &mut *self.free_variables);
            match self.thunks[position].traced(|traced| free_variables.of(code, traced)) {
                Traced::Code { code, environment, uses, binders } => {
                    let moved = self.demand(environment, uses, code, binders);
                    self.thunks[position].set_list(moved);
                    on_code(code, self);
                }
                Traced::Spine(spine) => {
                    let moved = self.demand_all(spine);
                    self.thunks[position].set_list(moved);
                }
                Traced::Nothing => {}
            }
        }
    }

    /// Traces the old thunks written since the last collection, each once,
    /// as if they had been copied: what they refer to is copied, and they
    /// are pointed at the copies where they stand.
    fn trace_remembered(&mut self, on_code: &mut impl FnMut(CodeId, &mut Self)) {
        self.remembered_traced = true;
        let mut remembered = std::mem::take(&mut self.heap.remembered);
        remembered.sort_unstable_by_key(|thunk| thunk.position());
        remembered.dedup();
        for &thunk in &remembered {
            let position = thunk.position();
            let old = self.heap.thunks[position];
            if let Some(target) = old.indirection() {
                let moved = self.move_thunk(target);
                self.heap.thunks[position].redirect(moved);
                continue;
            }
            let (code, free_variables) = (self.code, &mut *self.free_variables);
            match old.traced(|traced| free_variables.of(code, traced)) {
                Traced::Code { code, environment, uses, binders } => {
                    let moved = self.demand(environment, uses, code, binders);
                    self.heap.thunks[position].set_list(moved);
                    on_code(code, self);
                }
                Traced::Spine(spine) => {
                    let moved = self.demand_all(spine);
                    self.heap.thunks[position].set_list(moved);
                }
                Traced::Nothing => {}
            }
        }
        remembered.clear();
        self.heap.remembered = remembered;
    }

    /// Where `thunk` has been copied to, if it has: after [`trace`](Self::trace),
    /// whether it survives.
    pub(crate) fn kept(&self, thunk: ThunkId) -> Option<ThunkId> {
        debug_assert!(!self.young, "asked of a collection of the whole heap");
        self.heap.thunks[self.end_of_chain(thunk).position()].forwarded()
    }

    /// Whether `thunk`, which has not been copied, carries a normal form.
    pub(crate) fn has_normal_form(&self, thunk: ThunkId) -> bool {
        debug_assert!(!self.young, "asked of a collection of the whole heap");
        debug_assert_eq!(self.kept(thunk), None, "the thunk has not been copied");
        self.heap.normal_form(self.end_of_chain(thunk)).is_some()
    }

    /// The thunk at the end of the indirections from `thunk`, or the first
    /// old thunk on the way: an old thunk stays as it is.
    fn end_of_chain(&self, thunk: ThunkId) -> ThunkId {
        let mut end = thunk;
        while end.position() >= self.old_thunks
            && let Some(target) = self.heap.thunks[end.position()].indirection()
        {
            end = target;
        }
        end
    }

    /// Copies everything reachable from the roots, replaces the heap's
    /// contents and says what survived.
    ///
    /// `on_code` is called as by [`trace`](Self::trace).
    pub(crate) fn finish(mut self, on_code: impl FnMut(CodeId, &mut Self)) -> Collected {
        self.trace(on_code);
        if self.young {
            return self.finish_young();
        }
        // What is left in the heap's arenas is garbage and forwarding
        // markers. The survivors take its place, at the positions their
        // handles already name.
        self.heap.cells.clear();
        self.heap.cells.extend(self.cells.iter().map(|copied| copied.into_cell()));
        self.heap.spare_cells = self.cells;
        if self.thunks.len() <= self.heap.thunks.len() / Self::MOVED_BACK_UP_TO_ONE_IN {
            refill(&mut self.heap.thunks, &self.thunks);
            self.heap.spare_thunks = self.thunks;
        } else {
            self.heap.spare_thunks = std::mem::replace(&mut self.heap.thunks, self.thunks);
        }
        // Either way the survivors are at the positions they were copied to,
        // which the new table of normal forms is by.
        let mut old = std::mem::replace(&mut self.heap.normal_forms, self.normal_forms);
        old.clear();
        self.heap.spare_normal_forms = old;
        self.heap.forget_generations();
        Collected { objects: self.heap.objects(), cells_walked: self.cells_walked }
    }

    /// Puts the copies after the old objects, where their handles name
    /// them, in place of the young objects.
    fn finish_young(self) -> Collected {
        let heap = self.heap;
        heap.cells.truncate(self.old_cells);
        heap.cells.extend(self.cells.iter().map(|copied| copied.into_cell()));
        heap.spare_cells = self.cells;
        heap.thunks.truncate(self.old_thunks);
        heap.thunks.extend_from_slice(&self.thunks);
        heap.spare_thunks = self.thunks;
        heap.normal_forms.truncate(self.old_thunks);
        for (position, normal_form) in self.young_normal_forms {
            heap.normal_forms.set(position, normal_form);
        }
        Collected { objects: heap.objects(), cells_walked: self.cells_walked }
    }

    /// The thunks that survive are moved back into the arena they came from
    /// if they are at most this fraction of what it held; otherwise the
    /// arena they were copied into becomes the heap's.
    const MOVED_BACK_UP_TO_ONE_IN: usize = 2;

    fn move_thunk(&mut self, thunk: ThunkId) -> ThunkId {
        if thunk.position() < self.old_thunks {
            return thunk;
        }
        let end = self.end_of_chain(thunk);
        let old = &mut self.heap.thunks[end.position()];
        let destination = match old.forwarded() {
            Some(destination) => destination,
            None if end.position() < self.old_thunks => end,
            None => {
                let destination = ThunkId::new(self.old_thunks + self.thunks.len());
                self.thunks.push(*old);
                *old = Thunk::forward_to(destination);
                let normal_form = self.heap.normal_forms.get(end.position());
                if normal_form.is_known() {
                    if self.young {
                        self.young_normal_forms.push((destination.position(), normal_form));
                    } else {
                        self.normal_forms.set(destination.position(), normal_form);
                    }
                }
                destination
            }
        };
        if end != thunk {
            self.heap.thunks[thunk.position()] = Thunk::forward_to(destination);
        }
        destination
    }

    #[inline]
    fn move_list(&mut self, list: ListId) -> ListId {
        if list.position() < self.old_cells {
            return list;
        }
        let old = &mut self.heap.cells[list.position()];
        if old.thunk == 0 {
            // Already moved; the empty list "moves" to itself.
            return ListId::from_raw(old.next);
        }
        let destination = ListId::new(self.old_cells + self.cells.len());
        self.cells.push(CopiedCell { cell: *old, demanded: FreeVariables::NONE });
        *old = Cell { thunk: 0, next: destination.to_raw() };
        destination
    }
}

/// Replaces the contents of `arena` by `survivors`, in the memory `arena`
/// already has.
fn refill<T: Copy>(arena: &mut Vec<T>, survivors: &[T]) {
    arena.clear();
    arena.extend_from_slice(survivors);
}
