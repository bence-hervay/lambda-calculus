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
//! survives. A thunk or closure refers to the whole list of bindings that
//! was in scope where it was made, and would keep every one of them; the
//! collector instead asks which indices its code has free, copies the cells
//! up to the last of those, follows the bindings at those indices and no
//! others, and cuts the list after the last. A binding that is copied only
//! because the list passes through it is bound to [`ThunkId::HOLE`] in the
//! copy. A cell shared by several lists keeps what any of them needs, and
//! a spine needs every argument. Spines are made only from spines and
//! environments only from environments, so no spine ever passes through a
//! hole that an environment left.
//!
//! Each copied cell remembers what has been asked of the list from it on,
//! and a walk stops at the first cell that has been asked for as much
//! already. A walk that goes on past a cell has added to what that cell
//! remembers, which it can do only as often as there are indices to ask
//! for, so the collection stays linear in what survives.
//!
//! A cell remembers the indices below 62 one by one, and of the others
//! only that some were asked for. Code that uses an index from 62 on, which
//! code deep inside many binders does, is kept to exactly the bindings it
//! uses all the same, and the list as far as the farthest of them: the
//! first such code to go into a list copies it to its end, its other
//! bindings as holes, and fills jumps down the copy as the heap does for
//! lookups. Every far index is then reached in a number of links
//! logarithmic in how far down it is, so a collection costs, beyond what
//! survives, a few links for each far index of each surviving thunk. Which
//! indices far code uses the [`FreeVariableTable`] finds by going into it,
//! and keeps for the collections after, as far as memory in proportion to
//! the program allows.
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
use super::jumps::{Jump, jump_past};
use super::list::{Cell, Environment, ListId};
use super::thunk::{NormalForm, Thunk, ThunkId, Traced};
use crate::machine::chunked::ChunkedTable;
use crate::machine::code::{Code, CodeId, FreeVariableTable, FreeVariables};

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

    /// Copies what `uses` needs of `list` and returns the copy of its first
    /// cell: the empty list if it needs nothing. The uses are those of
    /// `code`, `binders` in from the list.
    #[inline(always)]
    fn demand(&mut self, list: ListId, uses: FreeVariables, code: CodeId, binders: u32) -> ListId {
        if uses.has_far() {
            return self.demand_far(list, code, binders);
        }
        if uses == FreeVariables::NONE {
            return ListId::EMPTY;
        }
        let first = self.move_list(list);
        self.walk(first, uses);
        first
    }

    /// Copies what `uses`, all below index 62, needs of the list whose
    /// first cell has been copied to `first`.
    #[inline(always)]
    fn walk(&mut self, first: ListId, mut uses: FreeVariables) {
        let mut cell = first;
        let mut walked = 0;
        // An old cell ends the walk: it and the rest of its list refer only
        // to old objects, which stay, and what code can look up through it
        // was kept when it survived.
        while let Some(position) = cell.position().checked_sub(self.old_cells) {
            let copied = &mut self.cells[position];
            let before = copied.demanded;
            if uses.is_within(before) {
                break;
            }
            copied.demanded = before.union(uses);
            let Cell { thunk, next } = copied.cell;
            if uses.includes_first() && !before.includes_first() {
                let thunk = ThunkId::from_raw(thunk).expect("a copied cell holds a thunk");
                self.cells[position].cell.thunk = self.move_thunk(thunk).to_raw();
            }
            uses = uses.under_binder();
            if uses == FreeVariables::NONE {
                break;
            }
            walked += 1;
            cell = if before.under_binder() == FreeVariables::NONE {
                let next = self.move_list(ListId::from_raw(next));
                self.cells[position].cell.next = next.to_raw();
                next
            } else {
                ListId::from_raw(next)
            };
        }
        self.cells_walked += walked;
    }

    /// Copies what far `code`, `binders` in from `list`, needs of it, as
    /// [`demand`](Self::demand) does: the indices below 62 by a walk, and
    /// each far one by the jumps from the one before.
    #[inline(never)]
    fn demand_far(&mut self, list: ListId, code: CodeId, binders: u32) -> ListId {
        let runs = self.free_variables.far_runs(self.code, code, binders);
        let mut near = FreeVariables::NONE;
        for position in 0..runs {
            let run = self.free_variables.answer(position);
            if run.first >= FreeVariables::EXACT {
                break;
            }
            for index in run.first..=run.last.min(FreeVariables::EXACT - 1) {
                near = near.union(FreeVariables::variable(lambda_term::Index::new(index)));
            }
        }
        let first = self.move_list(list);
        if near != FreeVariables::NONE {
            self.walk(first, near);
        }
        let (mut cell, mut depth) = (first, 0);
        for position in 0..runs {
            let run = self.free_variables.answer(position);
            for index in run.first.max(FreeVariables::EXACT)..=run.last {
                let Some(found) = self.reach(cell, index - depth) else {
                    return first;
                };
                (cell, depth) = (found, index);
                let position = found.position() - self.old_cells;
                let copied = &mut self.cells[position];
                if !copied.demanded.includes_first() {
                    copied.demanded = copied.demanded.union(FreeVariables::FIRST);
                    let thunk =
                        ThunkId::from_raw(copied.cell.thunk).expect("a copied cell holds a thunk");
                    self.cells[position].cell.thunk = self.move_thunk(thunk).to_raw();
                }
            }
        }
        first
    }

    /// Whether `list` is past the cells a walk can copy: the empty list,
    /// past which the indices are free in the whole term, or an old cell.
    fn ends_walk(&self, list: ListId) -> bool {
        list == ListId::EMPTY || list.position() < self.old_cells
    }

    /// The copied cell `distance` links down from `cell`, another, with the
    /// list copied and linked to its end on the way: `None` if the walk
    /// ends first.
    fn reach(&mut self, mut cell: ListId, mut distance: u32) -> Option<ListId> {
        while distance > 0 {
            if self.ends_walk(cell) {
                return None;
            }
            self.fill_far_jumps(cell);
            self.cells_walked += 1;
            let jump = self.far_jumps.get(cell.position());
            if jump.distance <= distance {
                distance -= jump.distance;
                cell = ListId::from_raw(jump.target);
            } else {
                distance -= 1;
                cell = ListId::from_raw(self.cells[cell.position() - self.old_cells].cell.next);
            }
        }
        (!self.ends_walk(cell)).then_some(cell)
    }

    /// Links the copied list from `cell` down to the first cell with a
    /// jump, or to its end, and fills the jumps of the cells on the way.
    fn fill_far_jumps(&mut self, mut cell: ListId) {
        while !self.ends_walk(cell) && self.far_jumps.get(cell.position()) == Jump::UNFILLED {
            self.waiting.push(cell.to_raw());
            let position = cell.position() - self.old_cells;
            let before = self.cells[position].demanded;
            self.cells[position].demanded = before.union(FreeVariables::PASSED);
            let next = ListId::from_raw(self.cells[position].cell.next);
            cell = if before.under_binder() == FreeVariables::NONE {
                let next = self.move_list(next);
                self.cells[position].cell.next = next.to_raw();
                next
            } else {
                next
            };
            self.cells_walked += 1;
        }
        while let Some(cell) = self.waiting.pop() {
            let position = cell as usize - self.old_cells;
            let next = self.cells[position].cell.next;
            let jump = jump_past(next, |list| {
                if self.ends_walk(ListId::from_raw(list)) {
                    Jump::UNFILLED
                } else {
                    self.far_jumps.get(list as usize)
                }
            });
            self.far_jumps.set(cell as usize, jump);
        }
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

    /// Copies all of `spine`, as [`demand`](Self::demand) does when every
    /// binding is used, and returns the copy of its first cell.
    ///
    /// Only spines are copied whole and only here, and no environment
    /// shares a cell with a spine, so a copied cell of a spine has had all
    /// of the spine from it on copied already: the walk stops at the first.
    #[inline(always)]
    fn demand_all(&mut self, spine: ListId) -> ListId {
        let Some(first) = self.copy_whole(spine) else {
            return self.copied(spine);
        };
        let mut cell = first;
        let mut walked = 0;
        loop {
            walked += 1;
            let place = cell.position() - self.old_cells;
            let mut copy = self.cells[place].cell;
            let thunk = ThunkId::from_raw(copy.thunk).expect("a spine holds thunks");
            copy.thunk = self.move_thunk(thunk).to_raw();
            let next = ListId::from_raw(copy.next);
            let copied_next = self.copy_whole(next);
            copy.next = copied_next.unwrap_or_else(|| self.copied(next)).to_raw();
            self.cells[place].cell = copy;
            match copied_next {
                Some(next) => cell = next,
                None => break,
            }
        }
        self.cells_walked += walked;
        first
    }

    /// Copies the cell at the head of `list` as one all of whose list is
    /// needed, if it is young and has not been copied yet, and returns
    /// where.
    #[inline(always)]
    fn copy_whole(&mut self, list: ListId) -> Option<ListId> {
        if list.position() < self.old_cells {
            return None;
        }
        let old = &mut self.heap.cells[list.position()];
        if old.thunk == 0 {
            return None;
        }
        let destination = ListId::new(self.old_cells + self.cells.len());
        self.cells.push(CopiedCell { cell: *old, demanded: FreeVariables::ALL });
        *old = Cell { thunk: 0, next: destination.to_raw() };
        Some(destination)
    }

    /// Where the head of `list`, which has been copied whole or is old, is
    /// now.
    fn copied(&self, list: ListId) -> ListId {
        if list.position() < self.old_cells {
            return list;
        }
        let copy = ListId::from_raw(self.heap.cells[list.position()].next);
        debug_assert_eq!(
            self.cells[copy.position() - self.old_cells].demanded,
            FreeVariables::ALL,
            "a spine"
        );
        copy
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

#[cfg(test)]
mod tests {
    use lambda_term::{Depth, Index, Level, TermId};

    use super::*;
    use crate::machine::code::CodeId;
    use crate::machine::heap::{Binding, Spine, ThunkState, Value};

    /// The indices free in a piece of code, as ranges.
    type Free = Vec<std::ops::RangeInclusive<u32>>;

    /// The code the thunks of a test run, as far as a collection sees it:
    /// the code at position `i` has the free variables at `i` of the table.
    struct Program {
        code: Code,
        free_variables: FreeVariableTable,
    }

    impl Program {
        fn new(free_variables: &[Free]) -> Self {
            Self {
                code: Code::default(),
                free_variables: FreeVariableTable::knowing(free_variables),
            }
        }

        /// Code at every position the tests use that can look up every
        /// binding, so that the collector keeps them all.
        fn everything() -> Self {
            Self::new(&vec![vec![0..=u32::MAX]; 16])
        }

        fn collect<'heap>(&'heap mut self, heap: &'heap mut Heap) -> Collection<'heap> {
            heap.collect(&self.code, &mut self.free_variables)
        }

        fn collect_young<'heap>(&'heap mut self, heap: &'heap mut Heap) -> Collection<'heap> {
            heap.collect_young(&self.code, &mut self.free_variables)
        }
    }

    /// Code that can look up every binding, in [`Program::everything`].
    const EVERY_BINDING: CodeId = CodeId::from_raw(0);

    fn variable(heap: &mut Heap, level: u32) -> ThunkId {
        heap.allocate(ThunkState::Evaluated(Value::Neutral {
            level: Level::new(level),
            spine: Spine::EMPTY,
        }))
    }

    /// The thunk a variable that the environment binds is bound to.
    #[track_caller]
    fn bound(heap: &Heap, environment: Environment, index: Index) -> ThunkId {
        match heap.lookup(environment, index) {
            Binding::Bound(thunk) => thunk,
            Binding::Outside(_) => panic!("the environment does not bind {index:?}"),
        }
    }

    #[test]
    fn the_empty_list_ends_every_walk_after_a_collection_as_before() {
        let mut heap = Heap::new();
        let kept = variable(&mut heap, 7);
        let mut environment = heap.bind(Environment::EMPTY, kept);
        for round in 0..3 {
            let mut program = Program::everything();
            let mut collection = program.collect(&mut heap);
            collection.environment(&mut environment, EVERY_BINDING);
            collection.finish(|_, _| {});
            assert_eq!(heap.cells[0], Cell::EMPTY_LIST, "round {round}");
            assert_eq!(
                heap.lookup(environment, Index::new(1_000_000)),
                Binding::Outside(Index::new(999_999)),
                "round {round}"
            );
            assert_eq!(heap.lookup(Environment::EMPTY, Index::ZERO), Binding::Outside(Index::ZERO));
            // Enough garbage for the next round to take the other path:
            // survivors moved back, then arenas exchanged, then back again.
            if round == 1 {
                let garbage = variable(&mut heap, 1);
                for _ in 0..10 {
                    heap.bind(Environment::EMPTY, garbage);
                }
            }
        }
    }

    #[test]
    fn a_far_variable_is_found_after_a_collection_moves_the_cells() {
        // Every far index is found as the walk finds it.
        let agree = |heap: &mut Heap, environment: Environment, reach: u32| {
            for index in (0..reach + 3).map(Index::new) {
                assert_eq!(heap.find(environment, index), heap.lookup(environment, index));
            }
        };
        let mut heap = Heap::new();
        // Garbage first, so that the survivors move down.
        for level in 0..50 {
            let garbage = variable(&mut heap, level);
            heap.bind(Environment::EMPTY, garbage);
        }
        let mut environment = levels(&mut heap, 200);
        agree(&mut heap, environment, 200);
        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, EVERY_BINDING);
        collection.finish(|_, _| {});
        heap.promote();
        agree(&mut heap, environment, 200);
        assert_eq!(level_at(&heap, environment, 150), Some(150));

        // Young cells over the old ones, garbage between, and a collection
        // of the young.
        for level in 0..30 {
            let garbage = variable(&mut heap, level);
            heap.bind(Environment::EMPTY, garbage);
        }
        for level in 0..100 {
            let thunk = variable(&mut heap, 1000 + level);
            environment = heap.bind(environment, thunk);
        }
        agree(&mut heap, environment, 300);
        let mut program = Program::everything();
        let mut collection = program.collect_young(&mut heap);
        collection.environment(&mut environment, EVERY_BINDING);
        collection.finish(|_, _| {});
        agree(&mut heap, environment, 300);
        assert_eq!(level_at(&heap, environment, 0), Some(1099));
        assert_eq!(level_at(&heap, environment, 250), Some(150));
    }

    /// The free variables of code that uses exactly these indices.
    fn uses(indices: &[u32]) -> Free {
        indices.iter().map(|&index| index..=index).collect()
    }

    /// An environment that binds index `i` to a neutral value of level `i`,
    /// for `i` below `size`.
    fn levels(heap: &mut Heap, size: u32) -> Environment {
        (0..size).rev().fold(Environment::EMPTY, |environment, level| {
            let thunk = variable(heap, level);
            heap.bind(environment, thunk)
        })
    }

    /// The level of the neutral value the variable `index` is bound to, or
    /// `None` for a hole.
    #[track_caller]
    fn level_at(heap: &Heap, environment: Environment, index: u32) -> Option<u32> {
        let thunk = bound(heap, environment, Index::new(index));
        if thunk == ThunkId::HOLE {
            return None;
        }
        match heap.state(thunk) {
            ThunkState::Evaluated(Value::Neutral { level, .. }) => Some(level.get()),
            other => panic!("index {index} is bound to {other:?}"),
        }
    }

    #[test]
    fn only_the_bindings_the_code_uses_survive_and_the_list_ends_after_the_last() {
        let mut heap = Heap::new();
        let mut environment = levels(&mut heap, 4);
        let mut program = Program::new(&[uses(&[0, 2])]);
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, CodeId::from_raw(0));
        assert_eq!(collection.finish(|_, _| {}).objects, 5, "two thunks and three cells");

        assert_eq!(level_at(&heap, environment, 0), Some(0));
        assert_eq!(level_at(&heap, environment, 1), None, "passed through, and a hole");
        assert_eq!(level_at(&heap, environment, 2), Some(2));
        // The list ends after the third cell now.
        assert_eq!(heap.lookup(environment, Index::new(3)), Binding::Outside(Index::ZERO));
    }

    #[test]
    fn a_cell_shared_by_two_lists_keeps_what_either_needs() {
        let mut heap = Heap::new();
        let base = levels(&mut heap, 2);
        let [left, right] = [10, 11].map(|level| variable(&mut heap, level));
        let mut left = heap.bind(base, left);
        let mut right = heap.bind(base, right);

        let mut program = Program::new(&[uses(&[2]), uses(&[1])]);
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut left, CodeId::from_raw(0));
        collection.environment(&mut right, CodeId::from_raw(1));
        assert_eq!(collection.finish(|_, _| {}).objects, 6, "two thunks and four cells");

        assert_eq!(level_at(&heap, left, 0), None);
        assert_eq!(level_at(&heap, right, 0), None);
        for environment in [left, right] {
            assert_eq!(level_at(&heap, environment, 1), Some(0));
            assert_eq!(level_at(&heap, environment, 2), Some(1));
        }
    }

    #[test]
    fn a_thunk_keeps_what_its_code_uses_and_a_closure_what_its_body_uses_outside_its_binder() {
        let mut table = vec![vec![0..=u32::MAX]; 16];
        table[11] = uses(&[0, 2]);
        table[12] = uses(&[]);
        // A thunk over three bindings, collected alone: the heap after, the
        // thunk, what survived and the environment it kept.
        let collected = |state: fn(Environment) -> ThunkState| {
            let mut heap = Heap::new();
            let environment = levels(&mut heap, 3);
            let mut thunk = heap.allocate(state(environment));
            let mut program = Program::new(&table);
            let mut collection = program.collect(&mut heap);
            collection.thunk(&mut thunk);
            let live = collection.finish(|_, _| {}).objects;
            let kept = match heap.state(thunk) {
                ThunkState::Delayed { environment, .. }
                | ThunkState::Evaluated(Value::Closure { environment, .. }) => environment,
                ThunkState::Evaluated(Value::Neutral { .. }) => unreachable!(),
            };
            let levels: Vec<Option<u32>> = (0..)
                .map_while(|index| match heap.lookup(kept, Index::new(index)) {
                    Binding::Bound(_) => Some(level_at(&heap, kept, index)),
                    Binding::Outside(_) => None,
                })
                .collect();
            (live, kept, levels)
        };

        let (live, _, levels) = collected(|environment| ThunkState::Delayed {
            code: CodeId::from_raw(11),
            environment,
        });
        assert_eq!(live, 1 + 2 + 3);
        assert_eq!(levels, [Some(0), None, Some(2)]);

        // The body's index 2 is the closure's index 1.
        let (live, _, levels) = collected(|environment| {
            ThunkState::Evaluated(Value::Closure { body: CodeId::from_raw(11), environment })
        });
        assert_eq!(live, 1 + 1 + 2);
        assert_eq!(levels, [None, Some(1)]);

        // Closed code keeps no environment at all.
        let (live, kept, levels) = collected(|environment| ThunkState::Delayed {
            code: CodeId::from_raw(12),
            environment,
        });
        assert_eq!(live, 1);
        assert_eq!(kept, Environment::EMPTY);
        assert!(levels.is_empty());
    }

    #[test]
    fn a_use_past_sixty_one_keeps_that_binding_and_no_other() {
        let mut heap = Heap::new();
        let mut environment = levels(&mut heap, 200);
        let mut program = Program::new(&[uses(&[5, 64, 65, 130])]);
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, CodeId::from_raw(0));
        // The list to its end, the bindings not used as holes.
        assert_eq!(collection.finish(|_, _| {}).objects, 200 + 4);
        let kept: Vec<u32> =
            (0..200).filter(|&index| level_at(&heap, environment, index).is_some()).collect();
        assert_eq!(kept, [5, 64, 65, 130]);
        assert_eq!(heap.lookup(environment, Index::new(200)), Binding::Outside(Index::ZERO));
    }

    #[test]
    fn a_closure_keeps_what_its_body_uses_past_sixty_one_outside_its_binder() {
        let mut heap = Heap::new();
        let environment = levels(&mut heap, 100);
        let body = CodeId::from_raw(0);
        let mut closure =
            heap.allocate(ThunkState::Evaluated(Value::Closure { body, environment }));
        // The body's index 62 is the closure's 61, and its 90 the 89.
        let mut program = Program::new(&[uses(&[0, 62, 90])]);
        let mut collection = program.collect(&mut heap);
        collection.thunk(&mut closure);
        assert_eq!(collection.finish(|_, _| {}).objects, 1 + 100 + 2);
        let ThunkState::Evaluated(Value::Closure { environment, .. }) = heap.state(closure) else {
            panic!("a closure stays a closure");
        };
        let kept: Vec<u32> =
            (0..100).filter(|&index| level_at(&heap, environment, index).is_some()).collect();
        assert_eq!(kept, [61, 89]);
    }

    #[test]
    fn a_use_past_the_end_of_the_list_stops_at_its_end() {
        // Indices past the list are free in the whole term.
        let mut heap = Heap::new();
        let mut environment = levels(&mut heap, 70);
        let mut program = Program::new(&[uses(&[66, 75, 1_000])]);
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, CodeId::from_raw(0));
        assert_eq!(collection.finish(|_, _| {}).objects, 70 + 1);
        assert_eq!(level_at(&heap, environment, 66), Some(66));
        assert_eq!(heap.lookup(environment, Index::new(75)), Binding::Outside(Index::new(5)));
    }

    #[test]
    fn a_young_collection_reaches_a_far_index_through_young_cells_and_stops_at_old_ones() {
        let mut heap = Heap::new();
        let mut environment = levels(&mut heap, 10);
        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, EVERY_BINDING);
        collection.finish(|_, _| {});
        heap.promote();
        for level in 10..200 {
            let thunk = variable(&mut heap, level);
            environment = heap.bind(environment, thunk);
        }
        let mut program = Program::new(&[uses(&[70, 150, 195])]);
        let mut collection = program.collect_young(&mut heap);
        collection.environment(&mut environment, CodeId::from_raw(0));
        // The old objects, the young cells, and the two young bindings used.
        assert_eq!(collection.finish(|_, _| {}).objects, 20 + 190 + 2);
        let young: Vec<u32> =
            (0..190).filter(|&index| level_at(&heap, environment, index).is_some()).collect();
        assert_eq!(young, [70, 150]);
        // The old list, from index 190 on, stays as it was.
        assert_eq!(level_at(&heap, environment, 195), Some(5));
    }

    /// A list of `size` cells and, for every `step`-th cell from the
    /// head, a thunk whose list starts there and whose code uses the
    /// indices `far`, all of them past 61: the program, the thunks, and
    /// how many objects and links a collection of the thunks took.
    fn far_uses(size: u32, step: u32, far: &[u32]) -> (u64, u64) {
        let mut heap = Heap::new();
        let mut lists = vec![Environment::EMPTY];
        for level in 0..size {
            let thunk = variable(&mut heap, level);
            let list = heap.bind(*lists.last().expect("one"), thunk);
            lists.push(list);
        }
        let code = CodeId::from_raw(0);
        let mut thunks: Vec<ThunkId> = (0..size)
            .step_by(step as usize)
            .map(|from_head| {
                let environment = lists[(size - from_head) as usize];
                heap.allocate(ThunkState::Delayed { code, environment })
            })
            .collect();
        let mut program = Program::new(&[uses(far)]);
        let mut collection = program.collect(&mut heap);
        for thunk in &mut thunks {
            collection.thunk(thunk);
        }
        let collected = collection.finish(|_, _| {});
        (collected.objects as u64, collected.cells_walked)
    }

    #[test]
    fn a_far_index_is_reached_in_jumps_whatever_the_depth() {
        // A thousand thunks along a chain of a quarter of a million
        // bindings, each using bindings a hundred thousand down from its
        // own list and further: walked cell by cell, a collection would
        // pass a hundred and fifty million cells. Copying the list costs a
        // link a cell, once, and each far index a few links more.
        let far = [100_000, 100_001, 150_000];
        let (size, step) = (250_000, 250);
        let (objects, walked) = far_uses(size, step, &far);
        let thunks = u64::from(size / step);
        assert!(objects <= u64::from(size) + thunks * 4, "{objects} objects");
        let per_index = (walked - u64::from(size)) / (thunks * far.len() as u64);
        assert!(per_index <= 3 * 18, "{walked} links, {per_index} a far index");
    }

    #[test]
    fn the_links_a_far_index_takes_grow_with_the_logarithm_of_its_depth() {
        // The same uses, ten times as far down the list.
        let links = |depth: u32| {
            let far = [depth, depth + 1, depth + depth / 2];
            let size = 3 * depth;
            let (_, walked) = far_uses(size, size / 100, &far);
            walked - u64::from(size)
        };
        let (near, far) = (links(1_000), links(100_000));
        assert!(far < 2 * near, "{near} links at a thousand, {far} at a hundred thousand");
    }

    #[test]
    fn unreachable_objects_are_reclaimed_and_survivors_keep_their_contents() {
        let mut heap = Heap::new();
        let kept = variable(&mut heap, 7);
        for level in 0..100 {
            let garbage = variable(&mut heap, level);
            heap.bind(Environment::EMPTY, garbage);
        }
        let mut environment = heap.bind(Environment::EMPTY, kept);
        assert_eq!(heap.objects(), 202);

        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, EVERY_BINDING);
        assert_eq!(collection.finish(|_, _| {}).objects, 2);

        let moved = bound(&heap, environment, Index::ZERO);
        assert_eq!(
            heap.state(moved),
            ThunkState::Evaluated(Value::Neutral { level: Level::new(7), spine: Spine::EMPTY })
        );
    }

    #[test]
    fn shared_objects_are_copied_once_and_stay_shared() {
        let mut heap = Heap::new();
        let shared = variable(&mut heap, 0);
        let base = heap.bind(Environment::EMPTY, shared);
        let mut left = heap.bind(base, shared);
        let mut right = heap.bind(base, shared);

        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut left, EVERY_BINDING);
        collection.environment(&mut right, EVERY_BINDING);
        assert_eq!(collection.finish(|_, _| {}).objects, 4, "one thunk and three cells");

        let through_left = bound(&heap, left, Index::new(1));
        let through_right = bound(&heap, right, Index::new(1));
        assert_eq!(through_left, through_right);
        assert_eq!(bound(&heap, left, Index::ZERO), through_left);
    }

    #[test]
    fn references_inside_thunks_are_followed() {
        let mut heap = Heap::new();
        let inner = variable(&mut heap, 3);
        let captured = heap.bind(Environment::EMPTY, inner);
        let mut closure = heap
            .allocate(ThunkState::Delayed { code: CodeId::from_raw(11), environment: captured });
        let spine = heap.push_argument(Spine::EMPTY, closure);
        let neutral = Value::Neutral { level: Level::new(1), spine };
        let mut neutral = heap.allocate(ThunkState::Evaluated(neutral));

        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.thunk(&mut closure);
        collection.thunk(&mut neutral);
        let mut reported = Vec::new();
        let live = collection.finish(|code, _| reported.push(code)).objects;
        assert_eq!(live, 5, "three thunks and two cells");
        assert_eq!(reported, [CodeId::from_raw(11)], "only the delayed thunk refers to code");

        let ThunkState::Delayed { code, environment } = heap.state(closure) else {
            panic!("the thunk kept its state");
        };
        assert_eq!(code, CodeId::from_raw(11));
        let inner = bound(&heap, environment, Index::ZERO);
        assert!(matches!(
            heap.state(inner),
            ThunkState::Evaluated(Value::Neutral { level, .. }) if level == Level::new(3)
        ));
        let ThunkState::Evaluated(Value::Neutral { spine, .. }) = heap.state(neutral) else {
            panic!("the neutral thunk kept its state");
        };
        assert_eq!(heap.last_argument(spine).map(|(thunk, _)| thunk), Some(closure));
    }

    #[test]
    fn indirections_are_replaced_by_their_targets() {
        let mut heap = Heap::new();
        let delayed =
            ThunkState::Delayed { code: CodeId::from_raw(5), environment: Environment::EMPTY };
        let mut start = heap.allocate(delayed);
        let middle = heap.allocate(delayed);
        let mut end = variable(&mut heap, 9);
        heap.redirect(start, middle);
        heap.redirect(middle, end);
        let mut also_start = start;

        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.thunk(&mut start);
        collection.thunk(&mut also_start);
        collection.thunk(&mut end);
        assert_eq!(collection.finish(|_, _| {}).objects, 1, "only the target survives");
        assert_eq!(start, end);
        assert_eq!(also_start, end);
        assert_eq!(heap.resolve(start), start);
        assert!(matches!(
            heap.state(start),
            ThunkState::Evaluated(Value::Neutral { level, .. }) if level == Level::new(9)
        ));
    }

    #[test]
    fn a_normal_form_moves_with_its_thunk_and_with_no_other() {
        let term = |raw: u32| TermId::from_raw(std::num::NonZeroU32::new(raw).unwrap());
        let mut heap = Heap::new();
        let mut thunks: Vec<ThunkId> = (0..8).map(|level| variable(&mut heap, level)).collect();
        // Every other thunk has been read back, each to its own term.
        for (position, &thunk) in
            thunks.iter().enumerate().filter(|(position, _)| position % 2 == 1)
        {
            let position = u32::try_from(position).unwrap();
            heap.record_normal_form(thunk, Depth::new(position), term(100 + position));
        }
        // An indirection hands on its target's normal form, not its own.
        let delayed =
            ThunkState::Delayed { code: CodeId::from_raw(5), environment: Environment::EMPTY };
        let mut indirection = heap.allocate(delayed);
        heap.record_normal_form(indirection, Depth::new(9), term(999));
        heap.redirect(indirection, thunks[3]);

        // Keep the last five and drop the first three, so that every
        // survivor changes its position.
        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        for thunk in &mut thunks[3..] {
            collection.thunk(thunk);
        }
        collection.thunk(&mut indirection);
        assert_eq!(collection.finish(|_, _| {}).objects, 5);

        for (position, &thunk) in thunks.iter().enumerate().skip(3) {
            let level = u32::try_from(position).unwrap();
            assert_eq!(
                heap.state(thunk),
                ThunkState::Evaluated(Value::Neutral {
                    level: Level::new(level),
                    spine: Spine::EMPTY
                })
            );
            let expected = (position % 2 == 1).then(|| (Depth::new(level), term(100 + level)));
            assert_eq!(heap.normal_form(thunk), expected, "thunk {position}");
        }
        assert_eq!(indirection, thunks[3]);
        assert!(
            heap.normal_forms.span()
                <= heap.thunks.len().next_multiple_of(ChunkedTable::<NormalForm>::CHUNK)
        );

        // A second collection finds them in the table the first one wrote.
        let mut last = thunks[7];
        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.thunk(&mut last);
        assert_eq!(collection.finish(|_, _| {}).objects, 1);
        assert_eq!(heap.normal_form(last), Some((Depth::new(7), term(107))));
        let fresh = variable(&mut heap, 0);
        assert_eq!(heap.normal_form(fresh), None);
    }

    #[test]
    fn roots_named_while_scanning_are_kept_too() {
        let mut heap = Heap::new();
        let mut late = variable(&mut heap, 4);
        let mut early = heap.allocate(ThunkState::Delayed {
            code: CodeId::from_raw(1),
            environment: Environment::EMPTY,
        });
        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.thunk(&mut early);
        let live = collection.finish(|_, collection| collection.thunk(&mut late)).objects;
        assert_eq!(live, 2);
        assert!(matches!(
            heap.state(late),
            ThunkState::Evaluated(Value::Neutral { level, .. }) if level == Level::new(4)
        ));
    }

    #[test]
    fn long_chains_do_not_exhaust_the_host_stack() {
        let mut heap = Heap::new();
        let thunk = variable(&mut heap, 0);
        let mut environment = Environment::EMPTY;
        for _ in 0..500_000 {
            environment = heap.bind(environment, thunk);
        }
        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, EVERY_BINDING);
        assert_eq!(collection.finish(|_, _| {}).objects, 500_001);
        assert_eq!(
            bound(&heap, environment, Index::new(499_999)),
            bound(&heap, environment, Index::ZERO)
        );
    }

    #[test]
    fn the_heap_stays_in_the_memory_it_has() {
        let mut heap = Heap::new();
        let kept = variable(&mut heap, 7);
        let mut environment = heap.bind(Environment::EMPTY, kept);
        let fill = |heap: &mut Heap| {
            for level in 0..1_000 {
                let garbage = variable(heap, level);
                heap.bind(Environment::EMPTY, garbage);
            }
        };
        let collect = |heap: &mut Heap, environment: &mut Environment| {
            let mut program = Program::everything();
            let mut collection = program.collect(heap);
            collection.environment(environment, EVERY_BINDING);
            assert_eq!(collection.finish(|_, _| {}).objects, 2);
        };
        // Where each arena is and how much it holds: all of it changes if
        // anything is allocated or given back.
        let memory = |heap: &Heap| {
            [
                (heap.thunks.as_ptr() as usize, heap.thunks.capacity()),
                (heap.cells.as_ptr() as usize, heap.cells.capacity()),
                (heap.spare_thunks.as_ptr() as usize, heap.spare_thunks.capacity()),
                (heap.spare_cells.as_ptr() as usize, heap.spare_cells.capacity()),
            ]
        };

        // The first round brings every arena to its working size.
        fill(&mut heap);
        collect(&mut heap, &mut environment);
        let settled = memory(&heap);
        let [thunks, cells, spare_thunks, spare_cells] = settled.map(|(_, capacity)| capacity);
        assert!(thunks > 1_000 && cells > 1_000, "room for a round of garbage: {settled:?}");
        // The arenas the survivors pass through are only as large as they.
        assert!(spare_thunks < 16 && spare_cells < 16, "room for two survivors: {settled:?}");

        // From then on nothing is allocated and nothing moves.
        for _ in 0..5 {
            fill(&mut heap);
            assert_eq!(memory(&heap), settled);
            collect(&mut heap, &mut environment);
            assert_eq!(memory(&heap), settled);
        }
        let moved = bound(&heap, environment, Index::ZERO);
        assert_eq!(
            heap.state(moved),
            ThunkState::Evaluated(Value::Neutral { level: Level::new(7), spine: Spine::EMPTY })
        );
    }

    #[test]
    fn thunks_that_are_most_of_their_arena_are_not_moved_back_and_cells_always_are() {
        let mut heap = Heap::new();
        let mut environment = Environment::EMPTY;
        for level in 0..1_000 {
            let kept = variable(&mut heap, level);
            environment = heap.bind(environment, kept);
        }
        let before = (heap.thunks.as_ptr(), heap.cells.as_ptr());
        assert!(heap.spare_thunks.capacity() == 0 && heap.spare_cells.capacity() == 0);

        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, EVERY_BINDING);
        assert_eq!(collection.finish(|_, _| {}).objects, 2_000);

        // The arena of thunks the heap had is now the spare one, as it was,
        // and the heap's thunks live in the one they were copied into. The
        // cells are back where they were.
        assert_eq!(heap.spare_thunks.as_ptr(), before.0);
        assert_ne!(heap.thunks.as_ptr(), before.0);
        assert_eq!(heap.cells.as_ptr(), before.1);
        for index in [0_u32, 1, 500, 999] {
            let moved = bound(&heap, environment, Index::new(index));
            let level = Level::new(999 - index);
            assert_eq!(
                heap.state(moved),
                ThunkState::Evaluated(Value::Neutral { level, spine: Spine::EMPTY })
            );
        }

        // Half of them at most are moved back: here, none of the garbage
        // and both of the two that are kept.
        let kept = bound(&heap, environment, Index::ZERO);
        let mut environment = heap.bind(Environment::EMPTY, kept);
        let home = (heap.thunks.as_ptr(), heap.cells.as_ptr());
        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, EVERY_BINDING);
        assert_eq!(collection.finish(|_, _| {}).objects, 2);
        assert_eq!((heap.thunks.as_ptr(), heap.cells.as_ptr()), home);
    }

    #[test]
    fn collecting_with_no_roots_empties_the_heap() {
        let mut heap = Heap::new();
        let thunk = variable(&mut heap, 0);
        heap.bind(Environment::EMPTY, thunk);
        assert_eq!(Program::everything().collect(&mut heap).finish(|_, _| {}).objects, 0);
        assert_eq!(heap.objects(), 0);
    }

    /// A heap whose objects are all old: `size` neutral values, bound in an
    /// environment that the code keeps whole, and what binds them.
    fn old_levels(size: u32) -> (Heap, Environment) {
        let mut heap = Heap::new();
        let mut environment = levels(&mut heap, size);
        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, EVERY_BINDING);
        collection.finish(|_, _| {});
        heap.promote();
        (heap, environment)
    }

    #[test]
    fn a_collection_of_the_young_objects_leaves_the_old_where_they_are() {
        let (mut heap, mut old) = old_levels(3);
        let old_objects = heap.objects();
        let garbage = variable(&mut heap, 20);
        heap.bind(old, garbage);
        let kept = variable(&mut heap, 10);
        let mut young = heap.bind(old, kept);

        let mut program = Program::everything();
        let mut collection = program.collect_young(&mut heap);
        collection.environment(&mut young, EVERY_BINDING);
        let before = old;
        collection.environment(&mut old, EVERY_BINDING);
        // A thunk and the cell that binds it, after the old objects.
        assert_eq!(collection.finish(|_, _| {}).objects, old_objects + 2);
        assert_eq!(old, before, "an old list stays where it is");
        assert_eq!(level_at(&heap, young, 0), Some(10));
        for index in 0..3 {
            assert_eq!(level_at(&heap, young, index + 1), Some(index));
            assert_eq!(level_at(&heap, old, index), Some(index));
        }
    }

    #[test]
    fn an_old_thunk_written_since_the_last_collection_keeps_what_it_now_refers_to() {
        let (mut heap, environment) = old_levels(2);
        let old = bound(&heap, environment, Index::ZERO);
        let young = variable(&mut heap, 30);
        let spine = heap.push_argument(Spine::EMPTY, young);
        heap.update(old, Value::Neutral { level: Level::new(5), spine });

        // No root but the old thunk's write.
        let mut program = Program::everything();
        assert_eq!(program.collect_young(&mut heap).finish(|_, _| {}).objects, 4 + 2);
        let ThunkState::Evaluated(Value::Neutral { level, spine }) = heap.state(old) else {
            panic!("the old thunk is as it was written");
        };
        assert_eq!(level.get(), 5);
        let (argument, rest) = heap.last_argument(spine).expect("one argument");
        assert_eq!(rest, Spine::EMPTY);
        assert_eq!(
            heap.state(argument),
            ThunkState::Evaluated(Value::Neutral { level: Level::new(30), spine: Spine::EMPTY })
        );
        // Remembered no longer: the next collection of the young objects
        // has nothing to copy.
        heap.promote();
        assert_eq!(program.collect_young(&mut heap).finish(|_, _| {}).objects, 6);
    }

    #[test]
    fn an_old_indirection_to_a_young_thunk_leads_to_its_copy() {
        let (mut heap, environment) = old_levels(1);
        let old = bound(&heap, environment, Index::ZERO);
        variable(&mut heap, 40);
        let young = variable(&mut heap, 41);
        heap.record_normal_form(young, Depth::ZERO, TermId::from_raw(std::num::NonZeroU32::MIN));
        heap.redirect(old, young);

        let mut program = Program::everything();
        assert_eq!(program.collect_young(&mut heap).finish(|_, _| {}).objects, 2 + 1);
        let copy = heap.resolve(old);
        assert_ne!(copy, old);
        assert_eq!(
            heap.state(copy),
            ThunkState::Evaluated(Value::Neutral { level: Level::new(41), spine: Spine::EMPTY })
        );
        assert!(heap.normal_form(copy).is_some(), "the normal form moved with it");
    }

    #[test]
    fn an_old_thunk_being_evaluated_is_emptied_where_it_stands() {
        let (mut heap, environment) = old_levels(1);
        let mut old = bound(&heap, environment, Index::ZERO);
        let before = old;
        let mut program = Program::everything();
        let mut collection = program.collect_young(&mut heap);
        collection.evaluating(&mut old);
        collection.finish(|_, _| {});
        assert_eq!(old, before);
        assert_eq!(heap.thunks[old.position()].traced(|_| unreachable!()), Traced::Nothing);
    }
}
