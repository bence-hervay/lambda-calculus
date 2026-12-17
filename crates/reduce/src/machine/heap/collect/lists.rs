//! How a collection copies lists of bindings: of a spine, all of it; of an
//! environment, only what the code running in it can look up.
//!
//! A thunk or closure refers to the whole list of bindings that was in
//! scope where it was made, and would keep every one of them; the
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
//! indices far code uses the
//! [`FreeVariableTable`](crate::machine::code::FreeVariableTable) finds by
//! going into it, and keeps for the collections after, as far as memory in
//! proportion to the program allows.

use super::super::jumps::{Jump, jump_past};
use super::super::list::{Cell, ListId};
use super::super::thunk::ThunkId;
use super::{Collection, CopiedCell};
use crate::machine::code::{CodeId, FreeVariables};

impl Collection<'_> {
    /// Copies what `uses` needs of `list` and returns the copy of its first
    /// cell: the empty list if it needs nothing. The uses are those of
    /// `code`, `binders` in from the list.
    #[inline(always)]
    pub(super) fn demand(
        &mut self,
        list: ListId,
        uses: FreeVariables,
        code: CodeId,
        binders: u32,
    ) -> ListId {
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

    /// Copies all of `spine`, as [`demand`](Self::demand) does when every
    /// binding is used, and returns the copy of its first cell.
    ///
    /// Only spines are copied whole and only here, and no environment
    /// shares a cell with a spine, so a copied cell of a spine has had all
    /// of the spine from it on copied already: the walk stops at the first.
    #[inline(always)]
    pub(super) fn demand_all(&mut self, spine: ListId) -> ListId {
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
}
