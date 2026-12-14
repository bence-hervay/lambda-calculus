//! Jump pointers over the lists of the heap, for finding a variable far
//! down an environment without walking every binding on the way.
//!
//! A program that binds a long run of names, such as a chain of
//! definitions with a tuple of every result at the end, refers to the
//! first of them from under all the others. Walked cell by cell, every such
//! use costs as many steps as there are bindings between, and reading the
//! whole term costs the product of the two. Here each cell has, beside its
//! link to the next, a jump further down its list, chosen as in Myers'
//! applicative random-access stacks (1983) so that any binding is reached
//! in a number of steps logarithmic in how far down it is.
//!
//! The jumps are filled lazily, only for lists that a lookup reaches far
//! into, and only from the cell looked up to the end of its list or to the
//! first cell already filled. Cells never change once made, so a jump stays
//! right for as long as its cell stays where it is: the heap forgets the
//! jumps of the cells it releases, and of the cells a collection moves.

use lambda_term::Index;

use super::list::{Cell, ListId};
use crate::machine::chunked::ChunkedTable;

/// The jump of one cell: the position of a cell further down its list and
/// how many links lie between. A distance of zero marks a cell whose jump
/// has not been filled.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Jump {
    pub(super) target: u32,
    pub(super) distance: u32,
}

impl Jump {
    pub(super) const UNFILLED: Self = Self { target: 0, distance: 0 };
}

/// The lookups below this index walk the list: they are as cheap as the
/// jumps would be, and leave nothing to fill.
pub(super) const FAR: u32 = 32;

/// The jumps of the cells of a heap, by the cell's position.
pub(super) struct Jumps {
    jumps: ChunkedTable<Jump>,
    /// The cells waiting for their jumps, the deepest last.
    waiting: Vec<u32>,
}

/// Where a lookup ended, and how many links it followed to get there.
pub(super) struct Found {
    pub(super) position: usize,
    /// The index still to go when the lookup reached the empty list.
    pub(super) beyond: u32,
    pub(super) links: u32,
}

impl Jumps {
    pub(super) const fn new() -> Self {
        Self { jumps: ChunkedTable::new(Jump::UNFILLED), waiting: Vec::new() }
    }

    /// Forgets the jumps of the cells from `length` on.
    pub(super) fn truncate(&mut self, length: usize) {
        self.jumps.truncate(length);
    }

    /// Forgets every jump.
    pub(super) fn clear(&mut self) {
        self.jumps.clear();
    }

    /// The cell `index` links down from `list`, found by its jumps. Where
    /// the list ends first, the position is the empty list's and `beyond`
    /// says how far past it the index reaches.
    pub(super) fn find(&mut self, cells: &[Cell], list: ListId, index: Index) -> Found {
        self.fill(cells, list);
        let mut position = list.position();
        let mut remaining = index.get();
        let mut links = 0;
        while remaining > 0 {
            if position == ListId::EMPTY.position() {
                return Found { position, beyond: remaining, links };
            }
            let jump = self.jumps.get(position);
            links += 1;
            if jump.distance <= remaining {
                remaining -= jump.distance;
                position = jump.target as usize;
            } else {
                remaining -= 1;
                position = cells[position].next as usize;
            }
        }
        Found { position, beyond: 0, links }
    }

    /// Fills the jumps of the cells from `list` down to the first that has
    /// one, or to the end.
    fn fill(&mut self, cells: &[Cell], list: ListId) {
        let empty = ListId::EMPTY.position();
        let mut position = list.position();
        while position != empty && self.jumps.get(position) == Jump::UNFILLED {
            self.waiting.push(position as u32);
            position = cells[position].next as usize;
        }
        while let Some(position) = self.waiting.pop() {
            let next = cells[position as usize].next;
            let jump = self.jump_past(next);
            self.jumps.set(position as usize, jump);
        }
    }

    /// The jump of a cell whose next cell is at `next`, whose own jump is
    /// filled, as [`jump_past`] finds it.
    fn jump_past(&self, next: u32) -> Jump {
        jump_past(next, |position| {
            if position as usize == ListId::EMPTY.position() {
                Jump::UNFILLED
            } else {
                self.jumps.get(position as usize)
            }
        })
    }
}

/// The jump of a cell whose next cell is at `next`, given the jumps of the
/// cells below it, unfilled for the end of the list: two equal jumps in a
/// row are taken as one, and otherwise the jump is one link.
pub(super) fn jump_past(next: u32, jump_of: impl Fn(u32) -> Jump) -> Jump {
    let one = Jump { target: next, distance: 1 };
    let first = jump_of(next);
    if first == Jump::UNFILLED {
        return one;
    }
    let second = jump_of(first.target);
    if second != Jump::UNFILLED && first.distance == second.distance {
        Jump { target: second.target, distance: 1 + first.distance + second.distance }
    } else {
        one
    }
}
