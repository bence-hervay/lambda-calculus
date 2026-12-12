//! The jump table of a program compiled to closures.
//!
//! The code at each target of a program is a block, `λtable. code`, and
//! the table is the tuple `λf. f b₀ … bₙ₋₁` of the blocks. A target is
//! named by its selector `λb₀ … bₙ₋₁. bₖ`, and code that jumps to it is
//! `λx … . table selector table x …`: the table hands the selector its
//! blocks, the selector picks one, and the block is handed the table, so
//! that no term refers to itself. Every block and every selector is
//! closed, so the table is built once.

use lambda_term::{Index, TermId, TermStore};

use super::address::MAXIMUM_INSTRUCTIONS;

/// The blocks of a program, in the order of their selectors.
pub(super) struct Table {
    /// How many blocks there are.
    count: u32,
}

impl Table {
    /// A table of `count` blocks.
    ///
    /// # Panics
    ///
    /// Panics if there are more blocks than a program has instructions.
    pub(super) fn new(count: usize) -> Self {
        assert!(count <= MAXIMUM_INSTRUCTIONS, "a block starts at an instruction of a program");
        let count = u32::try_from(count).expect("a program's instructions fit an index");
        Self { count }
    }

    /// `λb₀ … bₙ₋₁. bₖ`, the selector of the block at `position`.
    fn selector(&self, position: u32, store: &mut TermStore) -> TermId {
        debug_assert!(position < self.count, "a block of the table");
        let chosen = store.var(Index::new(self.count - 1 - position));
        store.abs_many(self.count, chosen)
    }

    /// Code inside a block that jumps to the block at `position`: under
    /// the block's binder and `arguments` binders of its own,
    /// `table selector table x₁ … xₐ`.
    pub(super) fn jump(&self, position: u32, arguments: u32, store: &mut TermStore) -> TermId {
        let selector = self.selector(position, store);
        let table = store.var(Index::new(arguments));
        let mut jump = store.app_many(table, [selector, table]);
        for argument in (0..arguments).rev() {
            let argument = store.var(Index::new(argument));
            jump = store.app(jump, argument);
        }
        store.abs_many(arguments, jump)
    }

    /// The code at the block at `position`, given the bodies of all the
    /// blocks, each under the binder of the table: `bₖ table`, with the
    /// table built of `λtable. body` for every body.
    ///
    /// # Panics
    ///
    /// Panics unless there is one body for every block.
    pub(super) fn enter(&self, bodies: &[TermId], position: u32, store: &mut TermStore) -> TermId {
        assert_eq!(bodies.len(), self.count as usize, "one body for every block");
        let blocks: Vec<TermId> = bodies.iter().map(|&body| store.abs(body)).collect();
        let tuple = store.var(Index::ZERO);
        let applied = store.app_many(tuple, blocks.iter().copied());
        let table = store.abs(applied);
        store.app(blocks[position as usize], table)
    }
}
