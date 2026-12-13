//! Places in a pre-order trie: the way from the root to a cell, and the term
//! that goes that way.
//!
//! A path is written as a *lens*, `λf n. n S₀ S₁`: given a function `f` and
//! a trie, the trie with the cell at the end of the path replaced by `f` of
//! it. The node at each level is applied to that level's selector and the
//! next one's: `λc c₁ c₂ t. λs. s c (c₁ t Sᵢ₊₂) c₂` to go into the first
//! child, `λc c₁ c₂ t. λs. s c c₁ (c₂ t Sᵢ₊₂)` into the second, and at the
//! cell `λc c₁ c₂ t. λs. s (λ^w. f (t c x₁ … x_w)) c₁ c₂`: the node taken
//! apart and built again, as many fields as it has, and the cell taken out
//! of its `w` binders, given to `f`, and put back in them. Past the cell the
//! next selector is the identity.
//!
//! A selector goes on only once its `t`, the next level's selector, has
//! come, and that comes after the node's fields. So a reduction that works
//! innermost first, applicative order, puts every field of a node back in
//! its place before it goes into the child on the path, and the rest of the
//! trie stays where it is while a write goes down. It costs one beta-step a
//! level more than a selector that holds the next one itself; the lens does
//! nothing on its way but select, so a write costs a few beta-steps a level,
//! whatever is in the trie.

use std::fmt;
use std::ops::RangeInclusive;

use lambda_term::{Index, Node, TermId, TermStore};

use super::trie;

/// Which way a path goes at a node.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Step {
    /// Into the first child.
    First,
    /// Into the second child.
    Second,
    /// To the node's own cell: the end of the path.
    Here,
}

/// A node a path passes: the way it goes there, and the node's fields, its
/// cell and its children, one to three.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Turn {
    /// The way the path goes.
    pub step: Step,
    /// The node's fields.
    pub fields: u32,
}

/// The way from the root of a pre-order trie to one of its cells, and the
/// binders the cell is wrapped in there.
///
/// One path serves every trie in which the same turns lead to a cell under
/// as many binders ([`counts`](Self::counts)): the first cell of a trie of
/// four and of five is reached the same way.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Path {
    turns: Vec<Turn>,
    wrappers: u32,
}

/// A path asked for a cell a trie does not have.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NoSuchCell {
    /// The cell asked for.
    pub index: u32,
    /// The cells of the trie.
    pub count: u32,
}

impl fmt::Display for NoSuchCell {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "there is no cell {} in a trie of {}", self.index, self.count)
    }
}

impl std::error::Error for NoSuchCell {}

/// Where a selector puts the new cell: inside the old cell's wrappers, under
/// `depth` binders counted from the outermost binder of the term the
/// selectors are built into, and there the indices of the selector's `t`
/// and of the old cell.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CellPlace {
    pub(crate) depth: u32,
    pub(crate) next: Index,
    pub(crate) old: Index,
    pub(crate) wrappers: u32,
}

impl CellPlace {
    /// `t c x₁ … x_w`: the old cell out of its wrappers, once the selector's
    /// `t` has come.
    pub(crate) fn old_cell(self, store: &mut TermStore) -> TermId {
        let next = store.var(self.next);
        let old = store.var(self.old);
        let mut arguments = vec![old];
        arguments.extend((0..self.wrappers).rev().map(|index| store.var(Index::new(index))));
        store.app_many(next, arguments)
    }
}

impl Path {
    /// The path to cell `index` of the pre-order trie of `count` cells.
    ///
    /// # Errors
    ///
    /// Fails if `index` is not below `count`.
    pub fn to(index: u32, count: u32) -> Result<Self, NoSuchCell> {
        if index >= count {
            return Err(NoSuchCell { index, count });
        }
        let mut turns = Vec::new();
        let (mut start, mut size) = (0, count);
        loop {
            let (first, second) = children(size);
            let fields = 1 + u32::from(first > 0) + u32::from(second > 0);
            if index == start {
                turns.push(Turn { step: Step::Here, fields });
                break;
            }
            if index <= start + first {
                turns.push(Turn { step: Step::First, fields });
                (start, size) = (start + 1, first);
            } else {
                turns.push(Turn { step: Step::Second, fields });
                (start, size) = (start + 1 + first, second);
            }
        }
        let level = u32::try_from(turns.len() - 1).expect("a path is shorter than its count");
        Ok(Self { turns, wrappers: trie::height(count as usize) - level })
    }

    /// The nodes the path passes, from the root, the last its cell's.
    #[must_use]
    pub fn turns(&self) -> &[Turn] {
        &self.turns
    }

    /// The binders the cell is wrapped in.
    #[must_use]
    pub const fn wrappers(&self) -> u32 {
        self.wrappers
    }

    /// The cell the path leads to in the trie of `count` cells, if it fits
    /// that trie.
    #[must_use]
    pub fn index_in(&self, count: u32) -> Option<u32> {
        let (mut start, mut size) = (0, count);
        for (level, turn) in self.turns.iter().enumerate() {
            if size == 0 {
                return None;
            }
            let (first, second) = children(size);
            if turn.fields != 1 + u32::from(first > 0) + u32::from(second > 0) {
                return None;
            }
            match turn.step {
                Step::Here => {
                    let last = level + 1 == self.turns.len();
                    let level = u32::try_from(level).ok()?;
                    let fits = last && trie::height(count as usize) == level + self.wrappers;
                    return fits.then_some(start);
                }
                Step::First => (start, size) = (start + 1, first),
                Step::Second => (start, size) = (start + 1 + first, second),
            }
        }
        None
    }

    /// The sizes of the tries the path fits, if any: those of the height
    /// its cell's level and wrappers make, in which every node it passes
    /// has the fields it says.
    #[must_use]
    pub fn counts(&self) -> Option<RangeInclusive<u64>> {
        // Backwards from the cell: the sizes the subtrie at each node can
        // have, an interval, since a child's size grows with its parent's.
        let (mut low, mut high) = (1_u64, u64::MAX);
        for (position, turn) in self.turns.iter().enumerate().rev() {
            let last = position + 1 == self.turns.len();
            match (turn.step, last) {
                (Step::Here, true) => {}
                (Step::First, false) => {
                    (low, high) = (low.saturating_mul(2), high.saturating_mul(2).saturating_add(1));
                }
                (Step::Second, false) => {
                    low = low.saturating_mul(2).saturating_add(1);
                    high = high.saturating_mul(2).saturating_add(2);
                }
                _ => return None,
            }
            let fields = match turn.fields {
                1 => 1..=1,
                2 => 2..=2,
                3 => 3..=u64::MAX,
                _ => return None,
            };
            (low, high) = (low.max(*fields.start()), high.min(*fields.end()));
        }
        let height = u32::try_from(self.turns.len() - 1).ok()?.checked_add(self.wrappers)?;
        let shortest = 1u64.checked_shl(height)?;
        let tallest = shortest.saturating_mul(2) - 1;
        let (low, high) = (low.max(shortest), high.min(tallest).min(u64::from(u32::MAX)));
        (low <= high).then_some(low..=high)
    }

    /// The two selectors a node is applied to to go down the path, built in
    /// `store` under `depth` binders, with `cell` building what is put in
    /// place of the old cell (see the module's documentation).
    pub(crate) fn selectors(
        &self,
        store: &mut TermStore,
        depth: u32,
        cell: &mut dyn FnMut(&mut TermStore, CellPlace) -> TermId,
    ) -> (TermId, TermId) {
        let levels = self.turns.len();
        // Selector i sits inside selector i - 2, under its fields, its `t`
        // and its node's binder; the first two sit at `depth`.
        let mut depths = Vec::with_capacity(levels);
        for level in 0..levels {
            depths.push(if level < 2 {
                depth
            } else {
                depths[level - 2] + self.turns[level - 2].fields + 2
            });
        }
        let identity = {
            let variable = store.var(Index::ZERO);
            store.abs(variable)
        };
        let mut built = vec![identity; levels + 1];
        for level in (0..levels).rev() {
            let Turn { step, fields } = self.turns[level];
            let mut arguments: Vec<TermId> =
                (0..fields).map(|field| store.var(Index::new(fields - field + 1))).collect();
            match step {
                Step::Here => {
                    let wrappers = self.wrappers;
                    let place = CellPlace {
                        depth: depths[level] + fields + 2 + wrappers,
                        next: Index::new(wrappers + 1),
                        old: Index::new(fields + 1 + wrappers),
                        wrappers,
                    };
                    let inner = cell(store, place);
                    arguments[0] = store.abs_many(wrappers, inner);
                }
                Step::First | Step::Second => {
                    let field = if step == Step::First { 1 } else { 2 };
                    let next = store.var(Index::new(1));
                    arguments[field] = store.app_many(arguments[field], [next, built[level + 2]]);
                }
            }
            let selector = store.var(Index::ZERO);
            let body = store.app_many(selector, arguments);
            let node = store.abs(body);
            built[level] = store.abs_many(fields + 1, node);
        }
        (built[0], built[1])
    }

    /// The lens of the path, `λf n. n S₀ S₁`, built in `store`: at the cell,
    /// `f (t c x₁ … x_w)`.
    pub(crate) fn lens(&self, store: &mut TermStore) -> TermId {
        let (first, second) = self.selectors(store, 2, &mut |store, place| {
            let given = place.old_cell(store);
            let function = store.var(Index::new(place.depth - 1));
            store.app(function, given)
        });
        let node = store.var(Index::ZERO);
        let body = store.app_many(node, [first, second]);
        store.abs_many(2, body)
    }

    /// The path two selectors are the form of, with what they put in place
    /// of the cell, taken out of its wrappers, a cell that has `own`
    /// binders of its own; or `None`. The form only: the caller builds them
    /// again and compares.
    pub(crate) fn of_selectors(
        store: &TermStore,
        first: TermId,
        second: TermId,
        own: u32,
    ) -> Option<(Self, TermId)> {
        let mut pending = [first, second];
        let mut turns = Vec::new();
        loop {
            let selector = pending[turns.len() % 2];
            let mut binders = 0;
            let mut body = selector;
            while let Node::Abs(inner) = store.node(body) {
                binders += 1;
                body = inner;
            }
            let mut arguments = Vec::with_capacity(3);
            while let Node::App(function, argument) = store.node(body) {
                arguments.push(argument);
                body = function;
            }
            arguments.reverse();
            let fields = u32::try_from(arguments.len()).ok()?;
            if store.node(body) != Node::Var(Index::ZERO) || binders != fields + 2 {
                return None;
            }
            let plain = |field: usize| Node::Var(Index::new(fields - field as u32 + 1));
            let way =
                (0..arguments.len()).find(|&field| store.node(arguments[field]) != plain(field))?;
            match way {
                0 => {
                    let mut binders: u32 = 0;
                    let mut inner = arguments[0];
                    while let Node::Abs(body) = store.node(inner) {
                        binders += 1;
                        inner = body;
                    }
                    let wrappers = binders.checked_sub(own)?;
                    let mut cell = arguments[0];
                    for _ in 0..wrappers {
                        let Node::Abs(body) = store.node(cell) else { return None };
                        cell = body;
                    }
                    turns.push(Turn { step: Step::Here, fields });
                    return Some((Self { turns, wrappers }, cell));
                }
                1 | 2 => {
                    let Node::App(applied, below) = store.node(arguments[way]) else { return None };
                    let Node::App(child, _) = store.node(applied) else { return None };
                    if store.node(child) != plain(way) {
                        return None;
                    }
                    let step = if way == 1 { Step::First } else { Step::Second };
                    turns.push(Turn { step, fields });
                    pending[(turns.len() - 1) % 2] = below;
                }
                _ => return None,
            }
        }
    }

    /// The path a lens is the form of, or `None`. The form only: the caller
    /// builds the lens again and compares.
    pub(crate) fn of_lens(store: &TermStore, lens: TermId) -> Option<Self> {
        let Node::Abs(inner) = store.node(lens) else { return None };
        let Node::Abs(body) = store.node(inner) else { return None };
        let Node::App(applied, second) = store.node(body) else { return None };
        let Node::App(_, first) = store.node(applied) else { return None };
        Self::of_selectors(store, first, second, 0).map(|(path, _)| path)
    }
}

impl fmt::Display for Path {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (position, turn) in self.turns.iter().enumerate() {
            let way = match turn.step {
                Step::First => "first",
                Step::Second => "second",
                Step::Here => "here",
            };
            let space = if position == 0 { "" } else { " " };
            write!(formatter, "{space}{way}/{}", turn.fields)?;
        }
        write!(formatter, ", under {}", self.wrappers)
    }
}

/// The sizes of the two children of a node of a subtrie of `size` cells.
fn children(size: u32) -> (u32, u32) {
    let rest = size - 1;
    let first = rest.div_ceil(2);
    (first, rest - first)
}
