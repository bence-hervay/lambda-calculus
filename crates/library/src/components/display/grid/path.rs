//! Places in a pre-order trie: the way from the root to a cell, and the term
//! that goes that way.
//!
//! A path is written as a *lens*, `λf. S₀`: given a function `f`, a selector
//! that a trie is applied to, `trie (lens f)`, to be the trie with the cell
//! at the end of the path replaced by `f` of it. Every `Sᵢ` is a selector,
//! `λc c₁ c₂. λs. s c (c₁ Sᵢ₊₁) c₂` to go into the first child,
//! `λc c₁ c₂. λs. s c c₁ (c₂ Sᵢ₊₁)` into the second, and at the cell
//! `λc c₁ c₂. λs. s (λ^w. f (c x₁ … x_w)) c₁ c₂`: the node taken apart and
//! built again, as many fields as it has, and the cell taken out of its `w`
//! binders, given to `f`, and put back in them. The lens does nothing on
//! its way but select, so a write costs a few beta-steps a level, whatever
//! is in the trie. The trie comes first, so that in the frames of a
//! reduction the selector is drawn after it, not before.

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

    /// The lens of the path, `λf. S₀`, built in `store`.
    pub(crate) fn lens(&self, store: &mut TermStore) -> TermId {
        // The binders above each selector: the lens's own, then the fields
        // and the node's own binder of every selector before.
        let mut depths = Vec::with_capacity(self.turns.len());
        let mut depth = 1;
        for turn in &self.turns {
            depths.push(depth);
            depth += turn.fields + 1;
        }
        let mut inner: Option<TermId> = None;
        for (turn, depth) in self.turns.iter().zip(depths).rev() {
            let fields = turn.fields;
            let mut arguments: Vec<TermId> =
                (0..fields).map(|field| store.var(Index::new(fields - field))).collect();
            match turn.step {
                Step::Here => {
                    let wrappers = self.wrappers;
                    let cell = store.var(Index::new(fields + wrappers));
                    let bound: Vec<TermId> =
                        (0..wrappers).rev().map(|index| store.var(Index::new(index))).collect();
                    let unwrapped = store.app_many(cell, bound);
                    let f = store.var(Index::new(depth + fields + wrappers));
                    let given = store.app(f, unwrapped);
                    arguments[0] = store.abs_many(wrappers, given);
                }
                Step::First | Step::Second => {
                    let field = if turn.step == Step::First { 1 } else { 2 };
                    let next = inner.expect("a path ends at a cell");
                    arguments[field] = store.app(arguments[field], next);
                }
            }
            let selector = store.var(Index::ZERO);
            let body = store.app_many(selector, arguments);
            let node = store.abs(body);
            inner = Some(store.abs_many(fields, node));
        }
        store.abs(inner.expect("a path has a turn"))
    }

    /// The path a lens is the form of, or `None`. The form only: the caller
    /// builds the lens again and compares.
    pub(crate) fn of_lens(store: &TermStore, lens: TermId) -> Option<Self> {
        let Node::Abs(mut selector) = store.node(lens) else { return None };
        let mut turns = Vec::new();
        loop {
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
            if store.node(body) != Node::Var(Index::ZERO) || binders != fields + 1 {
                return None;
            }
            let plain = |field: usize| {
                store.node(arguments[field]) == Node::Var(Index::new(fields - field as u32))
            };
            let way = (0..arguments.len()).find(|&field| !plain(field))?;
            match way {
                0 => {
                    let mut wrappers = 0;
                    let mut cell = arguments[0];
                    while let Node::Abs(inner) = store.node(cell) {
                        wrappers += 1;
                        cell = inner;
                    }
                    turns.push(Turn { step: Step::Here, fields });
                    return Some(Self { turns, wrappers });
                }
                1 | 2 => {
                    let Node::App(_, next) = store.node(arguments[way]) else { return None };
                    let step = if way == 1 { Step::First } else { Step::Second };
                    turns.push(Turn { step, fields });
                    selector = next;
                }
                _ => return None,
            }
        }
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
