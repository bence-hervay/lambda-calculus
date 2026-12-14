//! Places in a pre-order trie: the way from the root to a cell, and the term
//! that goes that way.
//!
//! A path is written as a *lens*, `λv n. n S₀ S₁`, used as `lens v trie k`:
//! the trie with the cell at the end of the path set to `v`, or changed by
//! `v`, handed to `k`. The node at each level is applied to that level's
//! selector, the next one's and `k`: `λc c₁ c₂ t k. c₁ t Sᵢ₊₂ (λx. k (λs. s
//! c x c₂))` to go into the first child, `λc c₁ c₂ t k. c₂ t Sᵢ₊₂ (λx. k
//! (λs. s c c₁ x))` into the second, and at the cell either `λc c₁ c₂ t k.
//! k (λs. s (λ^w. v) c₁ c₂)`, the cell set, or `λc c₁ c₂ t k. v (c t … t)
//! (λx. k (λs. s (λ^w. x) c₁ c₂))`, the cell taken out of its `w` binders,
//! changed by `v` and put back in them. Past the cell the next selector, the
//! `t` that takes the binders away, is the identity.
//!
//! A write is in continuation-passing style: a node is built again only
//! once the child on the path is, and handed on to the level above, so
//! every node a write makes is a value when the write is done. Call by
//! need, which evaluates nothing it is not asked for, therefore keeps a
//! display that has been written to as a trie of values, not as a chain of
//! writes still to do, and a display is whole again whenever a write is
//! finished. While a write goes down, the fields it leaves wait in the
//! continuations, to the right of the child it goes into; the lens does
//! nothing on its way but select, so a write costs a few beta-steps a
//! level, whatever is in the trie.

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

/// The selector at a path's cell, where the new cell is made, seen from
/// inside the selector's binders, `λc c₁ c₂ t k.`: the depth of its body,
/// counted from the outermost binder of the term the selectors are built
/// into, the node's fields, and the binders the cell is wrapped in.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CellPlace {
    pub(crate) depth: u32,
    pub(crate) fields: u32,
    pub(crate) wrappers: u32,
}

impl CellPlace {
    /// `c t … t`: the old cell out of its wrappers, each taken away by the
    /// selector's `t`, which past the cell is the identity.
    pub(crate) fn old_cell(self, store: &mut TermStore) -> TermId {
        let cell = store.var(Index::new(self.fields + 1));
        let next = store.var(Index::new(1));
        store.app_many(cell, vec![next; self.wrappers as usize])
    }

    /// `k (λs. s (λ^w. cell) c₁ c₂)`, `under` binders inside the selector's
    /// body: the node built again with `cell`, a term made `under + 1 + w`
    /// binders inside the body, in place of the old cell, and handed on.
    pub(crate) fn handed_on(self, store: &mut TermStore, under: u32, cell: TermId) -> TermId {
        let wrapped = store.abs_many(self.wrappers, cell);
        let mut arguments = vec![wrapped];
        arguments.extend(
            (1..self.fields)
                .map(|field| store.var(Index::new(self.fields + 1 - field + under + 1))),
        );
        let selector = store.var(Index::ZERO);
        let body = store.app_many(selector, arguments);
        let node = store.abs(body);
        let next = store.var(Index::new(under));
        store.app(next, node)
    }

    /// `λx. k (λs. s (λ^w. x) c₁ c₂)`: the node built again with whatever
    /// it is given as its cell, and handed on.
    pub(crate) fn rebuilt(self, store: &mut TermStore) -> TermId {
        let given = store.var(Index::new(self.wrappers + 1));
        let handed = self.handed_on(store, 1, given);
        store.abs(handed)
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
    /// `store` under `depth` binders, with `here` building the body of the
    /// selector at the cell (see the module's documentation).
    pub(crate) fn selectors(
        &self,
        store: &mut TermStore,
        depth: u32,
        here: &mut dyn FnMut(&mut TermStore, CellPlace) -> TermId,
    ) -> (TermId, TermId) {
        let levels = self.turns.len();
        // Selector i sits inside selector i - 2, under its fields, its `t`
        // and its `k`; the first two sit at `depth`.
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
            let body = match step {
                Step::Here => here(
                    store,
                    CellPlace {
                        depth: depths[level] + fields + 2,
                        fields,
                        wrappers: self.wrappers,
                    },
                ),
                Step::First | Step::Second => {
                    let way = if step == Step::First { 1 } else { 2 };
                    // c_way t S (λx. k (λs. s … x …)).
                    let child = store.var(Index::new(fields + 1 - way));
                    let next = store.var(Index::new(1));
                    let arguments: Vec<TermId> = (0..fields)
                        .map(|field| {
                            let index = if field == way { 1 } else { fields + 1 - field + 2 };
                            store.var(Index::new(index))
                        })
                        .collect();
                    let selector = store.var(Index::ZERO);
                    let node = store.app_many(selector, arguments);
                    let node = store.abs(node);
                    let handed = store.var(Index::new(1));
                    let handed = store.app(handed, node);
                    let continuation = store.abs(handed);
                    store.app_many(child, [next, built[level + 2], continuation])
                }
            };
            built[level] = store.abs_many(fields + 2, body);
        }
        (built[0], built[1])
    }

    /// The lens of the path, `λv n. n S₀ S₁`, built in `store`: at the cell,
    /// `k (λs. s (λ^w. v) c₁ c₂)`, the cell set to `v`, if `kind` is
    /// [`LensKind::Set`]; `v (c t … t) (λx. k (λs. s (λ^w. x) c₁ c₂))`, the
    /// old cell handed to `v` and the node built again with what `v` hands
    /// on, if it is [`LensKind::Change`].
    pub(crate) fn lens(&self, store: &mut TermStore, kind: LensKind) -> TermId {
        let (first, second) = self.selectors(store, 2, &mut |store, place| match kind {
            LensKind::Set => {
                let value = store.var(Index::new(place.depth + place.wrappers));
                place.handed_on(store, 0, value)
            }
            LensKind::Change => {
                let function = store.var(Index::new(place.depth - 1));
                let old = place.old_cell(store);
                let rebuilt = place.rebuilt(store);
                store.app_many(function, [old, rebuilt])
            }
        });
        let node = store.var(Index::ZERO);
        let body = store.app_many(node, [first, second]);
        store.abs_many(2, body)
    }

    /// The path two selectors are the form of, with the body of the
    /// selector at its cell and the cell that selector builds, taken out of
    /// its wrappers: a cell that has `own` binders of its own. `None` if
    /// they have no such form. The form only: the caller builds them again
    /// and compares.
    pub(crate) fn of_selectors(
        store: &TermStore,
        first: TermId,
        second: TermId,
        own: u32,
    ) -> Option<(Self, TermId, TermId)> {
        let mut pending = [first, second];
        let mut turns = Vec::new();
        loop {
            let selector = pending[turns.len() % 2];
            let (binders, body) = strip(store, selector);
            let fields = binders.checked_sub(2)?;
            if !(1..=3).contains(&fields) {
                return None;
            }
            let (head, arguments) = spine(store, body);
            let child = |way: u32| Node::Var(Index::new(fields + 1 - way));
            let way = (1..fields).find(|&way| store.node(head) == child(way));
            match way {
                Some(way) if arguments.len() == 3 => {
                    let step = if way == 1 { Step::First } else { Step::Second };
                    turns.push(Turn { step, fields });
                    pending[(turns.len() - 1) % 2] = arguments[1];
                }
                _ => {
                    // At the cell the new node is handed on, `k NODE`, at
                    // the end of the body or inside its last argument.
                    let last = *arguments.last()?;
                    let handed = match store.node(last) {
                        Node::Abs(inner) if arguments.len() > 1 => inner,
                        _ => body,
                    };
                    let Node::App(_, node) = store.node(handed) else { return None };
                    let Node::Abs(node) = store.node(node) else { return None };
                    let (_, given) = spine(store, node);
                    let given = *given.first()?;
                    let wrappers = strip(store, given).0.checked_sub(own)?;
                    let mut cell = given;
                    for _ in 0..wrappers {
                        let Node::Abs(inner) = store.node(cell) else { return None };
                        cell = inner;
                    }
                    turns.push(Turn { step: Step::Here, fields });
                    return Some((Self { turns, wrappers }, body, cell));
                }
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
        Self::of_selectors(store, first, second, 0).map(|(path, _, _)| path)
    }
}

/// What a lens does at its cell.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LensKind {
    /// Puts its value there, the old cell dropped unread: a [`Column`](super::Column).
    Set,
    /// Hands the old cell to its function and puts there what that hands
    /// on: a [`Row`](super::Row).
    Change,
}

/// The binders at the top of a term and the body under them.
fn strip(store: &TermStore, mut term: TermId) -> (u32, TermId) {
    let mut binders = 0;
    while let Node::Abs(body) = store.node(term) {
        binders += 1;
        term = body;
    }
    (binders, term)
}

/// The head of an application and its arguments, in order.
fn spine(store: &TermStore, mut term: TermId) -> (TermId, Vec<TermId>) {
    let mut arguments = Vec::new();
    while let Node::App(function, argument) = store.node(term) {
        arguments.push(argument);
        term = function;
    }
    arguments.reverse();
    (term, arguments)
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
