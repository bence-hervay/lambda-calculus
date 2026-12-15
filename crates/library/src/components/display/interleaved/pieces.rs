//! The pieces of an interleaved display's terminal and pages, made natively
//! with de Bruijn indices worked out from positions: the tables of rods,
//! the template the render fills, the handles of the rows of text, the
//! patches of a glyph's columns, the shift of a scroll and the state.
//!
//! Every builder here runs on a [`Nodes`] that counts before a store makes,
//! and asks for each piece it shares once.

use std::collections::HashMap;
use std::hash::Hash;

use super::super::grid::{Position, trie};
use super::super::text::build::{Scope, Terms};
use super::bits::Bits;
use super::layout::Layout;
use super::term::{Pair, Rod, chains, cycle, make};
use crate::encoding::build::Nodes;

/// `λa b. a` or `λa b. b`.
pub(super) fn truth<N: Nodes>(terms: &mut Terms<'_, N>, value: bool) -> N::Node {
    let variable = terms.nodes.var(u32::from(value));
    terms.lambdas(2, variable)
}

/// `λn c. n`: the empty list, and nothing.
pub(super) fn nil<N: Nodes>(terms: &mut Terms<'_, N>) -> N::Node {
    let variable = terms.nodes.var(1);
    terms.lambdas(2, variable)
}

/// `λn c. c head tail`, of closed `head` and `tail`.
fn cons<N: Nodes>(terms: &mut Terms<'_, N>, head: N::Node, tail: N::Node) -> N::Node {
    let selector = terms.nodes.var(0);
    let body = terms.apply(selector, &[head, tail]);
    terms.lambdas(2, body)
}

/// The Scott list of closed `items`.
pub(super) fn list<N: Nodes>(terms: &mut Terms<'_, N>, items: &[N::Node]) -> N::Node {
    let empty = nil(terms);
    items.iter().rev().fold(empty, |tail, &head| cons(terms, head, tail))
}

/// `λn s. s value`, of a closed `value`.
fn some<N: Nodes>(terms: &mut Terms<'_, N>, value: N::Node) -> N::Node {
    let selector = terms.nodes.var(0);
    let body = terms.apply(selector, &[value]);
    terms.lambdas(2, body)
}

/// `λs. s a b …`, of closed fields.
pub(super) fn record<N: Nodes>(terms: &mut Terms<'_, N>, fields: &[N::Node]) -> N::Node {
    let selector = terms.nodes.var(0);
    let body = terms.apply(selector, fields);
    terms.lambdas(1, body)
}

/// `Bal(leaves)`, nothing shared: the first `⌊n/2⌋` on the left.
fn balanced<N: Nodes>(terms: &mut Terms<'_, N>, leaves: &[N::Node]) -> N::Node {
    enum Task {
        Visit { start: usize, length: usize },
        Join,
    }
    let mut tasks = vec![Task::Visit { start: 0, length: leaves.len() }];
    let mut made = Vec::new();
    while let Some(task) = tasks.pop() {
        match task {
            Task::Visit { start, length: 1 } => made.push(leaves[start]),
            Task::Visit { start, length } => {
                let half = length / 2;
                tasks.push(Task::Join);
                tasks.push(Task::Visit { start: start + half, length: length - half });
                tasks.push(Task::Visit { start, length: half });
            }
            Task::Join => {
                let argument = made.pop().expect("a right subtree");
                let function = made.pop().expect("a left subtree");
                made.push(terms.nodes.app(function, argument));
            }
        }
    }
    made.pop().expect("a tree has a leaf")
}

/// The rods of a display's columns, each made once, and the feeds of the
/// neutral rods.
pub(super) struct Rods<Node> {
    rods: HashMap<Rod, Node>,
    /// `Z = R(L, L − 1)`.
    neutral: Node,
    /// `ZFEED_m` for every even `m` up to `2Q`, by `m / 2`.
    feeds: Vec<Node>,
}

/// Every rod a display of `layout` can have: the long `R(L, aD/2)` and the
/// short `R(zD/2, aD/2)` of every run `[a, z)`.
pub(super) fn every_rod(layout: Layout) -> Vec<Rod> {
    let rows = layout.shape().rows;
    let (half, long) = (layout.pixel_side().0 / 2, layout.rod_height().0);
    let mut rods = Vec::new();
    for top in 0..rows {
        rods.push(Rod { height: long, binder: top * half });
        rods.extend(
            (top + 1..=rows).map(|bottom| Rod { height: bottom * half, binder: top * half }),
        );
    }
    rods
}

impl<Node: Copy> Rods<Node> {
    /// The rods `wanted` of a display of `layout`, its neutral rod and the
    /// feeds of neutral rods.
    pub(super) fn new<N: Nodes<Node = Node>>(
        terms: &mut Terms<'_, N>,
        layout: Layout,
        wanted: &[Rod],
    ) -> Self {
        let long = layout.rod_height().0;
        let neutral = Rod { height: long, binder: long - 1 };
        let mut every = wanted.to_vec();
        every.push(neutral);
        let (_, rods) = chains(terms.nodes, &every);
        let neutral = rods[&neutral];
        let feeds = (0..=layout.intervals().0)
            .map(|pairs| feed(terms, &vec![neutral; 2 * pairs as usize]))
            .collect();
        Self { rods, neutral, feeds }
    }

    /// The rod `rod`.
    ///
    /// # Panics
    ///
    /// Panics if it was not made.
    pub(super) fn rod(&self, rod: Rod) -> Node {
        self.rods[&rod]
    }

    /// `STARTS` and `ZS`: for every row, `λs. s LONG ENDS`, the long rod
    /// of the runs that start there and their short rods by the row they
    /// end before; and the feeds of neutral rods from `2Q` down, one pair
    /// fewer a run.
    pub(super) fn tables<N: Nodes<Node = Node>>(
        &self,
        terms: &mut Terms<'_, N>,
        layout: Layout,
    ) -> [Node; 2] {
        let rows = layout.shape().rows;
        let (half, long) = (layout.pixel_side().0 / 2, layout.rod_height().0);
        let starts: Vec<Node> = (0..rows)
            .map(|top| {
                let ends: Vec<Node> = (top + 1..=rows)
                    .map(|bottom| self.rod(Rod { height: bottom * half, binder: top * half }))
                    .collect();
                let ends = list(terms, &ends);
                let long = self.rod(Rod { height: long, binder: top * half });
                record(terms, &[long, ends])
            })
            .collect();
        let starts = list(terms, &starts);
        let feeds: Vec<Node> = self.feeds.iter().rev().copied().collect();
        let feeds = list(terms, &feeds);
        [starts, feeds]
    }

    /// The feed of a column whose runs have the rods `runs`: those, then
    /// the neutral rod in every slot left.
    pub(super) fn column_feed<N: Nodes<Node = Node>>(
        &self,
        terms: &mut Terms<'_, N>,
        layout: Layout,
        runs: &[Node],
    ) -> Node {
        let slots = 2 * layout.intervals().0 as usize;
        let mut rods = runs.to_vec();
        rods.resize(slots, self.neutral);
        feed(terms, &rods)
    }
}

/// `λacc k. acc r₁ (λacc. acc r₂ (… (λacc. k acc)))`: hands a template the
/// rods `rods` one at a time, and `k` the template once they are in.
fn feed<N: Nodes>(terms: &mut Terms<'_, N>, rods: &[N::Node]) -> N::Node {
    // acc₀ at 0, k at 1, acc_j at j + 1.
    let accumulator = |level: u32| if level == 0 { 0 } else { level + 1 };
    let count = rods.len() as u32;
    let scope = Scope::new(2 + count);
    let handed = terms.var(&scope, 1);
    let last = terms.var(&scope, accumulator(count));
    let mut level = terms.apply(handed, &[last]);
    for (depth, &rod) in rods.iter().enumerate().rev() {
        let depth = depth as u32;
        let scope = Scope::new(2 + depth);
        let next = terms.lambdas(1, level);
        let template = terms.var(&scope, accumulator(depth));
        level = terms.apply(template, &[rod, next]);
    }
    terms.lambdas(2, level)
}

/// The template the render fills: `λh₁ k₁. k₁ (λh₂ k₂. k₂ (… (λh_n k_n. k_n
/// (λd. BODY))))`, `n = 2Q·W` holes, each column's rods in turn, and
/// `BODY = Bal(C₁, …, C_N) Bal(d, …, d)` with the cycle of column `j`
/// `d h_{2Qj+1} … h_{2Qj+2Q}`, `S` times. Filled, it is the display, a
/// closure whose holes are rods: no redex is left under its binder.
pub(super) fn template<N: Nodes>(terms: &mut Terms<'_, N>, layout: Layout) -> N::Node {
    let shape = layout.shape();
    let slots = 2 * layout.intervals().0;
    let holes = slots * shape.columns;
    // h_t at 2(t − 1), k_t at 2(t − 1) + 1, d at 2n.
    let scope = Scope::new(2 * holes + 1);
    let d = terms.var(&scope, 2 * holes);
    let mut leaves = Vec::new();
    for column in 0..shape.columns {
        let rods: Vec<N::Node> =
            (0..slots).map(|slot| terms.var(&scope, 2 * (column * slots + slot))).collect();
        let cycle = terms.apply(d, &rods);
        leaves.extend(std::iter::repeat_n(cycle, layout.cycles().get() as usize));
    }
    let tree = balanced(terms, &leaves);
    let padding = balanced(terms, &vec![d; layout.padding().0 as usize]);
    let body = terms.nodes.app(tree, padding);
    let mut filled = terms.lambdas(1, body);
    for hole in (0..holes).rev() {
        let scope = Scope::new(2 * hole + 2);
        let handed = terms.var(&scope, 2 * hole + 1);
        let applied = terms.nodes.app(handed, filled);
        filled = terms.lambdas(2, applied);
    }
    filled
}

/// The handle of a row of text whose glyph rows start `skip` pixel rows
/// down and are `height` high: `λf bits k. …`, which takes the first
/// `skip + height` bits of a column apart, hands `f` the `height` of the
/// row's glyph and a continuation, and hands `k` the column with what `f`
/// gave in their place.
pub(super) fn row_handle<N: Nodes>(terms: &mut Terms<'_, N>, skip: u32, height: u32) -> N::Node {
    let taken = skip + height;
    // f at 0, bits at 1, k at 2; b_i at 3 + 2(i − 1), t_i at 4 + 2(i − 1);
    // then c_1 … c_height.
    let bit = |index: u32| 3 + 2 * (index - 1);
    let tail = |index: u32| 4 + 2 * (index - 1);
    let inside = 3 + 2 * taken;
    let base = inside + height;
    let element = |position: u32| {
        if position < skip { bit(position + 1) } else { inside + position - skip }
    };
    let rest_scope = Scope::new(base + 2 * taken);
    let mut rebuilt = terms.var(&rest_scope, tail(taken));
    for position in (0..taken).rev() {
        let scope = Scope::new(base + 2 * position + 2);
        let head = terms.var(&scope, element(position));
        let selector = terms.var(&scope, base + 2 * position + 1);
        let body = terms.apply(selector, &[head, rebuilt]);
        rebuilt = terms.lambdas(2, body);
    }
    let scope = Scope::new(base);
    let handed = terms.var(&scope, 2);
    let inner = terms.apply(handed, &[rebuilt]);
    let continuation = terms.lambdas(height as usize, inner);
    let scope = Scope::new(inside);
    let function = terms.var(&scope, 0);
    let mut arguments: Vec<N::Node> =
        (skip + 1..=taken).map(|index| terms.var(&scope, bit(index))).collect();
    arguments.push(continuation);
    let mut body = terms.apply(function, &arguments);
    let bottom = terms.identity();
    for index in (1..=taken).rev() {
        let scope = Scope::new(3 + 2 * (index - 1));
        let taken_apart = terms.lambdas(2, body);
        let list =
            if index == 1 { terms.var(&scope, 1) } else { terms.var(&scope, tail(index - 1)) };
        body = terms.apply(list, &[bottom, taken_apart]);
    }
    terms.lambdas(3, body)
}

/// The patch of a glyph's column: `λb₁ … b_h k. k b'₁ … b'_h`, each bit
/// lit where the column has a lit pixel and kept where not.
pub(super) fn patch<N: Nodes>(terms: &mut Terms<'_, N>, lit: &[bool]) -> N::Node {
    let height = lit.len() as u32;
    let scope = Scope::new(height + 1);
    let on = truth(terms, true);
    let handed = terms.var(&scope, height);
    let bits: Vec<N::Node> = lit
        .iter()
        .enumerate()
        .map(|(row, &lit)| if lit { on } else { terms.var(&scope, row as u32) })
        .collect();
    let body = terms.apply(handed, &bits);
    terms.lambdas(height as usize + 1, body)
}

/// The shift of a scroll: `λbits k. …`, which hands `k` a column of
/// `rows` bits moved up by `line`, unlit bits coming in below.
pub(super) fn shift<N: Nodes>(terms: &mut Terms<'_, N>, rows: u32, line: u32) -> N::Node {
    let off = truth(terms, false);
    let falses = vec![off; line.min(rows) as usize];
    let mut rebuilt = list(terms, &falses);
    // bits at 0, k at 1; b_i at 2 + 2(i − 1), t_i at 3 + 2(i − 1).
    let bit = |index: u32| 2 + 2 * (index - 1);
    let inside = 2 + 2 * rows;
    let kept = rows.saturating_sub(line);
    for position in (0..kept).rev() {
        let scope = Scope::new(inside + 2 * position + 2);
        let head = terms.var(&scope, bit(line + position + 1));
        let selector = terms.var(&scope, inside + 2 * position + 1);
        let body = terms.apply(selector, &[head, rebuilt]);
        rebuilt = terms.lambdas(2, body);
    }
    let scope = Scope::new(inside);
    let handed = terms.var(&scope, 1);
    let mut body = terms.apply(handed, &[rebuilt]);
    let bottom = terms.identity();
    for index in (1..=rows).rev() {
        let scope = Scope::new(2 + 2 * (index - 1));
        let taken_apart = terms.lambdas(2, body);
        let list =
            if index == 1 { terms.var(&scope, 0) } else { terms.var(&scope, 3 + 2 * (index - 2)) };
        body = terms.apply(list, &[bottom, taken_apart]);
    }
    terms.lambdas(2, body)
}

/// The patterns of a glyph: for each of its columns, nothing if it has no
/// lit pixel, and its [`patch`] if it has.
pub(super) fn patterns<N: Nodes>(
    terms: &mut Terms<'_, N>,
    patches: &mut HashMap<Vec<bool>, N::Node>,
    columns: &[Vec<bool>],
) -> N::Node {
    let entries: Vec<N::Node> = columns
        .iter()
        .map(|lit| {
            if lit.iter().any(|&lit| lit) {
                let made = match patches.get(lit) {
                    Some(&made) => made,
                    None => {
                        let made = patch(terms, lit);
                        patches.insert(lit.clone(), made);
                        made
                    }
                };
                some(terms, made)
            } else {
                nil(terms)
            }
        })
        .collect();
    list(terms, &entries)
}

/// The program of a glyph whose [`patterns`] are `patterns`:
/// `λon row column state k. on PATTERNS row column state k`, so that the
/// terminal's `on` stamps it.
pub(super) fn program<N: Nodes>(terms: &mut Terms<'_, N>, patterns: N::Node) -> N::Node {
    let scope = Scope::new(5);
    let on = terms.var(&scope, 0);
    let arguments = [
        patterns,
        terms.var(&scope, 1),
        terms.var(&scope, 2),
        terms.var(&scope, 3),
        terms.var(&scope, 4),
    ];
    let body = terms.apply(on, &arguments);
    terms.lambdas(5, body)
}

/// The pre-order trie of `cells`: `λs. s (λ^{depth − level}. cell) C1 C2`,
/// as a display's.
pub(super) fn trie_of<N: Nodes>(terms: &mut Terms<'_, N>, cells: &[N::Node]) -> N::Node {
    let nodes = trie::nodes(cells.len());
    let deepest = trie::height(cells.len());
    let mut built: Vec<N::Node> = Vec::with_capacity(cells.len());
    for (position, node) in nodes.iter().enumerate().rev() {
        let cell = terms.lambdas((deepest - node.level) as usize, cells[position]);
        let selector = terms.nodes.var(0);
        let mut body = terms.nodes.app(selector, cell);
        for child in [node.first, node.second].into_iter().flatten() {
            let child = built[cells.len() - 1 - child];
            body = terms.nodes.app(body, child);
        }
        built.push(terms.lambdas(1, body));
    }
    *built.last().expect("a trie has a cell")
}

/// The state of `bits` on a terminal whose cells are `width` columns wide:
/// `λs. s TRIE SHOWN`, the trie of the cells, each the list of its
/// columns `λs. s BITS FEED`, and the display.
pub(super) fn state<N: Nodes>(
    terms: &mut Terms<'_, N>,
    rods: &Rods<N::Node>,
    bits: &Bits,
    width: u32,
) -> N::Node
where
    N::Node: Hash + Eq,
{
    let layout = bits.layout();
    let shape = layout.shape();
    let on = truth(terms, true);
    let off = truth(terms, false);
    let mut columns = HashMap::new();
    let records: Vec<N::Node> = (0..shape.columns)
        .map(|column| {
            let lit: Vec<bool> =
                (0..shape.rows).map(|row| bits.get(Position { column, row })).collect();
            if let Some(&record) = columns.get(&lit) {
                return record;
            }
            let values: Vec<N::Node> = lit.iter().map(|&lit| if lit { on } else { off }).collect();
            let values = list(terms, &values);
            let runs: Vec<N::Node> = cycle(bits, column)
                .into_iter()
                .filter(|pair| matches!(pair, Pair::Run(_)))
                .flat_map(|pair| pair.rods(layout))
                .map(|rod| rods.rod(rod))
                .collect();
            let feed = rods.column_feed(terms, layout, &runs);
            let record = record(terms, &[values, feed]);
            columns.insert(lit, record);
            record
        })
        .collect();
    let cells: Vec<N::Node> =
        records.chunks(width as usize).map(|cell| list(terms, cell)).collect();
    let trie = trie_of(terms, &cells);
    let shown = make(bits, terms.nodes);
    record(terms, &[trie, shown])
}

/// The rods of the runs of `bits`, each column's in turn.
pub(super) fn rods_of(bits: &Bits) -> Vec<Rod> {
    let layout = bits.layout();
    (0..layout.shape().columns)
        .flat_map(|column| cycle(bits, column))
        .filter(|pair| matches!(pair, Pair::Run(_)))
        .flat_map(|pair| pair.rods(layout))
        .collect()
}
