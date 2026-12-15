//! What each mark takes of a part that holds marks, so that the walk can
//! draw it whole all the same.
//!
//! A part with no marked subterm inside it goes whole to the mark around
//! it. A part with marks inside goes in pieces: what an occurrence of a
//! marked subterm draws, and the stems of the variables inside it, up to
//! their binders, go to that mark, the innermost where marks nest, and
//! the rest to the mark around. The *split* of a part says how many of
//! the lit pixels of its box each mark inside it takes, and how many of
//! the stems that leave it at the top, for each index; the mark around
//! takes the rest of both, which the part's summary and free list count.
//! A split depends only on the part and the marks, not on where the part
//! lies, so it is worked out once a frame for each part that holds a mark,
//! on the graph, parts first.
//!
//! Only parts that are drawn whole need one, and those are narrower than
//! an output pixel: their lists of stems are short.

use lambda_term::{Node, TermId, TermStore, TermTable};

use super::free::FreeLists;
use super::marks::{MOST, Marks};
use super::summary::Summaries;

/// Stems that leave a part at the top for one mark: the index as the
/// part sees it, the mark, and how many, modulo 2⁶⁴.
pub(super) type MarkedStems = (u32, u8, u64);

/// What the marks strictly inside a part take of it.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub(super) struct Split {
    /// The lit pixels of the box each mark takes, by its number less one,
    /// modulo 2⁶⁴.
    pub(super) lit: [u64; MOST],
    /// The stems that leave the part at the top for each mark, by index
    /// and then mark, none of them empty.
    pub(super) stems: Vec<MarkedStems>,
}

/// What the splits are worked out from.
#[derive(Clone, Copy)]
pub(super) struct Sources<'a> {
    pub(super) store: &'a TermStore,
    pub(super) summaries: &'a Summaries,
    pub(super) marks: &'a Marks,
}

/// The splits of the parts met in one frame.
#[derive(Clone, Debug, Default)]
pub(super) struct Splits {
    /// Where the split of each part is in `splits`.
    of: TermTable<u32>,
    splits: Vec<Split>,
    /// The parts still to be split, parts first.
    stack: Vec<TermId>,
}

impl Splits {
    /// No splits yet.
    pub(super) const fn new() -> Self {
        Self { of: TermTable::new(), splits: Vec::new(), stack: Vec::new() }
    }

    /// Forgets every split, for a frame with other marks, and keeps the
    /// memory.
    pub(super) fn clear(&mut self) {
        self.of.clear();
        self.splits.clear();
    }

    /// The bytes the splits take.
    pub(super) fn bytes(&self) -> usize {
        let stems: usize = self.splits.iter().map(|split| split.stems.capacity()).sum();
        self.of.len() * 4
            + self.of.index_cells() * 4
            + self.splits.capacity() * size_of::<Split>()
            + stems * size_of::<MarkedStems>()
            + self.stack.capacity() * size_of::<TermId>()
    }

    /// The split of `term`, which holds a marked subterm strictly inside
    /// it, worked out with those of its parts that hold one if they are
    /// not known; adds the parts split to `steps`.
    pub(super) fn split(
        &mut self,
        sources: Sources<'_>,
        lists: &mut FreeLists,
        term: TermId,
        steps: &mut u64,
    ) -> &Split {
        let Sources { store, marks, .. } = sources;
        debug_assert!(marks.inside(store, term), "a part with a mark inside it");
        self.of.attach(store);
        self.stack.clear();
        self.stack.push(term);
        while let Some(&part) = self.stack.last() {
            if self.of.contains(part) {
                self.stack.pop();
                continue;
            }
            let before = self.stack.len();
            let unknown = |inner: TermId| marks.inside(store, inner) && !self.of.contains(inner);
            match store.node(part) {
                Node::Var(_) => unreachable!("a variable holds nothing inside it"),
                Node::Abs(body) => {
                    if unknown(body) {
                        self.stack.push(body);
                    }
                }
                Node::App(function, argument) => {
                    for inner in [argument, function] {
                        if unknown(inner) {
                            self.stack.push(inner);
                        }
                    }
                }
            }
            if self.stack.len() > before {
                continue;
            }
            self.stack.pop();
            *steps += 1;
            let split = match store.node(part) {
                Node::Var(_) => unreachable!("a variable holds nothing inside it"),
                Node::Abs(body) => {
                    let Split { mut lit, stems } = self.outside(sources, lists, body);
                    // The stems of the occurrences it binds end at its
                    // line; the others go on up through the upper row of
                    // its band, a pixel each.
                    let mut lowered = Vec::with_capacity(stems.len());
                    for (index, mark, count) in stems {
                        if index > 0 {
                            let taken = &mut lit[usize::from(mark - 1)];
                            *taken = taken.wrapping_add(count);
                            lowered.push((index - 1, mark, count));
                        }
                    }
                    Split { lit, stems: lowered }
                }
                Node::App(function, argument) => {
                    let function = self.outside(sources, lists, function);
                    let argument = self.outside(sources, lists, argument);
                    let mut lit = function.lit;
                    for (sum, count) in lit.iter_mut().zip(argument.lit) {
                        *sum = sum.wrapping_add(count);
                    }
                    Split { lit, stems: merged(&function.stems, &argument.stems) }
                }
            };
            let at = u32::try_from(self.splits.len()).expect("fewer splits than subterms");
            self.splits.push(split);
            self.of.insert(part, at);
        }
        &self.splits[self.of[term] as usize]
    }

    /// What the marks take of `part`, a part of a term being split, seen
    /// from outside it: its split, and, if it is marked, everything else
    /// of it going to its own mark.
    fn outside(&self, sources: Sources<'_>, lists: &mut FreeLists, part: TermId) -> Split {
        let Sources { store, summaries, marks } = sources;
        let mut split = if marks.inside(store, part) {
            self.splits[self.of[part] as usize].clone()
        } else {
            Split::default()
        };
        let Some(mark) = marks.mark(part) else { return split };
        let taken = split.lit.iter().fold(0_u64, |sum, &count| sum.wrapping_add(count));
        let rest = summaries.get(store, part).lit.wrapping_sub(taken);
        let own = &mut split.lit[usize::from(mark - 1)];
        *own = own.wrapping_add(rest);
        let mut around = Vec::new();
        let mut inside = split.stems.iter().peekable();
        for (index, count) in lists.list(store, part).iter() {
            let index = index.get();
            let mut rest = count;
            while let Some(&&(at, _, taken)) = inside.peek() {
                if at > index {
                    break;
                }
                if at == index {
                    rest = rest.wrapping_sub(taken);
                }
                inside.next();
            }
            if rest != 0 {
                around.push((index, mark, rest));
            }
        }
        split.stems = merged(&split.stems, &around);
        split
    }
}

/// Two lists of stems by index and mark made one, the counts of the same
/// index and mark added.
fn merged(first: &[MarkedStems], second: &[MarkedStems]) -> Vec<MarkedStems> {
    let mut merged = Vec::with_capacity(first.len() + second.len());
    let (mut first, mut second) = (first.iter().peekable(), second.iter().peekable());
    loop {
        let next = match (first.peek(), second.peek()) {
            (Some(&&(index, mark, count)), Some(&&(other_index, other_mark, other_count))) => {
                let (key, other) = ((index, mark), (other_index, other_mark));
                if key < other {
                    first.next();
                    (index, mark, count)
                } else if other < key {
                    second.next();
                    (other_index, other_mark, other_count)
                } else {
                    first.next();
                    second.next();
                    (index, mark, count.wrapping_add(other_count))
                }
            }
            (Some(&&entry), None) => {
                first.next();
                entry
            }
            (None, Some(&&entry)) => {
                second.next();
                entry
            }
            (None, None) => break,
        };
        if next.2 != 0 {
            merged.push(next);
        }
    }
    merged
}
