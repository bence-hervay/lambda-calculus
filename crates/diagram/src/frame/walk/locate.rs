//! Locating subterms: where each occurrence of a chosen subterm lies in
//! the picture, worked out on the graph.
//!
//! One pass over the graph of the term, bottom-up, marks every subterm
//! with the chosen subterms it holds, 64 at a time. The search then goes
//! down from the root only into subterms that hold one still wanted,
//! counting columns with the [summaries](super::summary) as the walk
//! does, and stops once each has the occurrences asked for. It costs a
//! step for every node of the graph, and for every occurrence found a
//! step for each binder and application above it.

use lambda_term::traversal::{Folded, tabulate};
use lambda_term::{Node, TermId, TermStore, TermTable};

use super::summary::{Summaries, Summary};
use crate::diagram::Style;
use crate::frame::Placement;
use crate::geometry::PictureSize;

/// The scratch space of the search, kept for its memory.
#[derive(Clone, Debug)]
pub(super) struct Locator {
    /// The chosen subterms each subterm holds, a bit each.
    holds: TermTable<u64>,
    /// The bit of each chosen subterm.
    chosen: TermTable<u64>,
    /// The subterms still to go into, their left columns and depths.
    stack: Vec<(TermId, u64, u64)>,
}

impl Locator {
    pub(super) const fn new() -> Self {
        Self { holds: TermTable::new(), chosen: TermTable::new(), stack: Vec::new() }
    }

    pub(super) fn bytes(&self) -> usize {
        (self.holds.len() + self.chosen.len()) * size_of::<u64>()
            + (self.holds.index_cells() + self.chosen.index_cells()) * 4
            + self.stack.capacity() * size_of::<(TermId, u64, u64)>()
    }

    /// The occurrences of each of `parts` in `term`, whose subterms have
    /// been measured, at most `most` of each, the leftmost first.
    pub(super) fn locate(
        &mut self,
        store: &TermStore,
        summaries: &Summaries,
        term: TermId,
        (parts, most): (&[TermId], usize),
    ) -> Vec<Vec<Placement>> {
        let mut found = vec![Vec::new(); parts.len()];
        if most == 0 {
            return found;
        }
        for (chunk, parts) in parts.chunks(64).enumerate() {
            let found = &mut found[64 * chunk..];
            self.chosen.attach(store);
            self.chosen.clear();
            for (bit, &part) in parts.iter().enumerate() {
                let bits = self.chosen.get(part).copied().unwrap_or(0) | 1 << bit;
                self.chosen.insert(part, bits);
            }
            let chosen = &self.chosen;
            self.holds.attach(store);
            self.holds.clear();
            tabulate(store, term, &mut self.holds, |subterm, folded| {
                let own = chosen.get(subterm).copied().unwrap_or(0);
                own | match folded {
                    Folded::Var(_) => 0,
                    Folded::Abs(body) => body,
                    Folded::App(function, argument) => function | argument,
                }
            });
            let mut wanted = if parts.len() == 64 { u64::MAX } else { (1 << parts.len()) - 1 };
            self.stack.clear();
            self.stack.push((term, 0, u64::from(store.free_depth(term).get())));
            while let Some((subterm, left, depth)) = self.stack.pop() {
                if self.holds[subterm] & wanted == 0 {
                    continue;
                }
                let own = self.chosen.get(subterm).copied().unwrap_or(0) & wanted;
                if own != 0 {
                    let placement =
                        placement(summaries.get(store, subterm), left, depth, summaries.style());
                    for (bit, occurrences) in found.iter_mut().enumerate().take(parts.len()) {
                        if own & 1 << bit != 0 {
                            occurrences.push(placement);
                            if occurrences.len() == most {
                                wanted &= !(1 << bit);
                            }
                        }
                    }
                }
                match store.node(subterm) {
                    Node::Var(_) => {}
                    Node::Abs(body) => self.stack.push((body, left, depth + 1)),
                    Node::App(function, argument) => {
                        let pitch = summaries.get(store, function).pitch();
                        self.stack.push((argument, left + pitch, depth));
                        self.stack.push((function, left, depth));
                    }
                }
            }
        }
        found
    }
}

/// The box of a subterm whose left edge is in column `left`, under
/// `depth` binders.
fn placement(summary: Summary, left: u64, depth: u64, style: Style) -> Placement {
    let rows = summary.rows(style);
    // A term at depth 0 is closed, and its first row would be above the
    // picture.
    let (top, height) =
        if depth == 0 { (0, rows.saturating_sub(1)) } else { (2 * depth - 1, rows) };
    Placement { left, top, size: PictureSize { width: summary.width(), height } }
}
