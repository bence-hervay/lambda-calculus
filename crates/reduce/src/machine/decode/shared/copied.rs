//! The closed values a shared form writes in every place it uses them.

use lambda_term::operations::ScratchMap;
use lambda_term::{Node, TermId, TermStore};

use super::memory::{map_bytes, vector_bytes};
use crate::machine::heap::ThunkId;

/// The closed values a shared form writes in every place it uses them,
/// rather than binding each once: those whose term, as a tree, has at most
/// this many nodes.
///
/// A closed value, an abstraction in normal form with nothing free, is
/// the same term wherever it stands and holds no work to share. Written
/// in every place, it adds nothing to the store, which holds it once, and
/// nothing to the beta-steps that contract the form; only the term as a
/// tree grows, and its diagram with it. Bound once, a value used in many
/// places stands as a variable in each: the pixels of a display that are
/// alike are drawn as variables, bound far above the display. Written in
/// every place, a definition that a run applies a thousand times is drawn
/// a thousand times.
///
/// Code is written as the term it was compiled from in any case, closed
/// parts and all: this chooses only for the values of thunks, which the
/// machine shares between the places that use them.
///
/// The default keeps the values a large term uses everywhere bound. A
/// display is one: the page of a terminal starts as its blank display,
/// which it keeps for scrolling, so every row the page has not touched is
/// shared with the blank, and with the default the page stays bound at the
/// root, its rows variables. A display is drawn whole with a limit about
/// its own size, the nodes of its tree.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CopiedValues(u64);

impl CopiedValues {
    /// Every value bound once, however small.
    pub const NONE: Self = Self(0);
    /// Every value written in every place, however large.
    pub const ALL: Self = Self(u64::MAX);
    /// The values of up to 256 nodes.
    pub const DEFAULT: Self = Self(256);

    /// The values of up to `nodes` nodes.
    #[must_use]
    pub const fn up_to(nodes: u64) -> Self {
        Self(nodes)
    }

    /// The most nodes of a value written in every place.
    #[must_use]
    pub const fn nodes(self) -> u64 {
        self.0
    }
}

/// How a shared form is written.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SharedFormOptions {
    /// The closed values written in every place they are used.
    pub copied_values: CopiedValues,
}

impl SharedFormOptions {
    /// The values of up to [`CopiedValues::DEFAULT`] nodes in every place.
    pub const DEFAULT: Self = Self { copied_values: CopiedValues::DEFAULT };
}

impl Default for SharedFormOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A closed value a thunk holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ClosedValue {
    /// This term.
    Term(TermId),
    /// The abstraction of this body.
    Abstraction(TermId),
}

/// Which values a decoding writes in every place, kept between decodings
/// for its memory.
#[derive(Default)]
pub(super) struct Copies {
    copied: Option<CopiedValues>,
    /// The nodes of every term measured, as a tree, up to one more than the
    /// most copied.
    measured: ScratchMap<TermId, u64>,
    /// The terms still to count in a measure.
    stack: Vec<TermId>,
    /// The roots of a session, which its tuple binds.
    roots: ScratchMap<ThunkId, ()>,
}

impl Copies {
    pub(super) fn start_over(&mut self, copied: CopiedValues) {
        self.copied = Some(copied);
        self.measured.start_over();
        self.roots.start_over();
    }

    pub(super) fn bytes(&self) -> usize {
        map_bytes(&self.measured) + vector_bytes(&self.stack) + map_bytes(&self.roots)
    }

    /// Notes the roots of a session, which are never copied: the tuple
    /// names each of them.
    pub(super) fn note_roots(&mut self, roots: &[ThunkId]) {
        self.roots.extend(roots.iter().map(|&root| (root, ())));
    }

    pub(super) fn is_root(&self, thunk: ThunkId) -> bool {
        self.roots.contains_key(&thunk)
    }

    /// Whether `value` is written in every place, measuring it if it has
    /// not been: in a number of steps at most one more than the nodes of
    /// the largest value copied.
    pub(super) fn measure(&mut self, store: &TermStore, value: ClosedValue) -> bool {
        let most = self.most();
        if most == CopiedValues::ALL.nodes() || most == 0 {
            return most != 0;
        }
        let term = Self::measured_term(value);
        if !self.measured.contains_key(&term) {
            let nodes = self.count(store, term, most + 1);
            self.measured.insert(term, nodes);
        }
        self.copied(value)
    }

    /// Whether `value`, which the decoding has measured, is written in
    /// every place.
    pub(super) fn copied(&self, value: ClosedValue) -> bool {
        let most = self.most();
        if most == CopiedValues::ALL.nodes() || most == 0 {
            return most != 0;
        }
        let nodes = self.measured.get(&Self::measured_term(value)).copied();
        let nodes = nodes.expect("the analysis measured every value");
        match value {
            ClosedValue::Term(_) => nodes <= most,
            ClosedValue::Abstraction(_) => nodes < most,
        }
    }

    fn most(&self) -> u64 {
        self.copied.expect("the pass has started").nodes()
    }

    const fn measured_term(value: ClosedValue) -> TermId {
        match value {
            ClosedValue::Term(term) | ClosedValue::Abstraction(term) => term,
        }
    }

    /// The nodes of `term` as a tree, or `cap` if there are at least as
    /// many.
    fn count(&mut self, store: &TermStore, term: TermId, cap: u64) -> u64 {
        self.stack.clear();
        self.stack.push(term);
        let mut nodes = 0;
        while let Some(term) = self.stack.pop() {
            nodes += 1;
            if nodes == cap {
                break;
            }
            match store.node(term) {
                Node::Var(_) => {}
                Node::Abs(body) => self.stack.push(body),
                Node::App(function, argument) => self.stack.extend([function, argument]),
            }
        }
        nodes
    }
}
