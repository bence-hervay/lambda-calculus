//! Data terms made natively, node by node, and counted first: numerals,
//! pairs, optionals, booleans and tries, each made once.
//!
//! A table that a component reads, such as a vocabulary or a table of
//! weights, is made here as the term the encodings of its parts would
//! make, but with every repeated part made once. The same code runs on a
//! [`Count`] first, which asks for no node and counts the ones a store
//! would be asked for: an upper bound on what the term adds to a store,
//! which holds each distinct node once, to check against a limit before
//! anything is made.

use std::collections::HashMap;

use lambda_term::{Index, TermId, TermStore};

/// Something that makes nodes: a store, or a count of what a store would
/// be asked for.
pub(crate) trait Nodes {
    /// What a node is to it: a term, or nothing.
    type Node: Copy;

    /// The variable `index` binders up.
    fn var(&mut self, index: u32) -> Self::Node;
    /// `λ. body`.
    fn abs(&mut self, body: Self::Node) -> Self::Node;
    /// `function argument`.
    fn app(&mut self, function: Self::Node, argument: Self::Node) -> Self::Node;
}

impl Nodes for TermStore {
    type Node = TermId;

    fn var(&mut self, index: u32) -> TermId {
        TermStore::var(self, Index::new(index))
    }

    fn abs(&mut self, body: TermId) -> TermId {
        TermStore::abs(self, body)
    }

    fn app(&mut self, function: TermId, argument: TermId) -> TermId {
        TermStore::app(self, function, argument)
    }
}

/// The number of nodes a store would be asked for.
pub(crate) struct Count(pub(crate) usize);

impl Nodes for Count {
    type Node = ();

    fn var(&mut self, _index: u32) {
        self.0 = self.0.saturating_add(1);
    }

    fn abs(&mut self, _body: ()) {
        self.0 = self.0.saturating_add(1);
    }

    fn app(&mut self, _function: (), _argument: ()) {
        self.0 = self.0.saturating_add(1);
    }
}

/// The terms a table is made of, each made once.
pub(crate) struct DataBuilder<'a, N: Nodes> {
    /// What makes the nodes.
    pub(crate) nodes: &'a mut N,
    numerals: HashMap<u64, N::Node>,
    /// The variables 0, 1 and 2.
    pub(crate) variables: [N::Node; 3],
    /// `λn s. n`: nothing, and the empty list.
    pub(crate) none: N::Node,
    /// The empty list, the same term as nothing.
    pub(crate) nil: N::Node,
}

impl<'a, N: Nodes> DataBuilder<'a, N> {
    /// A builder that makes its nodes with `nodes`.
    pub(crate) fn new(nodes: &'a mut N) -> Self {
        let variables = [nodes.var(0), nodes.var(1), nodes.var(2)];
        // `λn s. n`, which is both nothing and the empty list.
        let inner = nodes.abs(variables[1]);
        let none = nodes.abs(inner);
        let mut builder = Self { nodes, numerals: HashMap::new(), variables, none, nil: none };
        let end = builder.lambdas(3, variables[2]);
        builder.numerals.insert(0, end);
        builder
    }

    /// `count` lambdas around `body`.
    pub(crate) fn lambdas(&mut self, count: usize, body: N::Node) -> N::Node {
        (0..count).fold(body, |body, _| self.nodes.abs(body))
    }

    /// `f a b …`.
    pub(crate) fn apply(&mut self, function: N::Node, arguments: &[N::Node]) -> N::Node {
        arguments.iter().fold(function, |applied, &argument| self.nodes.app(applied, argument))
    }

    /// The binary numeral of `value`, `λe z o. o rest` for a one bit and
    /// `λe z o. z rest` for a zero bit, lowest first, made once.
    pub(crate) fn numeral(&mut self, value: u64) -> N::Node {
        let mut missing = Vec::new();
        let mut known = value;
        while !self.numerals.contains_key(&known) {
            missing.push(known);
            known >>= 1;
        }
        let mut rest = self.numerals[&known];
        for &number in missing.iter().rev() {
            let constructor = if number & 1 == 1 { self.variables[0] } else { self.variables[1] };
            let body = self.nodes.app(constructor, rest);
            rest = self.lambdas(3, body);
            self.numerals.insert(number, rest);
        }
        rest
    }

    /// `λs. s first second`.
    pub(crate) fn pair(&mut self, first: N::Node, second: N::Node) -> N::Node {
        let body = self.apply(self.variables[0], &[first, second]);
        self.nodes.abs(body)
    }

    /// `λn s. s value`.
    pub(crate) fn some(&mut self, value: N::Node) -> N::Node {
        let body = self.nodes.app(self.variables[0], value);
        self.lambdas(2, body)
    }

    /// `λa b. a` or `λa b. b`.
    pub(crate) fn boolean(&mut self, value: bool) -> N::Node {
        let chosen = if value { self.variables[1] } else { self.variables[0] };
        self.lambdas(2, chosen)
    }

    /// The trie with `value` at every key: `F F` for `F = λs key. key
    /// value (s s) (s s)`, which unfolds a node at a time.
    pub(crate) fn constant(&mut self, value: N::Node) -> N::Node {
        let twice = self.nodes.app(self.variables[1], self.variables[1]);
        let body = self.apply(self.variables[0], &[value, twice, twice]);
        let unfold = self.lambdas(2, body);
        self.nodes.app(unfold, unfold)
    }

    /// The trie with the values of `entries` at their keys, `default` at
    /// every other key that ends at one of its nodes, and the trie
    /// `elsewhere` below them.
    pub(crate) fn trie(
        &mut self,
        entries: &[(u64, N::Node)],
        default: N::Node,
        elsewhere: N::Node,
    ) -> N::Node {
        self.trie_below(entries, 0, default, elsewhere)
    }

    /// The trie below a node at `depth` bits. Its recursion is as deep as
    /// the bits of a key, at most 64.
    fn trie_below(
        &mut self,
        entries: &[(u64, N::Node)],
        depth: u32,
        default: N::Node,
        elsewhere: N::Node,
    ) -> N::Node {
        if entries.is_empty() {
            return elsewhere;
        }
        let mut value = default;
        let (mut zeros, mut ones) = (Vec::new(), Vec::new());
        for &(key, entry) in entries {
            let rest = key >> depth;
            if rest == 0 {
                value = entry;
            } else if rest & 1 == 0 {
                zeros.push((key, entry));
            } else {
                ones.push((key, entry));
            }
        }
        let zero = self.trie_below(&zeros, depth + 1, default, elsewhere);
        let one = self.trie_below(&ones, depth + 1, default, elsewhere);
        let body = self.apply(self.variables[0], &[value, zero, one]);
        self.nodes.abs(body)
    }
}
