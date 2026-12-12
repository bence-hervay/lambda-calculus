//! A vocabulary as a term: the tables that encoding and decoding read.

use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

use lambda_term::{Index, TermId, TermStore};

use super::specification::{merge, start};
use super::{Entry, Shortcut, Start, TokenId, Vocabulary};
use crate::cost::NodeLimit;
use crate::reference::Specified;
use crate::typed::{Tokenizer, Typed};

/// The term of a vocabulary would take more nodes than the limit allows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TooManyNodes {
    /// An upper bound on the nodes the term adds to a store, as
    /// [`Vocabulary::term_nodes`] counts them.
    pub nodes: usize,
    /// The limit.
    pub limit: NodeLimit,
}

impl fmt::Display for TooManyNodes {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { nodes, limit } = self;
        let limit = limit.get();
        write!(
            formatter,
            "the term of the vocabulary takes up to {nodes} nodes, more than the limit of {limit}"
        )
    }
}

impl std::error::Error for TooManyNodes {}

impl Vocabulary {
    /// An upper bound on the nodes that [`vocabulary_term`] adds to a
    /// store: every node it asks the store for, counted on the vocabulary
    /// without making any. The store holds each distinct node once, so the
    /// term adds fewer: about half as many for a vocabulary of a hundred
    /// thousand tokens, whose term repeats many of its nodes.
    #[must_use]
    pub fn term_nodes(&self) -> usize {
        let mut count = Count(0);
        build(self, &mut count);
        count.0
    }
}

/// The term of `vocabulary` in `store`, with the vocabulary as its
/// meaning: the tuple `λs. s texts pairs starts fallbacks whole
/// characters` that the components of [`token`](super) read.
///
/// * `texts` is a trie from every token to the list of the bytes it
///   decodes to, and to the empty list from every other key.
/// * `pairs` is a trie from a token to a trie from a token to `some (pair
///   rank made)` where the two make a text, and `none` elsewhere.
/// * `starts` is the root of a trie of byte strings whose nodes are pairs
///   of `some token` or `none` and a trie from the next byte to `some
///   node` or `none`: the texts a byte string can start as, which are
///   those of one byte or of one character.
/// * `fallbacks` is a trie from every byte to the token it falls back to.
/// * `whole` is a root of the same kind: the texts that the shortcut takes
///   and that merging their bytes would not make, which in a trained
///   vocabulary are few or none, and none without the shortcut.
/// * `characters` is true if byte strings start as characters.
///
/// Every key of a trie is a [`Binary`](crate::typed::Binary) numeral. Below
/// the keys of its entries a trie goes on for ever, the same node again at
/// every key, made as `F F` for `F = λs key. key value (s s) (s s)` and
/// unfolded a node at a time as a key reaches it; so the term is finite,
/// and has no normal form. The size is counted first
/// ([`Vocabulary::term_nodes`]) and checked against `limit`, and only then
/// is the term made.
///
/// # Errors
///
/// Fails with [`TooManyNodes`], having made nothing, if the upper bound
/// on the nodes the term adds is more than `limit`.
pub fn vocabulary_term(
    vocabulary: &Rc<Vocabulary>,
    store: &mut TermStore,
    limit: NodeLimit,
) -> Result<Specified<Tokenizer>, TooManyNodes> {
    let nodes = vocabulary.term_nodes();
    if nodes > limit.get() {
        return Err(TooManyNodes { nodes, limit });
    }
    let term = build(vocabulary, store);
    Ok(Specified::new(Typed::assume(term), Rc::clone(vocabulary)))
}

/// Something that makes nodes: a store, or a count of what a store would
/// be asked for.
trait Nodes {
    type Node: Copy;

    fn var(&mut self, index: u32) -> Self::Node;
    fn abs(&mut self, body: Self::Node) -> Self::Node;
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
struct Count(usize);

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

/// The terms a vocabulary's term is made of, each made once.
struct Builder<'a, N: Nodes> {
    nodes: &'a mut N,
    numerals: HashMap<u64, N::Node>,
    variables: [N::Node; 3],
    none: N::Node,
    nil: N::Node,
}

impl<'a, N: Nodes> Builder<'a, N> {
    fn new(nodes: &'a mut N) -> Self {
        let variables = [nodes.var(0), nodes.var(1), nodes.var(2)];
        // `λn s. n`, which is both nothing and the empty list.
        let inner = nodes.abs(variables[1]);
        let none = nodes.abs(inner);
        let mut builder = Self { nodes, numerals: HashMap::new(), variables, none, nil: none };
        let end = builder.lambdas(3, variables[2]);
        builder.numerals.insert(0, end);
        builder
    }

    fn lambdas(&mut self, count: usize, body: N::Node) -> N::Node {
        (0..count).fold(body, |body, _| self.nodes.abs(body))
    }

    /// `f a b …`.
    fn apply(&mut self, function: N::Node, arguments: &[N::Node]) -> N::Node {
        arguments.iter().fold(function, |applied, &argument| self.nodes.app(applied, argument))
    }

    /// The binary numeral of `value`, `λe z o. o rest` for a one bit and
    /// `λe z o. z rest` for a zero bit, lowest first, made once.
    fn numeral(&mut self, value: u64) -> N::Node {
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

    fn token(&mut self, token: TokenId) -> N::Node {
        self.numeral(u64::from(token.get()))
    }

    /// `λs. s first second`.
    fn pair(&mut self, first: N::Node, second: N::Node) -> N::Node {
        let body = self.apply(self.variables[0], &[first, second]);
        self.nodes.abs(body)
    }

    /// `λn s. s value`.
    fn some(&mut self, value: N::Node) -> N::Node {
        let body = self.nodes.app(self.variables[0], value);
        self.lambdas(2, body)
    }

    /// The list of `bytes`, `λn c. c head tail`.
    fn bytes(&mut self, bytes: &[u8]) -> N::Node {
        let mut list = self.nil;
        for &byte in bytes.iter().rev() {
            let head = self.numeral(u64::from(byte));
            let body = self.apply(self.variables[0], &[head, list]);
            list = self.lambdas(2, body);
        }
        list
    }

    /// `λa b. a` or `λa b. b`.
    fn boolean(&mut self, value: bool) -> N::Node {
        let chosen = if value { self.variables[1] } else { self.variables[0] };
        self.lambdas(2, chosen)
    }

    /// The trie with `value` at every key: `F F` for `F = λs key. key
    /// value (s s) (s s)`, which unfolds a node at a time.
    fn constant(&mut self, value: N::Node) -> N::Node {
        let twice = self.nodes.app(self.variables[1], self.variables[1]);
        let body = self.apply(self.variables[0], &[value, twice, twice]);
        let unfold = self.lambdas(2, body);
        self.nodes.app(unfold, unfold)
    }

    /// The trie with the values of `entries` at their keys, `default` at
    /// every other key that ends at one of its nodes, and the trie
    /// `elsewhere` below them.
    fn trie(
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

    /// The root of a trie of byte strings with `entries`, sorted by their
    /// bytes, whose children are tries that give `none` to every other
    /// byte, below the default `absent`. The strings are taken in order,
    /// and the nodes on the path to the last one are kept open: a string
    /// closes those it does not go through, which then go into the
    /// children of the node above them.
    fn byte_trie(&mut self, entries: &[(&[u8], TokenId)], absent: N::Node) -> N::Node {
        let mut path: Vec<u8> = Vec::new();
        let mut open: Vec<Open<N::Node>> = vec![Open { entry: self.none, children: Vec::new() }];
        for &(bytes, token) in entries {
            let common = path.iter().zip(bytes).take_while(|(on, byte)| on == byte).count();
            while path.len() > common {
                self.close(&mut path, &mut open, absent);
            }
            for &byte in &bytes[common..] {
                path.push(byte);
                open.push(Open { entry: self.none, children: Vec::new() });
            }
            let token = self.token(token);
            let entry = self.some(token);
            open.last_mut().expect("the root stays open").entry = entry;
        }
        while !path.is_empty() {
            self.close(&mut path, &mut open, absent);
        }
        let root = open.pop().expect("the root stays open");
        self.byte_node(&root, absent)
    }

    /// Closes the last open node and makes it a child of the one above.
    fn close(&mut self, path: &mut Vec<u8>, open: &mut Vec<Open<N::Node>>, absent: N::Node) {
        let byte = path.pop().expect("a node below the root has a byte");
        let closed = open.pop().expect("a node below the root is open");
        let node = self.byte_node(&closed, absent);
        let child = self.some(node);
        open.last_mut().expect("the root stays open").children.push((u64::from(byte), child));
    }

    /// `pair entry children` for a node of a trie of byte strings.
    fn byte_node(&mut self, node: &Open<N::Node>, absent: N::Node) -> N::Node {
        let none = self.none;
        let next = self.trie(&node.children, none, absent);
        self.pair(node.entry, next)
    }
}

/// A node of a trie of byte strings that is still being made.
struct Open<Node> {
    /// `some token` if a text ends at it, and `none` otherwise.
    entry: Node,
    /// The children made so far, each `some node` under its byte.
    children: Vec<(u64, Node)>,
}

/// Makes the term of `vocabulary` with `nodes`.
fn build<N: Nodes>(vocabulary: &Vocabulary, nodes: &mut N) -> N::Node {
    let mut builder = Builder::new(nodes);
    let none = builder.none;
    let nothing_anywhere = builder.constant(none);
    // Texts.
    let mut texts = Vec::with_capacity(vocabulary.token_count());
    for (index, entry) in vocabulary.entries().iter().enumerate() {
        texts.push((index as u64, builder.bytes(entry.bytes())));
    }
    let nil = builder.nil;
    let empty_everywhere = builder.constant(nil);
    let texts = builder.trie(&texts, nil, empty_everywhere);
    // Pairs, by the left token and then the right.
    let no_pairs_anywhere = builder.constant(nothing_anywhere);
    let mut outer = Vec::new();
    let mut inner = Vec::new();
    let mut current: Option<TokenId> = None;
    for (left, right, made) in vocabulary.pairs() {
        if current != Some(left) {
            if let Some(previous) = current {
                let table = builder.trie(&inner, none, nothing_anywhere);
                outer.push((u64::from(previous.get()), table));
                inner.clear();
            }
            current = Some(left);
        }
        let rank = vocabulary.rank(made).expect("a pair makes a text");
        let rank = builder.numeral(u64::from(rank.get()));
        let made = builder.token(made);
        let value = builder.pair(rank, made);
        let value = builder.some(value);
        inner.push((u64::from(right.get()), value));
    }
    if let Some(previous) = current {
        let table = builder.trie(&inner, none, nothing_anywhere);
        outer.push((u64::from(previous.get()), table));
    }
    let pairs = builder.trie(&outer, nothing_anywhere, no_pairs_anywhere);
    // The texts a byte string starts as, and those the shortcut takes.
    let mut starts: Vec<(&[u8], TokenId)> = Vec::new();
    let mut whole: Vec<(&[u8], TokenId)> = Vec::new();
    for (index, entry) in vocabulary.entries().iter().enumerate() {
        if let Entry::Text { bytes, .. } = entry {
            let token = TokenId::from_index(index).expect("a vocabulary numbers its entries");
            if starts_as_one(vocabulary.start(), bytes) {
                starts.push((bytes, token));
            }
            if vocabulary.shortcut() == Shortcut::WholePiece
                && merge(vocabulary, start(vocabulary, bytes)) != [token]
            {
                whole.push((bytes, token));
            }
        }
    }
    starts.sort_unstable();
    whole.sort_unstable();
    let starts = builder.byte_trie(&starts, nothing_anywhere);
    let whole = builder.byte_trie(&whole, nothing_anywhere);
    // Fallbacks.
    let mut fallbacks = Vec::new();
    for byte in 0..=u8::MAX {
        if let Some(token) = vocabulary.fallback(byte) {
            fallbacks.push((u64::from(byte), builder.token(token)));
        }
    }
    let zero = builder.numeral(0);
    let zero_everywhere = builder.constant(zero);
    let fallbacks = builder.trie(&fallbacks, zero, zero_everywhere);
    let characters = builder.boolean(vocabulary.start() == Start::Characters);
    let variable = builder.variables[0];
    let body = builder.apply(variable, &[texts, pairs, starts, fallbacks, whole, characters]);
    builder.nodes.abs(body)
}

/// Whether a byte string that starts as `start` can start as the one text
/// `bytes`: a single byte, or a single character.
fn starts_as_one(start: Start, bytes: &[u8]) -> bool {
    match start {
        Start::Bytes => bytes.len() == 1,
        Start::Characters => {
            bytes.len() <= 4 && bytes[1..].iter().all(|byte| byte & 0b1100_0000 == 0b1000_0000)
        }
    }
}
