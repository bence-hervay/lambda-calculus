//! A splitter as a term: the automaton that reads the characters of a
//! text and their kinds out of its UTF-8 bytes, the contractions of the
//! patterns of GPT-2 and of Llama 3, and the steps.

use std::collections::HashMap;
use std::ops::RangeInclusive;
use std::sync::OnceLock;

use lambda_term::{NodeLimit, TermStore};

use super::gpt2::CONTRACTIONS;
use super::llama3::is_newline;
use super::{CharacterClass, SplitStep, is_digit};
use crate::components::text::token::TooManyNodes;
use crate::encoding::build::{Count, DataBuilder, Nodes};
use crate::reference::Specified;
use crate::typed::{Splitter, Typed};

/// What the steps of a split know of a character: its class, whether the
/// step Digits cuts it off, whether it is the space `U+0020` or the
/// apostrophe, which the patterns treat apart, and whether it is a
/// carriage return or a line feed, which the pattern of Llama 3 does.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct Kind {
    class: CharacterClass,
    digit: bool,
    space: bool,
    apostrophe: bool,
    newline: bool,
}

impl Kind {
    /// The kind of a character cut short, which no text has.
    pub(super) const BROKEN: Self = Self {
        class: CharacterClass::Other,
        digit: false,
        space: false,
        apostrophe: false,
        newline: false,
    };

    /// The kind of `character`.
    pub(super) fn of(character: char) -> Self {
        Self {
            class: CharacterClass::of(character),
            digit: is_digit(character),
            space: character == ' ',
            apostrophe: character == '\'',
            newline: is_newline(character),
        }
    }
}

/// The endings that make a contraction after an apostrophe when case is
/// ignored, as the pattern of Llama 3 ignores it: every ending of
/// [`CONTRACTIONS`] with each letter in either case, and `ſ` for `s`, as
/// their UTF-8 bytes.
fn caseless_contractions() -> Vec<Vec<u8>> {
    let mut endings = Vec::new();
    for ending in CONTRACTIONS {
        let mut spellings = vec![String::new()];
        for letter in ending.chars() {
            let mut cases = vec![letter, letter.to_ascii_uppercase()];
            if letter == 's' {
                cases.push('ſ');
            }
            spellings = spellings
                .iter()
                .flat_map(|spelling| cases.iter().map(move |case| format!("{spelling}{case}")))
                .collect();
        }
        endings.extend(spellings.into_iter().map(String::into_bytes));
    }
    endings
}

/// What a byte does in a state of the automaton.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Outcome {
    /// It ends a character of this kind.
    Done(Kind),
    /// The character goes on, in this state.
    More(usize),
}

/// The automaton that reads characters out of UTF-8: its states, each the
/// outcome of every byte that goes on with a character, every other byte
/// ending a broken one. A state comes after every state it leads to, and
/// the first state, where a character starts, is the last.
pub(in crate::components::text) struct Automaton {
    states: Vec<Vec<(u8, Outcome)>>,
}

impl Automaton {
    /// The automaton of the classes of [`CharacterClass`] and the digits
    /// of [`is_digit`], made the first time it is asked for: it reads every
    /// character once to make it.
    pub(in crate::components::text) fn get() -> &'static Self {
        static AUTOMATON: OnceLock<Automaton> = OnceLock::new();
        AUTOMATON.get_or_init(Self::new)
    }

    fn new() -> Self {
        let mut automaton = Self { states: Vec::new() };
        let mut known = HashMap::new();
        let mut first = Vec::with_capacity(256);
        for byte in 0..=u8::MAX {
            let code = u32::from(byte);
            let outcome = match byte {
                0x00..=0x7F => Outcome::Done(Kind::of(char::from(byte))),
                0xC2..=0xDF => automaton.state((code & 0x1F) << 6, 1, 0x80..=0xBF, &mut known),
                0xE0 => automaton.state(0, 2, 0xA0..=0xBF, &mut known),
                0xED => automaton.state((code & 0x0F) << 12, 2, 0x80..=0x9F, &mut known),
                0xE1..=0xEF => automaton.state((code & 0x0F) << 12, 2, 0x80..=0xBF, &mut known),
                0xF0 => automaton.state(0, 3, 0x90..=0xBF, &mut known),
                0xF1..=0xF3 => automaton.state((code & 0x07) << 18, 3, 0x80..=0xBF, &mut known),
                0xF4 => automaton.state(4 << 18, 3, 0x80..=0x8F, &mut known),
                0x80..=0xC1 | 0xF5..=0xFF => Outcome::Done(Kind::BROKEN),
            };
            first.push((byte, outcome));
        }
        automaton.states.push(first);
        automaton
    }

    /// The state that reads the last `remaining` bytes of a character whose
    /// code point starts with `base`, the next byte one of `next`; made
    /// once for every distinct table. The recursion is as deep as the
    /// bytes of a character, at most three.
    fn state(
        &mut self,
        base: u32,
        remaining: u32,
        next: RangeInclusive<u8>,
        known: &mut HashMap<Vec<(u8, Outcome)>, usize>,
    ) -> Outcome {
        let shift = 6 * (remaining - 1);
        let table: Vec<(u8, Outcome)> = next
            .map(|byte| {
                let code = base | (u32::from(byte & 0x3F) << shift);
                let outcome = if remaining == 1 {
                    let character = char::from_u32(code).expect("UTF-8 encodes scalar values");
                    Outcome::Done(Kind::of(character))
                } else {
                    self.state(code, remaining - 1, 0x80..=0xBF, known)
                };
                (byte, outcome)
            })
            .collect();
        let index = *known.entry(table).or_insert_with_key(|table| {
            self.states.push(table.clone());
            self.states.len() - 1
        });
        Outcome::More(index)
    }

    /// The number of states.
    pub(super) fn len(&self) -> usize {
        self.states.len()
    }

    /// The number of entries of every state together.
    #[cfg(test)]
    pub(super) fn entries(&self) -> usize {
        self.states.iter().map(Vec::len).sum()
    }

    /// The kind of the character that `bytes` starts with, and its length,
    /// as the term reads them: a character cut short by the end of `bytes`
    /// or by a byte that does not go on with it is broken, the byte taken
    /// in.
    ///
    /// # Panics
    ///
    /// Panics if `bytes` is empty.
    #[cfg(test)]
    pub(super) fn read(&self, bytes: &[u8]) -> (Kind, usize) {
        let mut state = self.states.len() - 1;
        for (position, byte) in bytes.iter().enumerate() {
            let table = &self.states[state];
            let outcome = table
                .binary_search_by_key(byte, |&(key, _)| key)
                .map_or(Outcome::Done(Kind::BROKEN), |found| table[found].1);
            match outcome {
                Outcome::Done(kind) => return (kind, position + 1),
                Outcome::More(next) => state = next,
            }
        }
        assert!(!bytes.is_empty(), "a character starts with a byte");
        (Kind::BROKEN, bytes.len())
    }
}

/// An upper bound on the nodes that [`split_term`] adds to a store for
/// `steps`, counted without making any. Every node it asks for is
/// distinct but for a few, so the bound is close.
#[must_use]
pub fn split_term_nodes(steps: &[SplitStep]) -> usize {
    let mut count = Count(0);
    build(Automaton::get(), steps, &mut count);
    count.0
}

/// The term of a splitter with `steps`, which the component
/// [`split_pieces`](super::Splits::pieces) reads: the tuple `λs. s classes
/// contractions caseless steps`.
///
/// * `classes` is the first state of an automaton that reads a character
///   out of UTF-8 and tells its kind. A state is a trie from a byte to
///   `λdone more. done kind` if the byte ends a character, or `λdone more.
///   more state` if the character goes on; a byte that goes on with no
///   character ends a broken one. A kind is `λs. s class digit space
///   apostrophe newline`, the class one of `λl n w o. …` for a letter, a
///   number, white space and anything else ([`CharacterClass`]).
/// * `contractions` is a trie of byte strings, whose nodes are pairs of an
///   optional entry and a trie from a byte to an optional node, of the
///   endings that make a contraction after an apostrophe to the pattern
///   of GPT-2, and `caseless` the same to the pattern of Llama 3, which
///   ignores case.
/// * `steps` is the list of the steps, `λdigits gpt2 llama3. digits` for
///   [`SplitStep::Digits`], `… gpt2` for [`SplitStep::Gpt2`] and `…
///   llama3` for [`SplitStep::Llama3`].
///
/// Every trie is keyed by bytes, and so is finite: the term is a normal
/// form. Its size is counted first ([`split_term_nodes`]) and checked
/// against `limit`, and only then is the term made.
///
/// # Errors
///
/// Fails with [`TooManyNodes`], having made nothing, if the term would add
/// more nodes than `limit` allows.
pub fn split_term(
    steps: &[SplitStep],
    store: &mut TermStore,
    limit: NodeLimit,
) -> Result<Specified<Splitter>, TooManyNodes> {
    let nodes = split_term_nodes(steps);
    if !limit.allows(nodes as u64) {
        return Err(TooManyNodes { nodes, limit });
    }
    let term = build(Automaton::get(), steps, store);
    Ok(Specified::new(Typed::assume(term), steps.to_vec()))
}

/// Makes the term of a splitter with `nodes`.
pub(in crate::components::text) fn build<N: Nodes>(
    automaton: &Automaton,
    steps: &[SplitStep],
    nodes: &mut N,
) -> N::Node {
    let mut builder = Shared::new(DataBuilder::new(nodes));
    let classes = builder.automaton(automaton);
    let marker = builder.marker();
    let mut endings: Vec<&[u8]> = CONTRACTIONS.iter().map(|ending| ending.as_bytes()).collect();
    endings.sort_unstable();
    let entries: Vec<(&[u8], usize)> = endings.into_iter().map(|ending| (ending, marker)).collect();
    let contractions = builder.byte_strings(&entries);
    let mut caseless = caseless_contractions();
    caseless.sort_unstable();
    let entries: Vec<(&[u8], usize)> =
        caseless.iter().map(|ending| (ending.as_slice(), marker)).collect();
    let caseless = builder.byte_strings(&entries);
    let mut list = builder.data.nil;
    for step in steps.iter().rev() {
        let chosen = match step {
            SplitStep::Digits => 2,
            SplitStep::Gpt2 => 1,
            SplitStep::Llama3 => 0,
        };
        let variable = builder.data.nodes.var(chosen);
        let selector = builder.data.lambdas(3, variable);
        let body = builder.data.apply(builder.data.variables[0], &[selector, list]);
        list = builder.data.lambdas(2, body);
    }
    let [classes, contractions, caseless] =
        [classes, contractions, caseless].map(|name| builder.made[name]);
    let body =
        builder.data.apply(builder.data.variables[0], &[classes, contractions, caseless, list]);
    builder.data.nodes.abs(body)
}

/// The nodes of a term made so far, each distinct one made once and named
/// by its position, so that a count of the nodes asked for is the count a
/// store holds.
pub(in crate::components::text) struct Shared<'a, N: Nodes> {
    /// What makes the nodes.
    pub(in crate::components::text) data: DataBuilder<'a, N>,
    /// Every node made, by its name.
    pub(in crate::components::text) made: Vec<N::Node>,
    /// The name of every node of a trie, by its value and its subtries.
    tries: HashMap<(usize, usize, usize), usize>,
    /// The trie below the keys of a table, which gives its default to
    /// every key, by the default and the depth.
    nowhere: HashMap<(usize, u32), usize>,
    /// Every other node with a name, by what it stands for.
    named: HashMap<Name, usize>,
}

/// What a node with a name stands for.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Name {
    Kind(Kind),
    Class(CharacterClass),
    Boolean(bool),
    Done(usize),
    More(usize),
    Some(usize),
    Pair(usize, usize),
    None,
    Marker,
    Variable(u32),
    Apply(usize, usize),
}

/// The bits of a byte, the most a key of a trie keyed by bytes has.
const BYTE_BITS: u32 = 8;

impl<'a, N: Nodes> Shared<'a, N> {
    pub(in crate::components::text) fn new(data: DataBuilder<'a, N>) -> Self {
        Self {
            data,
            made: Vec::new(),
            tries: HashMap::new(),
            nowhere: HashMap::new(),
            named: HashMap::new(),
        }
    }

    /// The name of the node `name` stands for, made by `make` the first
    /// time.
    fn name(
        &mut self,
        name: Name,
        make: impl FnOnce(&mut DataBuilder<'a, N>, &[N::Node]) -> N::Node,
    ) -> usize {
        if let Some(&known) = self.named.get(&name) {
            return known;
        }
        let node = make(&mut self.data, &self.made);
        self.made.push(node);
        self.named.insert(name, self.made.len() - 1);
        self.made.len() - 1
    }

    /// `λn s. n`.
    pub(in crate::components::text) fn none(&mut self) -> usize {
        self.name(Name::None, |data, _| data.none)
    }

    /// `λn s. s value`.
    pub(in crate::components::text) fn some(&mut self, value: usize) -> usize {
        self.name(Name::Some(value), |data, made| data.some(made[value]))
    }

    /// A node that stands for itself: the numeral 0.
    fn marker(&mut self) -> usize {
        self.name(Name::Marker, |data, _| data.numeral(0))
    }

    /// A node made outside, named.
    pub(in crate::components::text) fn adopt(&mut self, node: N::Node) -> usize {
        self.made.push(node);
        self.made.len() - 1
    }

    /// `λs. s class digit space apostrophe newline`, made once, and so is
    /// every node in it, as kinds share their class and their flags.
    fn kind(&mut self, kind: Kind) -> usize {
        if let Some(&known) = self.named.get(&Name::Kind(kind)) {
            return known;
        }
        let class = self.name(Name::Class(kind.class), |data, _| {
            let chosen = match kind.class {
                CharacterClass::Letter => 3,
                CharacterClass::Number => 2,
                CharacterClass::WhiteSpace => 1,
                CharacterClass::Other => 0,
            };
            let variable = data.nodes.var(chosen);
            data.lambdas(4, variable)
        });
        let flags = [kind.digit, kind.space, kind.apostrophe, kind.newline]
            .map(|flag| self.name(Name::Boolean(flag), |data, _| data.boolean(flag)));
        let selector = self.name(Name::Variable(0), |data, _| data.variables[0]);
        let body = std::iter::once(class).chain(flags).fold(selector, |function, argument| {
            self.name(Name::Apply(function, argument), |data, made| {
                data.nodes.app(made[function], made[argument])
            })
        });
        let node = self.data.nodes.abs(self.made[body]);
        let name = self.adopt(node);
        self.named.insert(Name::Kind(kind), name);
        name
    }

    /// `λdone more. done kind` or `λdone more. more state`.
    fn outcome(&mut self, outcome: Outcome, states: &[usize]) -> usize {
        match outcome {
            Outcome::Done(kind) => {
                let kind = self.kind(kind);
                self.name(Name::Done(kind), |data, made| {
                    let body = data.nodes.app(data.variables[1], made[kind]);
                    data.lambdas(2, body)
                })
            }
            Outcome::More(state) => {
                let state = states[state];
                self.name(Name::More(state), |data, made| {
                    let body = data.nodes.app(data.variables[0], made[state]);
                    data.lambdas(2, body)
                })
            }
        }
    }

    /// The first state of `automaton`, every state made once.
    fn automaton(&mut self, automaton: &Automaton) -> usize {
        let broken = self.outcome(Outcome::Done(Kind::BROKEN), &[]);
        let mut states = Vec::with_capacity(automaton.len());
        for table in &automaton.states {
            let entries: Vec<(u8, usize)> = table
                .iter()
                .map(|&(byte, outcome)| (byte, self.outcome(outcome, &states)))
                .collect();
            states.push(self.trie(&entries, broken));
        }
        *states.last().expect("the automaton has a first state")
    }

    /// The trie keyed by bytes with the values of `entries`, sorted by
    /// their keys, and `default` at every other byte.
    pub(in crate::components::text) fn trie(
        &mut self,
        entries: &[(u8, usize)],
        default: usize,
    ) -> usize {
        self.trie_below(entries, 0, default)
    }

    /// The trie below a node at `depth` bits. Its recursion is as deep as
    /// the bits of a byte.
    fn trie_below(&mut self, entries: &[(u8, usize)], depth: u32, default: usize) -> usize {
        if entries.is_empty() {
            return self.nowhere(default, depth);
        }
        let mut value = default;
        let (mut zeros, mut ones) = (Vec::new(), Vec::new());
        for &(key, entry) in entries {
            let rest = u32::from(key) >> depth;
            if rest == 0 {
                value = entry;
            } else if rest & 1 == 0 {
                zeros.push((key, entry));
            } else {
                ones.push((key, entry));
            }
        }
        let zero = self.trie_below(&zeros, depth + 1, default);
        let one = self.trie_below(&ones, depth + 1, default);
        self.trie_node(value, zero, one)
    }

    /// `λkey. key value zero one`, made once, and so is every application
    /// in it, as many nodes share their value and a subtrie.
    fn trie_node(&mut self, value: usize, zero: usize, one: usize) -> usize {
        if let Some(&known) = self.tries.get(&(value, zero, one)) {
            return known;
        }
        let key = self.name(Name::Variable(0), |data, _| data.variables[0]);
        let body = [value, zero, one].into_iter().fold(key, |function, argument| {
            self.name(Name::Apply(function, argument), |data, made| {
                data.nodes.app(made[function], made[argument])
            })
        });
        let node = self.data.nodes.abs(self.made[body]);
        let name = self.adopt(node);
        self.tries.insert((value, zero, one), name);
        name
    }

    /// The trie that gives `default` to every key of a byte below `depth`
    /// bits; below the bits of a byte, which no byte reaches, `default`
    /// itself stands in for it.
    fn nowhere(&mut self, default: usize, depth: u32) -> usize {
        if depth > BYTE_BITS {
            return default;
        }
        if let Some(&known) = self.nowhere.get(&(default, depth)) {
            return known;
        }
        let below = self.nowhere(default, depth + 1);
        let name = self.trie_node(default, below, below);
        self.nowhere.insert((default, depth), name);
        name
    }

    /// The root of a trie of byte strings with the values of `entries`,
    /// sorted by their bytes and none twice: nodes that are pairs of `some
    /// value` or `none` and a trie from the next byte to `some node`, or
    /// `none` for a byte that no string goes on with. The strings are taken
    /// in order, and the nodes on the path to the last one are kept open:
    /// a string closes those it does not go through, which then go into
    /// the children of the node above them.
    pub(in crate::components::text) fn byte_strings(
        &mut self,
        entries: &[(&[u8], usize)],
    ) -> usize {
        let none = self.none();
        let mut path: Vec<u8> = Vec::new();
        let mut open: Vec<(usize, Vec<(u8, usize)>)> = vec![(none, Vec::new())];
        for &(bytes, value) in entries {
            let common = path.iter().zip(bytes).take_while(|(on, byte)| on == byte).count();
            while path.len() > common {
                self.close(&mut path, &mut open);
            }
            for &byte in &bytes[common..] {
                path.push(byte);
                open.push((none, Vec::new()));
            }
            let entry = self.some(value);
            open.last_mut().expect("the root stays open").0 = entry;
        }
        while !path.is_empty() {
            self.close(&mut path, &mut open);
        }
        let (entry, children) = open.pop().expect("the root stays open");
        self.string_node(entry, &children)
    }

    /// Closes the last open node and makes it a child of the one above.
    fn close(&mut self, path: &mut Vec<u8>, open: &mut Vec<(usize, Vec<(u8, usize)>)>) {
        let byte = path.pop().expect("a node below the root has a byte");
        let (entry, children) = open.pop().expect("a node below the root is open");
        let node = self.string_node(entry, &children);
        let child = self.some(node);
        open.last_mut().expect("the root stays open").1.push((byte, child));
    }

    /// `pair entry children` for a node of a trie of byte strings.
    fn string_node(&mut self, entry: usize, children: &[(u8, usize)]) -> usize {
        let none = self.none();
        let children = self.trie(children, none);
        self.name(Name::Pair(entry, children), |data, made| data.pair(made[entry], made[children]))
    }
}
