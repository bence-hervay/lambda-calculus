//! The term of a splitter: its automaton against the classes, its size
//! and its limit, and its pieces against the split, on texts made of the
//! characters at every edge of the tables and on random text.

use lambda_reduce::Fuel;
use lambda_term::{NodeLimit, TermStore};
use proptest::prelude::*;

use super::super::checks::STEPS;
use super::super::tables::{DIGITS, LETTERS, NUMBERS, WHITE_SPACE};
use super::super::term::{Automaton, Kind};
use super::super::{SplitStep, split, split_term, split_term_nodes};
use super::properties::text;
use crate::StandardLibrary;
use crate::components::text::token::TooManyNodes;
use crate::cost::DEFAULT_NODE_LIMIT;

/// Enough for every text here.
const FUEL: Fuel = Fuel::steps(20_000_000);

/// The steps of `SmolLM2`'s tokenizer.
const BOTH: [SplitStep; 2] = [SplitStep::Digits, SplitStep::Gpt2];

#[test]
fn the_automaton_reads_every_character_with_its_kind() {
    let automaton = Automaton::get();
    let mut buffer = [0; 4];
    for character in '\0'..=char::MAX {
        let bytes = character.encode_utf8(&mut buffer).as_bytes();
        assert_eq!(automaton.read(bytes), (Kind::of(character), bytes.len()), "{character:?}");
    }
}

#[test]
fn bytes_that_are_no_character_read_as_broken_ones() {
    let automaton = Automaton::get();
    // A byte that starts nothing, two that no character starts with, a
    // character cut short by the end and one by a byte that does not go on
    // with it, a surrogate and a code point past the last.
    let cases: [(&[u8], usize); 7] = [
        (&[0x80, b'a'], 1),
        (&[0xC0, 0x80], 1),
        (&[0xFF], 1),
        (&[0xE4, 0xB8], 2),
        (&[0xE4, b'a'], 2),
        (&[0xED, 0xA0, 0x80], 2),
        (&[0xF4, 0x90, 0x80, 0x80], 2),
    ];
    for (bytes, length) in cases {
        assert_eq!(automaton.read(bytes), (Kind::BROKEN, length), "{bytes:x?}");
    }
}

#[test]
fn the_automaton_has_a_state_for_every_distinct_rest_of_a_character() {
    // Pinned: a change to the tables or to how states are shared shows here.
    let automaton = Automaton::get();
    assert_eq!((automaton.len(), automaton.entries()), (346, 22_208));
}

#[test]
fn the_count_of_nodes_is_what_the_term_adds() {
    for steps in STEPS {
        let mut store = TermStore::new();
        let nodes = split_term_nodes(steps);
        let splitter = split_term(steps, &mut store, NodeLimit::nodes(nodes as u64)).unwrap();
        assert!(store.len() <= nodes, "{} nodes added, {nodes} counted", store.len());
        // The count counts every node once but for a few small ones.
        assert!(store.len() * 100 > nodes * 99, "{} nodes added, {nodes} counted", store.len());
        let before = store.len();
        split_term(steps, &mut store, NodeLimit::nodes(nodes as u64)).unwrap();
        assert_eq!(store.len(), before, "a second term of the same steps is the first");
        // The term is a normal form, finite, with the size of its tables.
        assert!(store.is_normal(splitter.term().term()));
    }
}

#[test]
fn a_splitter_whose_term_passes_the_limit_makes_nothing() {
    let nodes = split_term_nodes(&BOTH);
    let mut store = TermStore::new();
    let limit = NodeLimit::nodes(nodes as u64 - 1);
    assert_eq!(split_term(&BOTH, &mut store, limit).err(), Some(TooManyNodes { nodes, limit }));
    assert!(store.is_empty());
}

/// The characters at either end of every range of the tables, and those
/// just outside it.
fn edges() -> Vec<char> {
    let mut edges: Vec<char> = [LETTERS, NUMBERS, WHITE_SPACE, DIGITS]
        .iter()
        .flat_map(|table| table.iter())
        .flat_map(|&(first, last)| [first.saturating_sub(1), first, last, last + 1])
        .filter_map(char::from_u32)
        .collect();
    edges.sort_unstable();
    edges.dedup();
    edges
}

/// The pieces of `text` by `steps`, each as its bytes.
fn expected(steps: &[SplitStep], text: &str) -> Vec<Vec<u8>> {
    split(steps, text).into_iter().map(|piece| text.as_bytes()[piece].to_vec()).collect()
}

#[test]
fn the_term_cuts_the_edges_of_the_tables_as_the_split_does() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let splitter = split_term(&BOTH, library.store_mut(), DEFAULT_NODE_LIMIT).unwrap();
    let pieces = components.text.split.pieces().apply(&splitter, library.store_mut());
    // Every edge between a letter and a digit, and after a space before
    // white space: the pieces show its class and whether it is a digit.
    for chunk in edges().chunks(64) {
        let text: String =
            chunk.iter().flat_map(|&edge| ['a', edge, '1', ' ', edge, '\n']).collect();
        let applied = pieces.apply_to(text.clone(), library.store_mut());
        assert_eq!(library.evaluate(applied.term(), FUEL), Ok(expected(&BOTH, &text)), "{text:?}");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn the_term_cuts_random_text_as_the_split_does(text in text(), steps in 0..STEPS.len()) {
        let steps = STEPS[steps];
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let splitter = split_term(steps, library.store_mut(), DEFAULT_NODE_LIMIT).unwrap();
        let pieces = components.text.split.pieces().apply(&splitter, library.store_mut());
        let applied = pieces.apply_to(text.clone(), library.store_mut());
        prop_assert_eq!(library.evaluate(applied.term(), FUEL), Ok(expected(steps, &text)));
    }
}

#[test]
fn the_long_s_makes_a_contraction_in_the_term_and_its_first_byte_alone_does_not() {
    // `ſ` is the bytes C5 BF, and `Ł` is C5 81: the walk down the caseless
    // contractions takes every byte of a character, not only its first.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let steps = [SplitStep::Llama3];
    let splitter = split_term(&steps, library.store_mut(), DEFAULT_NODE_LIMIT).unwrap();
    let pieces = components.text.split.pieces().apply(&splitter, library.store_mut());
    for text in ["it'ſ", "'Łx", "IT'S"] {
        let applied = pieces.apply_to(text.to_owned(), library.store_mut());
        assert_eq!(library.evaluate(applied.term(), FUEL), Ok(expected(&steps, text)), "{text:?}");
    }
    assert_eq!(expected(&steps, "it'ſ"), [&b"it"[..], "'ſ".as_bytes()]);
    assert_eq!(expected(&steps, "'Łx"), ["'Łx".as_bytes()]);
}

#[test]
fn the_term_of_a_splitter_is_small_as_a_graph_and_large_as_a_tree() {
    // Pinned: the nodes the store holds, and the bits of the term written
    // out in binary lambda calculus, where every shared state is written
    // again wherever it is reached.
    let mut store = TermStore::new();
    let splitter = split_term(&BOTH, &mut store, DEFAULT_NODE_LIMIT).unwrap();
    let bits = lambda_syntax::blc::encoded_length(&store, splitter.term().term());
    assert_eq!((store.len(), bits), (11_442, 1_119_563_296));
}
