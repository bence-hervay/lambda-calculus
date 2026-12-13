//! The terms of vocabularies, and the components against the
//! specification.

use std::rc::Rc;

use lambda_reduce::Fuel;
use lambda_term::{NodeLimit, TermStore};

use super::super::checks::{bytes_vocabulary, characters_vocabulary};
use super::super::{Shortcut, TooManyNodes, Vocabulary, specification, vocabulary_term};
use super::samples;
use super::trainer::{PARAGRAPHS, train_on_bytes, train_on_characters};
use crate::StandardLibrary;
use crate::cost::DEFAULT_NODE_LIMIT;

/// Enough for a sample of 64 bytes, and for the paragraphs, on every
/// vocabulary here.
const FUEL: Fuel = Fuel::steps(50_000_000);

/// Vocabularies trained on the paragraphs: on characters, as llama2.c's
/// are, and on bytes with the shortcut and without.
fn trained() -> [Rc<Vocabulary>; 3] {
    let text = PARAGRAPHS.as_bytes();
    [
        Rc::new(train_on_characters(text, 512).vocabulary),
        Rc::new(train_on_bytes(text, 400, Shortcut::WholePiece).vocabulary),
        Rc::new(train_on_bytes(text, 400, Shortcut::Never).vocabulary),
    ]
}

#[test]
fn the_count_of_nodes_bounds_the_nodes_the_term_adds() {
    let mut vocabularies: Vec<Rc<Vocabulary>> = trained().into();
    vocabularies.push(Rc::new(bytes_vocabulary()));
    vocabularies.push(Rc::new(characters_vocabulary()));
    for vocabulary in vocabularies {
        let mut store = TermStore::new();
        let nodes = vocabulary.term_nodes();
        vocabulary_term(&vocabulary, &mut store, NodeLimit::nodes(nodes as u64)).unwrap();
        assert!(store.len() <= nodes, "{} nodes added, {nodes} counted", store.len());
        // Most of what the count counts is made once.
        assert!(store.len() * 3 > nodes * 2, "{} nodes added, {nodes} counted", store.len());
        let before = store.len();
        vocabulary_term(&vocabulary, &mut store, NodeLimit::nodes(nodes as u64)).unwrap();
        assert_eq!(store.len(), before, "a second term of the same vocabulary is the first");
    }
}

#[test]
fn a_vocabulary_whose_term_passes_the_limit_makes_nothing() {
    let vocabulary = Rc::new(characters_vocabulary());
    let nodes = vocabulary.term_nodes();
    let mut store = TermStore::new();
    let limit = NodeLimit::nodes(nodes as u64 - 1);
    let error = vocabulary_term(&vocabulary, &mut store, limit).err();
    assert_eq!(error, Some(TooManyNodes { nodes, limit }));
    assert!(store.is_empty());
    assert_eq!(
        error.unwrap().to_string(),
        format!(
            "the term of the vocabulary takes up to {nodes} nodes, more than the limit of {}",
            nodes - 1
        )
    );
}

#[test]
fn the_terms_encode_and_decode_as_the_specification_does_with_trained_vocabularies() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let tokens = components.text.token;
    let inputs = samples();
    for vocabulary in trained() {
        let tokenizer =
            vocabulary_term(&vocabulary, library.store_mut(), DEFAULT_NODE_LIMIT).unwrap();
        let encode = tokens.encode().apply(&tokenizer, library.store_mut());
        let decode = tokens.decode().apply(&tokenizer, library.store_mut());
        // Every word, a few paragraphs, and one in five of the pieces and
        // random strings.
        for input in inputs.iter().step_by(5).chain(&inputs[..6]) {
            let expected = specification::encode(&vocabulary, input);
            let encoded = encode.apply_to(input.clone(), library.store_mut());
            assert_eq!(library.evaluate(encoded.term(), FUEL), Ok(expected.clone()), "{input:?}");
            let decoded = decode.apply_to(expected, library.store_mut());
            assert_eq!(library.evaluate(decoded.term(), FUEL), Ok(input.clone()), "{input:?}");
        }
    }
}

#[test]
fn the_stages_are_the_specification_s_stages_with_trained_vocabularies() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let tokens = components.text.token;
    let inputs = samples();
    for vocabulary in trained() {
        let tokenizer =
            vocabulary_term(&vocabulary, library.store_mut(), DEFAULT_NODE_LIMIT).unwrap();
        let start = tokens.start().apply(&tokenizer, library.store_mut());
        let merge = tokens.merge().apply(&tokenizer, library.store_mut());
        for input in inputs.iter().skip(2).step_by(7) {
            let started = specification::start(&vocabulary, input);
            let term = start.apply_to(input.clone(), library.store_mut());
            assert_eq!(library.evaluate(term.term(), FUEL), Ok(started.clone()), "{input:?}");
            let merged = specification::merge(&vocabulary, started.clone());
            let term = merge.apply_to(started, library.store_mut());
            assert_eq!(library.evaluate(term.term(), FUEL), Ok(merged), "{input:?}");
        }
    }
}
