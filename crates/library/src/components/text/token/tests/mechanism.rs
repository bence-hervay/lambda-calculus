//! The specification against llama2.c's encoding and tiktoken's, each
//! written again from its description: one mechanism for both.

use std::collections::HashMap;

use super::super::specification::encode;
use super::super::{Entry, Rank, Shortcut, TokenId, Vocabulary};
use super::llama2c::Llama2c;
use super::samples;
use super::tiktoken;
use super::trainer::{PARAGRAPHS, train_on_bytes, train_on_characters, words};

fn numbers(tokens: &[TokenId]) -> Vec<usize> {
    tokens.iter().map(|token| token.index()).collect()
}

#[test]
fn the_specification_encodes_as_llama2c_does_with_ranks_from_its_scores() {
    for size in [300, 512] {
        let trained = train_on_characters(PARAGRAPHS.as_bytes(), size);
        let llama2c = Llama2c::from_trained(&trained);
        // The vocabulary again, ranked by nothing but llama2.c's scores.
        let ranks = Rank::dense_from_scores(&trained.scores).unwrap();
        let entries = trained
            .vocabulary
            .entries()
            .iter()
            .zip(ranks)
            .map(|(entry, rank)| match entry {
                Entry::Text { bytes, .. } => Entry::Text { bytes: bytes.clone(), rank },
                Entry::Byte(_) | Entry::Special(_) => entry.clone(),
            })
            .collect();
        let vocabulary =
            Vocabulary::new(entries, trained.vocabulary.start(), trained.vocabulary.shortcut())
                .unwrap();
        let mut inputs = samples();
        inputs.extend(vocabulary.entries().iter().map(|entry| entry.bytes().to_vec()));
        for input in &inputs {
            assert_eq!(numbers(&encode(&vocabulary, input)), llama2c.encode(input), "{input:?}");
        }
    }
}

#[test]
fn the_specification_encodes_as_tiktoken_does_piece_by_piece() {
    for size in [300, 1024] {
        let trained = train_on_bytes(PARAGRAPHS.as_bytes(), size, Shortcut::WholePiece);
        let ranks: HashMap<Vec<u8>, u32> = trained
            .vocabulary
            .entries()
            .iter()
            .map(|entry| match entry {
                Entry::Text { bytes, rank } => (bytes.clone(), rank.get()),
                Entry::Byte(_) | Entry::Special(_) => unreachable!("the trainer makes only texts"),
            })
            .collect();
        let mut pieces: Vec<Vec<u8>> = Vec::new();
        for sample in samples() {
            pieces.extend(words(&sample).into_iter().map(<[u8]>::to_vec));
            pieces.push(sample);
        }
        for piece in &pieces {
            let tokens: Vec<u32> =
                encode(&trained.vocabulary, piece).iter().map(|token| token.get()).collect();
            assert_eq!(tokens, tiktoken::encode(&ranks, piece), "{piece:?}");
        }
    }
}
