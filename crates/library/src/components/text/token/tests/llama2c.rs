//! llama2.c's encoding, written again from its description, to pin that
//! the specification's one mechanism is llama2.c's.
//!
//! The algorithm is specified by the comments and the function `encode`
//! in `run.c` of Andrej Karpathy's llama2.c (MIT licence), and is
//! described there and here in words: every UTF-8 character of the text,
//! a byte with at most three continuation bytes after it, is looked up
//! among the strings of the vocabulary, and one that is not there becomes
//! one token for each of its bytes, the byte plus 3. Then, as long as the
//! strings of some two adjacent tokens, one after the other, are a string
//! of the vocabulary, the pair whose string has the highest score is
//! merged into that token, the first pair of equal scores. The space in
//! front and the token that starts a sequence are the caller's here, as
//! they are the specification's.
//!
//! This module is written from that description and not from the code,
//! and in another shape than the specification: strings, scores and a
//! search over every string, as llama2.c keeps its vocabulary.

use std::collections::HashMap;

use super::super::Entry;
use super::trainer::Trained;

/// A vocabulary as llama2.c keeps one: a string and a score for every
/// token.
pub(super) struct Llama2c {
    strings: Vec<Vec<u8>>,
    scores: Vec<f32>,
    tokens: HashMap<Vec<u8>, usize>,
}

impl Llama2c {
    /// The vocabulary the trainer made, as llama2.c's file would hold it:
    /// a byte entry as the string `<0x41>`.
    pub(super) fn from_trained(trained: &Trained) -> Self {
        let strings: Vec<Vec<u8>> = trained
            .vocabulary
            .entries()
            .iter()
            .map(|entry| match entry {
                Entry::Text { bytes, .. } | Entry::Special(bytes) => bytes.clone(),
                Entry::Byte(byte) => format!("<0x{byte:02X}>").into_bytes(),
            })
            .collect();
        let mut tokens = HashMap::new();
        for (token, string) in strings.iter().enumerate() {
            tokens.entry(string.clone()).or_insert(token);
        }
        Self { strings, scores: trained.scores.clone(), tokens }
    }

    /// The tokens of `text`.
    pub(super) fn encode(&self, text: &[u8]) -> Vec<usize> {
        let mut tokens = Vec::new();
        let mut character: Vec<u8> = Vec::new();
        for (position, &byte) in text.iter().enumerate() {
            character.push(byte);
            let next_continues = text.get(position + 1).is_some_and(|next| (next >> 6) == 0b10);
            if next_continues && character.len() < 4 {
                continue;
            }
            match self.tokens.get(&character) {
                Some(&token) => tokens.push(token),
                None => tokens.extend(character.iter().map(|&byte| usize::from(byte) + 3)),
            }
            character.clear();
        }
        loop {
            let mut best: Option<(f32, usize, usize)> = None;
            for position in 1..tokens.len() {
                let mut string = self.strings[tokens[position - 1]].clone();
                string.extend_from_slice(&self.strings[tokens[position]]);
                if let Some(&token) = self.tokens.get(&string) {
                    let score = self.scores[token];
                    if best.is_none_or(|(highest, _, _)| score > highest) {
                        best = Some((score, position - 1, token));
                    }
                }
            }
            match best {
                Some((_, position, token)) => {
                    tokens.splice(position..position + 2, [token]);
                }
                None => return tokens,
            }
        }
    }
}
