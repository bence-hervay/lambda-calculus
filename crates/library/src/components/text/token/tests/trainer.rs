//! A small trainer of vocabularies, for the tests: byte-pair encoding as
//! it is usually taught. It is test code, not a component; the
//! vocabularies it makes stand in for the files of real models, which do
//! not go into the repository.
//!
//! The text is cut into words, a word beginning at every space. Every word
//! starts as tokens, as the vocabulary will start it; then, as long as the
//! vocabulary is smaller than asked for and two adjacent texts occur
//! anywhere, the pair that occurs most often (the least pair of token
//! numbers among equally frequent ones) becomes a merge. Its text is added
//! to the vocabulary, with the next rank, unless it is already there, and
//! every occurrence of the pair in every word is merged, from the left.

use std::collections::{HashMap, HashSet};

use super::super::specification;
use super::super::{Entry, Merge, Rank, Shortcut, Start, TokenId, Vocabulary};

/// The paragraphs the vocabularies are trained on: plain English, written
/// for these tests.
pub(super) const PARAGRAPHS: &str = include_str!("paragraphs.txt");

/// What the trainer made.
pub(super) struct Trained {
    /// The vocabulary.
    pub(super) vocabulary: Vocabulary,
    /// The merges it was made by, in the order they were made.
    pub(super) merges: Vec<Merge>,
    /// A score for every token, the higher the earlier it merges, as
    /// llama2.c's files have them: minus one less than the rank of a text,
    /// and zero for every other token.
    pub(super) scores: Vec<f32>,
}

/// The words of `text`: a word begins at every space, and at the start.
pub(super) fn words(text: &[u8]) -> Vec<&[u8]> {
    let mut words = Vec::new();
    let mut first = 0;
    for (position, &byte) in text.iter().enumerate() {
        if byte == b' ' && position > first {
            words.push(&text[first..position]);
            first = position;
        }
    }
    if first < text.len() {
        words.push(&text[first..]);
    }
    words
}

/// A vocabulary of `size` tokens, or fewer if the text runs out of pairs,
/// whose byte strings start as bytes: the 256 bytes, with ranks 0 to 255,
/// and then the texts of the merges, so that a text's rank is its token,
/// as in tiktoken.
pub(super) fn train_on_bytes(text: &[u8], size: usize, shortcut: Shortcut) -> Trained {
    let entries = (0..=u8::MAX)
        .map(|byte| Entry::Text { bytes: vec![byte], rank: Rank::new(u32::from(byte)) })
        .collect();
    train(text, size, entries, Start::Bytes, shortcut)
}

/// A vocabulary of `size` tokens, or fewer if the text runs out of pairs,
/// shaped like llama2.c's: three special tokens, the 256 bytes to fall
/// back to as tokens 3 to 258, the characters of the text in the order
/// they first occur, and then the texts of the merges.
pub(super) fn train_on_characters(text: &[u8], size: usize) -> Trained {
    let mut entries = vec![
        Entry::Special(b"<unk>".to_vec()),
        Entry::Special(b"\n<s>\n".to_vec()),
        Entry::Special(b"\n</s>\n".to_vec()),
    ];
    entries.extend((0..=u8::MAX).map(Entry::Byte));
    let mut rank = 0;
    let mut seen = HashSet::new();
    for character in characters(text) {
        if seen.insert(character) {
            entries.push(Entry::Text { bytes: character.to_vec(), rank: Rank::new(rank) });
            rank += 1;
        }
    }
    train(text, size, entries, Start::Characters, Shortcut::Never)
}

/// The characters of `text`, as a vocabulary that starts as characters
/// cuts it.
fn characters(text: &[u8]) -> Vec<&[u8]> {
    let mut characters = Vec::new();
    let mut first = 0;
    while first < text.len() {
        let mut end = first + 1;
        while end < text.len() && end - first < 4 && text[end] & 0b1100_0000 == 0b1000_0000 {
            end += 1;
        }
        characters.push(&text[first..end]);
        first = end;
    }
    characters
}

fn train(
    text: &[u8],
    size: usize,
    mut entries: Vec<Entry>,
    start: Start,
    shortcut: Shortcut,
) -> Trained {
    let mut next_rank = entries
        .iter()
        .filter_map(|entry| match entry {
            Entry::Text { rank, .. } => Some(rank.get() + 1),
            Entry::Byte(_) | Entry::Special(_) => None,
        })
        .max()
        .unwrap_or(0);
    let first = Vocabulary::new(entries.clone(), start, shortcut)
        .expect("the first entries make a vocabulary");
    let mut frequencies: HashMap<&[u8], usize> = HashMap::new();
    for word in words(text) {
        *frequencies.entry(word).or_default() += 1;
    }
    let mut segmented: Vec<(Vec<TokenId>, usize)> = frequencies
        .into_iter()
        .map(|(word, count)| (specification::start(&first, word), count))
        .collect();
    segmented.sort();
    let mut texts: HashMap<Vec<u8>, TokenId> = HashMap::new();
    for (index, entry) in entries.iter().enumerate() {
        if let Entry::Text { bytes, .. } = entry {
            texts.insert(bytes.clone(), TokenId::from_index(index).expect("few entries"));
        }
    }
    let mut merges = Vec::new();
    while entries.len() < size {
        let mut counts: HashMap<(TokenId, TokenId), usize> = HashMap::new();
        for (word, count) in &segmented {
            for window in word.windows(2) {
                let is_text = |token: TokenId| matches!(entries[token.index()], Entry::Text { .. });
                if is_text(window[0]) && is_text(window[1]) {
                    *counts.entry((window[0], window[1])).or_default() += count;
                }
            }
        }
        let best = counts.into_iter().max_by(|(first, first_count), (second, second_count)| {
            first_count.cmp(second_count).then_with(|| second.cmp(first))
        });
        let Some(((left, right), _)) = best else {
            break;
        };
        let left_bytes = entries[left.index()].bytes().to_vec();
        let right_bytes = entries[right.index()].bytes().to_vec();
        let both = [left_bytes.as_slice(), right_bytes.as_slice()].concat();
        let made = match texts.get(&both) {
            Some(&made) => made,
            None => {
                let made = TokenId::from_index(entries.len()).expect("few entries");
                entries.push(Entry::Text { bytes: both.clone(), rank: Rank::new(next_rank) });
                next_rank += 1;
                texts.insert(both, made);
                made
            }
        };
        merges.push(Merge { left: left_bytes, right: right_bytes });
        for (word, _) in &mut segmented {
            let mut merged = Vec::with_capacity(word.len());
            let mut position = 0;
            while position < word.len() {
                if position + 1 < word.len()
                    && word[position] == left
                    && word[position + 1] == right
                {
                    merged.push(made);
                    position += 2;
                } else {
                    merged.push(word[position]);
                    position += 1;
                }
            }
            *word = merged;
        }
    }
    let scores = entries
        .iter()
        .map(|entry| match entry {
            Entry::Text { rank, .. } => -1.0 - rank.get() as f32,
            Entry::Byte(_) | Entry::Special(_) => 0.0,
        })
        .collect();
    let vocabulary =
        Vocabulary::new(entries, start, shortcut).expect("the trainer makes vocabularies");
    Trained { vocabulary, merges, scores }
}
