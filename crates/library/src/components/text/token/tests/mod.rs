//! Tests of vocabularies, ranks, merges lists, the specification and the
//! terms.

mod component;
mod encoding;
mod file;
mod listed;
mod llama2c;
mod mechanism;
mod merges;
mod rank;
mod scheme;
mod specification;
mod terms;
mod tiktoken;
mod trainer;
mod vocabulary;

use super::{Entry, Rank, Shortcut, Start, Vocabulary};

/// The 256 bytes as texts of their own, with their values as ranks, and
/// then `texts` with the ranks after them, in order.
fn bytes_and(texts: &[&[u8]]) -> Vec<Entry> {
    let mut entries: Vec<Entry> = (0..=u8::MAX)
        .map(|byte| Entry::Text { bytes: vec![byte], rank: Rank::new(u32::from(byte)) })
        .collect();
    for (rank, text) in (256..).zip(texts) {
        entries.push(Entry::Text { bytes: text.to_vec(), rank: Rank::new(rank) });
    }
    entries
}

/// A vocabulary that starts as bytes, of the 256 bytes and `texts`.
fn on_bytes(texts: &[&[u8]], shortcut: Shortcut) -> Vocabulary {
    Vocabulary::new(bytes_and(texts), Start::Bytes, shortcut).expect("a vocabulary")
}

/// Byte strings to encode: every paragraph and every line of the
/// paragraphs, every word, pieces of the text cut at random places, and
/// random bytes of every value, of lengths up to 64. The same every run.
fn samples() -> Vec<Vec<u8>> {
    let text = trainer::PARAGRAPHS.as_bytes();
    let mut samples: Vec<Vec<u8>> = vec![Vec::new(), text.to_vec()];
    samples
        .extend(trainer::PARAGRAPHS.split("\n\n").map(|paragraph| paragraph.as_bytes().to_vec()));
    samples.extend(trainer::words(text).into_iter().map(<[u8]>::to_vec));
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..300 {
        let length = (next() % 65) as usize;
        let first = (next() % (text.len() - 64) as u64) as usize;
        samples.push(text[first..first + length].to_vec());
        samples.push((0..length).map(|_| next().to_le_bytes()[0]).collect());
    }
    samples
}
