//! How the cost of the components grows: in proportion to the tokens
//! decoded and the bytes started, as `n log n` with the `n` tokens
//! merged, and with the logarithm of the number of tokens in the
//! vocabulary, the bits of a token's number that its lookups walk. Every
//! workload makes the term of its vocabulary in the library's store, which
//! keeps one copy however often it is made.

use std::rc::Rc;

use lambda_reduce::MachineOptions;
use lambda_term::TermId;

use super::checks::characters_vocabulary;
use super::{Entry, Rank, Shortcut, Start, TokenId, Tokens, Vocabulary, vocabulary_term};
use crate::cost::NodeLimit;
use crate::cost::law::{Growth, Input, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::typed::{Byte, List, Token};

/// A pattern whose bits do not matter: only the size does.
const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// The longest run of `a` that [`doubling`] has a token for is `2^LONGEST`.
const LONGEST: u32 = 10;

/// The merge law merges `2^MERGED` tokens in all, in pieces of `2^k`.
const MERGED: u64 = 8;

/// The 256 bytes, each a text whose rank is its value, and after them the
/// runs of `a` of the lengths 2, 4, … `2^LONGEST`, each made of two of the
/// run before it and ranked after it: a run of `2^k` bytes `a` merges
/// into one token in `2^k − 1` merges, the shorter runs first.
fn doubling() -> Vocabulary {
    let mut entries: Vec<Entry> = (0..=u8::MAX)
        .map(|byte| Entry::Text { bytes: vec![byte], rank: Rank::new(u32::from(byte)) })
        .collect();
    for power in 1..=LONGEST {
        entries.push(Entry::Text { bytes: vec![b'a'; 1 << power], rank: Rank::new(255 + power) });
    }
    Vocabulary::new(entries, Start::Bytes, Shortcut::Never).expect("the runs make a vocabulary")
}

/// The token of the run of two bytes `a` in [`doubling`].
const PAIR_OF_A: TokenId = TokenId::new(256);

/// The vocabulary of `2^bits + 3` tokens: the 256 bytes, each a text whose
/// rank is its value; texts of two bytes other than `a`, as many as make
/// `2^bits` tokens, ranked after everything else; and the runs of `a` of
/// the lengths 2, 4 and 8, each made of two of the run before it. The
/// runs are the tokens whose numbers have `bits + 1` bits, which their
/// lookups walk, and every text of two bytes adds a pair to look among.
fn widened(bits: u64) -> Vocabulary {
    let mut entries: Vec<Entry> = (0..=u8::MAX)
        .map(|byte| Entry::Text { bytes: vec![byte], rank: Rank::new(u32::from(byte)) })
        .collect();
    let others = || (0..=u8::MAX).filter(|&byte| byte != b'a');
    let fillers = others().flat_map(|first| others().map(move |second| vec![first, second]));
    let count = (1 << bits) - entries.len();
    entries.extend(
        fillers
            .take(count)
            .zip(1000..)
            .map(|(bytes, rank)| Entry::Text { bytes, rank: Rank::new(rank) }),
    );
    for power in 1..=3 {
        entries.push(Entry::Text { bytes: vec![b'a'; 1 << power], rank: Rank::new(255 + power) });
    }
    Vocabulary::new(entries, Start::Bytes, Shortcut::Never).expect("the texts make a vocabulary")
}

/// The vocabularies of the laws in the number of tokens have `2^k + 3`
/// tokens for these `k`.
const WIDTHS: std::ops::RangeInclusive<u64> = 8..=13;

/// The term of `vocabulary` in the library's store.
fn tokenizer(library: &mut Library, vocabulary: Vocabulary) -> TermId {
    let nodes = vocabulary.term_nodes();
    vocabulary_term(&Rc::new(vocabulary), library.store_mut(), NodeLimit::nodes(nodes))
        .expect("the limit is the count")
        .term()
        .term()
}

/// The definition `name` of the standard library.
fn defined(library: &Library, name: &str) -> TermId {
    library.lookup(name).unwrap_or_else(|| panic!("{name} is defined"))
}

/// The size as a count of elements.
fn count(input: Input) -> usize {
    usize::try_from(input.size).expect("a size of a law is small")
}

/// The laws of the group.
pub(super) fn laws(tokens: &Tokens) -> Vec<Growth> {
    let decode = tokens.decode().term().term();
    let start = tokens.start().term().term();
    let merge = tokens.merge().term().term();
    let encode = tokens.encode().term().term();
    vec![
        // A token is looked up among the texts and its bytes are put in
        // front of the rest: 67 beta-steps a token of two bytes (74
        // without closed sharing).
        Growth {
            name: "token_decode doubling (k × aa)".into(),
            workload: Workload::new(move |library, input: Input| {
                let vocabulary = tokenizer(library, doubling());
                let tokens = vec![PAIR_OF_A; count(input)];
                let tokens = List::<Token>::encode(&tokens, library.store_mut()).term();
                library.store_mut().app_many(decode, [vocabulary, tokens])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 1..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 50..=84 },
        },
        // A byte is walked down the trie of what a text starts as: 67
        // beta-steps a byte, with closed sharing and without.
        Growth {
            name: "token_start doubling (k × a)".into(),
            workload: Workload::new(move |library, input: Input| {
                let vocabulary = tokenizer(library, doubling());
                let bytes = vec![b'a'; count(input)];
                let bytes = List::<Byte>::encode(&bytes, library.store_mut()).term();
                library.store_mut().app_many(start, [vocabulary, bytes])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 1..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 50..=84 },
        },
        // A character of two bytes: its first byte, and its second byte
        // seen to continue it, walked down the trie together: 200
        // beta-steps a character (214 without closed sharing).
        Growth {
            name: "token_start characters (k × é)".into(),
            workload: Workload::new(move |library, input: Input| {
                let vocabulary = tokenizer(library, characters_vocabulary());
                let bytes = "é".repeat(count(input)).into_bytes();
                let bytes = List::<Byte>::encode(&bytes, library.store_mut()).term();
                library.store_mut().app_many(start, [vocabulary, bytes])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 1..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 150..=250 },
        },
        // 2^8 tokens `a` in pieces of 2^k, each merged into one token:
        // every merge goes down a tree of depth k and back, so that the
        // pieces cost in all a number of beta-steps in proportion to k,
        // 68 500 to 84 800 per k from 3 to 8 (73 100 to 93 100 without
        // closed sharing). Net of building the tree and reading it, a merge
        // takes about 700 beta-steps among 8 tokens, 1 050 among 16, 1 400
        // among 32 and 1 750 among 64. The same merges written in the
        // imperative language of the control family, with a heap, a linked
        // list and a table of pairs in arrays, took 9 600, 14 100, 18 900
        // and 24 200 a merge, net of reading its arrays back: about
        // thirteen times as many.
        Growth {
            name: "map (token_merge doubling) (2^(8 − k) × (2^k × a))".into(),
            workload: Workload::new(move |library, input: Input| {
                let vocabulary = tokenizer(library, doubling());
                let map = defined(library, "map");
                let piece = vec![TokenId::new(u32::from(b'a')); 1 << input.size];
                let pieces = vec![piece; 1 << (MERGED - input.size)];
                let pieces = List::<List<Token>>::encode(&pieces, library.store_mut()).term();
                let store = library.store_mut();
                let merged = store.app(merge, vocabulary);
                store.app_many(map, [merged, pieces])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 3..=MERGED,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 60_000..=100_000 },
        },
        // A word of eight bytes `a`, encoded: looked for among the texts
        // that take the shortcut, which the doubling vocabulary has none
        // of, started, and merged in seven merges: 7 030 to 7 130
        // beta-steps a word (7 470 to 7 480 without closed sharing). It is
        // no exact polynomial with closed sharing.
        Growth {
            name: "map (token_encode doubling) (k × aaaaaaaa)".into(),
            workload: Workload::new(move |library, input: Input| {
                let vocabulary = tokenizer(library, doubling());
                let map = defined(library, "map");
                let words = vec![vec![b'a'; 8]; count(input)];
                let words = List::<List<Byte>>::encode(&words, library.store_mut()).term();
                let store = library.store_mut();
                let encoded = store.app(encode, vocabulary);
                store.app_many(map, [encoded, words])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 1..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 5_300..=9_000 },
        },
        // Eight tokens `aa` decoded among 2^k + 3 tokens: each is looked
        // up among the texts by the k + 1 bits of its number, at the same
        // few beta-steps a bit with closed sharing and without.
        Growth {
            name: "token_decode (2^k + 3 tokens) (8 × aa)".into(),
            workload: Workload::new(move |library, input: Input| {
                let vocabulary = tokenizer(library, widened(input.size));
                let pair = TokenId::new(1 << input.size);
                let tokens = List::<Token>::encode(&vec![pair; 8], library.store_mut()).term();
                library.store_mut().app_many(decode, [vocabulary, tokens])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: WIDTHS,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 24..=40 },
        },
        // A word of eight bytes `a` encoded among 2^k + 3 tokens: the
        // pairs of the runs it merges into are looked up by the k + 1 bits
        // of the left token and then of the right. The lookups are a small
        // part of the whole: a vocabulary twice as large adds less than
        // one beta-step in a hundred to the word.
        Growth {
            name: "token_encode (2^k + 3 tokens) aaaaaaaa".into(),
            workload: Workload::new(move |library, input: Input| {
                let vocabulary = tokenizer(library, widened(input.size));
                let word = List::<Byte>::encode(&vec![b'a'; 8], library.store_mut()).term();
                library.store_mut().app_many(encode, [vocabulary, word])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: WIDTHS,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 40..=66 },
        },
    ]
}
