//! A digest of a term: a name for what a component or a value is, the
//! same in every store that holds it.

use std::fmt;

use lambda_term::traversal::{Folded, tabulate};
use lambda_term::{TermId, TermStore, TermTable};

/// 128 bits that name a term by its structure. Equal terms have equal
/// digests whatever store holds them; two different terms have the same
/// digest by chance only, about once in 2⁶⁴ pairs. It is not
/// cryptographic: it names terms that a run made, and guards against
/// mistakes, not against someone who sets out to forge one.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct Digest(u128);

impl Digest {
    /// The 128 bits.
    #[must_use]
    pub const fn get(self) -> u128 {
        self.0
    }

    /// The low 64 bits.
    const fn low(self) -> u64 {
        self.0 as u64
    }

    /// The high 64 bits.
    const fn high(self) -> u64 {
        (self.0 >> 64) as u64
    }
}

/// Thirty-two hexadecimal digits.
impl fmt::Display for Digest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:032x}", self.0)
    }
}

/// Digests the terms of a store, remembering the digest of every subterm
/// it has seen, so that terms which share subterms are digested in the
/// time of what they do not share. It belongs to one store at a time and
/// forgets what it knew when it is given another.
#[derive(Clone, Debug)]
pub struct Digester {
    table: TermTable<Digest>,
}

impl Default for Digester {
    fn default() -> Self {
        Self::new()
    }
}

impl Digester {
    /// A digester that has seen nothing.
    #[must_use]
    pub fn new() -> Self {
        Self { table: TermTable::new() }
    }

    /// The digest of `term`, one visit to each of its subterms not seen
    /// before, on an explicit stack.
    pub fn digest(&mut self, store: &TermStore, term: TermId) -> Digest {
        tabulate(store, term, &mut self.table, |_, folded| combine(folded))
    }
}

/// The digest of `term`, with a digester used once.
#[must_use]
pub fn digest(store: &TermStore, term: TermId) -> Digest {
    Digester::new().digest(store, term)
}

/// The seeds of the two halves.
const LOW_SEED: u64 = 0x243F_6A88_85A3_08D3;
const HIGH_SEED: u64 = 0x1319_8A2E_0370_7344;

/// One word mixed into a state: the finaliser of `SplitMix64` after an
/// exclusive or, so that every bit of the word reaches every bit of the
/// state.
const fn mix(state: u64, word: u64) -> u64 {
    let mut z = (state ^ word).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The digest of a node from its kind and the digests of its children,
/// each half mixing all of them, in order.
fn combine(folded: Folded<Digest>) -> Digest {
    let (kind, words) = match folded {
        Folded::Var(index) => (1, [u64::from(index.get()), 0, 0, 0]),
        Folded::Abs(body) => (2, [body.low(), body.high(), 0, 0]),
        Folded::App(function, argument) => {
            (3, [function.low(), function.high(), argument.low(), argument.high()])
        }
    };
    let half = |seed: u64| words.iter().fold(mix(seed, kind), |state, &word| mix(state, word));
    Digest((u128::from(half(HIGH_SEED)) << 64) | u128::from(half(LOW_SEED)))
}
