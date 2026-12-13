//! A digest of a term's structure, the same in every store and every run.

use std::fmt;

use lambda_term::traversal::{Folded, tabulate};
use lambda_term::{TermId, TermStore, TermTable};

/// A digest of a term: 128 bits made from its structure alone, de Bruijn
/// indices and all, so that equal terms in any two stores have equal
/// digests and a changed term, or a changed definition anywhere inside
/// it, has another. It is computed on the graph, every shared subterm
/// once, without recursion. It tells terms apart against accident, not
/// against an adversary: it is no cryptographic hash.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct TermDigest([u64; 2]);

impl TermDigest {
    /// The two halves, the first the high one.
    #[must_use]
    pub const fn halves(self) -> [u64; 2] {
        self.0
    }
}

impl fmt::Display for TermDigest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:016x}{:016x}", self.0[0], self.0[1])
    }
}

/// The digest of `term`, which must belong to `store`.
#[must_use]
pub fn term_digest(store: &TermStore, term: TermId) -> TermDigest {
    let mut table = TermTable::new();
    tabulate(store, term, &mut table, |_, node| {
        let lane = |half: usize| match node {
            Folded::Var(index) => combine(half, VAR, &[u64::from(index.get())]),
            Folded::Abs(body) => combine(half, ABS, &[body.0[half]]),
            Folded::App(function, argument) => {
                combine(half, APP, &[function.0[half], argument.0[half]])
            }
        };
        TermDigest([lane(0), lane(1)])
    })
}

/// The tags of the three shapes of node.
const VAR: u64 = 1;
const ABS: u64 = 2;
const APP: u64 = 3;

/// The seeds of the two halves, which make them two unrelated functions.
const SEEDS: [u64; 2] = [0x9e37_79b9_7f4a_7c15, 0xd1b5_4a32_d192_ed03];

/// A node's half of the digest from its tag and its children's halves,
/// each taken in order through a mixing function.
fn combine(half: usize, tag: u64, parts: &[u64]) -> u64 {
    let mut state = mix(SEEDS[half] ^ tag);
    for &part in parts {
        state = mix(state.rotate_left(23) ^ mix(part ^ SEEDS[1 - half]));
    }
    state
}

/// The finaliser of `SplitMix64`: every bit of the input moves about half
/// the bits of the output.
const fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
