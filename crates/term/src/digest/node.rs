//! The digest of one node from the digests of its children.

use super::sip_hash::sip_hash_128;
use super::term_digest::TermDigest;
use crate::traversal::Folded;

/// The key: the first 32 hexadecimal digits of the fraction of π, a
/// constant chosen for having nothing up its sleeve. It is public, so it
/// keeps nothing secret.
const KEY: [u64; 2] = [0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344];

/// Rounds of `SipHash` for each word taken in.
const COMPRESSION_ROUNDS: usize = 2;

/// Rounds of `SipHash` for each half of the output.
const FINALIZATION_ROUNDS: usize = 4;

/// The digest of a node: the `SipHash` of its index, of its body's digest,
/// or of its function's digest followed by its argument's. The three are
/// 8, 16 and 32 bytes long, and `SipHash` takes the length in, so no two
/// different nodes hash the same message.
pub(super) fn node_digest(node: Folded<TermDigest>) -> TermDigest {
    let bits = match node {
        Folded::Var(index) => hash(&[u64::from(index.get())]),
        Folded::Abs(body) => hash(&[body.low(), body.high()]),
        Folded::App(function, argument) => {
            hash(&[function.low(), function.high(), argument.low(), argument.high()])
        }
    };
    TermDigest::new(bits)
}

fn hash(words: &[u64]) -> u128 {
    sip_hash_128::<COMPRESSION_ROUNDS, FINALIZATION_ROUNDS>(KEY, words)
}
