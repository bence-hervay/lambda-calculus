//! The memory the decoding of shared forms keeps from one decoding to the
//! next.

use rustc_hash::FxHashMap;

/// What decoding a machine's shared forms keeps between decodings, for
/// the next: the tables of its passes, with their spare capacity.
///
/// The tables grow with the pieces of the state a decoding writes, its
/// elements, and with the code it writes for them, and keep the room of
/// the largest decoding so far, the hash maps among them only while the
/// next decoding uses a good part of it. A constant, a closed term in
/// normal form, takes no room at all, whatever its size.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DecodingMemory {
    /// The pieces of the state the last decoding wrote: thunks, shared
    /// closed subterms, code and abstractions in their environments, and
    /// computations in progress.
    pub elements: u64,
    /// The bytes the tables take.
    pub bytes: u64,
}

/// The bytes a vector takes, its spare capacity included.
pub(super) fn vector_bytes<T>(vector: &Vec<T>) -> usize {
    vector.capacity() * size_of::<T>()
}

/// The bytes a hash map takes: a slot and a control byte for every bucket
/// its capacity needs, seven buckets of eight being usable.
pub(super) fn map_bytes<K, V>(map: &FxHashMap<K, V>) -> usize {
    let capacity = map.capacity();
    let buckets = match capacity {
        0 => 0,
        1..8 => (capacity + 1).next_power_of_two(),
        _ => (capacity * 8 / 7).next_power_of_two(),
    };
    buckets * (size_of::<(K, V)>() + 1)
}
