//! The values of a journal: every argument and result of an application as its
//! canonical term, written in binary lambda calculus, each kept once.

use std::collections::HashMap;

use lambda_syntax::blc::{self, BitLimit, Bits, EncodingTooLong};
use lambda_term::{Digester, TermDigest, TermId, TermStore};

use super::entry::EntryIndex;

/// Where a value is in its journal.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct ValueId(u32);

impl ValueId {
    /// The place, counted from zero in the order the values were first
    /// seen.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// A value as its canonical term: the term's digest and its encoding in
/// binary lambda calculus, from which it is decoded into any store.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StoredValue {
    digest: TermDigest,
    bits: Bits,
    producer: Option<EntryIndex>,
}

impl StoredValue {
    /// The digest of the term.
    #[must_use]
    pub const fn digest(&self) -> TermDigest {
        self.digest
    }

    /// The term in binary lambda calculus.
    #[must_use]
    pub const fn bits(&self) -> &Bits {
        &self.bits
    }

    /// At most how many nodes the term takes in a store: half its bits,
    /// as every node takes two bits or more. Exact for a term in which
    /// nothing is shared and every variable is the innermost.
    #[must_use]
    pub fn nodes(&self) -> u64 {
        self.bits.len() as u64 / 2
    }

    /// The first entry whose result this is, if one has it: where the
    /// value comes from when a later application reads it.
    #[must_use]
    pub const fn producer(&self) -> Option<EntryIndex> {
        self.producer
    }

    /// The term, decoded into `store`.
    ///
    /// # Panics
    ///
    /// Never for a value of a journal: its bits are the encoding of a
    /// closed term.
    pub fn term(&self, store: &mut TermStore) -> TermId {
        blc::decode(&self.bits, store).expect("the encoding of a closed term the journal made")
    }
}

/// The values of a journal, each kept once, found by digest.
#[derive(Clone, Debug, Default)]
pub(crate) struct Values {
    stored: Vec<StoredValue>,
    by_digest: HashMap<TermDigest, ValueId>,
    bits: u64,
}

impl Values {
    /// The place of the value `term` of `store`, kept if it is new and its
    /// encoding is no longer than `limit`.
    pub(crate) fn intern(
        &mut self,
        store: &TermStore,
        term: TermId,
        digester: &mut Digester,
        limit: BitLimit,
    ) -> Result<ValueId, EncodingTooLong> {
        let digest = digester.digest(store, term);
        if let Some(&value) = self.by_digest.get(&digest) {
            return Ok(value);
        }
        let bits = blc::encode_within(store, term, limit)?;
        let value = ValueId(u32::try_from(self.stored.len()).expect("fewer than 2^32 values"));
        self.bits += bits.len() as u64;
        self.stored.push(StoredValue { digest, bits, producer: None });
        self.by_digest.insert(digest, value);
        Ok(value)
    }

    /// Notes that `entry` made `value`, unless an entry before it did.
    pub(crate) fn produced(&mut self, value: ValueId, entry: EntryIndex) {
        let stored = &mut self.stored[value.index()];
        stored.producer.get_or_insert(entry);
    }

    /// The value at `value`.
    pub(crate) fn get(&self, value: ValueId) -> &StoredValue {
        &self.stored[value.index()]
    }

    /// How many values there are.
    pub(crate) fn len(&self) -> usize {
        self.stored.len()
    }

    /// The bits of all of them.
    pub(crate) const fn bits(&self) -> u64 {
        self.bits
    }
}
