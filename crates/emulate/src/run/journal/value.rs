//! The values of a journal: every argument and result of an application as its
//! canonical term, written in binary lambda calculus, each kept once; a
//! list of signed numbers, such as a step's logits, kept packed instead, at
//! the width its widest number takes, and made its canonical term when it
//! is read; and a result that is replayed, known by its digest alone and
//! made again by reducing the application that gave it.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use lambda_library::typed::{List, Signed};
use lambda_library::{Encoding, Integer};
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

/// A list of signed numbers, each in `width` bits of two's complement,
/// packed into words from the lowest bit up.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct PackedSigned {
    width: u32,
    count: usize,
    words: Vec<u64>,
}

impl PackedSigned {
    /// `numbers` packed, unless one of them is wider than 64 bits.
    pub(crate) fn new(numbers: &[Integer]) -> Option<Self> {
        let numbers: Vec<i64> =
            numbers.iter().map(|number| i64::try_from(number).ok()).collect::<Option<_>>()?;
        // The bits a number takes besides its sign, and one for the sign.
        let width = numbers
            .iter()
            .map(|&number| 64 - (number ^ (number >> 63)).leading_zeros() + 1)
            .max()
            .unwrap_or(1);
        let mut words = vec![0_u64; (numbers.len() * width as usize).div_ceil(64)];
        let mask = if width == 64 { u64::MAX } else { (1_u64 << width) - 1 };
        for (index, &number) in numbers.iter().enumerate() {
            let bits = u64::from_ne_bytes(number.to_ne_bytes()) & mask;
            let at = index * width as usize;
            let (word, shift) = (at / 64, at % 64);
            words[word] |= bits << shift;
            if shift + width as usize > 64 {
                words[word + 1] |= bits >> (64 - shift);
            }
        }
        Some(Self { width, count: numbers.len(), words })
    }

    /// The numbers.
    pub(crate) fn numbers(&self) -> Vec<Integer> {
        let width = self.width as usize;
        let mask = if width == 64 { u64::MAX } else { (1_u64 << width) - 1 };
        (0..self.count)
            .map(|index| {
                let at = index * width;
                let (word, shift) = (at / 64, at % 64);
                let mut bits = self.words[word] >> shift;
                if shift + width > 64 {
                    bits |= self.words[word + 1] << (64 - shift);
                }
                // Sign-extended from the width.
                let number = i64::from_ne_bytes(((bits & mask) << (64 - width)).to_ne_bytes())
                    >> (64 - width);
                Integer::from(number)
            })
            .collect()
    }

    /// The bits it keeps.
    pub(crate) fn bits(&self) -> u64 {
        self.count as u64 * u64::from(self.width)
    }
}

/// How a value is kept.
#[derive(Clone, PartialEq, Eq, Debug)]
enum Form {
    /// Its canonical term in binary lambda calculus, and the term's digest.
    Term {
        /// The digest.
        digest: TermDigest,
        /// The encoding.
        bits: Bits,
    },
    /// A list of signed numbers, packed; its term is made when it is read.
    Signed(PackedSigned),
    /// A result made again when it is read, by reducing the application
    /// that gave it: its term's digest, and how long the term is.
    Replayed {
        /// The digest.
        digest: TermDigest,
        /// The bits of the term in binary lambda calculus, not kept.
        length: u64,
        /// How many applications making it again reduces, its own among
        /// them.
        depth: u32,
    },
}

/// A value as its canonical term, from which it is made in any store:
/// written in binary lambda calculus, or a list of signed numbers packed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StoredValue {
    form: Form,
    producer: Option<EntryIndex>,
}

impl StoredValue {
    /// The bits it keeps: those of the term in binary lambda calculus, or
    /// of the packed numbers.
    #[must_use]
    pub fn stored_bits(&self) -> u64 {
        match &self.form {
            Form::Term { bits, .. } => bits.len() as u64,
            Form::Signed(packed) => packed.bits(),
            Form::Replayed { .. } => 0,
        }
    }

    /// How many applications making the value again reduces: none for a
    /// value the journal keeps, and for a replayed one its producer and
    /// those that made the replayed values it was applied to, no more
    /// than the journal's [`ReplayDepth`](super::ReplayDepth).
    #[must_use]
    pub const fn replays(&self) -> u32 {
        match &self.form {
            Form::Term { .. } | Form::Signed(_) => 0,
            Form::Replayed { depth, .. } => *depth,
        }
    }

    /// The digest of the term.
    #[must_use]
    pub fn digest(&self) -> TermDigest {
        match &self.form {
            Form::Term { digest, .. } | Form::Replayed { digest, .. } => *digest,
            Form::Signed(packed) => {
                let mut store = TermStore::new();
                let term = signed_term(packed, &mut store);
                Digester::new().digest(&store, term)
            }
        }
    }

    /// At most how many nodes the term takes in a store. Of a term kept in
    /// binary lambda calculus, half its bits, as every node takes two bits
    /// or more: exact for a term in which nothing is shared and every
    /// variable is the innermost. Of a packed list, the nodes its term
    /// takes in a store of its own, which it is made in to count them. Of
    /// a replayed value, half the bits its term would take.
    #[must_use]
    pub fn nodes(&self) -> u64 {
        match &self.form {
            Form::Term { bits, .. } => bits.len() as u64 / 2,
            Form::Replayed { length, .. } => length / 2,
            Form::Signed(packed) => {
                let mut store = TermStore::new();
                signed_term(packed, &mut store);
                store.len() as u64
            }
        }
    }

    /// The first entry whose result this is, if one has it: where the
    /// value comes from when a later application reads it.
    #[must_use]
    pub const fn producer(&self) -> Option<EntryIndex> {
        self.producer
    }

    /// The term of a value the journal keeps, decoded into `store`; none
    /// of a replayed value, which only reducing its producer again makes
    /// ([`Unpacker::value_term`](super::Unpacker::value_term) makes either).
    pub fn term(&self, store: &mut TermStore) -> Option<TermId> {
        match &self.form {
            Form::Term { bits, .. } => Some(
                blc::decode(bits, store).expect("the encoding of a closed term the journal made"),
            ),
            Form::Signed(packed) => Some(signed_term(packed, store)),
            Form::Replayed { .. } => None,
        }
    }
}

/// The canonical term of the packed list `packed`, made in `store`.
fn signed_term(packed: &PackedSigned, store: &mut TermStore) -> TermId {
    <List<Signed>>::encode(&packed.numbers(), store).term()
}

/// The values of a journal, each kept once: a term found by its digest, a
/// packed list by a hash of its words and then compared.
#[derive(Clone, Debug, Default)]
pub(crate) struct Values {
    stored: Vec<StoredValue>,
    by_digest: HashMap<TermDigest, ValueId>,
    by_packed: HashMap<u64, Vec<ValueId>>,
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
        let value = self.push(Form::Term { digest, bits });
        self.by_digest.insert(digest, value);
        Ok(value)
    }

    /// The place of the value `term` of `store`, known by its digest and
    /// not kept if it is new: a result that `depth` applications make
    /// again.
    pub(crate) fn intern_replayed(
        &mut self,
        store: &TermStore,
        term: TermId,
        digester: &mut Digester,
        depth: u32,
    ) -> ValueId {
        let digest = digester.digest(store, term);
        if let Some(&value) = self.by_digest.get(&digest) {
            return value;
        }
        let length = blc::encoded_length(store, term);
        let value = self.push(Form::Replayed { digest, length, depth });
        self.by_digest.insert(digest, value);
        value
    }

    /// The place of the packed list `packed`, kept if it is new.
    pub(crate) fn intern_packed(&mut self, packed: PackedSigned) -> ValueId {
        let mut hasher = DefaultHasher::new();
        packed.hash(&mut hasher);
        let hash = hasher.finish();
        let candidates = self.by_packed.get(&hash).map_or(&[][..], Vec::as_slice);
        for &candidate in candidates {
            if self.stored[candidate.index()].form == Form::Signed(packed.clone()) {
                return candidate;
            }
        }
        let value = self.push(Form::Signed(packed));
        self.by_packed.entry(hash).or_default().push(value);
        value
    }

    /// `form` kept as a new value.
    fn push(&mut self, form: Form) -> ValueId {
        let value = ValueId(u32::try_from(self.stored.len()).expect("fewer than 2^32 values"));
        self.stored.push(StoredValue { form, producer: None });
        self.bits += self.stored[value.index()].stored_bits();
        value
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
