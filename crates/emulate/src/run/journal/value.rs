//! The values of a journal: every argument and result of an application as its
//! canonical term, written in binary lambda calculus or as its graph,
//! whichever is shorter, each kept once; a
//! list of signed numbers, such as a step's logits, kept packed instead, at
//! the width its widest number takes, and a list of floating-point numbers,
//! such as a row of an embedding, as the bits of each, and a Church
//! numeral, such as a row's index, as its count, each made its canonical
//! term when it is read; and a result that is replayed, known by
//! its digest alone and made again by reducing the application that gave it.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use lambda_library::typed::{Church, Float, List, Signed};
use lambda_library::{Encoding, Floating, Integer};
use lambda_syntax::blc::{self, Bits};
use lambda_syntax::graph::{self, ByteLimit, EncodingTooLong};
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

    /// The handle of place `index`: one read back from a journal file.
    ///
    /// # Panics
    ///
    /// Panics if `index` is 2³² or more, more values than a journal holds.
    pub(super) fn new(index: usize) -> Self {
        Self(u32::try_from(index).expect("fewer than 2^32 values"))
    }
}

/// A list of signed numbers, each in `width` bits of two's complement,
/// packed into words from the lowest bit up.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct PackedSigned {
    pub(super) width: u32,
    pub(super) count: usize,
    pub(super) words: Vec<u64>,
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

/// A list of floating-point numbers of one of the formats the models use,
/// binary16 of eight bits of precision (bfloat16), binary32 or binary64,
/// each kept as its bits, `precision + exponent` of them.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct PackedFloats {
    pub(super) precision: u32,
    pub(super) exponent: u32,
    pub(super) count: usize,
    pub(super) words: Vec<u64>,
}

/// The formats a list of floating-point numbers is packed in: precision
/// and exponent bits.
pub(super) const PACKED_FORMATS: [(u32, u32); 3] = [(8, 8), (24, 8), (53, 11)];

impl PackedFloats {
    /// `numbers`, packed.
    pub(crate) fn new<const P: usize, const W: usize>(numbers: &[Floating<P, W>]) -> Self {
        let (precision, exponent) = (P as u32, W as u32);
        let width = (precision + exponent) as usize;
        let mut words = vec![0_u64; (numbers.len() * width).div_ceil(64)];
        for (index, number) in numbers.iter().enumerate() {
            let bits = number.to_bits();
            let at = index * width;
            let (word, shift) = (at / 64, at % 64);
            words[word] |= bits << shift;
            if shift + width > 64 {
                words[word + 1] |= bits >> (64 - shift);
            }
        }
        Self { precision, exponent, count: numbers.len(), words }
    }

    /// The numbers.
    ///
    /// # Panics
    ///
    /// Panics if the list was packed in another format than `P` and `W`.
    fn numbers<const P: usize, const W: usize>(&self) -> Vec<Floating<P, W>> {
        assert_eq!((self.precision, self.exponent), (P as u32, W as u32), "the packed format");
        let width = (self.precision + self.exponent) as usize;
        let mask = if width == 64 { u64::MAX } else { (1_u64 << width) - 1 };
        (0..self.count)
            .map(|index| {
                let at = index * width;
                let (word, shift) = (at / 64, at % 64);
                let mut bits = self.words[word] >> shift;
                if shift + width > 64 {
                    bits |= self.words[word + 1] << (64 - shift);
                }
                Floating::from_bits(bits & mask).expect("the bits of a number of the format")
            })
            .collect()
    }

    /// The bits it keeps.
    pub(crate) fn bits(&self) -> u64 {
        self.count as u64 * u64::from(self.precision + self.exponent)
    }

    /// The term of the list, made in `store`.
    fn term(&self, store: &mut TermStore) -> TermId {
        match (self.precision, self.exponent) {
            (8, 8) => <List<Float<8, 8>>>::encode(&self.numbers::<8, 8>(), store).term(),
            (24, 8) => <List<Float<24, 8>>>::encode(&self.numbers::<24, 8>(), store).term(),
            (53, 11) => <List<Float<53, 11>>>::encode(&self.numbers::<53, 11>(), store).term(),
            format => unreachable!("a list is packed only in {PACKED_FORMATS:?}, not {format:?}"),
        }
    }
}

/// A list or a numeral kept packed.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Packed {
    /// Signed numbers.
    Signed(PackedSigned),
    /// Floating-point numbers.
    Floats(PackedFloats),
    /// A Church numeral, as its count: its term takes a node a unit, so a
    /// row's index into a vocabulary takes as many nodes as the index.
    Church(u64),
    /// A list of Church numerals, as their counts.
    Churches(Vec<u64>),
}

impl Packed {
    /// The bits it keeps.
    pub(crate) fn bits(&self) -> u64 {
        match self {
            Self::Signed(packed) => packed.bits(),
            Self::Floats(packed) => packed.bits(),
            Self::Church(_) => u64::BITS.into(),
            Self::Churches(counts) => u64::from(u64::BITS) * counts.len() as u64,
        }
    }

    /// The term of the list, made in `store`.
    fn term(&self, store: &mut TermStore) -> TermId {
        match self {
            Self::Signed(packed) => <List<Signed>>::encode(&packed.numbers(), store).term(),
            Self::Floats(packed) => packed.term(store),
            Self::Church(count) => Church::encode(count, store).term(),
            Self::Churches(counts) => <List<Church>>::encode(counts, store).term(),
        }
    }
}

/// How the term of a value is written.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) enum Written {
    /// In binary lambda calculus, as a tree: the shorter for a term that
    /// shares little, every node in a few bits.
    Tree(Bits),
    /// As its graph ([`graph`]): the shorter for a term that shares much,
    /// such as a page whose cells repeat a glyph, every distinct node in a
    /// few bytes.
    Graph(Vec<u8>),
}

impl Written {
    /// The shorter encoding of `term`, if it takes no more than `limit`
    /// bytes.
    fn shorter(store: &TermStore, term: TermId, limit: ByteLimit) -> Result<Self, EncodingTooLong> {
        // Both lengths are measured on the graph; the tree's saturates.
        let tree = blc::encoded_length(store, term).div_ceil(8);
        let graph = graph::encoded_length(store, term);
        let length = tree.min(graph);
        if length > limit.get() {
            return Err(EncodingTooLong { length, limit });
        }
        Ok(if tree <= graph {
            Self::Tree(blc::encode(store, term))
        } else {
            Self::Graph(graph::encode(store, term))
        })
    }

    /// The bits it takes.
    fn bits(&self) -> u64 {
        match self {
            Self::Tree(bits) => bits.len() as u64,
            Self::Graph(bytes) => 8 * bytes.len() as u64,
        }
    }

    /// The term, decoded into `store`.
    fn term(&self, store: &mut TermStore) -> TermId {
        const MADE: &str = "the encoding of a closed term the journal made";
        match self {
            Self::Tree(bits) => blc::decode(bits, store).expect(MADE),
            Self::Graph(bytes) => graph::decode(bytes, store).expect(MADE),
        }
    }
}

/// How a value is kept.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) enum Form {
    /// Its canonical term, written the shorter way, and the term's digest.
    Term {
        /// The digest.
        digest: TermDigest,
        /// The encoding.
        written: Written,
        /// The nodes of the graph.
        nodes: u64,
    },
    /// A list of numbers, packed; its term is made when it is read.
    Packed(Packed),
    /// A result made again when it is read, by reducing the application
    /// that gave it: its term's digest, and how large the term is.
    Replayed {
        /// The digest.
        digest: TermDigest,
        /// The nodes of the term's graph, not kept.
        nodes: u64,
        /// How many applications making it again reduces, its own among
        /// them.
        depth: u32,
    },
}

/// A value as its canonical term, from which it is made in any store:
/// written as a tree or as its graph, or a list of numbers packed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StoredValue {
    pub(super) form: Form,
    pub(super) producer: Option<EntryIndex>,
}

impl StoredValue {
    /// The bits it keeps: those of the term's encoding, or of the packed
    /// numbers.
    #[must_use]
    pub fn stored_bits(&self) -> u64 {
        match &self.form {
            Form::Term { written, .. } => written.bits(),
            Form::Packed(packed) => packed.bits(),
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
            Form::Term { .. } | Form::Packed(_) => 0,
            Form::Replayed { depth, .. } => *depth,
        }
    }

    /// The digest of the term.
    #[must_use]
    pub fn digest(&self) -> TermDigest {
        match &self.form {
            Form::Term { digest, .. } | Form::Replayed { digest, .. } => *digest,
            Form::Packed(packed) => {
                let mut store = TermStore::new();
                let term = packed.term(&mut store);
                Digester::new().digest(&store, term)
            }
        }
    }

    /// At most how many nodes the term takes in a store: the nodes of its
    /// graph, which a store that holds nothing else takes. Of a packed
    /// list, those its term takes in a store of its own, which it is made
    /// in to count them.
    #[must_use]
    pub fn nodes(&self) -> u64 {
        match &self.form {
            Form::Term { nodes, .. } | Form::Replayed { nodes, .. } => *nodes,
            Form::Packed(packed) => {
                let mut store = TermStore::new();
                packed.term(&mut store);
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
            Form::Term { written, .. } => Some(written.term(store)),
            Form::Packed(packed) => Some(packed.term(store)),
            Form::Replayed { .. } => None,
        }
    }
}

/// The values of a journal, each kept once: a term found by its digest, a
/// packed list by a hash of its words and then compared.
#[derive(Clone, Debug, Default)]
pub(crate) struct Values {
    pub(super) stored: Vec<StoredValue>,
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
        limit: ByteLimit,
    ) -> Result<ValueId, EncodingTooLong> {
        let digest = digester.digest(store, term);
        if let Some(&value) = self.by_digest.get(&digest) {
            return Ok(value);
        }
        let written = Written::shorter(store, term, limit)?;
        let nodes = distinct_nodes(store, term);
        let value = self.push(Form::Term { digest, written, nodes });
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
        let nodes = distinct_nodes(store, term);
        let value = self.push(Form::Replayed { digest, nodes, depth });
        self.by_digest.insert(digest, value);
        value
    }

    /// The place of the packed list `packed`, kept if it is new.
    pub(crate) fn intern_packed(&mut self, packed: Packed) -> ValueId {
        let mut hasher = DefaultHasher::new();
        packed.hash(&mut hasher);
        let hash = hasher.finish();
        let candidates = self.by_packed.get(&hash).map_or(&[][..], Vec::as_slice);
        for &candidate in candidates {
            if matches!(&self.stored[candidate.index()].form, Form::Packed(kept) if *kept == packed)
            {
                return candidate;
            }
        }
        let value = self.push(Form::Packed(packed));
        self.by_packed.entry(hash).or_default().push(value);
        value
    }

    /// The values `stored`, in order, each found by its digest or its
    /// words as if it had been interned: a journal's values read back.
    pub(super) fn from_stored(stored: Vec<StoredValue>) -> Self {
        let mut values = Self::default();
        for value in stored {
            let place =
                ValueId(u32::try_from(values.stored.len()).expect("fewer than 2^32 values"));
            match &value.form {
                Form::Term { digest, .. } | Form::Replayed { digest, .. } => {
                    values.by_digest.entry(*digest).or_insert(place);
                }
                Form::Packed(packed) => {
                    let mut hasher = DefaultHasher::new();
                    packed.hash(&mut hasher);
                    values.by_packed.entry(hasher.finish()).or_default().push(place);
                }
            }
            values.bits += value.stored_bits();
            values.stored.push(value);
        }
        values
    }

    /// The values, in order.
    pub(super) fn stored(&self) -> &[StoredValue] {
        &self.stored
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

/// The nodes of the graph of `term`.
fn distinct_nodes(store: &TermStore, term: TermId) -> u64 {
    lambda_term::analysis::measure(store, term).distinct_nodes as u64
}
