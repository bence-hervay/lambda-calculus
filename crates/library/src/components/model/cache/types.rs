//! The values of the cache group: the cache of one group of heads, and the
//! weights of a group of query heads that share a key and a value.

use lambda_term::{TermId, TermStore};

use crate::components::model::record::Record;
use crate::encoding::{DecodeError, Encoding, Found};
use crate::number::Integer;
use crate::reference::{Sampled, Specified};
use crate::typed::{
    Fixed, List, Matrix, Pair, Signature, SignatureArgument, TermType, Typed, Vector,
};

/// The cache of one group of heads with keys and values of width `K`, as
/// numbers of scale `S`. The term is the [`Pair`] of the keys and the
/// values, each a [`List`] of vectors, the oldest position first, and the
/// native value is a [`KeyValues`].
pub struct KeyValueCache<const S: usize, const K: usize>(());

/// The keys and the values of the positions a group of heads has read, the
/// oldest first: as many of one as of the other.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct KeyValues<const K: usize> {
    keys: Vec<[Integer; K]>,
    values: Vec<[Integer; K]>,
}

impl<const K: usize> KeyValues<K> {
    /// The cache of no positions.
    #[must_use]
    pub const fn new() -> Self {
        Self { keys: Vec::new(), values: Vec::new() }
    }

    /// The cache of the positions whose keys and values these are, or none
    /// if there are not as many of one as of the other.
    #[must_use]
    pub fn of(keys: Vec<[Integer; K]>, values: Vec<[Integer; K]>) -> Option<Self> {
        (keys.len() == values.len()).then_some(Self { keys, values })
    }

    /// The cache with one more position.
    pub fn push(&mut self, key: [Integer; K], value: [Integer; K]) {
        self.keys.push(key);
        self.values.push(value);
    }

    /// The keys, the oldest first.
    #[must_use]
    pub fn keys(&self) -> &[[Integer; K]] {
        &self.keys
    }

    /// The values, the oldest first.
    #[must_use]
    pub fn values(&self) -> &[[Integer; K]] {
        &self.values
    }

    /// The number of positions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Whether no position has been read.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

/// The type of the keys or of the values of a cache.
type Entries<const S: usize, const K: usize> = List<Vector<Fixed<S>, K>>;

impl<const S: usize, const K: usize> TermType for KeyValueCache<S, K> {
    type Value = KeyValues<K>;

    fn signature() -> Signature {
        Signature::data(
            "KeyValueCache",
            [SignatureArgument::Size(S as u64), SignatureArgument::Size(K as u64)],
        )
    }
}

/// `λs. s keys values`, the pair of the two lists.
impl<const S: usize, const K: usize> Encoding for KeyValueCache<S, K> {
    fn encode(value: &KeyValues<K>, store: &mut TermStore) -> Typed<Self> {
        let pair = (value.keys.clone(), value.values.clone());
        Typed::assume(<Pair<Entries<S, K>, Entries<S, K>>>::encode(&pair, store).term())
    }

    fn decode(store: &TermStore, term: TermId) -> Result<KeyValues<K>, DecodeError> {
        let (keys, values) = <Pair<Entries<S, K>, Entries<S, K>>>::decode(store, term)?;
        let found = Found::Length { expected: keys.len() as u64, found: values.len() as u64 };
        KeyValues::of(keys, values).ok_or_else(|| DecodeError::new(Self::signature(), found, term))
    }
}

/// The caches of no, one and two positions, from the samples of vectors.
impl<const S: usize, const K: usize> Sampled for KeyValueCache<S, K> {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let vectors: Vec<[Integer; K]> = <Vector<Fixed<S>, K>>::samples(store)
            .iter()
            .filter_map(|sample| sample.reference().ok().cloned())
            .collect();
        let count = vectors.len();
        let mut caches = vec![KeyValues::new()];
        if count > 0 {
            let at = |position: usize| vectors[position % count].clone();
            caches.push(KeyValues { keys: vec![at(0)], values: vec![at(1)] });
            caches.push(KeyValues { keys: vec![at(1), at(2)], values: vec![at(2), at(0)] });
        }
        caches.into_iter().map(|cache| Specified::value(cache, store)).collect()
    }
}

/// One query head of a group: a term `λh. h query output`, the native
/// value a [`QueryWeights`].
pub struct QueryHead<const S: usize, const D: usize, const K: usize>(());

/// The weights of one query head of a group: the matrix that makes its
/// query of width `K` from a position of width `D`, and its output
/// projection back to width `D`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct QueryWeights<const D: usize, const K: usize> {
    /// Row `k` makes entry `k` of the query.
    pub query: [[Integer; D]; K],
    /// Row `d` makes entry `d` of what the head adds to the position.
    pub output: [[Integer; K]; D],
}

/// A group of query heads that share one key and one value, as several
/// heads of a model with grouped keys and values do: a term `λg. g key
/// value heads`, the native value a [`GroupWeights`].
pub struct Group<const S: usize, const D: usize, const K: usize>(());

/// The weights of a group of query heads: the key and the value they share
/// and the heads.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GroupWeights<const D: usize, const K: usize> {
    /// Row `k` makes entry `k` of the key.
    pub key: [[Integer; D]; K],
    /// Row `k` makes entry `k` of the value.
    pub value: [[Integer; D]; K],
    /// The query heads.
    pub heads: Vec<QueryWeights<D, K>>,
}

impl<const S: usize, const D: usize, const K: usize> TermType for QueryHead<S, D, K> {
    type Value = QueryWeights<D, K>;

    fn signature() -> Signature {
        Signature::data("QueryHead", sizes::<S, D, K>())
    }
}

impl<const S: usize, const D: usize, const K: usize> TermType for Group<S, D, K> {
    type Value = GroupWeights<D, K>;

    fn signature() -> Signature {
        Signature::data("Group", sizes::<S, D, K>())
    }
}

/// The sizes a query head and a group are typed by.
fn sizes<const S: usize, const D: usize, const K: usize>() -> [SignatureArgument; 3] {
    [S, D, K].map(|size| SignatureArgument::Size(size as u64))
}

/// A query head is a record of its two matrices.
const QUERY_HEAD: Record<2> = Record::new("query head");

/// A group is a record of its key, its value and its heads.
const GROUP: Record<3> = Record::new("group");

impl<const S: usize, const D: usize, const K: usize> Encoding for QueryHead<S, D, K> {
    fn encode(value: &QueryWeights<D, K>, store: &mut TermStore) -> Typed<Self> {
        let query = <Matrix<Fixed<S>, K, D>>::encode(&value.query, store).term();
        let output = <Matrix<Fixed<S>, D, K>>::encode(&value.output, store).term();
        Typed::assume(QUERY_HEAD.construct([query, output], store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<QueryWeights<D, K>, DecodeError> {
        let fields = QUERY_HEAD.fields(store, term, Self::signature())?;
        Ok(QueryWeights {
            query: QUERY_HEAD.field::<Matrix<Fixed<S>, K, D>>(store, &fields, 0)?,
            output: QUERY_HEAD.field::<Matrix<Fixed<S>, D, K>>(store, &fields, 1)?,
        })
    }
}

impl<const S: usize, const D: usize, const K: usize> Encoding for Group<S, D, K> {
    fn encode(value: &GroupWeights<D, K>, store: &mut TermStore) -> Typed<Self> {
        let key = <Matrix<Fixed<S>, K, D>>::encode(&value.key, store).term();
        let projected = <Matrix<Fixed<S>, K, D>>::encode(&value.value, store).term();
        let heads = <List<QueryHead<S, D, K>>>::encode(&value.heads, store).term();
        Typed::assume(GROUP.construct([key, projected, heads], store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<GroupWeights<D, K>, DecodeError> {
        let fields = GROUP.fields(store, term, Self::signature())?;
        Ok(GroupWeights {
            key: GROUP.field::<Matrix<Fixed<S>, K, D>>(store, &fields, 0)?,
            value: GROUP.field::<Matrix<Fixed<S>, K, D>>(store, &fields, 1)?,
            heads: GROUP.field::<List<QueryHead<S, D, K>>>(store, &fields, 2)?,
        })
    }
}

/// Up to three query heads, each taking its matrices from the samples of
/// their types starting at a different place.
impl<const S: usize, const D: usize, const K: usize> Sampled for QueryHead<S, D, K> {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let projections = <Matrix<Fixed<S>, K, D>>::samples(store);
        let outputs = <Matrix<Fixed<S>, D, K>>::samples(store);
        let count = projections.len().min(outputs.len()).min(3);
        (0..count)
            .filter_map(|start| {
                let query = projections[start].reference().ok()?.clone();
                let output = outputs[(start + 1) % count].reference().ok()?.clone();
                Some(Specified::value(QueryWeights { query, output }, store))
            })
            .collect()
    }
}

/// Groups of no, one and two query heads, the key and the value taken from
/// the samples of their type at different places.
impl<const S: usize, const D: usize, const K: usize> Sampled for Group<S, D, K> {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let projections = <Matrix<Fixed<S>, K, D>>::samples(store);
        let heads: Vec<QueryWeights<D, K>> = <QueryHead<S, D, K>>::samples(store)
            .iter()
            .filter_map(|sample| sample.reference().ok().cloned())
            .collect();
        let count = projections.len().min(3);
        (0..count)
            .filter_map(|start| {
                let key = projections[start].reference().ok()?.clone();
                let value = projections[(start + 1) % count].reference().ok()?.clone();
                let heads = heads.iter().cycle().skip(start).take(start).cloned().collect();
                Some(Specified::value(GroupWeights { key, value, heads }, store))
            })
            .collect()
    }
}
