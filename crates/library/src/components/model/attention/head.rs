//! The weights of one head as a value: a marker, its native value and the
//! encoding between them.

use lambda_term::{TermId, TermStore};

use crate::components::model::record::Record;
use crate::encoding::{DecodeError, Encoding};
use crate::number::Integer;
use crate::reference::{Sampled, Specified};
use crate::typed::{Fixed, Matrix, Signature, SignatureArgument, TermType, Typed};

/// The weights of one head of attention on positions of width `D`, with
/// queries, keys and values of width `K`, as numbers of scale `S`
/// ([`Fixed`]). The term is `λh. h query key value output`, the four
/// matrices in the order of [`HeadWeights`]' fields, and the native value
/// is a [`HeadWeights`].
pub struct Head<const S: usize, const D: usize, const K: usize>(());

/// The weights of one head: the matrices that project a position of width
/// `D` to its query, its key and its value, of width `K`, and the output
/// projection that takes what a position receives, of width `K`, back to
/// width `D`. Entries count units of the scale of the [`Head`] they are
/// the value of. The heads of a layer each have their own output
/// projection: together they are the projection of the heads' outputs
/// side by side, a matrix of `D` rows and `K` columns a head.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HeadWeights<const D: usize, const K: usize> {
    /// Row `k` makes entry `k` of a query.
    pub query: [[Integer; D]; K],
    /// Row `k` makes entry `k` of a key.
    pub key: [[Integer; D]; K],
    /// Row `k` makes entry `k` of a value.
    pub value: [[Integer; D]; K],
    /// Row `d` makes entry `d` of what the head adds to a position.
    pub output: [[Integer; K]; D],
}

impl<const S: usize, const D: usize, const K: usize> TermType for Head<S, D, K> {
    type Value = HeadWeights<D, K>;

    fn signature() -> Signature {
        Signature::data(
            "Head",
            [
                SignatureArgument::Size(S as u64),
                SignatureArgument::Size(D as u64),
                SignatureArgument::Size(K as u64),
            ],
        )
    }
}

/// A head is a record of its four matrices.
pub(in crate::components::model) const RECORD: Record<4> = Record::new("head");

/// `λh. h query key value output`, each matrix encoded as a
/// [`Matrix`] of [`Fixed`] numbers.
impl<const S: usize, const D: usize, const K: usize> Encoding for Head<S, D, K> {
    fn encode(value: &HeadWeights<D, K>, store: &mut TermStore) -> Typed<Self> {
        let query = <Matrix<Fixed<S>, K, D>>::encode(&value.query, store).term();
        let key = <Matrix<Fixed<S>, K, D>>::encode(&value.key, store).term();
        let projected = <Matrix<Fixed<S>, K, D>>::encode(&value.value, store).term();
        let output = <Matrix<Fixed<S>, D, K>>::encode(&value.output, store).term();
        Typed::assume(RECORD.construct([query, key, projected, output], store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<HeadWeights<D, K>, DecodeError> {
        let fields = RECORD.fields(store, term, Self::signature())?;
        Ok(HeadWeights {
            query: RECORD.field::<Matrix<Fixed<S>, K, D>>(store, &fields, 0)?,
            key: RECORD.field::<Matrix<Fixed<S>, K, D>>(store, &fields, 1)?,
            value: RECORD.field::<Matrix<Fixed<S>, K, D>>(store, &fields, 2)?,
            output: RECORD.field::<Matrix<Fixed<S>, D, K>>(store, &fields, 3)?,
        })
    }
}

/// Up to three heads, each taking its matrices from the samples of their
/// types starting at a different place, so that no two of the matrices of
/// a head are alike where the samples allow.
impl<const S: usize, const D: usize, const K: usize> Sampled for Head<S, D, K> {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let projections = <Matrix<Fixed<S>, K, D>>::samples(store);
        let outputs = <Matrix<Fixed<S>, D, K>>::samples(store);
        let count = projections.len().min(outputs.len()).min(3);
        (0..count)
            .filter_map(|start| {
                let query = projections[start].reference().ok()?.clone();
                let key = projections[(start + 1) % count].reference().ok()?.clone();
                let value = projections[(start + 2) % count].reference().ok()?.clone();
                let output = outputs[(start + 1) % count].reference().ok()?.clone();
                Some(Specified::value(HeadWeights { query, key, value, output }, store))
            })
            .collect()
    }
}
