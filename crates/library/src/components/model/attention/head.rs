//! The weights of one head as a value: a marker, its native value and the
//! encoding between them.

use lambda_term::{TermId, TermStore};

use crate::encoding::scott::Constructors;
use crate::encoding::{DecodeError, DecodeStep, Encoding};
use crate::number::Integer;
use crate::reference::{Sampled, Specified};
use crate::typed::{Fixed, Matrix, Signature, SignatureArgument, TermType, Typed};

/// The weights of one head of attention on positions of width `D`, with
/// queries and keys of width `K`, as numbers of scale `S`
/// ([`Fixed`]). The term is `λh. h query key value`, the three
/// matrices in the order of [`HeadWeights`]' fields, and the native value
/// is a [`HeadWeights`].
pub struct Head<const S: usize, const D: usize, const K: usize>(());

/// The weights of one head: the matrices that project a position of width
/// `D` to its query and its key, of width `K`, and to its value, of width
/// `D`. Entries count units of the scale of the [`Head`] they are the
/// value of. The value is not projected again on the way out: a projection
/// after the selection is a linear map applied to the rows selected from,
/// and is folded into `value`, which changes nothing under the hard rule
/// and only the roundings under the normalised one.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HeadWeights<const D: usize, const K: usize> {
    /// Row `k` makes entry `k` of a query.
    pub query: [[Integer; D]; K],
    /// Row `k` makes entry `k` of a key.
    pub key: [[Integer; D]; K],
    /// Row `d` makes entry `d` of a value.
    pub value: [[Integer; D]; D],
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

/// The single constructor of a head, with its three matrices.
pub(super) const CONSTRUCTORS: Constructors<'static> = Constructors::new(&[3]);

/// `λh. h query key value`, each matrix encoded as a
/// [`Matrix`] of [`Fixed`] numbers.
impl<const S: usize, const D: usize, const K: usize> Encoding for Head<S, D, K> {
    fn encode(value: &HeadWeights<D, K>, store: &mut TermStore) -> Typed<Self> {
        let query = <Matrix<Fixed<S>, K, D>>::encode(&value.query, store).term();
        let key = <Matrix<Fixed<S>, K, D>>::encode(&value.key, store).term();
        let projected = <Matrix<Fixed<S>, D, D>>::encode(&value.value, store).term();
        Typed::assume(CONSTRUCTORS.construct(0, &[query, key, projected], store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<HeadWeights<D, K>, DecodeError> {
        let mut fields = Vec::new();
        CONSTRUCTORS
            .inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        let [query, key, projected] = fields[..] else {
            unreachable!("inspection checked the constructor against its field count");
        };
        let within = |position: u32| {
            move |error: DecodeError| {
                error.within(DecodeStep::Field { constructor: "head", position })
            }
        };
        Ok(HeadWeights {
            query: <Matrix<Fixed<S>, K, D>>::decode(store, query).map_err(within(0))?,
            key: <Matrix<Fixed<S>, K, D>>::decode(store, key).map_err(within(1))?,
            value: <Matrix<Fixed<S>, D, D>>::decode(store, projected).map_err(within(2))?,
        })
    }
}

/// Up to three heads, each taking its query, key and value matrices from
/// the samples of their types starting at a different place, so that no
/// two of the three matrices of a head are alike where the samples allow.
impl<const S: usize, const D: usize, const K: usize> Sampled for Head<S, D, K> {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let projections = <Matrix<Fixed<S>, K, D>>::samples(store);
        let values = <Matrix<Fixed<S>, D, D>>::samples(store);
        let count = projections.len().min(values.len()).min(3);
        (0..count)
            .filter_map(|start| {
                let query = projections[start].reference().ok()?.clone();
                let key = projections[(start + 1) % count].reference().ok()?.clone();
                let value = values[(start + 2) % count].reference().ok()?.clone();
                Some(Specified::value(HeadWeights { query, key, value }, store))
            })
            .collect()
    }
}
