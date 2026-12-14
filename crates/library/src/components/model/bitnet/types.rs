//! The values of the `BitNet` group as terms: a ternary matrix with its
//! scale, the weights of a part of a layer, the embedding, the rows of the
//! classifier's first pass and the constants of its bound.

use lambda_term::{TermId, TermStore};

use super::classifier::{FirstPassRows, RowBound, ScoreBounds};
use super::embedding::{Embedding, EmbeddingError};
use super::matrix::{TernaryMatrix, TernaryMatrixError, TernaryRow, Trit};
use super::weights::{AttentionWeights, FeedForwardWeights, LayerConstants, LayerWeights};
use crate::encoding::list::write_list_of_terms;
use crate::encoding::pair::CONSTRUCTORS as PAIR;
use crate::encoding::scott::Constructors;
use crate::encoding::{DecodeError, DecodeStep, Encoding, Found};
use crate::evaluation::{Held, HeldName, Rows};
use crate::number::{Integer, Natural};
use crate::typed::{
    Church, Float, List, Pair, Signature, SignatureArgument, Signed, TermType, Typed,
};
use crate::{FormTag, ProductForm, TaggedRows};

/// A [`TernaryMatrix`]: the [`Pair`] of its scale, a [`Float`], and its
/// rows as the integer product takes them, [`TaggedRows`] in the
/// [ternary form](ProductForm::Ternary).
pub struct ScaledTernaryRows<const P: usize, const W: usize>(());

/// [`FeedForwardWeights`]: `λs. s gains gate up hidden_gains down`, the
/// gains [`List`]s of [`Float`]s and the matrices [`ScaledTernaryRows`].
pub struct FeedForwardParts<const P: usize, const W: usize>(());

/// [`AttentionWeights`]: `λs. s gains query key value sub_gains output`,
/// the gains [`List`]s of [`Float`]s and the matrices
/// [`ScaledTernaryRows`].
pub struct AttentionParts<const P: usize, const W: usize>(());

/// [`LayerWeights`]: `λs. s attention feed_forward`, the
/// [`AttentionParts`] and the [`FeedForwardParts`].
pub struct LayerParts<const P: usize, const W: usize>(());

/// [`LayerConstants`]: `λs. s ε floor scale group`, three [`Float`]s and
/// a [`Church`] numeral.
pub struct LayerConstantsTerm<const P: usize, const W: usize>(());

/// An [`Embedding`]: the [`List`] of its rows, each a [`List`] of
/// bfloat16 [`Float`]s.
pub struct BfloatRows(());

/// [`FirstPassRows`]: [`TaggedRows`], the pair of the form's tag and the
/// rows in the form's encoding.
pub struct FirstPassTerm(());

/// [`ScoreBounds`]: `pair (pair (pair half reach) (pair shift
/// subnormals)) (pair margin rows)`, each row `pair shift magnitude`; the
/// shifts [`Church`] numerals and the rest [`Signed`] integers.
pub struct ScoreBoundsTerm(());

/// The term the constants of [`ScoreBounds`] are read from.
pub(super) type BoundsShape = Pair<
    Pair<Pair<Signed, Signed>, Pair<Church, Signed>>,
    Pair<Signed, List<Pair<Church, Signed>>>,
>;

impl TermType for BfloatRows {
    type Value = Embedding;

    fn signature() -> Signature {
        Signature::named("BfloatRows")
    }
}

impl TermType for FirstPassTerm {
    type Value = FirstPassRows;

    fn signature() -> Signature {
        Signature::named("FirstPassRows")
    }
}

impl TermType for ScoreBoundsTerm {
    type Value = ScoreBounds;

    fn signature() -> Signature {
        Signature::named("ScoreBounds")
    }
}

/// `error`, said of `expected` where it is about the whole term.
pub(super) fn of_the_whole(error: DecodeError, expected: Signature) -> DecodeError {
    if error.path.is_empty() { DecodeError { expected, ..error } } else { error }
}

impl Encoding for BfloatRows {
    fn encode(value: &Embedding, store: &mut TermStore) -> Typed<Self> {
        let rows: Vec<TermId> = (0..value.rows())
            .map(|token| List::<Float<8, 8>>::encode(&value.row(token), store).term())
            .collect();
        Typed::assume(write_list_of_terms(&rows, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Embedding, DecodeError> {
        let rows = List::<List<Float<8, 8>>>::decode(store, term)
            .map_err(|error| of_the_whole(error, Self::signature()))?;
        Embedding::new(rows).map_err(|error| {
            let found = match error {
                EmbeddingError::NoRows => Found::Length { expected: 1, found: 0 },
                EmbeddingError::Ragged { length, columns, .. } => {
                    Found::Length { expected: columns as u64, found: length as u64 }
                }
            };
            DecodeError::new(Self::signature(), found, term)
        })
    }
}

impl Encoding for FirstPassTerm {
    /// The rows are written as [`TaggedRows`] writes a matrix, a row at a
    /// time from the integers.
    fn encode(value: &FirstPassRows, store: &mut TermStore) -> Typed<Self> {
        let tag = FormTag::encode(&value.form(), store).term();
        let rows: Vec<TermId> =
            (0..value.count()).map(|row| value.row(row).encode(store).term()).collect();
        let rows = write_list_of_terms(&rows, store);
        Typed::assume(PAIR.construct(0, &[tag, rows], store))
    }

    /// A weight wider than sixteen bits is refused.
    fn decode(store: &TermStore, term: TermId) -> Result<FirstPassRows, DecodeError> {
        let matrix = TaggedRows::decode(store, term)
            .map_err(|error| of_the_whole(error, Self::signature()))?;
        FirstPassRows::from_integers(matrix.form(), matrix.rows())
            .ok_or_else(|| DecodeError::new(Self::signature(), Found::Body, term))
    }
}

impl Encoding for ScoreBoundsTerm {
    fn encode(value: &ScoreBounds, store: &mut TermStore) -> Typed<Self> {
        let signed = |number: u64| Integer::from(Natural::from(number));
        let rows: Vec<(u64, Integer)> =
            value.rows.iter().map(|row| (row.shift, signed(row.magnitude))).collect();
        let shape = (
            (
                (signed(value.half), signed(value.reach)),
                (value.rounding_shift, value.subnormals.clone()),
            ),
            (Integer::from(value.margin.clone()), rows),
        );
        Typed::assume(BoundsShape::encode(&shape, store).term())
    }

    fn decode(store: &TermStore, term: TermId) -> Result<ScoreBounds, DecodeError> {
        let (((half, reach), (rounding_shift, subnormals)), (margin, rows)) =
            BoundsShape::decode(store, term)
                .map_err(|error| of_the_whole(error, Self::signature()))?;
        let margin = Natural::try_from(&margin).ok();
        let natural = |number: &Integer| {
            i64::try_from(number).ok().and_then(|number| u64::try_from(number).ok())
        };
        let rows: Option<Vec<RowBound>> = rows
            .iter()
            .map(|(shift, magnitude)| {
                Some(RowBound { shift: *shift, magnitude: natural(magnitude)? })
            })
            .collect();
        match (natural(&half), natural(&reach), margin, rows) {
            (Some(half), Some(reach), Some(margin), Some(rows)) => {
                Ok(ScoreBounds { half, reach, rounding_shift, subnormals, margin, rows })
            }
            _ => Err(DecodeError::new(Self::signature(), Found::Body, term)),
        }
    }
}

impl<const P: usize, const W: usize> TermType for ScaledTernaryRows<P, W> {
    type Value = TernaryMatrix<P, W>;

    fn signature() -> Signature {
        Signature::data(
            "ScaledTernaryRows",
            [SignatureArgument::Size(P as u64), SignatureArgument::Size(W as u64)],
        )
    }
}

/// The signature of a type of the group in the format `P`, `W`.
pub(super) fn of_format<const P: usize, const W: usize>(name: &'static str) -> Signature {
    Signature::data(name, [SignatureArgument::Size(P as u64), SignatureArgument::Size(W as u64)])
}

impl<const P: usize, const W: usize> TermType for AttentionParts<P, W> {
    type Value = AttentionWeights<P, W>;

    fn signature() -> Signature {
        of_format::<P, W>("AttentionParts")
    }
}

impl<const P: usize, const W: usize> TermType for LayerParts<P, W> {
    type Value = LayerWeights<P, W>;

    fn signature() -> Signature {
        of_format::<P, W>("LayerParts")
    }
}

impl<const P: usize, const W: usize> TermType for LayerConstantsTerm<P, W> {
    type Value = LayerConstants<P, W>;

    fn signature() -> Signature {
        of_format::<P, W>("LayerConstants")
    }
}

impl<const P: usize, const W: usize> TermType for FeedForwardParts<P, W> {
    type Value = FeedForwardWeights<P, W>;

    fn signature() -> Signature {
        Signature::data(
            "FeedForwardParts",
            [SignatureArgument::Size(P as u64), SignatureArgument::Size(W as u64)],
        )
    }
}

impl<const P: usize, const W: usize> Encoding for ScaledTernaryRows<P, W> {
    /// The rows are written as [`TaggedRows`] writes a matrix in the
    /// ternary form, a row at a time from the packed weights.
    fn encode(value: &TernaryMatrix<P, W>, store: &mut TermStore) -> Typed<Self> {
        let scale = Float::<P, W>::encode(value.scale(), store).term();
        let tag = FormTag::encode(&ProductForm::Ternary, store).term();
        let rows: Vec<TermId> =
            (0..value.count()).map(|row| value.row(row).encode(store).term()).collect();
        let rows = write_list_of_terms(&rows, store);
        let rows = PAIR.construct(0, &[tag, rows], store);
        Typed::assume(PAIR.construct(0, &[scale, rows], store))
    }

    /// Rows in a form other than the ternary one are refused, as their
    /// term is another matrix's.
    fn decode(store: &TermStore, term: TermId) -> Result<TernaryMatrix<P, W>, DecodeError> {
        let (scale, matrix) = Pair::<Float<P, W>, TaggedRows>::decode(store, term)
            .map_err(|error| of_the_whole(error, Self::signature()))?;
        if matrix.form() != ProductForm::Ternary {
            return Err(DecodeError::new(Self::signature(), Found::Body, term));
        }
        let rows = matrix
            .rows()
            .iter()
            .map(|row| {
                row.integers()
                    .iter()
                    .map(|weight| {
                        i64::try_from(weight).ok().and_then(Trit::from_value).unwrap_or_else(|| {
                            unreachable!("the ternary form holds weights of −1, 0 and 1")
                        })
                    })
                    .collect::<TernaryRow>()
            })
            .collect();
        TernaryMatrix::new(rows, scale).map_err(|error| {
            let found = match error {
                TernaryMatrixError::NoRows => Found::Length { expected: 1, found: 0 },
                TernaryMatrixError::Ragged { length, columns, .. } => {
                    Found::Length { expected: columns as u64, found: length as u64 }
                }
            };
            DecodeError::new(Self::signature(), found, term)
        })
    }
}

/// The one constructor of the parts of a feed-forward part, of five fields.
const FEED_FORWARD: Constructors<'static> = Constructors::new(&[5]);

/// A decoded part, held under the name of its role: what was decoded has
/// no name of its own.
pub(super) fn decoded<T>(role: &str, value: T) -> Held<T> {
    Held::new(HeldName::new(role), value)
}

impl<const P: usize, const W: usize> Encoding for FeedForwardParts<P, W> {
    fn encode(value: &FeedForwardWeights<P, W>, store: &mut TermStore) -> Typed<Self> {
        let gains = |gains: &Held<Vec<_>>, store: &mut TermStore| {
            List::<Float<P, W>>::encode(gains.value(), store).term()
        };
        let matrix = |matrix: &Held<TernaryMatrix<P, W>>, store: &mut TermStore| {
            ScaledTernaryRows::<P, W>::encode(matrix.value(), store).term()
        };
        let fields = [
            gains(&value.gains, store),
            matrix(&value.gate, store),
            matrix(&value.up, store),
            gains(&value.hidden_gains, store),
            matrix(&value.down, store),
        ];
        Typed::assume(FEED_FORWARD.construct(0, &fields, store))
    }

    /// The parts are held under the names of their roles, `gate` and so
    /// on, as a term does not name them.
    fn decode(store: &TermStore, term: TermId) -> Result<FeedForwardWeights<P, W>, DecodeError> {
        let mut fields = Vec::new();
        FEED_FORWARD
            .inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        let step = |field: usize| DecodeStep::Field {
            constructor: "feed-forward part",
            position: u32::try_from(field).unwrap_or(u32::MAX),
        };
        let gains = |field: usize| {
            List::<Float<P, W>>::decode(store, fields[field])
                .map_err(|error| error.within(step(field)))
        };
        let matrix = |field: usize| {
            ScaledTernaryRows::<P, W>::decode(store, fields[field])
                .map_err(|error| error.within(step(field)))
        };
        Ok(FeedForwardWeights {
            gains: decoded("feed-forward gains", gains(0)?),
            gate: decoded("gate", matrix(1)?),
            up: decoded("up", matrix(2)?),
            hidden_gains: decoded("hidden gains", gains(3)?),
            down: decoded("down", matrix(4)?),
        })
    }
}

/// The one constructor of the parts of an attention part, of six fields.
const ATTENTION: Constructors<'static> = Constructors::new(&[6]);

/// The one constructor of the parts of a layer, of two fields.
const LAYER: Constructors<'static> = Constructors::new(&[2]);

/// The one constructor of a layer's constants, of four fields.
const CONSTANTS: Constructors<'static> = Constructors::new(&[4]);

/// The step into field `field` of the constructor `constructor`.
pub(super) fn field_step(constructor: &'static str, field: usize) -> DecodeStep {
    DecodeStep::Field { constructor, position: u32::try_from(field).unwrap_or(u32::MAX) }
}

impl<const P: usize, const W: usize> Encoding for AttentionParts<P, W> {
    fn encode(value: &AttentionWeights<P, W>, store: &mut TermStore) -> Typed<Self> {
        let gains = |gains: &Held<Vec<_>>, store: &mut TermStore| {
            List::<Float<P, W>>::encode(gains.value(), store).term()
        };
        let matrix = |matrix: &Held<TernaryMatrix<P, W>>, store: &mut TermStore| {
            ScaledTernaryRows::<P, W>::encode(matrix.value(), store).term()
        };
        let fields = [
            gains(&value.gains, store),
            matrix(&value.query, store),
            matrix(&value.key, store),
            matrix(&value.value, store),
            gains(&value.sub_gains, store),
            matrix(&value.output, store),
        ];
        Typed::assume(ATTENTION.construct(0, &fields, store))
    }

    /// The parts are held under the names of their roles, `query` and so
    /// on, as a term does not name them.
    fn decode(store: &TermStore, term: TermId) -> Result<AttentionWeights<P, W>, DecodeError> {
        let mut fields = Vec::new();
        ATTENTION
            .inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        let gains = |field: usize| {
            List::<Float<P, W>>::decode(store, fields[field])
                .map_err(|error| error.within(field_step("attention part", field)))
        };
        let matrix = |field: usize| {
            ScaledTernaryRows::<P, W>::decode(store, fields[field])
                .map_err(|error| error.within(field_step("attention part", field)))
        };
        Ok(AttentionWeights {
            gains: decoded("attention gains", gains(0)?),
            query: decoded("query", matrix(1)?),
            key: decoded("key", matrix(2)?),
            value: decoded("value", matrix(3)?),
            sub_gains: decoded("attention sub-gains", gains(4)?),
            output: decoded("output", matrix(5)?),
        })
    }
}

impl<const P: usize, const W: usize> Encoding for LayerParts<P, W> {
    fn encode(value: &LayerWeights<P, W>, store: &mut TermStore) -> Typed<Self> {
        let attention = AttentionParts::<P, W>::encode(&value.attention, store).term();
        let feed_forward = FeedForwardParts::<P, W>::encode(&value.feed_forward, store).term();
        Typed::assume(LAYER.construct(0, &[attention, feed_forward], store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<LayerWeights<P, W>, DecodeError> {
        let mut fields = Vec::new();
        LAYER
            .inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        let attention = AttentionParts::<P, W>::decode(store, fields[0])
            .map_err(|error| error.within(field_step("layer", 0)))?;
        let feed_forward = FeedForwardParts::<P, W>::decode(store, fields[1])
            .map_err(|error| error.within(field_step("layer", 1)))?;
        Ok(LayerWeights { attention, feed_forward })
    }
}

impl<const P: usize, const W: usize> Encoding for LayerConstantsTerm<P, W> {
    fn encode(value: &LayerConstants<P, W>, store: &mut TermStore) -> Typed<Self> {
        let fields = [
            Float::<P, W>::encode(&value.epsilon, store).term(),
            Float::<P, W>::encode(&value.floor, store).term(),
            Float::<P, W>::encode(&value.head_scale, store).term(),
            Church::encode(&value.group, store).term(),
        ];
        Typed::assume(CONSTANTS.construct(0, &fields, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<LayerConstants<P, W>, DecodeError> {
        let mut fields = Vec::new();
        CONSTANTS
            .inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        let number = |field: usize| {
            Float::<P, W>::decode(store, fields[field])
                .map_err(|error| error.within(field_step("layer constants", field)))
        };
        let group = Church::decode(store, fields[3])
            .map_err(|error| error.within(field_step("layer constants", 3)))?;
        Ok(LayerConstants { epsilon: number(0)?, floor: number(1)?, head_scale: number(2)?, group })
    }
}
