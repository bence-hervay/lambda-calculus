//! The weights of a whole model as values: markers, their native values
//! and the encodings between them.

use lambda_term::{TermId, TermStore};

use crate::components::model::attention::{Head, HeadWeights};
use crate::components::model::record::Record;
use crate::encoding::{DecodeError, Encoding};
use crate::number::Integer;
use crate::reference::{Sampled, Specified};
use crate::typed::{Fixed, List, Matrix, Signature, SignatureArgument, TermType, Typed, Vector};

/// The signature of a marker named `name` with the given sizes.
fn sized(name: &'static str, sizes: &[usize]) -> Signature {
    Signature::data(name, sizes.iter().map(|&size| SignatureArgument::Size(size as u64)))
}

/// The weights of a feed-forward layer on positions of width `D` with a
/// hidden layer of width `H`, as numbers of scale `S`. The term is
/// `λf. f hidden hidden_bias output output_bias`, in the order of
/// [`FeedForwardWeights`]' fields, which is the native value.
pub struct FeedForward<const S: usize, const D: usize, const H: usize>(());

/// The weights of a feed-forward layer: `output · relu(hidden · x +
/// hidden_bias) + output_bias` for every position `x`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FeedForwardWeights<const D: usize, const H: usize> {
    /// Row `h` makes entry `h` of the hidden layer.
    pub hidden: [[Integer; D]; H],
    /// Added to the hidden layer before the rectifier.
    pub hidden_bias: [Integer; H],
    /// Row `d` makes entry `d` of the output from the hidden layer.
    pub output: [[Integer; H]; D],
    /// Added to the output.
    pub output_bias: [Integer; D],
}

/// The weights of one block: heads of attention and a feed-forward layer,
/// as numbers of scale `S`. The term is `λb. b heads feed_forward`, the
/// heads a [`List`] of [`Head`]s, and the native value a [`BlockWeights`].
pub struct Block<const S: usize, const D: usize, const K: usize, const H: usize>(());

/// The weights of one block: the heads of attention, then the feed-forward
/// layer, each added to what it was given. The number of heads is data,
/// not a type.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BlockWeights<const D: usize, const K: usize, const H: usize> {
    /// The heads of attention, whose outputs are added up.
    pub heads: Vec<HeadWeights<D, K>>,
    /// The feed-forward layer.
    pub feed_forward: FeedForwardWeights<D, H>,
}

/// A whole model on `V` tokens and sequences of `T` positions of width `D`,
/// with keys of width `K` and hidden layers of width `H`, as numbers of
/// scale `S`. The term is `λw. w embedding positions blocks unembedding`,
/// the blocks a [`List`] of [`Block`]s, and the native value a [`Weights`].
pub struct Transformer<
    const S: usize,
    const V: usize,
    const T: usize,
    const D: usize,
    const K: usize,
    const H: usize,
>(());

/// The weights of a whole model: what every token and every position
/// starts as, the blocks in the order they are applied, and what scores
/// every token at the end. The number of blocks is data, not a type.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Weights<const V: usize, const T: usize, const D: usize, const K: usize, const H: usize> {
    /// Row `t` is what the token `t` starts as.
    pub embedding: [[Integer; D]; V],
    /// Row `p` is added to whatever token stands at position `p`.
    pub positions: [[Integer; D]; T],
    /// The blocks, the first applied first.
    pub blocks: Vec<BlockWeights<D, K, H>>,
    /// Row `t` scores the token `t` at the end.
    pub unembedding: [[Integer; D]; V],
}

impl<const S: usize, const D: usize, const H: usize> TermType for FeedForward<S, D, H> {
    type Value = FeedForwardWeights<D, H>;

    fn signature() -> Signature {
        sized("FeedForward", &[S, D, H])
    }
}

impl<const S: usize, const D: usize, const K: usize, const H: usize> TermType
    for Block<S, D, K, H>
{
    type Value = BlockWeights<D, K, H>;

    fn signature() -> Signature {
        sized("Block", &[S, D, K, H])
    }
}

impl<const S: usize, const V: usize, const T: usize, const D: usize, const K: usize, const H: usize>
    TermType for Transformer<S, V, T, D, K, H>
{
    type Value = Weights<V, T, D, K, H>;

    fn signature() -> Signature {
        sized("Transformer", &[S, V, T, D, K, H])
    }
}

/// A feed-forward layer is a record of its two matrices and two biases.
pub(super) const FEED_FORWARD: Record<4> = Record::new("feed-forward layer");
/// A block is a record of its list of heads and its feed-forward layer.
pub(super) const BLOCK: Record<2> = Record::new("block");
/// A model is a record of its embedding, positions, blocks and
/// unembedding.
pub(super) const MODEL: Record<4> = Record::new("model");

impl<const S: usize, const D: usize, const H: usize> Encoding for FeedForward<S, D, H> {
    fn encode(value: &FeedForwardWeights<D, H>, store: &mut TermStore) -> Typed<Self> {
        let fields = [
            <Matrix<Fixed<S>, H, D>>::encode(&value.hidden, store).term(),
            <Vector<Fixed<S>, H>>::encode(&value.hidden_bias, store).term(),
            <Matrix<Fixed<S>, D, H>>::encode(&value.output, store).term(),
            <Vector<Fixed<S>, D>>::encode(&value.output_bias, store).term(),
        ];
        Typed::assume(FEED_FORWARD.construct(fields, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<FeedForwardWeights<D, H>, DecodeError> {
        let fields = FEED_FORWARD.fields(store, term, Self::signature())?;
        Ok(FeedForwardWeights {
            hidden: FEED_FORWARD.field::<Matrix<Fixed<S>, H, D>>(store, &fields, 0)?,
            hidden_bias: FEED_FORWARD.field::<Vector<Fixed<S>, H>>(store, &fields, 1)?,
            output: FEED_FORWARD.field::<Matrix<Fixed<S>, D, H>>(store, &fields, 2)?,
            output_bias: FEED_FORWARD.field::<Vector<Fixed<S>, D>>(store, &fields, 3)?,
        })
    }
}

impl<const S: usize, const D: usize, const K: usize, const H: usize> Encoding
    for Block<S, D, K, H>
{
    fn encode(value: &BlockWeights<D, K, H>, store: &mut TermStore) -> Typed<Self> {
        let fields = [
            <List<Head<S, D, K>>>::encode(&value.heads, store).term(),
            <FeedForward<S, D, H>>::encode(&value.feed_forward, store).term(),
        ];
        Typed::assume(BLOCK.construct(fields, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<BlockWeights<D, K, H>, DecodeError> {
        let fields = BLOCK.fields(store, term, Self::signature())?;
        Ok(BlockWeights {
            heads: BLOCK.field::<List<Head<S, D, K>>>(store, &fields, 0)?,
            feed_forward: BLOCK.field::<FeedForward<S, D, H>>(store, &fields, 1)?,
        })
    }
}

impl<const S: usize, const V: usize, const T: usize, const D: usize, const K: usize, const H: usize>
    Encoding for Transformer<S, V, T, D, K, H>
{
    fn encode(value: &Weights<V, T, D, K, H>, store: &mut TermStore) -> Typed<Self> {
        let fields = [
            <Matrix<Fixed<S>, V, D>>::encode(&value.embedding, store).term(),
            <Matrix<Fixed<S>, T, D>>::encode(&value.positions, store).term(),
            <List<Block<S, D, K, H>>>::encode(&value.blocks, store).term(),
            <Matrix<Fixed<S>, V, D>>::encode(&value.unembedding, store).term(),
        ];
        Typed::assume(MODEL.construct(fields, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Weights<V, T, D, K, H>, DecodeError> {
        let fields = MODEL.fields(store, term, Self::signature())?;
        Ok(Weights {
            embedding: MODEL.field::<Matrix<Fixed<S>, V, D>>(store, &fields, 0)?,
            positions: MODEL.field::<Matrix<Fixed<S>, T, D>>(store, &fields, 1)?,
            blocks: MODEL.field::<List<Block<S, D, K, H>>>(store, &fields, 2)?,
            unembedding: MODEL.field::<Matrix<Fixed<S>, V, D>>(store, &fields, 3)?,
        })
    }
}

/// The values of `samples`, in order, as far as they have them.
fn values<A: TermType>(samples: &[Specified<A>]) -> Vec<A::Value> {
    samples.iter().filter_map(|sample| sample.reference().ok().cloned()).collect()
}

/// Up to three layers, each taking its parts from the samples of their
/// types starting at a different place.
impl<const S: usize, const D: usize, const H: usize> Sampled for FeedForward<S, D, H> {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let hidden = values(&<Matrix<Fixed<S>, H, D>>::samples(store));
        let hidden_bias = values(&<Vector<Fixed<S>, H>>::samples(store));
        let output = values(&<Matrix<Fixed<S>, D, H>>::samples(store));
        let output_bias = values(&<Vector<Fixed<S>, D>>::samples(store));
        let count = [hidden.len(), hidden_bias.len(), output.len(), output_bias.len()]
            .into_iter()
            .min()
            .unwrap_or(0)
            .min(3);
        (0..count)
            .map(|start| {
                let weights = FeedForwardWeights {
                    hidden: hidden[start].clone(),
                    hidden_bias: hidden_bias[(start + 1) % count].clone(),
                    output: output[(start + 2) % count].clone(),
                    output_bias: output_bias[start].clone(),
                };
                Specified::value(weights, store)
            })
            .collect()
    }
}

/// Blocks of one head, of two heads and of none, with the samples of
/// feed-forward layers in order.
impl<const S: usize, const D: usize, const K: usize, const H: usize> Sampled for Block<S, D, K, H> {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let heads = values(&<Head<S, D, K>>::samples(store));
        let layers = values(&<FeedForward<S, D, H>>::samples(store));
        let lists = [0..1, 1..3, 0..0].map(|range| heads.get(range).unwrap_or_default().to_vec());
        lists
            .into_iter()
            .zip(layers)
            .map(|(heads, feed_forward)| {
                Specified::value(BlockWeights { heads, feed_forward }, store)
            })
            .collect()
    }
}

/// Models of no block, one block and two blocks, the matrices around them
/// taken from their samples starting at a different place each.
impl<const S: usize, const V: usize, const T: usize, const D: usize, const K: usize, const H: usize>
    Sampled for Transformer<S, V, T, D, K, H>
{
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let tables = values(&<Matrix<Fixed<S>, V, D>>::samples(store));
        let positions = values(&<Matrix<Fixed<S>, T, D>>::samples(store));
        let blocks = values(&<Block<S, D, K, H>>::samples(store));
        let count = tables.len().min(positions.len()).min(3);
        (0..count)
            .map(|start| {
                let weights = Weights {
                    embedding: tables[start].clone(),
                    positions: positions[(start + 1) % count].clone(),
                    blocks: blocks.iter().cycle().skip(start).take(start).cloned().collect(),
                    unembedding: tables[(start + 2) % count].clone(),
                };
                Specified::value(weights, store)
            })
            .collect()
    }
}
