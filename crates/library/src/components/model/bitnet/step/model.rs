//! A whole model as one term, as the step takes it apart.

use lambda_term::{TermId, TermStore};

use crate::components::control::sample::TableOptions;
use crate::components::model::bitnet::classifier::Reach;
use crate::components::model::bitnet::components::stream_factor;
use crate::components::model::bitnet::model::ModelWeights;
use crate::components::model::bitnet::types::{
    BfloatRows, FirstPassTerm, LayerConstantsTerm, LayerParts, ScoreBoundsTerm, decoded,
    field_step, of_format,
};
use crate::components::model::bitnet::weights::ClassifierWeights;
use crate::components::model::llama::{Shape, Sizes};
use crate::encoding::scott::Constructors;
use crate::encoding::{DecodeError, Encoding, Found};
use crate::number::{Floating, Natural};
use crate::typed::number::Binary;
use crate::typed::{Church, Float, List, Pair, Signature, TermType, Typed};

/// [`ModelWeights`] as one term, a record of eleven fields: `λk. k
/// constants heads layers gains rotary factor first_pass bounds table
/// logits reach`. The constants of every layer, [`LayerConstantsTerm`];
/// the key-value heads, a [`Church`] numeral; the layers,
/// [`LayerParts`]; the gains of the final normalisation; a row of rotary
/// turns a position of the context; and the classifier: `2^q`, the first
/// pass ([`FirstPassTerm`]), the bounds ([`ScoreBoundsTerm`]), the
/// embedding ([`BfloatRows`]), `2^f` and its [`Reach`], the [`Pair`] of
/// its bits and its entries.
///
/// A released model is never this term: its matrices are more than the
/// store holds. It is held natively as a constant and made a term only if
/// a run reduces a whole step, which a small model can.
pub struct ModelParts<const P: usize, const W: usize>(());

impl<const P: usize, const W: usize> TermType for ModelParts<P, W> {
    type Value = ModelWeights<P, W>;

    fn signature() -> Signature {
        of_format::<P, W>("ModelParts")
    }
}

/// The record of a model: one constructor of eleven fields.
const MODEL: Constructors<'static> = Constructors::new(&[11]);

/// The name of the record in a decoding error's path.
const RECORD: &str = "model";

impl<const P: usize, const W: usize> Encoding for ModelParts<P, W> {
    fn encode(value: &ModelWeights<P, W>, store: &mut TermStore) -> Typed<Self> {
        let shape = value.shape();
        let classifier = value.classifier();
        let layers: Vec<TermId> = value
            .layers()
            .iter()
            .map(|layer| LayerParts::<P, W>::encode(layer, store).term())
            .collect();
        let rotary: Vec<Vec<(Floating<P, W>, Floating<P, W>)>> = (0..shape.context())
            .map(|position| value.rotary_row(position).value().clone())
            .collect();
        let reach = classifier.reach;
        let fields = [
            LayerConstantsTerm::<P, W>::encode(value.constants(), store).term(),
            Church::encode(&(shape.key_value_heads() as u64), store).term(),
            crate::encoding::list::write_list_of_terms(&layers, store),
            List::<Float<P, W>>::encode(value.final_gains().value(), store).term(),
            List::<List<Pair<Float<P, W>, Float<P, W>>>>::encode(&rotary, store).term(),
            Float::<P, W>::encode(&classifier.factor, store).term(),
            FirstPassTerm::encode(classifier.first_pass.value(), store).term(),
            ScoreBoundsTerm::encode(classifier.bounds.value(), store).term(),
            BfloatRows::encode(classifier.embedding.value(), store).term(),
            Float::<P, W>::encode(&classifier.logit_factor, store).term(),
            Pair::<Church, Binary>::encode(
                &(u64::from(reach.logits), Natural::from(reach.entries)),
                store,
            )
            .term(),
        ];
        Typed::assume(MODEL.construct(0, &fields, store))
    }

    /// The shape is read from the parts' lengths, the query heads as the
    /// key-value heads times the group; the parts are held under the
    /// names of their roles. A record whose parts do not fit together as
    /// a model's, whose divisor of a head's scores is not the square root
    /// of the head's width or whose `2^f` is not of its reach's bits, is
    /// refused.
    fn decode(store: &TermStore, term: TermId) -> Result<ModelWeights<P, W>, DecodeError> {
        let mut fields = Vec::new();
        MODEL
            .inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        let within =
            |field: usize| move |error: DecodeError| error.within(field_step(RECORD, field));
        let constants = LayerConstantsTerm::<P, W>::decode(store, fields[0]).map_err(within(0))?;
        let heads = Church::decode(store, fields[1]).map_err(within(1))?;
        let layers = List::<LayerParts<P, W>>::decode(store, fields[2]).map_err(within(2))?;
        let gains = List::<Float<P, W>>::decode(store, fields[3]).map_err(within(3))?;
        let rotary = List::<List<Pair<Float<P, W>, Float<P, W>>>>::decode(store, fields[4])
            .map_err(within(4))?;
        let factor = Float::<P, W>::decode(store, fields[5]).map_err(within(5))?;
        let first_pass = FirstPassTerm::decode(store, fields[6]).map_err(within(6))?;
        let bounds = ScoreBoundsTerm::decode(store, fields[7]).map_err(within(7))?;
        let embedding = BfloatRows::decode(store, fields[8]).map_err(within(8))?;
        let logit_factor = Float::<P, W>::decode(store, fields[9]).map_err(within(9))?;
        let (logits, entries) =
            Pair::<Church, Binary>::decode(store, fields[10]).map_err(within(10))?;
        let refused = || DecodeError::new(Self::signature(), Found::Body, term);
        let logits = u32::try_from(logits)
            .ok()
            .filter(|&logits| logits <= TableOptions::MAXIMUM_LOGITS)
            .ok_or_else(refused)?;
        let entries = u64::try_from(&entries).map_err(|_| refused())?;
        if logit_factor != stream_factor(logits) {
            return Err(refused());
        }
        let size = |count: u64| usize::try_from(count).map_err(|_| refused());
        let sizes = Sizes {
            width: gains.len(),
            hidden: layers.first().map_or(0, |layer| layer.feed_forward.hidden_gains.value().len()),
            layers: layers.len(),
            heads: size(heads.saturating_mul(constants.group))?,
            key_value_heads: size(heads)?,
            vocabulary: embedding.rows(),
            context: rotary.len(),
        };
        let shape = Shape::new(sizes).map_err(|_| refused())?;
        let classifier = ClassifierWeights {
            factor,
            first_pass: decoded("classifier first pass", first_pass),
            bounds: decoded("classifier bounds", bounds),
            embedding: decoded("embedding", embedding),
            logit_factor,
            reach: Reach { logits, entries },
        };
        let weights = ModelWeights::new(
            shape,
            constants.epsilon,
            constants.floor,
            layers,
            gains,
            rotary,
            classifier,
        )
        .map_err(|_| refused())?;
        if *weights.constants() != constants {
            return Err(refused());
        }
        Ok(weights)
    }
}
