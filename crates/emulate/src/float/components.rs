//! The float pass as the library's float components: every operation on
//! a vector an application of `lambda-library`'s binary32 components, in
//! the order the float pass computes it, so that the two agree to the
//! bit with the exponential [defined](Mathematics::Defined) by the
//! library.

use lambda_library::Floating;
use lambda_library::components::float::components::{
    Apply, Attend, Gated, Normalise, Residual, Rotate,
};
use lambda_library::components::model::llama::{ForwardError, StepError};
use lambda_library::evaluation::{Evaluator, Held, HeldName, Kept};

use super::mathematics::Mathematics;
use super::operations::rotary_angle;
use crate::model::{FloatMatrix, FloatModel, TokenId};

/// Binary32.
pub type Single = Floating<24, 8>;

/// A matrix's rows in binary32, held under a name.
pub type HeldMatrix = Held<Vec<Vec<Single>>>;

/// A vector of gains in binary32, held under a name.
pub type HeldGains = Held<Vec<Single>>;

/// The turns of a position's rotation, a cosine and a sine for every pair
/// of a head, held under a name.
pub type HeldTurns = Held<Vec<(Single, Single)>>;

/// The constants of a block, held.
#[derive(Debug)]
pub struct HeldFloatLayer {
    /// The gains before attention, `layer L attention norm`.
    pub attention_norm: HeldGains,
    /// `layer L query`.
    pub query: HeldMatrix,
    /// `layer L key`.
    pub key: HeldMatrix,
    /// `layer L value`.
    pub value: HeldMatrix,
    /// `layer L output`.
    pub output: HeldMatrix,
    /// The gains before the feed-forward layer, `layer L feed-forward norm`.
    pub feed_forward_norm: HeldGains,
    /// `layer L gate`.
    pub gate: HeldMatrix,
    /// `layer L up`.
    pub up: HeldMatrix,
    /// `layer L down`.
    pub down: HeldMatrix,
}

/// A float model's constants in binary32, each held under a name, so that
/// an application passes it by name and a journal can rebuild it: every
/// matrix and every vector of gains, the classifier (`classifier`), the
/// gains before it (`final norm`), and the turns of every position of the
/// context (`rotary row P`), from the host's power, cosine and sine as
/// the float pass computes them.
#[derive(Debug)]
pub struct HeldFloatModel<'m> {
    model: &'m FloatModel,
    layers: Vec<HeldFloatLayer>,
    final_norm: HeldGains,
    classifier: HeldMatrix,
    turns: Vec<HeldTurns>,
    epsilon: Single,
    scale: Single,
}

/// `values` in binary32.
fn single(values: &[f32]) -> Vec<Single> {
    values.iter().map(|&value| Single::from_f32(value)).collect()
}

/// `matrix` held as `name`.
fn held_matrix(name: String, matrix: &FloatMatrix) -> HeldMatrix {
    Held::new(HeldName::new(name), matrix.row_slices().map(single).collect())
}

impl<'m> HeldFloatModel<'m> {
    /// The constants of `model`.
    #[must_use]
    pub fn new(model: &'m FloatModel) -> Self {
        let shape = model.shape();
        let constants = model.constants();
        let weights = model.weights();
        let layers = weights
            .layers
            .iter()
            .enumerate()
            .map(|(number, layer)| {
                let matrix =
                    |tensor: &str, matrix| held_matrix(format!("layer {number} {tensor}"), matrix);
                let gains = |tensor: &str, gains: &[f32]| {
                    Held::new(HeldName::new(format!("layer {number} {tensor}")), single(gains))
                };
                HeldFloatLayer {
                    attention_norm: gains("attention norm", &layer.attention_norm),
                    query: matrix("query", &layer.query),
                    key: matrix("key", &layer.key),
                    value: matrix("value", &layer.value),
                    output: matrix("output", &layer.output),
                    feed_forward_norm: gains("feed-forward norm", &layer.feed_forward_norm),
                    gate: matrix("gate", &layer.gate),
                    up: matrix("up", &layer.up),
                    down: matrix("down", &layer.down),
                }
            })
            .collect();
        let head_width = shape.head_width();
        let turns = (0..shape.context())
            .map(|position| {
                let position = u32::try_from(position).expect("a context within a u32");
                let turns = (0..head_width / 2)
                    .map(|pair| {
                        let mathematics = Mathematics::Defined;
                        let angle = rotary_angle(
                            mathematics,
                            position,
                            pair,
                            head_width,
                            constants.rotary_base,
                        );
                        let (cosine, sine) = (mathematics.cos(angle), mathematics.sin(angle));
                        (Single::from_f32(cosine), Single::from_f32(sine))
                    })
                    .collect();
                Held::new(HeldName::new(format!("rotary row {position}")), turns)
            })
            .collect();
        Self {
            model,
            layers,
            final_norm: Held::new(HeldName::new("final norm"), single(&weights.final_norm)),
            classifier: held_matrix("classifier".to_owned(), model.classifier()),
            turns,
            epsilon: Single::from_f32(constants.norm_epsilon),
            scale: Single::from_f32((head_width as f32).sqrt()),
        }
    }

    /// The model.
    #[must_use]
    pub const fn model(&self) -> &'m FloatModel {
        self.model
    }

    /// The constants of every block.
    #[must_use]
    pub fn layers(&self) -> &[HeldFloatLayer] {
        &self.layers
    }

    /// The gains before the classifier.
    #[must_use]
    pub const fn final_norm(&self) -> &HeldGains {
        &self.final_norm
    }

    /// The classifier.
    #[must_use]
    pub const fn classifier(&self) -> &HeldMatrix {
        &self.classifier
    }

    /// The turns of every position of the context.
    #[must_use]
    pub fn turns(&self) -> &[HeldTurns] {
        &self.turns
    }
}

/// What one group of heads keeps of every position.
#[derive(Clone, Debug)]
struct HeadCache {
    keys: Kept<Vec<Single>>,
    values: Kept<Vec<Single>>,
}

/// The float pass through an [`Evaluator`] of the library's components:
/// at every position the embedding's row looked up natively, and then
/// every normalisation, product of a matrix with a vector, rotation, head
/// of attention, residual sum and gated unit an application, with the
/// keys and values every group of heads keeps passed as kept lists
/// (`layer L head H keys` and `… values`), so that a journal holds one new
/// entry of each a position.
#[derive(Debug)]
pub struct FloatComponentForward<'h, 'm> {
    held: &'h HeldFloatModel<'m>,
    cache: Vec<Vec<HeadCache>>,
    position: usize,
}

impl<'h, 'm> FloatComponentForward<'h, 'm> {
    /// The pass of `held`, at the start of a sequence.
    #[must_use]
    pub fn new(held: &'h HeldFloatModel<'m>) -> Self {
        let shape = held.model.shape();
        let cache = (0..shape.layers())
            .map(|layer| {
                (0..shape.key_value_heads())
                    .map(|head| {
                        let named = |what: &str| {
                            Kept::new(HeldName::new(format!("layer {layer} head {head} {what}")))
                        };
                        HeadCache { keys: named("keys"), values: named("values") }
                    })
                    .collect()
            })
            .collect();
        Self { held, cache, position: 0 }
    }

    /// The position the next step computes.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// Forgets every position, to start a new sequence.
    pub fn reset(&mut self) {
        self.truncate(0);
        self.position = 0;
    }

    /// Computes the next position with `token` at it through `evaluator`,
    /// and gives every token's score for the position after. If an
    /// application fails, the pass is as it was before.
    ///
    /// # Errors
    ///
    /// Fails if the token is past the vocabulary or the context is full,
    /// and with the evaluator's error if an application fails.
    pub fn step_with<E: Evaluator>(
        &mut self,
        evaluator: &mut E,
        token: TokenId,
    ) -> Result<Vec<f32>, StepError<E::Error>> {
        let shape = self.held.model.shape();
        if token.index() >= shape.vocabulary() {
            let vocabulary = shape.vocabulary();
            return Err(StepError::Forward(ForwardError::TokenOutOfRange { token, vocabulary }));
        }
        if self.position >= shape.context() {
            let context = shape.context();
            return Err(StepError::Forward(ForwardError::ContextFull { context }));
        }
        let computed = self.compute(evaluator, token);
        // What the evaluator held for this step alone it may let go.
        evaluator.finish_step();
        match computed {
            Ok(logits) => {
                self.position += 1;
                Ok(logits.into_iter().map(Single::to_f32).collect())
            }
            Err(error) => {
                self.truncate(self.position);
                Err(StepError::Evaluation(error))
            }
        }
    }

    /// Drops what every head keeps from position `length` on.
    fn truncate(&mut self, length: usize) {
        for head in self.cache.iter_mut().flatten() {
            head.keys.truncate(length);
            head.values.truncate(length);
        }
    }

    /// The blocks, the final normalisation and the classifier at the
    /// current position.
    fn compute<E: Evaluator>(
        &mut self,
        evaluator: &mut E,
        token: TokenId,
    ) -> Result<Vec<Single>, E::Error> {
        let held = self.held;
        let shape = held.model.shape();
        let head_width = shape.head_width();
        let turns = &held.turns[self.position];
        let epsilon = &held.epsilon;
        let mut stream = single(held.model.weights().embedding.row(token.index()));
        for (layer, cache) in held.layers.iter().zip(&mut self.cache) {
            let normalised = evaluator.apply::<Normalise<24, 8>>((
                &(),
                epsilon,
                &layer.attention_norm,
                &stream,
            ))?;
            let query = evaluator.apply::<Apply<24, 8>>((&(), &layer.query, &normalised))?;
            let query = evaluator.apply::<Rotate<24, 8>>((&(), turns, &query))?;
            let key = evaluator.apply::<Apply<24, 8>>((&(), &layer.key, &normalised))?;
            let key = evaluator.apply::<Rotate<24, 8>>((&(), turns, &key))?;
            let value = evaluator.apply::<Apply<24, 8>>((&(), &layer.value, &normalised))?;
            for ((head, key), value) in cache
                .iter_mut()
                .zip(key.chunks_exact(head_width))
                .zip(value.chunks_exact(head_width))
            {
                head.keys.push(key.to_vec());
                head.values.push(value.to_vec());
            }
            let mut heads = Vec::with_capacity(shape.width());
            for (index, query) in query.chunks_exact(head_width).enumerate() {
                let head = &cache[index / shape.group()];
                let received = evaluator.apply::<Attend<24, 8>>((
                    &held.scale,
                    &query.to_vec(),
                    &head.keys,
                    &head.values,
                ))?;
                heads.extend(received);
            }
            let output = evaluator.apply::<Apply<24, 8>>((&(), &layer.output, &heads))?;
            stream = evaluator.apply::<Residual<24, 8>>((&(), &stream, &output))?;
            let normalised = evaluator.apply::<Normalise<24, 8>>((
                &(),
                epsilon,
                &layer.feed_forward_norm,
                &stream,
            ))?;
            let gate = evaluator.apply::<Apply<24, 8>>((&(), &layer.gate, &normalised))?;
            let up = evaluator.apply::<Apply<24, 8>>((&(), &layer.up, &normalised))?;
            let hidden = evaluator.apply::<Gated>((&gate, &up))?;
            let down = evaluator.apply::<Apply<24, 8>>((&(), &layer.down, &hidden))?;
            stream = evaluator.apply::<Residual<24, 8>>((&(), &stream, &down))?;
        }
        let normalised =
            evaluator.apply::<Normalise<24, 8>>((&(), epsilon, &held.final_norm, &stream))?;
        evaluator.apply::<Apply<24, 8>>((&(), &held.classifier, &normalised))
    }
}
