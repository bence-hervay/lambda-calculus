//! The model as the library's `BitNet` components hold it: every matrix a
//! [`TernaryMatrix`] of the library, four weights a byte, its scale and
//! every gain a number of the format the components compute in; and the
//! whole model as the library's step takes it, [`ModelWeights`].

use std::fmt;

use lambda_library::components::model::bitnet::classifier::{ClassifierError, ClassifyOptions};
use lambda_library::components::model::bitnet::{
    AttentionWeights, Bfloat16, BfloatRows, ClassifierWeights, Embedding, FeedForwardWeights,
    FirstPassTerm, LayerWeights, ModelWeights, ScaledTernaryRows, ScoreBoundsTerm, TernaryMatrix,
    TernaryRow, Trit, WeightsError,
};
use lambda_library::components::model::llama::{Shape, ShapeError, Sizes};
use lambda_library::typed::{Float, List, Pair};
use lambda_library::{Floating, Lifetime, ProductForm, TaggedRow};

use super::float::Float as PassFloat;
use super::model::{BitNetModel, BitNetModelLayer};
use super::operations::{QUANTISATION_FLOOR, rotary_turn};
use crate::huggingface::bitnet::{BitNetMatrix, BitNetNorm, Ternary, TernaryMatrix as Packed};
use crate::run::journal::HeldTable;

/// `x` in the format of precision `P` and exponent width `W`, rounded once
/// if it does not fit; exact in binary32 and binary64, as the pass's
/// `F::from_f32` is.
fn number<const P: usize, const W: usize>(x: f32) -> Floating<P, W> {
    Floating::<24, 8>::from_f32(x).convert::<P, W>()
}

/// The numbers of `values` in the format `P`, `W`.
#[must_use]
pub fn numbers<const P: usize, const W: usize>(values: &[f32]) -> Vec<Floating<P, W>> {
    values.iter().map(|&x| number(x)).collect()
}

/// The library's trit of a weight of the checkpoint.
const fn trit(weight: Ternary) -> Trit {
    match weight {
        Ternary::Negative => Trit::Negative,
        Ternary::Zero => Trit::Zero,
        Ternary::Positive => Trit::Positive,
    }
}

/// `matrix` as the library holds it, a row at a time, with its scale in
/// the format `P`, `W`.
///
/// # Panics
///
/// Panics if the matrix has no rows, which a checkpoint the reader took
/// never has.
#[must_use]
pub fn ternary_matrix<const P: usize, const W: usize>(matrix: &Packed<'_>) -> TernaryMatrix<P, W> {
    let mut row = vec![Ternary::Zero; matrix.columns()];
    let rows = (0..matrix.rows())
        .map(|number| {
            matrix.read_row(number, &mut row);
            row.iter().map(|&weight| trit(weight)).collect::<TernaryRow>()
        })
        .collect();
    TernaryMatrix::new(rows, number(matrix.scale().value()))
        .expect("a checkpoint's matrix has rows of one length")
}

/// The feed-forward part of `layer`, layer `number` of the model, in the
/// format `P`, `W`, its matrices held for `lifetime`.
#[must_use]
pub fn feed_forward_weights<const P: usize, const W: usize>(
    layer: &BitNetModelLayer<'_>,
    number: usize,
    lifetime: Lifetime,
) -> FeedForwardWeights<P, W> {
    let matrix = |which| ternary_matrix(layer.matrix(which));
    FeedForwardWeights::new(
        number,
        numbers(layer.gains(BitNetNorm::PostAttention)),
        [matrix(BitNetMatrix::Gate), matrix(BitNetMatrix::Up), matrix(BitNetMatrix::Down)],
        numbers(layer.gains(BitNetNorm::FeedForwardSub)),
        lifetime,
    )
}

/// The embedding of `model`, whose numbers are bfloat16 read as binary32,
/// as the library holds it.
///
/// # Panics
///
/// Panics if a number of the embedding is not a bfloat16, which the
/// reader never gives.
#[must_use]
pub fn embedding(model: &BitNetModel<'_>) -> Embedding {
    let rows = (0..model.shape().vocabulary()).map(|token| {
        model
            .embedding_row(token)
            .iter()
            .map(|&x| {
                let number = Floating::<24, 8>::from_f32(x);
                let narrowed: Bfloat16 = number.convert();
                assert_eq!(narrowed.convert::<24, 8>(), number, "a bfloat16");
                narrowed
            })
            .collect()
    });
    Embedding::new(rows).expect("an embedding of rows of one length")
}

/// The attention part of `layer`, layer `number` of the model, in the
/// format `P`, `W`, its matrices held for `lifetime`.
#[must_use]
pub fn attention_weights<const P: usize, const W: usize>(
    layer: &BitNetModelLayer<'_>,
    number: usize,
    lifetime: Lifetime,
) -> AttentionWeights<P, W> {
    let matrix = |which| ternary_matrix(layer.matrix(which));
    AttentionWeights::new(
        number,
        numbers(layer.gains(BitNetNorm::Input)),
        [
            matrix(BitNetMatrix::Query),
            matrix(BitNetMatrix::Key),
            matrix(BitNetMatrix::Value),
            matrix(BitNetMatrix::Output),
        ],
        numbers(layer.gains(BitNetNorm::AttentionSub)),
        lifetime,
    )
}

/// How the library's step holds a model: its matrices, the classifier's
/// rows and the embedding for `lifetime`, the classifier's first pass in
/// `form` with the choices of `classify`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HoldOptions {
    /// How long a matrix, the first pass's rows and the embedding are
    /// held: [`Lifetime::Application`] for a released model.
    pub lifetime: Lifetime,
    /// The form of the classifier's first pass.
    pub form: ProductForm,
    /// The classifier's widths.
    pub classify: ClassifyOptions,
}

impl HoldOptions {
    /// As a released model is held: for each application, the first pass
    /// in the lookup form, the classifier's default widths.
    pub const DEFAULT: Self = Self {
        lifetime: Lifetime::Application,
        form: ProductForm::Lookup,
        classify: ClassifyOptions::DEFAULT,
    };
}

impl Default for HoldOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Why the library's step does not take a model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LibraryError {
    /// The library does not take the model's shape.
    Shape(ShapeError),
    /// The classifier cannot be made with the choices given.
    Classifier(ClassifierError),
    /// The weights do not fit the shape.
    Weights(WeightsError),
}

impl fmt::Display for LibraryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(error) => write!(formatter, "the library's shape: {error}"),
            Self::Classifier(error) => write!(formatter, "the library's classifier: {error}"),
            Self::Weights(error) => write!(formatter, "the library's weights: {error}"),
        }
    }
}

impl std::error::Error for LibraryError {}

/// `x` of the format `F` in the format `P`, `W`, exactly where `F` is that
/// format.
fn of_format<F: PassFloat, const P: usize, const W: usize>(x: F) -> Floating<P, W> {
    Floating::<53, 11>::from_f64(x.to_f64()).convert::<P, W>()
}

/// The whole of `model` as the library's step takes it, held as `options`
/// says, in the format `P`, `W`, which is to be that of `F`: the
/// normalisations' `ε`, the floor of a quantisation and every row of
/// rotary turns worked out in `F` as this crate's pass works them out, so
/// that the step and the pass in `F` compute one thing.
///
/// # Errors
///
/// Fails if the library does not take the model's shape, cannot make its
/// classifier with the choices given, or its weights do not fit.
pub fn model_weights<F: PassFloat, const P: usize, const W: usize>(
    model: &BitNetModel<'_>,
    options: HoldOptions,
) -> Result<ModelWeights<P, W>, LibraryError> {
    let sizes = model.shape().sizes();
    let shape = Shape::new(Sizes {
        width: sizes.width,
        hidden: sizes.hidden,
        layers: sizes.layers,
        heads: sizes.heads,
        key_value_heads: sizes.key_value_heads,
        vocabulary: sizes.vocabulary,
        context: sizes.context,
    })
    .map_err(LibraryError::Shape)?;
    let constants = model.constants();
    let epsilon = of_format::<F, P, W>(F::from_decimal(constants.norm_epsilon));
    let floor = of_format::<F, P, W>(F::from_decimal(QUANTISATION_FLOOR));
    let layers = model
        .layers()
        .iter()
        .enumerate()
        .map(|(number, layer)| LayerWeights {
            attention: attention_weights(layer, number, options.lifetime),
            feed_forward: feed_forward_weights(layer, number, options.lifetime),
        })
        .collect();
    let head_width = shape.head_width();
    let rotary = (0..shape.context())
        .map(|position| {
            let position = u32::try_from(position).expect("a context within a u32");
            (0..head_width / 2)
                .map(|pair| {
                    let (cosine, sine) =
                        rotary_turn::<F>(position, pair, head_width, constants.rotary_base);
                    (of_format::<F, P, W>(cosine), of_format::<F, P, W>(sine))
                })
                .collect()
        })
        .collect();
    let classifier =
        ClassifierWeights::new(embedding(model), options.classify, options.form, options.lifetime)
            .map_err(LibraryError::Classifier)?;
    ModelWeights::new(
        shape,
        epsilon,
        floor,
        layers,
        numbers(model.final_gains()),
        rotary,
        classifier,
    )
    .map_err(LibraryError::Weights)
}

/// The table of every constant the library's step on `weights` holds,
/// from which a journal of its run is unpacked: every matrix, the
/// classifier's first pass and the embedding with their rows, which the
/// run enters one at a time, and every gain, rotary row and the
/// classifier's bounds whole.
#[must_use]
pub fn held_table<const P: usize, const W: usize>(weights: &ModelWeights<P, W>) -> HeldTable<'_> {
    let mut table = HeldTable::new();
    for layer in weights.layers() {
        let (attention, feed_forward) = (&layer.attention, &layer.feed_forward);
        for matrix in [
            &attention.query,
            &attention.key,
            &attention.value,
            &attention.output,
            &feed_forward.gate,
            &feed_forward.up,
            &feed_forward.down,
        ] {
            table.constant_with_rows::<ScaledTernaryRows<P, W>, TaggedRow>(matrix);
        }
        for gains in [
            &attention.gains,
            &attention.sub_gains,
            &feed_forward.gains,
            &feed_forward.hidden_gains,
        ] {
            table.constant::<List<Float<P, W>>>(gains);
        }
    }
    table.constant::<List<Float<P, W>>>(weights.final_gains());
    for position in 0..weights.shape().context() {
        table.constant::<List<Pair<Float<P, W>, Float<P, W>>>>(weights.rotary_row(position));
    }
    let classifier = weights.classifier();
    table.constant_with_rows::<FirstPassTerm, TaggedRow>(&classifier.first_pass);
    table.constant::<ScoreBoundsTerm>(&classifier.bounds);
    table.constant_with_rows::<BfloatRows, List<Float<8, 8>>>(&classifier.embedding);
    table
}
