//! A float model made into integers.

use super::error::{IntegerError, Quantity};
use super::matrix::{IntegerMatrix, Quantisation};
use super::options::QuantiseOptions;
use super::tables::{GateTable, PowerTable};
use crate::model::{FloatModel, Shape};

/// One block in integers.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct IntegerLayer {
    /// The query, with the attention gains, `√width`, `log₂ e` and
    /// `1 / √(head width)` folded in.
    pub query: IntegerMatrix,
    /// The key, with the attention gains and `√width` folded in.
    pub key: IntegerMatrix,
    /// The value, likewise.
    pub value: IntegerMatrix,
    /// The output of the heads, into the residual stream.
    pub output: IntegerMatrix,
    /// The gate, with the feed-forward gains and `√width` folded in.
    pub gate: IntegerMatrix,
    /// The up projection, likewise.
    pub up: IntegerMatrix,
    /// The down projection, into the residual stream.
    pub down: IntegerMatrix,
}

/// A model in integers: what the terms compute, defined natively.
#[derive(Clone, PartialEq, Debug)]
pub struct IntegerModel {
    shape: Shape,
    options: QuantiseOptions,
    /// Every token's row at the residual's fraction.
    pub(super) embedding: Vec<i64>,
    pub(super) layers: Vec<IntegerLayer>,
    /// The classifier with the final gains and `√width` folded in.
    pub(super) classifier: IntegerMatrix,
    /// `round(width · ε · 2^(2 · residual))`, added to every sum of
    /// squares.
    pub(super) epsilon: i64,
    /// The rotary base.
    pub(super) rotary_base: f64,
    pub(super) powers: PowerTable,
    pub(super) gates: GateTable,
}

impl IntegerModel {
    /// `model` in integers of the widths `options` gives.
    ///
    /// # Errors
    ///
    /// Fails if an entry of the embedding at the residual's fraction is
    /// 2⁶² or more, past what the native pass has room for.
    ///
    /// # Panics
    ///
    /// Panics if a width is out of the range its table or its matrix
    /// allows: weights of 2 to 31 bits, multipliers of 1 to 32, powers to
    /// 62, exponents to 20, gates to 18.
    pub fn quantise(model: &FloatModel, options: QuantiseOptions) -> Result<Self, IntegerError> {
        let shape = *model.shape();
        let weights = model.weights();
        let constants = model.constants();
        let power = |fraction: super::Fraction| 2_f64.powi(fraction.0 as i32);
        let ratio = |output: super::Fraction, input: super::Fraction| power(output) / power(input);
        let root_width = (shape.width() as f64).sqrt();
        let folded = |gains: &[f32]| -> Vec<f64> {
            gains.iter().map(|&gain| f64::from(gain) * root_width).collect()
        };
        let matrix = |matrix, columns: Option<&[f64]>, bits, factor| {
            IntegerMatrix::quantise(
                matrix,
                Quantisation { columns, bits, factor, multiplier_bits: options.multiplier_bits },
            )
        };
        let bits = options.weight_bits;
        let normalised = options.normalised;
        let temperature = std::f64::consts::LOG2_E / (shape.head_width() as f64).sqrt();
        let layers = weights
            .layers
            .iter()
            .map(|layer| {
                let attention = folded(&layer.attention_norm);
                let feed_forward = folded(&layer.feed_forward_norm);
                let attention = Some(attention.as_slice());
                let feed_forward = Some(feed_forward.as_slice());
                IntegerLayer {
                    query: matrix(
                        &layer.query,
                        attention,
                        bits,
                        ratio(options.query, normalised) * temperature,
                    ),
                    key: matrix(&layer.key, attention, bits, ratio(options.key, normalised)),
                    value: matrix(&layer.value, attention, bits, ratio(options.value, normalised)),
                    output: matrix(
                        &layer.output,
                        None,
                        bits,
                        ratio(options.residual, options.attended),
                    ),
                    gate: matrix(&layer.gate, feed_forward, bits, ratio(options.gate, normalised)),
                    up: matrix(&layer.up, feed_forward, bits, ratio(options.up, normalised)),
                    down: matrix(&layer.down, None, bits, ratio(options.residual, options.hidden)),
                }
            })
            .collect();
        let final_gains = folded(&weights.final_norm);
        let classifier = matrix(
            model.classifier(),
            Some(&final_gains),
            options.classifier_bits,
            ratio(options.logits, normalised),
        );
        let residual = power(options.residual);
        let limit = 2_f64.powi(62);
        let embedding = weights
            .embedding
            .entries()
            .iter()
            .map(|&entry| {
                let scaled = (f64::from(entry) * residual).round();
                if scaled.abs() < limit {
                    Ok(scaled as i64)
                } else {
                    Err(IntegerError::TooLarge { quantity: Quantity::Residual })
                }
            })
            .collect::<Result<_, _>>()?;
        let epsilon = (shape.width() as f64
            * f64::from(constants.norm_epsilon)
            * residual
            * residual)
            .round() as i64;
        Ok(Self {
            shape,
            options,
            embedding,
            layers,
            classifier,
            epsilon,
            rotary_base: f64::from(constants.rotary_base),
            powers: PowerTable::new(options.exponent, options.power),
            gates: GateTable::new(options.gate),
        })
    }

    /// The shape.
    #[must_use]
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The widths it was made with.
    #[must_use]
    pub const fn options(&self) -> &QuantiseOptions {
        &self.options
    }

    /// The blocks.
    #[must_use]
    pub fn layers(&self) -> &[IntegerLayer] {
        &self.layers
    }

    /// The classifier.
    #[must_use]
    pub const fn classifier(&self) -> &IntegerMatrix {
        &self.classifier
    }

    /// How many weights of the blocks and the classifier are zero, and how
    /// many there are.
    #[must_use]
    pub fn zero_weights(&self) -> (usize, usize) {
        let matrices = self
            .layers
            .iter()
            .flat_map(|layer| {
                [
                    &layer.query,
                    &layer.key,
                    &layer.value,
                    &layer.output,
                    &layer.gate,
                    &layer.up,
                    &layer.down,
                ]
            })
            .chain([&self.classifier]);
        matrices.fold((0, 0), |(zeros, all), matrix| {
            (zeros + matrix.zeros(), all + matrix.rows() * matrix.columns())
        })
    }
}
