//! The integer model run forward, one position at a time.

use super::arithmetic::round_shift;
use super::error::{IntegerError, Quantity};
use super::magnitudes::Magnitudes;
use super::matrix::IntegerMatrix;
use super::model::IntegerModel;
use super::steps::{NativeSteps, Product, Rows, Steps};
use super::tables::rotary_row;
use crate::journal::ModelPart;
use crate::model::{Position, Tensor, TokenId};
use crate::staged::Step;

/// `x / 2^places` rounded as [`round_shift`] rounds, or `x · 2^−places`
/// for a negative number of places.
fn shift(x: i128, places: i64) -> i128 {
    if places >= 0 {
        round_shift(x, u32::try_from(places).expect("a shift within an i128"))
    } else {
        x << places.unsigned_abs()
    }
}

/// A value of `quantity` stored in an `i64`.
fn stored(value: i128, quantity: Quantity) -> Result<i64, IntegerError> {
    i64::try_from(value).map_err(|_| IntegerError::TooLarge { quantity })
}

/// The scratch space of one position.
#[derive(Default)]
struct Scratch {
    stream: Vec<i64>,
    normalised: Vec<i64>,
    query: Vec<i64>,
    key: Vec<i64>,
    value: Vec<i64>,
    attended: Vec<i64>,
    added: Vec<i64>,
    scores: Vec<i128>,
    powers: Vec<i64>,
    /// Exact products before they are rescaled.
    products: Vec<i128>,
    /// Cached keys or values gathered into the rows of a product.
    gathered: Vec<i64>,
    gate: Vec<i64>,
    up: Vec<i64>,
    logits: Vec<i64>,
}

/// An integer model run forward, one position after another, with a cache
/// of keys and values: what [`FloatForward`](crate::FloatForward) is for
/// the float model, in the integer definition the
/// [module](super) states.
///
/// It is the native pass for sweeps: a checked stand-in for the library's
/// native step ([`ModelForward`] on [`IntegerModel::model_weights`]),
/// with a test that pins their agreement at every position of a context,
/// and the fact that they agreed on every position of every
/// configuration of SmolLM2-135M that was run through both. The reason
/// is cost: at 135M's size the library's step, on integers of any size,
/// took about five and a half seconds a position, some forty times as
/// long as this pass on machine integers, measured side by side.
///
/// [`ModelForward`]: lambda_library::components::model::llama::ModelForward
pub struct IntegerForward<'model> {
    model: &'model IntegerModel,
    keys: Vec<Vec<i64>>,
    values: Vec<Vec<i64>>,
    position: usize,
    magnitudes: Magnitudes,
    scratch: Scratch,
}

impl<'model> IntegerForward<'model> {
    /// A forward pass of `model` at the first position.
    #[must_use]
    pub fn new(model: &'model IntegerModel) -> Self {
        let shape = model.shape();
        let scratch = Scratch {
            stream: vec![0; shape.width()],
            normalised: vec![0; shape.width()],
            query: vec![0; shape.width()],
            key: vec![0; shape.key_value_width()],
            value: vec![0; shape.key_value_width()],
            attended: vec![0; shape.width()],
            added: vec![0; shape.width()],
            gate: vec![0; shape.hidden()],
            up: vec![0; shape.hidden()],
            logits: vec![0; shape.vocabulary()],
            ..Scratch::default()
        };
        Self {
            model,
            keys: vec![Vec::new(); shape.layers()],
            values: vec![Vec::new(); shape.layers()],
            position: 0,
            magnitudes: Magnitudes::default(),
            scratch,
        }
    }

    /// The position the next step computes.
    #[must_use]
    pub fn position(&self) -> Position {
        Position(
            u32::try_from(self.position).unwrap_or_else(|_| unreachable!("within the context")),
        )
    }

    /// The largest magnitude of every quantity since the pass was made.
    #[must_use]
    pub const fn magnitudes(&self) -> &Magnitudes {
        &self.magnitudes
    }

    /// Forgets every position, to start a new sequence. The magnitudes
    /// are kept.
    pub fn reset(&mut self) {
        self.keys.iter_mut().chain(&mut self.values).for_each(Vec::clear);
        self.position = 0;
    }

    /// Computes the next position with `token` at it, and gives every
    /// token's score for the position after, at the
    /// [`logits`](super::QuantiseOptions::logits) fraction.
    ///
    /// # Errors
    ///
    /// Fails if `token` is past the vocabulary or the context is full,
    /// and changes nothing then; or if a quantity outgrows an `i64`, which
    /// leaves the pass to be [reset](Self::reset).
    pub fn step(&mut self, token: TokenId) -> Result<&[i64], IntegerError> {
        self.step_with(token, &mut NativeSteps)
    }

    /// [`step`](Self::step) with every step computed by `steps`: the exact
    /// products of matrices and vectors (the weights', the scores', the
    /// values weighted by the powers) as [`Product`]s, and every other
    /// step as a native one of its [`Step`].
    ///
    /// # Errors
    ///
    /// Fails as [`step`](Self::step) does, and wherever `steps` fails; a
    /// failure of `steps` leaves the pass to be [reset](Self::reset).
    pub fn step_with<S: Steps>(
        &mut self,
        token: TokenId,
        steps: &mut S,
    ) -> Result<&[i64], S::Error> {
        let model = self.model;
        let shape = model.shape();
        if token.index() >= shape.vocabulary() {
            let vocabulary = shape.vocabulary();
            return Err(IntegerError::TokenOutOfRange { token, vocabulary }.into());
        }
        if self.position >= shape.context() {
            return Err(IntegerError::ContextFull { context: shape.context() }.into());
        }
        let options = *model.options();
        let position = self.position();
        let (width, head_width) = (shape.width(), shape.head_width());
        let key_value_width = shape.key_value_width();
        let rotary = rotary_row(position.0, head_width / 2, model.rotary_base, options.rotary);
        let magnitudes = &mut self.magnitudes;
        let scratch = &mut self.scratch;
        let count = |count: usize| count as u64;
        let (query_width, hidden) = (shape.heads() * head_width, shape.hidden());
        steps.native(Step::Embedding, count(width), || {
            scratch.stream.copy_from_slice(&model.embedding[token.index() * width..][..width]);
            magnitudes.note_all(Quantity::Residual, &scratch.stream);
        });
        let positions = self.position + 1;
        let exponent_shift =
            i64::from(options.query.0 + options.key.0) - i64::from(options.exponent.0);
        let output_shift = i64::from(options.power.0 + options.attention_reciprocal_bits)
            + i64::from(options.value.0)
            - i64::from(options.attended.0);
        let hidden_shift = i64::from(options.gate.0 + options.up.0) - i64::from(options.hidden.0);
        let layers = model.layers.iter().zip(&mut self.keys).zip(&mut self.values);
        for (number, ((layer, keys), values)) in layers.enumerate() {
            let part = |tensor| ModelPart::layer(tensor, number);
            normalise(steps, model, &scratch.stream, &mut scratch.normalised, magnitudes)?;
            let matrices = [
                (&layer.query, Tensor::Query, &mut scratch.query, Quantity::Query),
                (&layer.key, Tensor::Key, &mut scratch.key, Quantity::Key),
                (&layer.value, Tensor::Value, &mut scratch.value, Quantity::Value),
            ];
            for (matrix, tensor, output, quantity) in matrices {
                let input = &scratch.normalised;
                apply(steps, matrix, part(tensor), input, &mut scratch.products, output, quantity)?;
            }
            // Four multiplications, two sums and two shifts a pair.
            steps.native(Step::Rotation, count(4 * (query_width + key_value_width)), || {
                rotate(&mut scratch.query, head_width, &rotary, options.rotary.0, Quantity::Query)?;
                rotate(&mut scratch.key, head_width, &rotary, options.rotary.0, Quantity::Key)?;
                magnitudes.note_all(Quantity::Query, &scratch.query);
                magnitudes.note_all(Quantity::Key, &scratch.key);
                magnitudes.note_all(Quantity::Value, &scratch.value);
                keys.extend_from_slice(&scratch.key);
                values.extend_from_slice(&scratch.value);
                Ok::<(), IntegerError>(())
            })?;
            for head in 0..shape.heads() {
                let offset = (head / shape.group()) * head_width;
                let query = &scratch.query[head * head_width..(head + 1) * head_width];
                // The keys of the head's key-value head, position after
                // position: a matrix of a row a position.
                scratch.gathered.clear();
                for earlier in 0..positions {
                    scratch.gathered.extend_from_slice(
                        &keys[earlier * key_value_width + offset..][..head_width],
                    );
                }
                let scores = Product {
                    step: Step::Scores,
                    rows: Rows::Activations(&scratch.gathered),
                    columns: head_width,
                    input: query,
                };
                steps.product(scores, &mut scratch.scores)?;
                // The greatest score, then a difference, a shift, a lookup
                // and a sum a score; then the sum's reciprocal.
                let sum = steps.native(Step::Softmax, count(5 * positions), || {
                    softmax(&scratch.scores, exponent_shift, model, &mut scratch.powers, magnitudes)
                });
                let bits = options.power.0 + options.attention_reciprocal_bits;
                let reciprocal = to_i128(steps.reciprocal(sum, bits)?)?;
                // The values of the head turned on their side: a row an
                // entry, a column a position.
                scratch.gathered.clear();
                for entry in 0..head_width {
                    scratch.gathered.extend(
                        (0..positions)
                            .map(|earlier| values[earlier * key_value_width + offset + entry]),
                    );
                }
                let weighted = Product {
                    step: Step::WeightedValues,
                    rows: Rows::Activations(&scratch.gathered),
                    columns: positions,
                    input: &scratch.powers,
                };
                steps.product(weighted, &mut scratch.products)?;
                let received = &mut scratch.attended[head * head_width..(head + 1) * head_width];
                steps.native(Step::Rescale, count(2 * head_width), || {
                    for (slot, &accumulated) in received.iter_mut().zip(&scratch.products) {
                        let attended = shift(accumulated * reciprocal, output_shift);
                        *slot = stored(attended, Quantity::Attended)?;
                    }
                    Ok::<(), IntegerError>(())
                })?;
            }
            magnitudes.note_all(Quantity::Attended, &scratch.attended);
            let (output, attended) = (&layer.output, &scratch.attended);
            apply(
                steps,
                output,
                part(Tensor::Output),
                attended,
                &mut scratch.products,
                &mut scratch.added,
                Quantity::Residual,
            )?;
            steps.native(Step::Residual, count(width), || {
                add(&mut scratch.stream, &scratch.added, magnitudes)
            })?;
            normalise(steps, model, &scratch.stream, &mut scratch.normalised, magnitudes)?;
            let normalised = &scratch.normalised;
            apply(
                steps,
                &layer.gate,
                part(Tensor::Gate),
                normalised,
                &mut scratch.products,
                &mut scratch.gate,
                Quantity::Gate,
            )?;
            apply(
                steps,
                &layer.up,
                part(Tensor::Up),
                normalised,
                &mut scratch.products,
                &mut scratch.up,
                Quantity::Up,
            )?;
            // A lookup, a multiplication and a shift an entry.
            steps.native(Step::GatedUnit, count(3 * hidden), || {
                magnitudes.note_all(Quantity::Gate, &scratch.gate);
                magnitudes.note_all(Quantity::Up, &scratch.up);
                for (gate, &up) in scratch.gate.iter_mut().zip(&scratch.up) {
                    let gated = i128::from(model.gates.get(*gate)) * i128::from(up);
                    *gate = stored(shift(gated, hidden_shift), Quantity::Hidden)?;
                }
                magnitudes.note_all(Quantity::Hidden, &scratch.gate);
                Ok::<(), IntegerError>(())
            })?;
            let (down, hidden) = (&layer.down, &scratch.gate);
            apply(
                steps,
                down,
                part(Tensor::Down),
                hidden,
                &mut scratch.products,
                &mut scratch.added,
                Quantity::Residual,
            )?;
            steps.native(Step::Residual, count(width), || {
                add(&mut scratch.stream, &scratch.added, magnitudes)
            })?;
        }
        normalise(steps, model, &scratch.stream, &mut scratch.normalised, magnitudes)?;
        let (classifier, normalised) = (&model.classifier, &scratch.normalised);
        apply(
            steps,
            classifier,
            ModelPart::model(Tensor::Classifier),
            normalised,
            &mut scratch.products,
            &mut scratch.logits,
            Quantity::Logit,
        )?;
        magnitudes.note_all(Quantity::Logit, &scratch.logits);
        self.position += 1;
        Ok(&self.scratch.logits)
    }
}

/// `output = rescale(matrix · input)`: the exact product as a
/// [`Product`] of [`Step::WeightProduct`], then every row's rescaling as a
/// native [`Step::Rescale`].
fn apply<S: Steps>(
    steps: &mut S,
    matrix: &IntegerMatrix,
    part: ModelPart,
    input: &[i64],
    products: &mut Vec<i128>,
    output: &mut [i64],
    quantity: Quantity,
) -> Result<(), S::Error> {
    let product = Product {
        step: Step::WeightProduct,
        rows: Rows::Weights { part, entries: matrix.weights() },
        columns: matrix.columns(),
        input,
    };
    steps.product(product, products)?;
    // A multiplication and a shift a row.
    let operations = 2 * matrix.rows() as u64;
    steps.native(Step::Rescale, operations, || matrix.rescale(products, output, quantity))?;
    Ok(())
}

/// The powers of one head's scores and their sum: `d = ⟦max z − z⟧`,
/// `e = table(d)`, `Σ e`.
fn softmax(
    scores: &[i128],
    exponent_shift: i64,
    model: &IntegerModel,
    powers: &mut Vec<i64>,
    magnitudes: &mut Magnitudes,
) -> u128 {
    let greatest = scores.iter().copied().max().unwrap_or(0);
    powers.clear();
    let mut sum = 0_i128;
    for &score in scores {
        magnitudes.note(Quantity::Score, score);
        let distance = shift(greatest - score, exponent_shift);
        magnitudes.note(Quantity::Exponent, distance);
        let power = model.powers.get(u64::try_from(distance).unwrap_or(u64::MAX));
        sum += i128::from(power);
        powers.push(power);
    }
    u128::try_from(sum).unwrap_or_else(|_| unreachable!("powers are not negative"))
}

/// A reciprocal as the signed integer it multiplies. A reciprocal at
/// `bits` is at most `2^bits` and always fits; one that a term computed
/// wrongly may not, and is refused rather than wrapped.
fn to_i128(value: u128) -> Result<i128, IntegerError> {
    i128::try_from(value).map_err(|_| IntegerError::TooLarge { quantity: Quantity::Root })
}

/// `stream += added`, entry by entry.
fn add(stream: &mut [i64], added: &[i64], magnitudes: &mut Magnitudes) -> Result<(), IntegerError> {
    for (x, a) in stream.iter_mut().zip(added) {
        *x = x.checked_add(*a).ok_or(IntegerError::TooLarge { quantity: Quantity::Residual })?;
    }
    magnitudes.note_all(Quantity::Residual, stream);
    Ok(())
}

/// The root-mean-square normalisation: `r = ⌊√(Σ x² + ε)⌋`, one
/// reciprocal `ι = round(2^N / r)`, and every entry
/// `round(x · ι / 2^(N − normalised))`. The sum of squares and the scaling
/// are steps of [`Step::Normalisation`], each two operations an entry; the
/// root and the reciprocal are steps of their own.
fn normalise<S: Steps>(
    steps: &mut S,
    model: &IntegerModel,
    stream: &[i64],
    output: &mut [i64],
    magnitudes: &mut Magnitudes,
) -> Result<(), S::Error> {
    let options = model.options();
    let too_large = IntegerError::TooLarge { quantity: Quantity::Root };
    let entries = 2 * stream.len() as u64;
    let sum = steps.native(Step::Normalisation, entries + 1, || {
        let mut sum = u128::try_from(model.epsilon).map_err(|_| too_large)?;
        for &x in stream {
            let square = u128::from(x.unsigned_abs()) * u128::from(x.unsigned_abs());
            sum = sum.checked_add(square).ok_or(too_large)?;
        }
        Ok::<u128, IntegerError>(sum)
    })?;
    let root = steps.square_root(sum)?;
    magnitudes.note(Quantity::Root, i128::try_from(root).unwrap_or(i128::MAX));
    let inverse = to_i128(steps.reciprocal(root, options.norm_reciprocal_bits)?)?;
    let places = i64::from(options.norm_reciprocal_bits) - i64::from(options.normalised.0);
    steps.native(Step::Normalisation, entries, || {
        for (out, &x) in output.iter_mut().zip(stream) {
            *out = stored(shift(i128::from(x) * inverse, places), Quantity::Normalised)?;
        }
        magnitudes.note_all(Quantity::Normalised, output);
        Ok::<(), IntegerError>(())
    })?;
    Ok(())
}

/// Turns every pair of every head of `vector` by the angles of `rotary`:
/// `(round((a·c − b·s) / 2^f), round((a·s + b·c) / 2^f))`.
fn rotate(
    vector: &mut [i64],
    head_width: usize,
    rotary: &[(i64, i64)],
    fraction: u32,
    quantity: Quantity,
) -> Result<(), IntegerError> {
    for head in vector.chunks_exact_mut(head_width) {
        for (entries, &(cosine, sine)) in head.chunks_exact_mut(2).zip(rotary) {
            let (a, b) = (i128::from(entries[0]), i128::from(entries[1]));
            let (c, s) = (i128::from(cosine), i128::from(sine));
            entries[0] = stored(round_shift(a * c - b * s, fraction), quantity)?;
            entries[1] = stored(round_shift(a * s + b * c, fraction), quantity)?;
        }
    }
    Ok(())
}
