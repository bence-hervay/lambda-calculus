//! The integer model run forward, one position at a time.

use super::arithmetic::{reciprocal, round_shift, square_root};
use super::error::{IntegerError, Quantity};
use super::magnitudes::Magnitudes;
use super::model::IntegerModel;
use super::tables::rotary_row;
use crate::model::{Position, TokenId};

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
    gate: Vec<i64>,
    up: Vec<i64>,
    logits: Vec<i64>,
}

/// An integer model run forward, one position after another, with a cache
/// of keys and values: what [`FloatForward`](crate::FloatForward) is for
/// the float model, in the integer definition the
/// [module](super) states.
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
        let model = self.model;
        let shape = model.shape();
        if token.index() >= shape.vocabulary() {
            return Err(IntegerError::TokenOutOfRange { token, vocabulary: shape.vocabulary() });
        }
        if self.position >= shape.context() {
            return Err(IntegerError::ContextFull { context: shape.context() });
        }
        let options = *model.options();
        let position = self.position();
        let (width, head_width) = (shape.width(), shape.head_width());
        let key_value_width = shape.key_value_width();
        let rotary = rotary_row(position.0, head_width / 2, model.rotary_base, options.rotary);
        let magnitudes = &mut self.magnitudes;
        let scratch = &mut self.scratch;
        scratch.stream.copy_from_slice(&model.embedding[token.index() * width..][..width]);
        magnitudes.note_all(Quantity::Residual, &scratch.stream);
        let positions = self.position + 1;
        for ((layer, keys), values) in model.layers.iter().zip(&mut self.keys).zip(&mut self.values)
        {
            normalise(model, &scratch.stream, &mut scratch.normalised, magnitudes)?;
            magnitudes.note_all(Quantity::Normalised, &scratch.normalised);
            layer.query.apply(&scratch.normalised, &mut scratch.query, Quantity::Query)?;
            layer.key.apply(&scratch.normalised, &mut scratch.key, Quantity::Key)?;
            layer.value.apply(&scratch.normalised, &mut scratch.value, Quantity::Value)?;
            rotate(&mut scratch.query, head_width, &rotary, options.rotary.0, Quantity::Query)?;
            rotate(&mut scratch.key, head_width, &rotary, options.rotary.0, Quantity::Key)?;
            magnitudes.note_all(Quantity::Query, &scratch.query);
            magnitudes.note_all(Quantity::Key, &scratch.key);
            magnitudes.note_all(Quantity::Value, &scratch.value);
            keys.extend_from_slice(&scratch.key);
            values.extend_from_slice(&scratch.value);
            let exponent_shift =
                i64::from(options.query.0 + options.key.0) - i64::from(options.exponent.0);
            let output_shift = i64::from(options.power.0 + options.attention_reciprocal_bits)
                + i64::from(options.value.0)
                - i64::from(options.attended.0);
            for head in 0..shape.heads() {
                let offset = (head / shape.group()) * head_width;
                let query = &scratch.query[head * head_width..(head + 1) * head_width];
                scratch.scores.clear();
                for earlier in 0..positions {
                    let key = &keys[earlier * key_value_width + offset..][..head_width];
                    let score: i128 =
                        query.iter().zip(key).map(|(&q, &k)| i128::from(q) * i128::from(k)).sum();
                    magnitudes.note(Quantity::Score, score);
                    scratch.scores.push(score);
                }
                let greatest = scratch.scores.iter().copied().max().unwrap_or(0);
                scratch.powers.clear();
                let mut sum = 0_i128;
                for &score in &scratch.scores {
                    let distance = shift(greatest - score, exponent_shift);
                    magnitudes.note(Quantity::Exponent, distance);
                    let power = model.powers.get(u64::try_from(distance).unwrap_or(u64::MAX));
                    sum += i128::from(power);
                    scratch.powers.push(power);
                }
                let sum =
                    u128::try_from(sum).unwrap_or_else(|_| unreachable!("powers are not negative"));
                let reciprocal =
                    reciprocal(sum, options.power.0 + options.attention_reciprocal_bits) as i128;
                let received = &mut scratch.attended[head * head_width..(head + 1) * head_width];
                for (entry, slot) in received.iter_mut().enumerate() {
                    let mut accumulated = 0_i128;
                    for (earlier, &power) in scratch.powers.iter().enumerate() {
                        let value = values[earlier * key_value_width + offset + entry];
                        accumulated += i128::from(power) * i128::from(value);
                    }
                    let attended = shift(accumulated * reciprocal, output_shift);
                    *slot = stored(attended, Quantity::Attended)?;
                }
            }
            magnitudes.note_all(Quantity::Attended, &scratch.attended);
            layer.output.apply(&scratch.attended, &mut scratch.added, Quantity::Residual)?;
            add(&mut scratch.stream, &scratch.added)?;
            magnitudes.note_all(Quantity::Residual, &scratch.stream);
            normalise(model, &scratch.stream, &mut scratch.normalised, magnitudes)?;
            magnitudes.note_all(Quantity::Normalised, &scratch.normalised);
            layer.gate.apply(&scratch.normalised, &mut scratch.gate, Quantity::Gate)?;
            layer.up.apply(&scratch.normalised, &mut scratch.up, Quantity::Up)?;
            magnitudes.note_all(Quantity::Gate, &scratch.gate);
            magnitudes.note_all(Quantity::Up, &scratch.up);
            let hidden_shift =
                i64::from(options.gate.0 + options.up.0) - i64::from(options.hidden.0);
            for (gate, &up) in scratch.gate.iter_mut().zip(&scratch.up) {
                let gated = i128::from(model.gates.get(*gate)) * i128::from(up);
                *gate = stored(shift(gated, hidden_shift), Quantity::Hidden)?;
            }
            magnitudes.note_all(Quantity::Hidden, &scratch.gate);
            layer.down.apply(&scratch.gate, &mut scratch.added, Quantity::Residual)?;
            add(&mut scratch.stream, &scratch.added)?;
            magnitudes.note_all(Quantity::Residual, &scratch.stream);
        }
        normalise(model, &scratch.stream, &mut scratch.normalised, magnitudes)?;
        magnitudes.note_all(Quantity::Normalised, &scratch.normalised);
        model.classifier.apply(&scratch.normalised, &mut scratch.logits, Quantity::Logit)?;
        magnitudes.note_all(Quantity::Logit, &scratch.logits);
        self.position += 1;
        Ok(&self.scratch.logits)
    }
}

/// `stream += added`, entry by entry.
fn add(stream: &mut [i64], added: &[i64]) -> Result<(), IntegerError> {
    for (x, a) in stream.iter_mut().zip(added) {
        *x = x.checked_add(*a).ok_or(IntegerError::TooLarge { quantity: Quantity::Residual })?;
    }
    Ok(())
}

/// The root-mean-square normalisation: `r = ⌊√(Σ x² + ε)⌋`, one
/// reciprocal `ι = round(2^N / r)`, and every entry
/// `round(x · ι / 2^(N − normalised))`.
fn normalise(
    model: &IntegerModel,
    stream: &[i64],
    output: &mut [i64],
    magnitudes: &mut Magnitudes,
) -> Result<(), IntegerError> {
    let options = model.options();
    let too_large = IntegerError::TooLarge { quantity: Quantity::Root };
    let mut sum = u128::try_from(model.epsilon).map_err(|_| too_large)?;
    for &x in stream {
        let square = u128::from(x.unsigned_abs()) * u128::from(x.unsigned_abs());
        sum = sum.checked_add(square).ok_or(too_large)?;
    }
    let root = square_root(sum);
    magnitudes.note(Quantity::Root, i128::try_from(root).unwrap_or(i128::MAX));
    let inverse = reciprocal(root, options.norm_reciprocal_bits) as i128;
    let places = i64::from(options.norm_reciprocal_bits) - i64::from(options.normalised.0);
    for (out, &x) in output.iter_mut().zip(stream) {
        *out = stored(shift(i128::from(x) * inverse, places), Quantity::Normalised)?;
    }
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
