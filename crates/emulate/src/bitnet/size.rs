//! How long the term of a model held as [`ModelWeights`] is in binary
//! lambda calculus: every constant a run of the library's `BitNet` binds,
//! each as its canonical term, the weights the term runs read.
//!
//! The whole term of a released model is far too large to build, so it is
//! measured a row at a time, on the graph. A matrix, the classifier's first
//! pass and the embedding are each a list of closed rows inside a fixed
//! frame, and a closed term is written the same way wherever it stands: so
//! a constant's length is that of its frame and of one list cell a row,
//! measured once on small terms, plus the length of each row, each built
//! alone and dropped. The small constants (the gains, the rotary angles,
//! the classifier's bounds) are built whole.

use lambda_library::components::FormTag;
use lambda_library::components::model::bitnet::{
    Bfloat16, ModelWeights, ScoreBoundsTerm, TernaryMatrix,
};
use lambda_library::evaluation::{Held, Rows};
use lambda_library::typed::{Boolean, Float, List, Pair};
use lambda_library::{Encoding, ProductForm};
use lambda_syntax::blc::encoded_length;
use lambda_term::{TermId, TermStore};

/// How many rows are built into one store before it is dropped.
const ROWS_A_STORE: usize = 256;

/// The length in bits of each part of a model's term in binary lambda
/// calculus.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ModelBits {
    /// The layers' ternary matrices, each its scale, its form and its rows.
    pub matrices: u64,
    /// The gains of every norm, the layers' and the final one.
    pub gains: u64,
    /// The rotary angles of every position of the context.
    pub rotary: u64,
    /// The classifier's first pass, in its form, and the bounds of its
    /// scores.
    pub classifier: u64,
    /// The embedding, a row of bfloat16 numbers a token.
    pub embedding: u64,
}

impl ModelBits {
    /// The whole term's: every part's.
    #[must_use]
    pub fn total(&self) -> u64 {
        [self.matrices, self.gains, self.rotary, self.classifier, self.embedding]
            .into_iter()
            .fold(0, u64::saturating_add)
    }
}

/// What a list and a pair add to the closed terms they hold.
struct Frames {
    /// The empty list.
    empty: u64,
    /// A cell of a list, beside its element and the rest.
    cell: u64,
    /// A pair, beside its two parts.
    pair: u64,
}

impl Frames {
    fn measured() -> Self {
        let mut store = TermStore::new();
        let length = |term: TermId, store: &TermStore| encoded_length(store, term);
        let no = Boolean::encode(&false, &mut store).term();
        let empty = List::<Boolean>::encode(&Vec::new(), &mut store).term();
        let one = List::<Boolean>::encode(&vec![false], &mut store).term();
        let pair = Pair::<Boolean, Boolean>::encode(&(false, false), &mut store).term();
        let (no, empty, one, pair) =
            (length(no, &store), length(empty, &store), length(one, &store), length(pair, &store));
        Self { empty, cell: one - empty - no, pair: pair - 2 * no }
    }

    /// The length of a list of `value`'s rows, each written as `row`
    /// writes it, built a few at a time.
    fn rows<V: Rows>(&self, value: &V, row: impl Fn(&V::Row, &mut TermStore) -> TermId) -> u64 {
        let mut length = self.empty;
        let mut store = TermStore::new();
        for index in 0..value.count() {
            if index % ROWS_A_STORE == 0 {
                store = TermStore::new();
            }
            let term = row(&value.row(index), &mut store);
            length = length.saturating_add(self.cell).saturating_add(encoded_length(&store, term));
        }
        length
    }
}

/// The length of `value`'s canonical term as the encoding `M`, built whole.
fn whole<M: Encoding>(value: &M::Value) -> u64 {
    let mut store = TermStore::new();
    let term = M::encode(value, &mut store).term();
    encoded_length(&store, term)
}

/// The length of the term of `matrix` as the library's `ScaledTernaryRows`
/// writes it:
/// its scale and its form in two pairs around the list of its rows.
fn matrix_bits<const P: usize, const W: usize>(
    frames: &Frames,
    matrix: &Held<TernaryMatrix<P, W>>,
) -> u64 {
    let matrix = matrix.value();
    let scale = whole::<Float<P, W>>(matrix.scale());
    let tag = whole::<FormTag>(&ProductForm::Ternary);
    let rows = frames.rows(matrix, |row, store| row.encode(store).term());
    (2 * frames.pair).saturating_add(scale).saturating_add(tag).saturating_add(rows)
}

/// The length of the term of `weights` in binary lambda calculus, part by
/// part, its classifier's first pass in `form`, the form it was held in,
/// measured a row at a time; see the [module](self).
#[must_use]
pub fn model_bits<const P: usize, const W: usize>(
    weights: &ModelWeights<P, W>,
    form: ProductForm,
) -> ModelBits {
    let frames = Frames::measured();
    let mut bits = ModelBits::default();
    let add = |part: &mut u64, length: u64| *part = part.saturating_add(length);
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
            add(&mut bits.matrices, matrix_bits(&frames, matrix));
        }
        for gains in [
            &attention.gains,
            &attention.sub_gains,
            &feed_forward.gains,
            &feed_forward.hidden_gains,
        ] {
            add(&mut bits.gains, whole::<List<Float<P, W>>>(gains.value()));
        }
    }
    add(&mut bits.gains, whole::<List<Float<P, W>>>(weights.final_gains().value()));
    for position in 0..weights.shape().context() {
        let row = weights.rotary_row(position).value();
        add(&mut bits.rotary, whole::<List<Pair<Float<P, W>, Float<P, W>>>>(row));
    }
    let classifier = weights.classifier();
    let first_pass = classifier.first_pass.value();
    let rows = frames.rows(first_pass, |row, store| row.encode(store).term());
    let tag = whole::<FormTag>(&form);
    add(&mut bits.classifier, frames.pair.saturating_add(tag).saturating_add(rows));
    add(&mut bits.classifier, whole::<ScoreBoundsTerm>(classifier.bounds.value()));
    let embedding = classifier.embedding.value();
    let row =
        |row: &Vec<Bfloat16>, store: &mut TermStore| List::<Float<8, 8>>::encode(row, store).term();
    add(&mut bits.embedding, frames.rows(embedding, row));
    bits
}

/// The length of the terms of `weights`, each constant built whole: what
/// [`model_bits`] measures a row at a time, for a model small enough to
/// build.
#[cfg(test)]
pub(crate) fn model_bits_whole<const P: usize, const W: usize>(
    weights: &ModelWeights<P, W>,
) -> ModelBits {
    use lambda_library::components::model::bitnet::{BfloatRows, FirstPassTerm, ScaledTernaryRows};
    let mut bits = ModelBits::default();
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
            bits.matrices += whole::<ScaledTernaryRows<P, W>>(matrix.value());
        }
        for gains in [
            &attention.gains,
            &attention.sub_gains,
            &feed_forward.gains,
            &feed_forward.hidden_gains,
        ] {
            bits.gains += whole::<List<Float<P, W>>>(gains.value());
        }
    }
    bits.gains += whole::<List<Float<P, W>>>(weights.final_gains().value());
    for position in 0..weights.shape().context() {
        let row = weights.rotary_row(position).value();
        bits.rotary += whole::<List<Pair<Float<P, W>, Float<P, W>>>>(row);
    }
    let classifier = weights.classifier();
    bits.classifier = whole::<FirstPassTerm>(classifier.first_pass.value())
        + whole::<ScoreBoundsTerm>(classifier.bounds.value());
    bits.embedding = whole::<BfloatRows>(classifier.embedding.value());
    bits
}
