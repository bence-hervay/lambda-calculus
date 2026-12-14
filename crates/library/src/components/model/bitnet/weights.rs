//! The weights of the parts of a `BitNet` layer and of its classifier,
//! each held under a name of its own (`layer 3 gate`), so that a journal
//! refers to it without copying it.

use super::classifier::{
    Classifier, ClassifierError, ClassifyOptions, FirstPassRows, Reach, ScoreBounds,
};
use super::components::stream_factor;
use super::embedding::Embedding;
use super::matrix::TernaryMatrix;
use crate::ProductForm;
use crate::evaluation::{Held, HeldName, Lifetime};
use crate::number::{Floating, Natural};

/// The numbers every layer reads besides its weights: the
/// normalisations' `ε`, the floor of a quantisation's largest magnitude,
/// the divisor of a head's scores, `√(head width)`, and how many query
/// heads share a key-value head.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LayerConstants<const P: usize, const W: usize> {
    /// The normalisations' `ε`.
    pub epsilon: Floating<P, W>,
    /// The floor of a quantisation's largest magnitude.
    pub floor: Floating<P, W>,
    /// The divisor of a head's scores.
    pub head_scale: Floating<P, W>,
    /// The query heads a key-value head serves.
    pub group: u64,
}

/// The weights of a layer's attention part: the gains of the
/// normalisation before it, the query, key and value matrices, the gains
/// of the normalisation of what the heads receive, and the output matrix.
#[derive(Clone, PartialEq, Debug)]
pub struct AttentionWeights<const P: usize, const W: usize> {
    /// The gains of the normalisation of the stream, a gain an entry.
    pub gains: Held<Vec<Floating<P, W>>>,
    /// `width × width`.
    pub query: Held<TernaryMatrix<P, W>>,
    /// `key-value width × width`.
    pub key: Held<TernaryMatrix<P, W>>,
    /// `key-value width × width`.
    pub value: Held<TernaryMatrix<P, W>>,
    /// The gains of the normalisation of what the heads receive.
    pub sub_gains: Held<Vec<Floating<P, W>>>,
    /// `width × width`.
    pub output: Held<TernaryMatrix<P, W>>,
}

impl<const P: usize, const W: usize> AttentionWeights<P, W> {
    /// The parts of layer `layer`'s attention part, each held under its
    /// name: `layer 3 attention gains`, `layer 3 query`, and so on; the
    /// gains for the session and the matrices for `lifetime`, as
    /// [`FeedForwardWeights::new`] holds them.
    #[must_use]
    pub fn new(
        layer: usize,
        gains: Vec<Floating<P, W>>,
        [query, key, value, output]: [TernaryMatrix<P, W>; 4],
        sub_gains: Vec<Floating<P, W>>,
        lifetime: Lifetime,
    ) -> Self {
        let name = |part: &str| HeldName::new(format!("layer {layer} {part}"));
        let matrix = |part: &str, matrix| Held::with_lifetime(name(part), matrix, lifetime);
        Self {
            gains: Held::new(name("attention gains"), gains),
            query: matrix("query", query),
            key: matrix("key", key),
            value: matrix("value", value),
            sub_gains: Held::new(name("attention sub-gains"), sub_gains),
            output: matrix("output", output),
        }
    }
}

/// The weights of a layer: its attention part and its feed-forward part.
#[derive(Clone, PartialEq, Debug)]
pub struct LayerWeights<const P: usize, const W: usize> {
    /// The attention part.
    pub attention: AttentionWeights<P, W>,
    /// The feed-forward part.
    pub feed_forward: FeedForwardWeights<P, W>,
}

/// The weights of a layer's feed-forward part: the gains of the
/// normalisation before it, the gate, up and down matrices, and the gains
/// of the normalisation of the hidden layer between them.
#[derive(Clone, PartialEq, Debug)]
pub struct FeedForwardWeights<const P: usize, const W: usize> {
    /// The gains of the normalisation of the stream, a gain an entry.
    pub gains: Held<Vec<Floating<P, W>>>,
    /// `hidden × width`.
    pub gate: Held<TernaryMatrix<P, W>>,
    /// `hidden × width`.
    pub up: Held<TernaryMatrix<P, W>>,
    /// The gains of the normalisation of the hidden layer.
    pub hidden_gains: Held<Vec<Floating<P, W>>>,
    /// `width × hidden`.
    pub down: Held<TernaryMatrix<P, W>>,
}

impl<const P: usize, const W: usize> FeedForwardWeights<P, W> {
    /// The parts of layer `layer`'s feed-forward part, each held under its
    /// name: `layer 3 feed-forward gains`, `layer 3 gate`, and so on. The
    /// gains, which every step reads whole, are held for the session; the
    /// matrices for `lifetime`, which for a released model is
    /// [`Lifetime::Application`]: a matrix is never a term held whole, and
    /// a row is a term only while a product reads it.
    #[must_use]
    pub fn new(
        layer: usize,
        gains: Vec<Floating<P, W>>,
        [gate, up, down]: [TernaryMatrix<P, W>; 3],
        hidden_gains: Vec<Floating<P, W>>,
        lifetime: Lifetime,
    ) -> Self {
        let name = |part: &str| HeldName::new(format!("layer {layer} {part}"));
        let matrix = |part: &str, matrix| Held::with_lifetime(name(part), matrix, lifetime);
        Self {
            gains: Held::new(name("feed-forward gains"), gains),
            gate: matrix("gate", gate),
            up: matrix("up", up),
            hidden_gains: Held::new(name("hidden gains"), hidden_gains),
            down: matrix("down", down),
        }
    }
}

/// The classifier as its components take it: the factor `2^q` of the
/// stream's integers, the first pass's rows held in a form of the integer
/// product, the constants of the bound, the embedding, whose rows the
/// second pass scores and a step begins with, and the factor `2^f` of the
/// logits a draw reads.
#[derive(Clone, PartialEq, Debug)]
pub struct ClassifierWeights<const P: usize, const W: usize> {
    /// `2^q`, in the format.
    pub factor: Floating<P, W>,
    /// The rows of the first pass, as integers in a form.
    pub first_pass: Held<FirstPassRows>,
    /// The constants of the bound.
    pub bounds: Held<ScoreBounds>,
    /// The embedding.
    pub embedding: Held<Embedding>,
    /// `2^f`, in the format, for the logits of the reach.
    pub logit_factor: Floating<P, W>,
    /// The reach the candidates cover.
    pub reach: Reach,
}

impl<const P: usize, const W: usize> ClassifierWeights<P, W> {
    /// The classifier of `embedding` with the choices of `options`, its
    /// first pass in `form`: the first pass's rows and the embedding,
    /// which a step reads a row at a time, held for `lifetime`, and the
    /// constants of the bound for the session.
    ///
    /// # Errors
    ///
    /// Fails as [`Classifier::new`] does, and if `form` holds no weight
    /// as wide as the width asks for.
    pub fn new(
        embedding: Embedding,
        options: ClassifyOptions,
        form: ProductForm,
        lifetime: Lifetime,
    ) -> Result<Self, ClassifierError> {
        let classifier = Classifier::<P, W>::new(&embedding, options)?;
        let widest = Natural::from((1_u64 << options.weight_width) - 1);
        if form.maximum_weight().is_some_and(|maximum| maximum < widest) {
            return Err(ClassifierError::Form { form, weight_width: options.weight_width });
        }
        let rows = FirstPassRows::new(form, classifier.rows()).expect("weights the form holds");
        Ok(Self {
            factor: stream_factor(options.fraction),
            first_pass: Held::with_lifetime(HeldName::new("classifier first pass"), rows, lifetime),
            bounds: Held::new(HeldName::new("classifier bounds"), classifier.bounds().clone()),
            embedding: Held::with_lifetime(HeldName::new("embedding"), embedding, lifetime),
            logit_factor: stream_factor(options.reach.logits),
            reach: options.reach,
        })
    }
}
