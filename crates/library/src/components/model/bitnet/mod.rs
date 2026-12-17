//! `BitNet` b1.58 as components of the library, in floating point of any
//! format: binary64, the faithful one, and binary32, the cheap one.
//!
//! Every component is a [`Component`](crate::evaluation::Component) in
//! [`components`]: a term of the library and a native definition written
//! against an [`Evaluator`](crate::evaluation::Evaluator) of the
//! components it is made of, which are the float family's
//! [components](crate::components::float::components). The native
//! definitions follow the order of operations of `lambda-emulate`'s
//! `BitNet` pass, operation for operation, so that the native evaluator,
//! the terms and the pass agree to the bit: every operation rounds once,
//! and every sum is a left fold from `+0` in index order.
//!
//! The queries and the keys turn by halves: the checkpoints store a head
//! with entry `i` paired with entry `i + h/2`, and the ternary matrices
//! are applied as stored, so no row is permuted, which would change the
//! order of a score's sum. [`RotateHalves`] does it with the float
//! family's turn and a rotary table held as a constant, the cosines and
//! sines computed natively as for the Llama.
//!
//! A ternary matrix is never a term held whole: one layer's matrices
//! would take hundreds of millions of nodes and the model more than the
//! store has handles. A [`TernaryMatrix`] is held natively, four weights a
//! byte, and a row is a term only while a product reads it: a released
//! model's matrices are held for each application
//! ([`Lifetime::Application`](crate::evaluation::Lifetime::Application)).
//! Its product is the integer family's product of a matrix held in a
//! form, in the [ternary form](crate::ProductForm::Ternary), so that the
//! group's definitions name no form and the product's laws are that
//! form's.
//!
//! A layer is a component, and so is its attention part ([`Layer`],
//! [`Attention`]): each a term of the whole part, with the keys and the
//! values of the positions before as lists, and a native definition that
//! applies its children. [`BitNetForward`] runs a whole model a position
//! at a time through those native definitions, as a straight line of the
//! children's applications, the float family's attention head among them,
//! the keys and values kept between positions; [`ModelWeights`] is the
//! model as it takes it. The token's row of the embedding is selected by
//! the Llama's lookup ([`Lookup`](components::Lookup)), an application
//! like any other.
//!
//! A whole position is one component too, [`Step`]: from the model held
//! as a constant ([`ModelParts`]), the log of what the positions before
//! added and a token, what the token's position adds and the scores of
//! the stream it leaves, the candidates of the classifier's first pass
//! [within](components::Within) its reach, with their scores and logits.
//! [`BitNetGeneration`] runs it in the rolling window of the control
//! family's loops, choosing the first best candidate, the token
//! `BitNetForward` finds, or drawing by the library's sampler with a
//! [`DrawTable`](components::DrawTable) the candidates' [`Reach`](classifier::Reach) covers,
//! which draws as it would among every token.

mod checks;
pub mod classifier;
pub mod components;
mod embedding;
mod forward;
mod laws;
mod matrix;
mod model;
pub mod step;
#[cfg(test)]
mod tests;
mod types;
mod weights;

pub use self::embedding::{Bfloat16, Embedding, EmbeddingError};
pub use self::forward::{BitNetForward, HeadCache, Prediction};
pub use self::matrix::{TernaryMatrix, TernaryMatrixError, TernaryRow, Trit};
pub use self::model::{ModelWeights, Part, WeightsError};
pub use self::step::{BitNetEntry, BitNetGeneration, EntryValue, HeadEntry, ModelParts, Step};
pub use self::types::{
    AttentionParts, BfloatRows, FeedForwardParts, FirstPassTerm, LayerConstantsTerm, LayerParts,
    ScaledTernaryRows, ScoreBoundsTerm,
};
pub use self::weights::{
    AttentionWeights, ClassifierWeights, FeedForwardWeights, LayerConstants, LayerWeights,
};

use self::checks::{
    SamplingValue, attention_parts, best_tokens, classified_streams, classifier_streams,
    embedded_tokens, feed_forward_parts, layer_parts, linear_maps, scored_choices, scored_rows,
    scored_streams, scored_tokens, ternary_maps, widened_streams, within_cases,
};
use self::classifier::{FirstPassRows, ScoreBounds};
use self::components::{
    Attention, Best, Candidates, Choose, ClassifierStream, Classify, Embed, FeedForward, HeadLists,
    Layer, Linear, PartResult, RotateHalves, Score, Scored, ScoredValue, Scores, Slice,
    TernaryApply, Within, drawn_from,
};
use crate::TokenId;
use crate::components::Naming;
use crate::components::control::generate::{ShowType, ShownRest};
use crate::components::model::llama::components::SamplingTerm;
use crate::evaluation::{Held, HeldName, SharedValue, TermCell, native};
use crate::number::{Floating, Integer, Natural};
use crate::reference::native::{binary, curried, ternary, unary};
use crate::typed::number::Binary;
use crate::typed::{
    Byte, Church, Float, FloatFormat, Function, Function2, Function3, Function4, Function5, List,
    Optional, Pair, Signed, Token, Vector,
};

/// The entries of a vector of `N`, from a native definition that gives as
/// many.
fn entries<T, const N: usize>(entries: Vec<T>) -> [T; N] {
    entries.try_into().unwrap_or_else(|_| unreachable!("a definition gives an entry for each"))
}

/// A value held under the name of what it stands for in a check.
fn held<T>(value: T) -> Held<T> {
    Held::new(HeldName::new("argument"), value)
}

crate::component_group! {
    /// The components of `BitNet` b1.58 in floating point of any format,
    /// each checked against its native definition.
    pub struct BitNet {
        family: "model",
        group: "bitnet",
        names: Naming::Prefixed(&["model"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `model_bitnet_rotate_halves format turns x`: every head of `x`, as wide as
    /// twice the table, its entry `i` turned with its entry `i + h/2` by
    /// the table's turn `i`.
    rotate_halves[P = 24, W = 8, T = 2, N = 9] = "model_bitnet_rotate_halves":
        Function3<
            FloatFormat<P, W>,
            Vector<Pair<Float<P, W>, Float<P, W>>, T>,
            Vector<Float<P, W>, N>,
            Vector<Float<P, W>, N>,
        >
        => ternary(
            |(): (), turns: [(Floating<P, W>, Floating<P, W>); T], x: [Floating<P, W>; N]| {
                let turned = native::<RotateHalves<P, W>>((&(), &held(turns.to_vec()), &x.to_vec()));
                entries::<_, N>(turned)
            },
        );

    /// `model_bitnet_slice s c x`: the `c` entries of `x` from the `s`th
    /// on.
    slice[P = 24, W = 8] = "model_bitnet_slice":
        Function3<Church, Church, List<Float<P, W>>, List<Float<P, W>>>
        => ternary(|start: u64, count: u64, x: Vec<Floating<P, W>>| {
            let cell = TermCell::new();
            native::<Slice<P, W>>((&start, &count, SharedValue::new(&x, &cell)))
        });

    /// `model_bitnet_ternary_apply format m s v`: the rows of `m`, in the
    /// ternary form, applied to the integers `v`, quantised with the scale
    /// `s`, and the sums scaled back by the scale of `m` over `s`.
    ternary_apply[P = 24, W = 8] = "model_bitnet_ternary_apply":
        Function4<
            FloatFormat<P, W>,
            ScaledTernaryRows<P, W>,
            Float<P, W>,
            List<Signed>,
            List<Float<P, W>>,
        >
        => curried(
            |(): (), matrix: TernaryMatrix<P, W>, scale: Floating<P, W>, integers: Vec<Integer>| {
                native::<TernaryApply<P, W>>((&(), &held(matrix), &scale, &integers))
            },
        ),
        checked with ternary_maps::<P, W>;

    /// `model_bitnet_linear format floor m x`: `x` quantised to eight bits
    /// with the floor `floor`, the ternary rows of `m` applied to the
    /// integers, and the sums scaled back by the scale of `m` over that of
    /// the quantisation.
    linear[P = 24, W = 8] = "model_bitnet_linear":
        Function4<
            FloatFormat<P, W>,
            Float<P, W>,
            ScaledTernaryRows<P, W>,
            List<Float<P, W>>,
            List<Float<P, W>>,
        >
        => curried(
            |(): (), floor: Floating<P, W>, matrix: TernaryMatrix<P, W>, x: Vec<Floating<P, W>>| {
                native::<Linear<P, W>>((&(), &floor, &held(matrix), &x))
            },
        ),
        checked with linear_maps::<P, W>;

    /// `model_bitnet_feed_forward format ε floor parts x`: the stream `x`
    /// with the feed-forward part of `parts` added; checked in binary16,
    /// where its every operation is cheapest.
    feed_forward[P = 11, W = 5, N = 2] = "model_bitnet_feed_forward":
        Function5<
            FloatFormat<P, W>,
            Float<P, W>,
            Float<P, W>,
            FeedForwardParts<P, W>,
            Vector<Float<P, W>, N>,
            Vector<Float<P, W>, N>,
        >
        => curried(
            |(): (),
             epsilon: Floating<P, W>,
             floor: Floating<P, W>,
             parts: FeedForwardWeights<P, W>,
             x: [Floating<P, W>; N]| {
                let added = native::<FeedForward<P, W>>((&(), &epsilon, &floor, &held(parts), &x.to_vec()));
                entries::<_, N>(added)
            },
        ),
        checked with feed_forward_parts::<P, W>;

    /// `model_bitnet_float32_attention format constants parts turns keys values x`:
    /// the attention part of a layer in binary32: the stream after it, and the key and
    /// the value of the position for every key-value head.
    attention = "model_bitnet_float32_attention":
        Function2<
            FloatFormat<24, 8>,
            LayerConstantsTerm<24, 8>,
            Function5<
                AttentionParts<24, 8>,
                List<Pair<Float<24, 8>, Float<24, 8>>>,
                HeadLists<24, 8>,
                HeadLists<24, 8>,
                List<Float<24, 8>>,
                PartResult<24, 8>,
            >,
        >
        => curried(
            |(): (),
             constants: LayerConstants<24, 8>,
             parts: AttentionWeights<24, 8>,
             turns: Vec<(Floating<24, 8>, Floating<24, 8>)>,
             keys: Vec<Vec<Vec<Floating<24, 8>>>>,
             values: Vec<Vec<Vec<Floating<24, 8>>>>,
             x: Vec<Floating<24, 8>>| {
                native::<Attention<24, 8>>((
                    &(),
                    &held(constants),
                    &held(parts),
                    &held(turns),
                    &keys,
                    &values,
                    &x,
                ))
            },
        ),
        checked with attention_parts::<24, 8>;

    /// `model_bitnet_float64_attention format constants parts turns keys values x`:
    /// the attention part of a layer in binary64: the stream after it, and the key and
    /// the value of the position for every key-value head.
    attention_binary64 = "model_bitnet_float64_attention":
        Function2<
            FloatFormat<53, 11>,
            LayerConstantsTerm<53, 11>,
            Function5<
                AttentionParts<53, 11>,
                List<Pair<Float<53, 11>, Float<53, 11>>>,
                HeadLists<53, 11>,
                HeadLists<53, 11>,
                List<Float<53, 11>>,
                PartResult<53, 11>,
            >,
        >
        => curried(
            |(): (),
             constants: LayerConstants<53, 11>,
             parts: AttentionWeights<53, 11>,
             turns: Vec<(Floating<53, 11>, Floating<53, 11>)>,
             keys: Vec<Vec<Vec<Floating<53, 11>>>>,
             values: Vec<Vec<Vec<Floating<53, 11>>>>,
             x: Vec<Floating<53, 11>>| {
                native::<Attention<53, 11>>((
                    &(),
                    &held(constants),
                    &held(parts),
                    &held(turns),
                    &keys,
                    &values,
                    &x,
                ))
            },
        ),
        checked with attention_parts::<53, 11>;

    /// `model_bitnet_float32_layer format constants parts turns keys values x`:
    /// a whole layer, its attention part and its feed-forward part in binary32: the stream after it, and the key and
    /// the value of the position for every key-value head.
    layer = "model_bitnet_float32_layer":
        Function2<
            FloatFormat<24, 8>,
            LayerConstantsTerm<24, 8>,
            Function5<
                LayerParts<24, 8>,
                List<Pair<Float<24, 8>, Float<24, 8>>>,
                HeadLists<24, 8>,
                HeadLists<24, 8>,
                List<Float<24, 8>>,
                PartResult<24, 8>,
            >,
        >
        => curried(
            |(): (),
             constants: LayerConstants<24, 8>,
             parts: LayerWeights<24, 8>,
             turns: Vec<(Floating<24, 8>, Floating<24, 8>)>,
             keys: Vec<Vec<Vec<Floating<24, 8>>>>,
             values: Vec<Vec<Vec<Floating<24, 8>>>>,
             x: Vec<Floating<24, 8>>| {
                native::<Layer<24, 8>>((
                    &(),
                    &held(constants),
                    &held(parts),
                    &held(turns),
                    &keys,
                    &values,
                    &x,
                ))
            },
        ),
        checked with layer_parts::<24, 8>;

    /// `model_bitnet_float64_layer format constants parts turns keys values x`:
    /// a whole layer, its attention part and its feed-forward part in binary64: the stream after it, and the key and
    /// the value of the position for every key-value head.
    layer_binary64 = "model_bitnet_float64_layer":
        Function2<
            FloatFormat<53, 11>,
            LayerConstantsTerm<53, 11>,
            Function5<
                LayerParts<53, 11>,
                List<Pair<Float<53, 11>, Float<53, 11>>>,
                HeadLists<53, 11>,
                HeadLists<53, 11>,
                List<Float<53, 11>>,
                PartResult<53, 11>,
            >,
        >
        => curried(
            |(): (),
             constants: LayerConstants<53, 11>,
             parts: LayerWeights<53, 11>,
             turns: Vec<(Floating<53, 11>, Floating<53, 11>)>,
             keys: Vec<Vec<Vec<Floating<53, 11>>>>,
             values: Vec<Vec<Vec<Floating<53, 11>>>>,
             x: Vec<Floating<53, 11>>| {
                native::<Layer<53, 11>>((
                    &(),
                    &held(constants),
                    &held(parts),
                    &held(turns),
                    &keys,
                    &values,
                    &x,
                ))
            },
        ),
        checked with layer_parts::<53, 11>;

    /// `model_bitnet_embed format row`: a token's row of the embedding,
    /// widened into the format.
    embed[P = 11, W = 8] = "model_bitnet_embed":
        Function2<FloatFormat<P, W>, List<Float<8, 8>>, List<Float<P, W>>>
        => binary(|(): (), row: Vec<Bfloat16>| native::<Embed<P, W>>((&(), &row))),
        checked with embedded_tokens::<P, W>;

    /// `model_bitnet_classifier_stream format factor x`: every entry of
    /// `x` times `factor`, rounded to the nearest integer.
    classifier_stream[P = 24, W = 8] = "model_bitnet_classifier_stream":
        Function3<FloatFormat<P, W>, Float<P, W>, List<Float<P, W>>, List<Signed>>
        => ternary(|(): (), factor: Floating<P, W>, stream: Vec<Floating<P, W>>| {
            native::<ClassifierStream<P, W>>((&(), &factor, &stream))
        }),
        checked with classifier_streams::<P, W>;

    /// `model_bitnet_widening bounds X`: the part of every row's doubled
    /// bound that belongs to the stream's integers.
    widening = "model_bitnet_widening": Function2<ScoreBoundsTerm, List<Signed>, Signed>
        => binary(|bounds: ScoreBounds, stream: Vec<Integer>| bounds.widening(&stream)),
        checked with widened_streams;

    /// `model_bitnet_candidates bounds Δ S`: the tokens the first pass
    /// cannot rule out.
    candidates = "model_bitnet_candidates":
        Function3<ScoreBoundsTerm, Signed, List<Signed>, List<Token>>
        => ternary(|bounds: ScoreBounds, widening: Integer, scores: Vec<Integer>| {
            native::<Candidates>((&held(bounds), &widening, &scores))
        }),
        checked with scored_tokens;

    /// `model_bitnet_score format row x`: a bfloat16 row's dot product
    /// with `x` in the format.
    score[P = 24, W = 8] = "model_bitnet_score":
        Function3<FloatFormat<P, W>, List<Float<8, 8>>, List<Float<P, W>>, Float<P, W>>
        => ternary(|(): (), row: Vec<Bfloat16>, stream: Vec<Floating<P, W>>| {
            native::<Score<P, W>>((&(), &row, &stream))
        }),
        checked with scored_rows::<P, W>;

    /// `model_bitnet_best tokens scores`: the first token with the
    /// greatest score.
    best[P = 24, W = 8] = "model_bitnet_best":
        Function2<List<Token>, List<Float<P, W>>, Token>
        => binary(|tokens: Vec<TokenId>, scores: Vec<Floating<P, W>>| {
            native::<Best<P, W>>((&tokens, &scores))
        }),
        checked with best_tokens::<P, W>;

    /// `model_bitnet_classify format factor m bounds table x`: the best
    /// token of the stream `x`, found in two passes.
    classify[P = 11, W = 8] = "model_bitnet_classify":
        Function<
            FloatFormat<P, W>,
            Function5<Float<P, W>, FirstPassTerm, ScoreBoundsTerm, BfloatRows, List<Float<P, W>>, Token>,
        >
        => curried(
            |(): (),
             factor: Floating<P, W>,
             matrix: FirstPassRows,
             bounds: ScoreBounds,
             table: Embedding,
             stream: Vec<Floating<P, W>>| {
                native::<Classify<P, W>>((
                    &(),
                    &factor,
                    &held(matrix),
                    &held(bounds),
                    &held(table),
                    &stream,
                ))
            },
        ),
        checked with classified_streams::<P, W>;

    /// `model_bitnet_scores format factor m bounds table g x`: the
    /// candidates of the stream `x`, their scores in floating point and
    /// their logits, the scores times `g` rounded.
    scores[P = 11, W = 8] = "model_bitnet_scores":
        Function2<
            FloatFormat<P, W>,
            Float<P, W>,
            Function5<FirstPassTerm, ScoreBoundsTerm, BfloatRows, Float<P, W>, List<Float<P, W>>, Scored<P, W>>,
        >
        => curried(
            |(): (),
             factor: Floating<P, W>,
             matrix: FirstPassRows,
             bounds: ScoreBounds,
             table: Embedding,
             logits: Floating<P, W>,
             stream: Vec<Floating<P, W>>| {
                native::<Scores<P, W>>((
                    &(),
                    &factor,
                    &held(matrix),
                    &held(bounds),
                    &held(table),
                    &logits,
                    &stream,
                ))
            },
        ),
        checked with scored_streams::<P, W>;

    /// `model_bitnet_within entries scores`: the candidates of `scores`
    /// whose logits are fewer than `entries` below the greatest, every one
    /// if `entries` is zero; see [`Within`].
    within[P = 24, W = 8] = "model_bitnet_within":
        Function2<Binary, Scored<P, W>, Scored<P, W>>
        => binary(|entries: Natural, scores: ScoredValue<P, W>| {
            native::<Within<P, W>>((&entries, &scores))
        }),
        checked with within_cases::<P, W>;

    /// `model_bitnet_choose scores`: the first candidate with the
    /// greatest score.
    choose[P = 24, W = 8] = "model_bitnet_choose": Function<Scored<P, W>, Token>
        => unary(|scores: ScoredValue<P, W>| native::<Choose<P, W>>((&scores,))),
        checked with scored_choices::<P, W>;

    /// `model_bitnet_float32_step model log token`: what `token` adds to
    /// the log at the position after those it holds, and the scores of
    /// the stream it leaves, in binary32; see [`Step`].
    step = "model_bitnet_float32_step":
        Function3<ModelParts<24, 8>, List<BitNetEntry<24, 8>>, Token, Pair<BitNetEntry<24, 8>, Scored<24, 8>>>
        => ternary(|model: ModelWeights<24, 8>, log: Vec<EntryValue<24, 8>>, token: TokenId| {
            step::natively(&model, &log, token)
        }),
        checked with step::steps::<24, 8>;

    /// `model_bitnet_float64_step model log token`: the same in binary64.
    step_binary64 = "model_bitnet_float64_step":
        Function3<ModelParts<53, 11>, List<BitNetEntry<53, 11>>, Token, Pair<BitNetEntry<53, 11>, Scored<53, 11>>>
        => ternary(|model: ModelWeights<53, 11>, log: Vec<EntryValue<53, 11>>, token: TokenId| {
            step::natively(&model, &log, token)
        }),
        checked with step::steps::<53, 11>;

    /// `model_bitnet_float32_window model count end size prompt`: the
    /// model's tokens after `prompt` in a rolling window, in binary32, as
    /// `generate_window` makes them.
    window = "model_bitnet_float32_window": Function<
            ModelParts<24, 8>,
            Function4<Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>, List<Token>>,
        >
        => curried(step::windowed::<24, 8>),
        checked with step::windows::<24, 8>;

    /// `model_bitnet_float64_window model count end size prompt`: the
    /// same in binary64.
    window_binary64 = "model_bitnet_float64_window": Function<
            ModelParts<53, 11>,
            Function4<Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>, List<Token>>,
        >
        => curried(step::windowed::<53, 11>),
        checked with step::windows::<53, 11>;

    /// `model_bitnet_draw table scores state`: the candidate drawn from
    /// the logits of `scores` by `sample_logits table`, and the state of
    /// the generator after.
    draw[P = 24, W = 8] = "model_bitnet_draw":
        Function3<SamplingTerm, Scored<P, W>, Binary, Pair<Binary, Binary>>
        => ternary(|table: SamplingValue, scores: ScoredValue<P, W>, state: Natural| {
            drawn_from(&table, &scores, state)
        }),
        checked with step::drawn_scores::<P, W>;

    /// `model_bitnet_float32_drawn model table seed count end size
    /// prompt`: the window's tokens each drawn by `model_bitnet_draw
    /// table` with the generator's state, `seed` at first, as
    /// `generate_window_drawn` draws them, in binary32.
    drawn = "model_bitnet_float32_drawn": Function3<
            ModelParts<24, 8>,
            SamplingTerm,
            Binary,
            Function4<Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>, List<Token>>,
        >
        => curried(step::drawn::<24, 8>),
        checked with step::draws::<24, 8>(2);

    /// `model_bitnet_float64_drawn model table seed count end size
    /// prompt`: the same in binary64.
    drawn_binary64 = "model_bitnet_float64_drawn": Function3<
            ModelParts<53, 11>,
            SamplingTerm,
            Binary,
            Function4<Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>, List<Token>>,
        >
        => curried(step::drawn::<53, 11>),
        checked with step::draws::<53, 11>(1);

    /// `model_bitnet_float32_shown model show shown count end size
    /// prompt`: the tokens `model_bitnet_float32_window` puts out, each
    /// shown by `show` on what is shown so far, from `shown` on, and what
    /// is shown after the last, as `generate_window_shown` gives them.
    shown<S = List<Byte>> = "model_bitnet_float32_shown":
        Function3<ModelParts<24, 8>, ShowType<S>, S, ShownRest<S>>
        => curried(step::shown::<24, 8, S>),
        checked with step::shows::<24, 8>;

    /// `model_bitnet_float64_shown model show shown count end size
    /// prompt`: the same in binary64.
    shown_binary64<S = List<Byte>> = "model_bitnet_float64_shown":
        Function3<ModelParts<53, 11>, ShowType<S>, S, ShownRest<S>>
        => curried(step::shown::<53, 11, S>),
        checked with step::shows::<53, 11>;

    /// `model_bitnet_float32_drawn_shown model table show from count end
    /// size prompt`: the tokens `model_bitnet_float32_drawn` puts out from
    /// the seed, where `from` is `pair seed shown`, shown as
    /// `model_bitnet_float32_shown` shows them.
    drawn_shown<S = List<Byte>> = "model_bitnet_float32_drawn_shown":
        Function4<ModelParts<24, 8>, SamplingTerm, ShowType<S>, Pair<Binary, S>, ShownRest<S>>
        => curried(step::drawn_shown::<24, 8, S>),
        checked with step::drawn_shows::<24, 8>(2);

    /// `model_bitnet_float64_drawn_shown model table show from count end
    /// size prompt`: the same in binary64.
    drawn_shown_binary64<S = List<Byte>> = "model_bitnet_float64_drawn_shown":
        Function4<ModelParts<53, 11>, SamplingTerm, ShowType<S>, Pair<Binary, S>, ShownRest<S>>
        => curried(step::drawn_shown::<53, 11, S>),
        checked with step::drawn_shows::<53, 11>(1);
}
