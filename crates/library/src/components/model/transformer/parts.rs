//! Where the beta-steps of a forward pass go, part by part.

use std::fmt;

use lambda_reduce::Fuel;
use lambda_term::TermId;
use lambda_term::option::named_option;

use super::demonstration::{DEMONSTRATION_SCALE, Demonstration};
use super::dense::{DENSE_BITS, dense_tokens, dense_weights};
use super::native::SelectionRule;
use super::weights::Weights;
use crate::components::Components;
use crate::components::model::cache::StepCosts;
use crate::cost::law::{Pattern, Seed};
use crate::cost::{CostError, MeasureOptions, measure_with};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::reference::Specified;
use crate::typed::TermType;

/// A part of a forward pass through a model of one block, in the order the
/// pass computes them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Part {
    /// Every token's row of the table, plus its position's row.
    Embedding,
    /// The query of every position.
    Queries,
    /// The key of every position.
    Keys,
    /// The value of every position.
    Values,
    /// The products of the queries and the keys.
    Scores,
    /// The rule of selection, applied to every position's scores.
    Selection,
    /// The head's output projection, applied to what every position
    /// receives.
    HeadOutput,
    /// What the head adds, added to the embedded sequence.
    AttentionSum,
    /// The hidden layer of the feed-forward layer.
    Hidden,
    /// The rectifier on the hidden layer.
    Rectifier,
    /// The output of the feed-forward layer.
    Output,
    /// The output added to what the feed-forward layer was given.
    FeedForwardSum,
    /// The logits of every token and their argmax.
    Unembedding,
    /// Taking the record of weights apart and folding over the list of
    /// blocks.
    Plumbing,
}

named_option! {
    Part: "part of a forward pass" {
        Embedding => "embedding",
        Queries => "queries",
        Keys => "keys",
        Values => "values",
        Scores => "scores",
        Selection => "selection",
        HeadOutput => "head output",
        AttentionSum => "attention sum",
        Hidden => "hidden layer",
        Rectifier => "rectifier",
        Output => "output layer",
        FeedForwardSum => "feed-forward sum",
        Unembedding => "unembedding",
        Plumbing => "plumbing",
    }
}

impl Part {
    /// What the part computes, in a few words.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Embedding => "a lookup in the trie of rows a token, plus the positional row",
            Self::Queries => "a matrix of weights applied to every position",
            Self::Keys => "a matrix of weights applied to every position",
            Self::Values => "a matrix of weights applied to the positions selected",
            Self::Scores => "every query times every key, exactly",
            Self::Selection => "the rule on every position's row of scores",
            Self::HeadOutput => "the output projection of what every position receives",
            Self::AttentionSum => "what the head adds, added to the sequence",
            Self::Hidden => "a matrix of weights and a bias on every position",
            Self::Rectifier => "the positive part of the hidden layer",
            Self::Output => "a matrix of weights and a bias on every position",
            Self::FeedForwardSum => "the output added to the sequence",
            Self::Unembedding => "a logit a token at every position, and their argmax",
            Self::Plumbing => "taking the weights apart, the fold over the blocks",
        }
    }
}

/// What a part of a forward pass cost.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PartCost {
    /// The part.
    pub part: Part,
    /// Its beta-steps. They are differences of measurements, so a part the
    /// pass does more work without than with would count below zero; none
    /// of the parts measured here do.
    pub beta_steps: i64,
}

/// Where the beta-steps of one forward pass go, part by part, on the
/// default machine.
///
/// A part's beta-steps are those the pass no longer takes when the part's
/// result is handed to it as a value, less those of the parts that only
/// feed it. The pass computes only what it uses: a value row that no
/// position selects, or an entry a weight of zero multiplies, costs
/// nothing, and is counted nowhere. The parts add up to the total.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PassCosts {
    /// The parts, in the order of [`Part::ALL`].
    pub parts: Vec<PartCost>,
    /// The beta-steps of the whole pass.
    pub total: u64,
}

/// The results of a pass's stages that can be handed to it as values, in
/// the order they are computed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Embedded,
    Queries,
    Keys,
    Values,
    Scores,
    Selected,
    Projected,
    Mixed,
    Hidden,
    Rectified,
    Output,
    Block,
    Chosen,
}

/// The term of a stage, or its value where the stage is handed over.
fn stage<A: Encoding>(
    library: &mut Library,
    computed: Specified<A>,
    this: Stage,
    given: Option<Stage>,
) -> Specified<A>
where
    <A as TermType>::Value: Clone,
{
    if given != Some(this) {
        return computed;
    }
    let value = computed.reference().expect("the native forward pass does not overflow").clone();
    Specified::value(value, library.store_mut())
}

impl PassCosts {
    /// Measures one forward pass of a model of one block on `tokens`, with
    /// the heads selecting by `rule`, at scale `S`. Every evaluation may
    /// take up to `fuel` beta-steps.
    ///
    /// # Errors
    ///
    /// Fails if an evaluation runs out of fuel.
    ///
    /// # Panics
    ///
    /// Panics if the model has not exactly one block of exactly one head.
    pub fn measure<
        const S: usize,
        const V: usize,
        const T: usize,
        const D: usize,
        const K: usize,
        const H: usize,
    >(
        library: &mut Library,
        components: &Components,
        rule: SelectionRule,
        weights: &Weights<V, T, D, K, H>,
        tokens: &[Natural; T],
        fuel: Fuel,
    ) -> Result<Self, CostError> {
        assert_eq!(weights.blocks.len(), 1, "the parts are those of a model of one block");
        assert_eq!(weights.blocks[0].heads.len(), 1, "the parts are those of a block of one head");
        let measure = |term: TermId, library: &Library| -> Result<i64, CostError> {
            let measured = measure_with(library.store(), term, fuel, MeasureOptions::MACHINE_ONLY)?;
            Ok(i64::try_from(measured.machine.beta_steps).unwrap_or(i64::MAX))
        };
        let mut pass = |given: Option<Stage>| {
            let term =
                Self::pass::<S, V, T, D, K, H>(library, components, rule, weights, tokens, given);
            measure(term, library)
        };
        let composed = pass(None)?;
        let mut saved =
            |given: Stage| -> Result<i64, CostError> { Ok(composed - pass(Some(given))?) };
        let embedded = saved(Stage::Embedded)?;
        let queries = saved(Stage::Queries)?;
        let keys = saved(Stage::Keys)?;
        let values = saved(Stage::Values)?;
        let scores = saved(Stage::Scores)?;
        let selected = saved(Stage::Selected)?;
        let projected = saved(Stage::Projected)?;
        let mixed = saved(Stage::Mixed)?;
        let hidden = saved(Stage::Hidden)?;
        let rectified = saved(Stage::Rectified)?;
        let output = saved(Stage::Output)?;
        let block = saved(Stage::Block)?;
        let chosen = saved(Stage::Chosen)?;
        let store = library.store_mut();
        let model = components
            .model
            .transformer
            .forward::<S, V, T, D, K, H>(rule)
            .apply_to(S as u64, store)
            .apply_to(weights.clone(), store)
            .apply_to(tokens.clone(), store);
        let total = measure(model.term().term(), library)?;
        // A stage handed over takes with it the stages that only feed it.
        let costs = [
            (Part::Embedding, embedded),
            (Part::Queries, queries),
            (Part::Keys, keys),
            (Part::Values, values),
            (Part::Scores, scores - queries - keys),
            (Part::Selection, selected - scores - values),
            (Part::HeadOutput, projected - selected),
            (Part::AttentionSum, mixed - projected - embedded),
            (Part::Hidden, hidden),
            (Part::Rectifier, rectified - hidden),
            (Part::Output, output - rectified),
            (Part::FeedForwardSum, block - mixed - output),
            (Part::Unembedding, chosen - block),
            (Part::Plumbing, total - composed),
        ];
        let parts = costs.map(|(part, beta_steps)| PartCost { part, beta_steps }).into();
        Ok(Self { parts, total: u64::try_from(total).unwrap_or(0) })
    }

    /// The pass of the [reversal](super::reversal) model on the tokens
    /// 3 1 2 0, with the hard rule.
    ///
    /// # Errors
    ///
    /// Fails if an evaluation takes more than ten million beta-steps,
    /// which would be a defect.
    pub fn reversal() -> Result<Self, CostError> {
        let crate::StandardLibrary { mut library, components } = crate::StandardLibrary::new();
        let weights = Demonstration::Reversal.weights();
        let tokens = [3, 1, 2, 0].map(Natural::from);
        Self::measure::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(
            &mut library,
            &components,
            SelectionRule::Hard,
            &weights,
            &tokens,
            Fuel::steps(10_000_000),
        )
    }

    /// The pass of the dense model of width 8 that the laws of the group
    /// measure: eight tokens, eight positions of width 8, keys and a
    /// hidden layer of width 8, every weight drawn at random with 4 bits
    /// (seed 1) at scale 4, on the tokens 0 to 7, with the hard rule: the
    /// model [`dense_weights`](super::dense_weights) draws for the width 8,
    /// [`DENSE_BITS`](super::DENSE_BITS) and `Pattern::Random(Seed(1))`,
    /// run on [`dense_tokens`](super::dense_tokens).
    ///
    /// # Errors
    ///
    /// Fails if an evaluation takes more than ten million beta-steps,
    /// which would be a defect.
    pub fn dense() -> Result<Self, CostError> {
        let crate::StandardLibrary { mut library, components } = crate::StandardLibrary::new();
        let weights = dense_weights::<8>(DENSE_BITS, Pattern::Random(Seed(1)));
        let tokens = dense_tokens::<8>();
        Self::measure::<{ DENSE_BITS as usize }, 8, 8, 8, 8, 8>(
            &mut library,
            &components,
            SelectionRule::Hard,
            &weights,
            &tokens,
            Fuel::steps(10_000_000),
        )
    }

    /// The tables the documentation of the transformer group shows: the
    /// pass of the [reversal](Self::reversal) model and that of the
    /// [dense](Self::dense) one, and the [step with the
    /// cache](StepCosts::dense) of the dense one, each under a sentence that
    /// says which.
    ///
    /// # Errors
    ///
    /// Fails as measuring any of them does.
    pub fn documentation() -> Result<String, CostError> {
        Ok(format!(
            "The reversal model on the tokens 3 1 2 0, with the hard rule:\n\n{}\n\
             A model of one block of width 8 with dense random weights of 4 bits \
             (seed 1) at scale 4, on the tokens 0 to 7, with the hard rule:\n\n{}\n\
             The same model generating with the cache of keys and values, its last step \
             after the tokens 0 to 6: the token it chooses read at the last position, the \
             keys and the values of the seven before it kept, with the hard rule. Every \
             product of weights is the accumulator's, made for the one vector it meets, and \
             the scores are its dot products, the query made a multiplier once.\n\n{}",
            Self::reversal()?,
            Self::dense()?,
            StepCosts::dense()?,
        ))
    }

    /// The pass composed of the components of a model of one block, with
    /// the result of the stage `given` handed over as a value.
    fn pass<
        const S: usize,
        const V: usize,
        const T: usize,
        const D: usize,
        const K: usize,
        const H: usize,
    >(
        library: &mut Library,
        components: &Components,
        rule: SelectionRule,
        weights: &Weights<V, T, D, K, H>,
        tokens: &[Natural; T],
        given: Option<Stage>,
    ) -> TermId {
        let layers = components.model.layer;
        let heads = components.model.attention;
        let block = &weights.blocks[0];
        let head = &block.heads[0];
        let scale = S as u64;
        let select = match rule {
            SelectionRule::Hard => heads.select_hard::<S, T, K>(),
            SelectionRule::Normalised => heads.select_normalised::<S, T, K>(),
        };
        let store = library.store_mut();
        let embedded = layers
            .embed::<S, V, T, D>()
            .apply_to(weights.embedding.clone(), store)
            .apply_to(weights.positions.clone(), store)
            .apply_to(tokens.clone(), store);
        let embedded = stage(library, embedded, Stage::Embedded, given);
        let project = |library: &mut Library, matrix: [[crate::number::Integer; D]; K], this| {
            let store = library.store_mut();
            let projected = layers
                .project::<S, K, D, T>()
                .apply_to(scale, store)
                .apply_to(matrix, store)
                .apply(&embedded, store);
            stage(library, projected, this, given)
        };
        let queries = project(library, head.query.clone(), Stage::Queries);
        let keys = project(library, head.key.clone(), Stage::Keys);
        let values = project(library, head.value.clone(), Stage::Values);
        let store = library.store_mut();
        let scores = heads.scores::<S, T, K>().apply(&queries, store).apply(&keys, store);
        let scores = stage(library, scores, Stage::Scores, given);
        let store = library.store_mut();
        let selected = heads
            .attend_with::<S, T, K>()
            .apply(&select, store)
            .apply_to(scale, store)
            .apply(&scores, store)
            .apply(&values, store);
        let selected = stage(library, selected, Stage::Selected, given);
        let store = library.store_mut();
        let projected = layers
            .project::<S, D, K, T>()
            .apply_to(scale, store)
            .apply_to(head.output.clone(), store)
            .apply(&selected, store);
        let projected = stage(library, projected, Stage::Projected, given);
        let store = library.store_mut();
        let mixed = layers.residual::<S, T, D>().apply(&embedded, store).apply(&projected, store);
        let mixed = stage(library, mixed, Stage::Mixed, given);
        let layer = &block.feed_forward;
        let store = library.store_mut();
        let hidden = layers
            .linear::<S, H, D, T>()
            .apply_to(scale, store)
            .apply_to(layer.hidden.clone(), store)
            .apply_to(layer.hidden_bias.clone(), store)
            .apply(&mixed, store);
        let hidden = stage(library, hidden, Stage::Hidden, given);
        let store = library.store_mut();
        let rectified = layers.positive_part::<S, T, H>().apply(&hidden, store);
        let rectified = stage(library, rectified, Stage::Rectified, given);
        let store = library.store_mut();
        let output = layers
            .linear::<S, D, H, T>()
            .apply_to(scale, store)
            .apply_to(layer.output.clone(), store)
            .apply_to(layer.output_bias.clone(), store)
            .apply(&rectified, store);
        let output = stage(library, output, Stage::Output, given);
        let store = library.store_mut();
        let block = layers.residual::<S, T, D>().apply(&mixed, store).apply(&output, store);
        let block = stage(library, block, Stage::Block, given);
        let store = library.store_mut();
        let chosen = layers
            .unembed::<S, V, T, D>()
            .apply_to(weights.unembedding.clone(), store)
            .apply(&block, store);
        stage(library, chosen, Stage::Chosen, given).term().term()
    }
}

/// A table in Markdown: every part, what it computes, its beta-steps and
/// its share of the total.
impl fmt::Display for PassCosts {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(formatter, "| part | what it computes | beta-steps | share |")?;
        writeln!(formatter, "|------|------------------|-----------:|------:|")?;
        let total = self.total.max(1) as f64;
        for cost in &self.parts {
            writeln!(
                formatter,
                "| {} | {} | {} | {:.1} % |",
                cost.part,
                cost.part.description(),
                cost.beta_steps,
                cost.beta_steps as f64 * 100.0 / total
            )?;
        }
        writeln!(formatter, "| total | | {} | 100 % |", self.total)
    }
}
