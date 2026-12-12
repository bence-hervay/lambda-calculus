//! Where the beta-steps of a step with the cache go, part by part.

use std::fmt;

use lambda_reduce::Fuel;
use lambda_term::option::named_option;
use lambda_term::{TermId, TermStore};

use super::native::{attend, block_step, push};
use super::types::KeyValues;
use crate::components::ComponentGroup;
use crate::components::model::layer::native::{dot, first_greatest};
use crate::components::model::transformer::dense::{DENSE_BITS, dense_tokens, dense_weights};
use crate::components::model::transformer::native::rule;
use crate::components::model::transformer::{SelectionRule, Weights};
use crate::cost::law::{Pattern, Seed};
use crate::cost::{CostError, MeasureOptions, measure_with};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::typed::number::Binary;
use crate::typed::{Church, List, Pair, Signed};

/// A part of a step of generation with the cache through a model of one
/// block of one head, in the order the step computes them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StepPart {
    /// The new token's row of the table, plus its position's row.
    Embedding,
    /// The key of the new position.
    Key,
    /// The value of the new position.
    Value,
    /// The key and the value appended to the cache.
    Push,
    /// The query of the new position.
    Query,
    /// The products of the query and the keys kept.
    Scores,
    /// The rule of selection on the scores and the values kept.
    Selection,
    /// The head's output projection of what the position receives.
    HeadOutput,
    /// What the head adds, rounded and added to the position.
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
    /// Taking the weights and the caches apart, the loop over the prompt,
    /// and evaluating the state.
    Plumbing,
}

named_option! {
    StepPart: "part of a step with the cache" {
        Embedding => "embedding",
        Key => "key",
        Value => "value",
        Push => "push",
        Query => "query",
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

impl StepPart {
    /// What the part computes, in a few words.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Embedding => "a lookup in the trie of rows, plus the positional row",
            Self::Key | Self::Value | Self::Query => {
                "a matrix of weights applied to the new position"
            }
            Self::Push => "the key and the value appended to the cache, evaluated",
            Self::Scores => "the query times every key kept, exactly",
            Self::Selection => "the rule on the scores and the values kept",
            Self::HeadOutput => "the output projection of what the position receives",
            Self::AttentionSum => "what the head adds, rounded and added to the position",
            Self::Hidden | Self::Output => "a matrix of weights and a bias on the position",
            Self::Rectifier => "the positive part of the hidden layer",
            Self::FeedForwardSum => "the output added to the position",
            Self::Unembedding => "a logit a token, and their argmax",
            Self::Plumbing => "taking the weights and the caches apart, the loop, the forcing",
        }
    }
}

/// The beta-steps of one part of a step.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StepPartCost {
    /// The part.
    pub part: StepPart,
    /// The beta-steps it costs, measured as what handing its result to
    /// the step saves.
    pub beta_steps: i64,
}

/// Where the beta-steps of one step with the cache go: what reading the
/// token the model chose costs a generation, and how that divides into
/// parts.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StepCosts {
    /// The parts, in the order the step computes them; they add up to the
    /// total.
    pub parts: Vec<StepPartCost>,
    /// What the step costs a generation: two steps from the prompt less
    /// one. The first step reads the prompt and appends the token chosen
    /// at its last position; the second evaluates what the first read,
    /// the chosen token at the next position.
    pub total: u64,
}

/// A stage of the step that can be handed over as its value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Embedded,
    Key,
    Value,
    Pushed,
    Query,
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

/// What a step computes, natively: the token it reads, and every stage's
/// value.
struct Values {
    token: Natural,
    embedded: Vec<Integer>,
    key: Vec<Integer>,
    value: Vec<Integer>,
    pushed: (Vec<Vec<Integer>>, Vec<Vec<Integer>>),
    query: Vec<Integer>,
    scores: Vec<Integer>,
    selected: Vec<Integer>,
    projected: Vec<Integer>,
    mixed: Vec<Integer>,
    hidden: Vec<Integer>,
    rectified: Vec<Integer>,
    output: Vec<Integer>,
    block: Vec<Integer>,
    chosen: Natural,
}

/// The sources of the stages, each a function of what it reads.
const EMBED: &str = "λtable row token. fixed_vector_add \
    (trie_get token (trie_from_rows (map (λx. integer_zero) row) table)) row";
const PROJECT: &str = "λs m x. map (fixed_rescale_rounded s) (integer_matrix_apply_plain m x)";
const SCORES: &str = "λcache q. cache (λkeys values. integer_matrix_apply_plain keys q)";
const SELECT: &str = "λselect s scores cache. cache (λkeys values. select s scores values)";
const MIX: &str = "λs x o. fixed_vector_add x (map (fixed_rescale_rounded s) o)";
const LINEAR: &str = "λs m b x. fixed_vector_add \
    (map (fixed_rescale_rounded s) (integer_matrix_apply_plain m x)) b";
const RECTIFY: &str = "map fixed_positive_part";
const CHOOSE: &str = "λu y. integer_vector_argmax (integer_matrix_apply_plain u y)";
const PRODUCT: &str = "integer_matrix_apply_plain";
const ADD: &str = "fixed_vector_add";

/// A vector as a list of entries.
fn entries<const N: usize>(vector: &[Integer; N]) -> Vec<Integer> {
    vector.to_vec()
}

/// A matrix as a list of rows.
fn rows<const M: usize, const N: usize>(matrix: &[[Integer; N]; M]) -> Vec<Vec<Integer>> {
    matrix.iter().map(|row| row.to_vec()).collect()
}

/// `W x` rounded at `scale`, on vectors of any length.
fn project(scale: u64, matrix: &[Vec<Integer>], x: &[Integer]) -> Vec<Integer> {
    matrix.iter().map(|row| exact(row, x).shift_right_rounded(scale)).collect()
}

/// The exact dot product of two vectors of any length.
fn exact(left: &[Integer], right: &[Integer]) -> Integer {
    left.iter().zip(right).map(|(x, y)| x * y).sum()
}

/// Two vectors added entry by entry.
fn add(left: &[Integer], right: &[Integer]) -> Vec<Integer> {
    left.iter().zip(right).map(|(x, y)| x + y).collect()
}

impl StepCosts {
    /// Measures the step after `prompt`: the token the model chooses at
    /// the prompt's last position, read at the next with the keys and the
    /// values of the prompt kept, on a model of one block of one head at
    /// scale `S` with `rule`.
    ///
    /// # Errors
    ///
    /// Fails if a term does not reach its normal form within `fuel`.
    ///
    /// # Panics
    ///
    /// Panics unless the model has one block of one head, and unless the
    /// prompt has a token and leaves a position.
    pub fn measure<
        const S: usize,
        const V: usize,
        const T: usize,
        const D: usize,
        const K: usize,
        const H: usize,
    >(
        library: &mut Library,
        rule: SelectionRule,
        weights: &Weights<V, T, D, K, H>,
        prompt: &[Natural],
        fuel: Fuel,
    ) -> Result<Self, CostError> {
        assert_eq!(weights.blocks.len(), 1, "the parts are those of a model of one block");
        assert_eq!(weights.blocks[0].heads.len(), 1, "the parts are those of a block of one head");
        assert!((1..T).contains(&prompt.len()), "a step after at least one token, within T");
        let values = Self::values::<S, V, T, D, K, H>(rule, weights, prompt);
        let measure = |term: TermId, library: &Library| -> Result<i64, CostError> {
            let measured = measure_with(library.store(), term, fuel, MeasureOptions::MACHINE_ONLY)?;
            Ok(i64::try_from(measured.machine.beta_steps).unwrap_or(i64::MAX))
        };
        let mut pass = |given: Option<Stage>| {
            let term = Self::pass::<S, V, T, D, K, H>(
                library,
                rule,
                weights,
                prompt.len(),
                &values,
                given,
            );
            measure(term, library)
        };
        let composed = pass(None)?;
        let mut saved =
            |given: Stage| -> Result<i64, CostError> { Ok(composed - pass(Some(given))?) };
        let embedded = saved(Stage::Embedded)?;
        let key = saved(Stage::Key)?;
        let value = saved(Stage::Value)?;
        let pushed = saved(Stage::Pushed)?;
        let query = saved(Stage::Query)?;
        let scores = saved(Stage::Scores)?;
        let selected = saved(Stage::Selected)?;
        let projected = saved(Stage::Projected)?;
        let mixed = saved(Stage::Mixed)?;
        let hidden = saved(Stage::Hidden)?;
        let rectified = saved(Stage::Rectified)?;
        let output = saved(Stage::Output)?;
        let block = saved(Stage::Block)?;
        let chosen = saved(Stage::Chosen)?;
        let generated = |library: &mut Library, steps: u64| {
            let term = Self::generation::<S, V, T, D, K, H>(library, rule, weights, steps, prompt);
            measure(term, library)
        };
        let total = generated(library, 2)? - generated(library, 1)?;
        // A stage handed over takes with it the stages that only feed it.
        let costs = [
            (StepPart::Embedding, embedded),
            (StepPart::Key, key),
            (StepPart::Value, value),
            (StepPart::Push, pushed - key - value),
            (StepPart::Query, query),
            (StepPart::Scores, scores - query),
            (StepPart::Selection, selected - scores - pushed),
            (StepPart::HeadOutput, projected - selected),
            (StepPart::AttentionSum, mixed - projected - embedded),
            (StepPart::Hidden, hidden),
            (StepPart::Rectifier, rectified - hidden),
            (StepPart::Output, output - rectified),
            (StepPart::FeedForwardSum, block - mixed - output),
            (StepPart::Unembedding, chosen - block),
            (StepPart::Plumbing, total - composed),
        ];
        let parts = costs.map(|(part, beta_steps)| StepPartCost { part, beta_steps }).into();
        Ok(Self { parts, total: u64::try_from(total).unwrap_or(0) })
    }

    /// The last step of the dense model of width 8
    /// ([`dense_weights`](crate::components::model::transformer::dense_weights))
    /// after the tokens 0 to 6: the token it chooses read at the last
    /// position, the keys and the values of the seven before it kept.
    ///
    /// # Errors
    ///
    /// As [`measure`](Self::measure).
    pub fn dense() -> Result<Self, CostError> {
        let crate::StandardLibrary { mut library, .. } = crate::StandardLibrary::new();
        let weights = dense_weights::<8>(DENSE_BITS, Pattern::Random(Seed(1)));
        let tokens = dense_tokens::<8>();
        Self::measure::<{ DENSE_BITS as usize }, 8, 8, 8, 8, 8>(
            &mut library,
            SelectionRule::Hard,
            &weights,
            &tokens[..7],
            Fuel::steps(10_000_000),
        )
    }

    /// `model_generate_cached_with select s weights steps prompt`.
    fn generation<
        const S: usize,
        const V: usize,
        const T: usize,
        const D: usize,
        const K: usize,
        const H: usize,
    >(
        library: &mut Library,
        rule: SelectionRule,
        weights: &Weights<V, T, D, K, H>,
        steps: u64,
        prompt: &[Natural],
    ) -> TermId {
        let select = super::cache_rule::<S, K>(library, rule).expect("the model family is loaded");
        let caches = super::Caches::bind(library).expect("the model family is loaded");
        let store = library.store_mut();
        caches
            .generate_cached_with::<S, V, T, D, K, H>()
            .apply(&select, store)
            .apply_to(S as u64, store)
            .apply_to(weights.clone(), store)
            .apply_to(steps, store)
            .apply_to(prompt.to_vec(), store)
            .term()
            .term()
    }

    /// Every stage of the step, natively.
    fn values<
        const S: usize,
        const V: usize,
        const T: usize,
        const D: usize,
        const K: usize,
        const H: usize,
    >(
        selection: SelectionRule,
        weights: &Weights<V, T, D, K, H>,
        prompt: &[Natural],
    ) -> Values {
        let scale = S as u64;
        let select = rule::<K>(selection, scale);
        let block = &weights.blocks[0];
        let head = &block.heads[0];
        let embed = |token: &Natural, position: usize| -> [Integer; D] {
            let row = usize::try_from(token).ok().and_then(|token| weights.embedding.get(token));
            std::array::from_fn(|entry| match row {
                Some(row) => &row[entry] + &weights.positions[position][entry],
                None => weights.positions[position][entry].clone(),
            })
        };
        let choose = |y: &[Integer]| -> Natural {
            let logits: Vec<Integer> =
                weights.unembedding.iter().map(|row| exact(row, y)).collect();
            Natural::from(first_greatest(&logits) as u64)
        };
        let mut caches = vec![KeyValues::<K>::new()];
        let mut token = Natural::zero();
        for (position, read) in prompt.iter().enumerate() {
            let (y, next) = block_step(&select, scale, block, &caches, &embed(read, position))
                .unwrap_or_else(|_| unreachable!("the native rules do not overflow"));
            caches = next;
            token = choose(&y);
        }
        let x = embed(&token, prompt.len());
        let project_one = |matrix: &[[Integer; D]; K]| -> [Integer; K] {
            matrix.each_ref().map(|row| dot(row, &x).shift_right_rounded(scale))
        };
        let key = project_one(&head.key);
        let value = project_one(&head.value);
        let pushed = push(&caches[0], &key, &value);
        let query = project_one(&head.query);
        let scores: Vec<Integer> = pushed.keys().iter().map(|key| dot(key, &query)).collect();
        let selected = attend(&select, &pushed, &query)
            .unwrap_or_else(|_| unreachable!("the native rules do not overflow"));
        let projected: Vec<Integer> = head.output.iter().map(|row| dot(row, &selected)).collect();
        let rounded: Vec<Integer> =
            projected.iter().map(|entry| entry.shift_right_rounded(scale)).collect();
        let mixed = add(&x, &rounded);
        let layer = &block.feed_forward;
        let hidden = add(&project(scale, &rows(&layer.hidden), &mixed), &layer.hidden_bias);
        let rectified: Vec<Integer> = hidden
            .iter()
            .map(|entry| if entry.is_negative() { Integer::zero() } else { entry.clone() })
            .collect();
        let output = add(&project(scale, &rows(&layer.output), &rectified), &layer.output_bias);
        let after = add(&mixed, &output);
        let chosen = choose(&after);
        Values {
            token,
            embedded: entries(&x),
            key: entries(&key),
            value: entries(&value),
            pushed: (rows_of(pushed.keys()), rows_of(pushed.values())),
            query: entries(&query),
            scores,
            selected: entries(&selected),
            projected,
            mixed,
            hidden,
            rectified,
            output,
            block: after,
            chosen,
        }
    }

    /// The step composed of its stages, the stage `given` handed over as
    /// its value.
    fn pass<
        const S: usize,
        const V: usize,
        const T: usize,
        const D: usize,
        const K: usize,
        const H: usize,
    >(
        library: &mut Library,
        rule: SelectionRule,
        weights: &Weights<V, T, D, K, H>,
        position: usize,
        values: &Values,
        given: Option<Stage>,
    ) -> TermId {
        let functions =
            [EMBED, PROJECT, SCORES, SELECT, MIX, LINEAR, RECTIFY, CHOOSE, PRODUCT, ADD]
                .map(|source| library.parse(source).expect("the model family is loaded"));
        let [embed, project, scores, select, mix, linear, rectify, choose, product, add] =
            functions;
        let push = library.lookup("model_cache_push").expect("the model family is loaded");
        let rule = super::cache_rule::<S, K>(library, rule).expect("the model family is loaded");
        let rule = rule.term().term();
        let block = &weights.blocks[0];
        let head = &block.heads[0];
        let layer = &block.feed_forward;
        let store = library.store_mut();
        let scale = Church::encode(&(S as u64), store).term();
        // The stage's term, or its value where it is the one handed over.
        let stage = |store: &mut TermStore,
                     this: Stage,
                     function: TermId,
                     arguments: &[TermId],
                     value: TermId| {
            if given == Some(this) {
                value
            } else {
                store.app_many(function, arguments.iter().copied())
            }
        };
        let table = matrix(store, &rows(&weights.embedding));
        let row = vector(store, &weights.positions[position]);
        let token = Binary::encode(&values.token, store).term();
        let literal = vector(store, &values.embedded);
        let x = stage(store, Stage::Embedded, embed, &[table, row, token], literal);
        let weights_of = |store: &mut TermStore, rows: Vec<Vec<Integer>>| matrix(store, &rows);
        let key_matrix = weights_of(store, rows(&head.key));
        let literal = vector(store, &values.key);
        let key = stage(store, Stage::Key, project, &[scale, key_matrix, x], literal);
        let value_matrix = weights_of(store, rows(&head.value));
        let literal = vector(store, &values.value);
        let value = stage(store, Stage::Value, project, &[scale, value_matrix, x], literal);
        let (keys, kept) = &values.pushed;
        let before = cache(store, &(keys[..position].to_vec(), kept[..position].to_vec()));
        let literal = cache(store, &values.pushed);
        let pushed = stage(store, Stage::Pushed, push, &[before, key, value], literal);
        let query_matrix = weights_of(store, rows(&head.query));
        let literal = vector(store, &values.query);
        let query = stage(store, Stage::Query, project, &[scale, query_matrix, x], literal);
        let literal = vector(store, &values.scores);
        let scored = stage(store, Stage::Scores, scores, &[pushed, query], literal);
        let literal = vector(store, &values.selected);
        let selected =
            stage(store, Stage::Selected, select, &[rule, scale, scored, pushed], literal);
        let output_matrix = weights_of(store, rows(&head.output));
        let literal = vector(store, &values.projected);
        let projected =
            stage(store, Stage::Projected, product, &[output_matrix, selected], literal);
        let literal = vector(store, &values.mixed);
        let mixed = stage(store, Stage::Mixed, mix, &[scale, x, projected], literal);
        let hidden_matrix = weights_of(store, rows(&layer.hidden));
        let hidden_bias = vector(store, &layer.hidden_bias);
        let literal = vector(store, &values.hidden);
        let hidden = stage(
            store,
            Stage::Hidden,
            linear,
            &[scale, hidden_matrix, hidden_bias, mixed],
            literal,
        );
        let literal = vector(store, &values.rectified);
        let rectified = stage(store, Stage::Rectified, rectify, &[hidden], literal);
        let output_matrix = weights_of(store, rows(&layer.output));
        let output_bias = vector(store, &layer.output_bias);
        let literal = vector(store, &values.output);
        let output = stage(
            store,
            Stage::Output,
            linear,
            &[scale, output_matrix, output_bias, rectified],
            literal,
        );
        let literal = vector(store, &values.block);
        let after = stage(store, Stage::Block, add, &[mixed, output], literal);
        let unembedding = weights_of(store, rows(&weights.unembedding));
        let literal = Binary::encode(&values.chosen, store).term();
        stage(store, Stage::Chosen, choose, &[unembedding, after], literal)
    }
}

/// A matrix as a term, a list of rows.
fn matrix(store: &mut TermStore, rows: &[Vec<Integer>]) -> TermId {
    <List<List<Signed>>>::encode(&rows.to_vec(), store).term()
}

/// A vector as a term.
fn vector(store: &mut TermStore, entries: &[Integer]) -> TermId {
    <List<Signed>>::encode(&entries.to_vec(), store).term()
}

/// A cache as a term, the pair of its keys and its values.
fn cache(store: &mut TermStore, cache: &(Vec<Vec<Integer>>, Vec<Vec<Integer>>)) -> TermId {
    <Pair<List<List<Signed>>, List<List<Signed>>>>::encode(cache, store).term()
}

/// Rows of a fixed width as rows of any length.
fn rows_of<const K: usize>(rows: &[[Integer; K]]) -> Vec<Vec<Integer>> {
    rows.iter().map(|row| row.to_vec()).collect()
}

/// A table in Markdown: every part, what it computes, its beta-steps and
/// its share of the total.
impl fmt::Display for StepCosts {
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
