//! Tests of the transformer group.

use lambda_term::TermStore;
use proptest::prelude::*;

use super::dense::{DENSE_BITS, dense_tokens, dense_weights};
use super::laws::dense_forward;
use super::{
    Block, BlockWeights, DEMONSTRATION_SCALE, Demonstration, DemonstrationModel, FeedForward,
    FeedForwardWeights, SelectionRule, Transformer, Weights,
};
use crate::components::model::attention::HeadWeights;
use crate::components::model::layer::tests::{integers, tokens};
use crate::cost::law::{Pattern, Seed};
use crate::cost::{MeasureOptions, measure_with};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Integer;
use crate::reference::Specified;
use crate::testing::{FUEL, agrees, assert_agrees};
use crate::typed::number::Binary;
use crate::typed::{Fixed, Function, List, Matrix, TermType, Typed, Vector};
use crate::{DecodeStep, Found, StandardLibrary};

/// What evaluating `term` costs on the default machine.
fn beta_steps(library: &Library, term: lambda_term::TermId) -> u64 {
    measure_with(library.store(), term, FUEL, MeasureOptions::MACHINE_ONLY)
        .unwrap_or_else(|error| panic!("{error}"))
        .machine
        .beta_steps
}

/// The demonstration's model with the heads selecting by `rule`: one term
/// from four tokens to four tokens.
fn demonstrated(
    library: &mut Library,
    transformers: super::Transformers,
    demonstration: Demonstration,
    rule: SelectionRule,
) -> Specified<Function<Vector<Binary, 4>, Vector<Binary, 4>>> {
    let store = library.store_mut();
    transformers
        .forward::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(rule)
        .apply_to(DEMONSTRATION_SCALE as u64, store)
        .apply_to(demonstration.weights(), store)
}

/// Checks a demonstration on every input of its task, under both rules,
/// natively and as a term.
fn assert_does_its_task(demonstration: Demonstration) {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let weights = demonstration.weights();
    for rule in SelectionRule::ALL {
        let model = demonstrated(&mut library, components.model.transformer, demonstration, rule);
        for input in Demonstration::inputs() {
            let expected = demonstration.task(&input);
            assert_eq!(weights.forward::<DEMONSTRATION_SCALE>(rule, &input), expected);
            let applied = model.apply_to(input.clone(), library.store_mut());
            assert_eq!(applied.reference(), Ok(&expected), "{demonstration}, {rule}, {input:?}");
            assert_agrees(&mut library, &applied);
        }
    }
}

#[test]
fn the_reversal_model_reverses_every_sequence_of_four_tokens() {
    assert_does_its_task(Demonstration::Reversal);
}

#[test]
fn the_indirection_model_follows_every_pointer() {
    assert_does_its_task(Demonstration::Indirection);
}

#[test]
fn the_period_model_repeats_every_third_token() {
    assert_does_its_task(Demonstration::Period);
}

#[test]
fn the_period_model_is_the_same_with_the_causal_mask() {
    let weights = Demonstration::Period.weights();
    for rule in SelectionRule::ALL {
        for input in Demonstration::inputs() {
            assert_eq!(
                weights.forward_causal::<DEMONSTRATION_SCALE>(rule, &input),
                Demonstration::Period.task(&input),
                "{rule}, {input:?}"
            );
        }
    }
}

#[test]
fn the_neighbour_sum_adds_the_tokens_on_either_side_of_every_position() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let weights = super::neighbour_sum();
    for rule in SelectionRule::ALL {
        let store = library.store_mut();
        let model = components
            .model
            .transformer
            .forward::<DEMONSTRATION_SCALE, 4, 4, 20, 4, 16>(rule)
            .apply_to(DEMONSTRATION_SCALE as u64, store)
            .apply_to(weights.clone(), store);
        for input in Demonstration::inputs() {
            let expected = super::neighbour_sum_task(&input);
            assert_eq!(weights.forward::<DEMONSTRATION_SCALE>(rule, &input), expected);
            let applied = model.apply_to(input.clone(), library.store_mut());
            assert_eq!(applied.reference(), Ok(&expected), "{rule}, {input:?}");
            assert_agrees(&mut library, &applied);
        }
    }
    assert_eq!(super::neighbour_sum_task(&tokens([1, 2, 3, 3])), tokens([1, 0, 1, 0]));
}

#[test]
fn without_either_head_the_neighbour_sum_outputs_token_0_everywhere() {
    // Without a head, the block it writes stays empty, no hidden unit
    // fires, and every position outputs token 0.
    for kept in 0..2 {
        let mut weights = super::neighbour_sum();
        weights.blocks[0].heads.remove(1 - kept);
        for input in Demonstration::inputs() {
            let output = weights.forward::<DEMONSTRATION_SCALE>(SelectionRule::Hard, &input);
            assert_eq!(output, tokens([0; 4]), "head {kept} kept, {input:?}");
        }
    }
}

#[test]
fn the_tasks_mean_what_their_names_say() {
    let input = tokens([2, 0, 3, 3]);
    assert_eq!(Demonstration::Reversal.task(&input), tokens([3, 3, 0, 2]));
    assert_eq!(Demonstration::Indirection.task(&input), tokens([3, 2, 3, 3]));
    assert_eq!(Demonstration::Period.task(&input), tokens([2, 0, 2, 0]));
    assert_eq!(Demonstration::inputs().count(), 256);
    assert_eq!(Demonstration::inputs().nth(27), Some(tokens([0, 1, 2, 3])));
    assert_eq!("indirection".parse(), Ok(Demonstration::Indirection));
}

#[test]
fn a_model_with_its_weights_is_one_closed_term_and_links_to_a_pure_one() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let model = demonstrated(
        &mut library,
        components.model.transformer,
        Demonstration::Reversal,
        SelectionRule::Hard,
    );
    let linked = library.link(model.term().term());
    let store = library.store_mut();
    assert!(store.is_closed(model.term().term()));
    assert!(store.is_closed(linked.term));
    let input = Typed::<Vector<Binary, 4>>::encode(&tokens([1, 2, 3, 0]), store);
    let applied = store.app(linked.term, input.term());
    let output = library.evaluate(Typed::<Vector<Binary, 4>>::assume(applied), FUEL);
    assert_eq!(output, Ok(tokens([0, 3, 2, 1])));
}

#[test]
fn the_fold_over_the_blocks_costs_a_few_beta_steps_a_block() {
    // The model against the same blocks composed when the term is built.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let layers = components.model.layer;
    let transformer = components.model.transformer;
    let rule = components.model.attention.select_hard::<DEMONSTRATION_SCALE, 4, 4>();
    let reversal = Demonstration::Reversal.weights();
    let input = tokens([2, 0, 3, 1]);
    let mut extra = Vec::new();
    for count in 0..4 {
        // Blocks that differ in one hidden bias, so that no two of them are
        // the same term: what they compute does not matter here, only that
        // the fold and the composition compute the same.
        let blocks = (0..count)
            .map(|bias| {
                let mut block = reversal.blocks[0].clone();
                block.feed_forward.hidden_bias[0] = Integer::from(-4 - bias);
                block
            })
            .collect();
        let weights = Weights { blocks, ..reversal.clone() };
        let store = library.store_mut();
        let folded = transformer
            .forward_hard::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>()
            .apply_to(DEMONSTRATION_SCALE as u64, store)
            .apply_to(weights.clone(), store)
            .apply_to(input.clone(), store);
        let mut sequence = layers
            .embed::<DEMONSTRATION_SCALE, 4, 4, 12>()
            .apply_to(weights.embedding.clone(), store)
            .apply_to(weights.positions.clone(), store)
            .apply_to(input.clone(), store);
        for block in &weights.blocks {
            sequence = transformer
                .block_with::<DEMONSTRATION_SCALE, 4, 12, 4, 4>()
                .apply(&rule, store)
                .apply_to(DEMONSTRATION_SCALE as u64, store)
                .apply_to(block.clone(), store)
                .apply(&sequence, store);
        }
        let composed = layers
            .unembed::<DEMONSTRATION_SCALE, 4, 4, 12>()
            .apply_to(weights.unembedding.clone(), store)
            .apply(&sequence, store);
        assert_eq!(folded.reference(), composed.reference());
        let folded = beta_steps(&library, folded.term().term());
        let composed = beta_steps(&library, composed.term().term());
        extra.push(folded - composed);
    }
    // The record of weights is taken apart once, and every block costs the
    // fold a case of the list and a call; composing saves two more steps a
    // block after the first because the machine shares the closed
    // `model_block_with model_select_hard 2` the blocks are applied with.
    let per_block: Vec<u64> = extra.windows(2).map(|pair| pair[1] - pair[0]).collect();
    assert_eq!(extra[0], 20, "the fold's extra cost {extra:?}");
    assert!(per_block.iter().all(|&steps| (6..=FOLD_PER_BLOCK).contains(&steps)), "{extra:?}");
}

/// The most the fold over the blocks costs a block, in beta-steps: stated
/// in the module documentation.
const FOLD_PER_BLOCK: u64 = 10;

#[test]
fn a_model_reads_back_as_written() {
    let mut store = TermStore::new();
    let weights = Demonstration::Indirection.weights();
    let term = DemonstrationModel::encode(&weights, &mut store).term();
    assert_eq!(DemonstrationModel::decode(&store, term), Ok(weights));
}

#[test]
fn a_feed_forward_layer_with_a_bias_too_short_is_reported_where_it_lies() {
    // The second block's feed-forward layer, of width 3, has an output bias
    // of two entries.
    let mut store = TermStore::new();
    let head = HeadWeights::<3, 1> {
        query: integers([[1, 0, 0]]),
        key: integers([[0, 1, 0]]),
        value: integers([[0, 0, 1]]),
        output: integers([[1], [0], [0]]),
    };
    let heads = <List<crate::Head<4, 3, 1>>>::encode(&vec![head], &mut store).term();
    let layer = FeedForwardWeights::<3, 1> {
        hidden: integers([[1, 2, 3]]),
        hidden_bias: [Integer::from(0)],
        output: integers([[1], [2], [3]]),
        output_bias: [1, 2, 3].map(Integer::from),
    };
    let layer = <FeedForward<4, 3, 1>>::encode(&layer, &mut store).term();
    let good = super::weights::BLOCK.construct([heads, layer], &mut store);
    let signature = FeedForward::<4, 3, 1>::signature();
    let mut fields = super::weights::FEED_FORWARD.fields(&store, layer, signature).unwrap();
    fields[3] = <Vector<Fixed<4>, 2>>::encode(&[1, 2].map(Integer::from), &mut store).term();
    let short = super::weights::FEED_FORWARD.construct(fields, &mut store);
    let bad = super::weights::BLOCK.construct([heads, short], &mut store);
    let blocks = <List<Block<4, 3, 1, 1>>>::encode(&Vec::new(), &mut store).term();
    let list = crate::encoding::list::CONSTRUCTORS;
    let blocks = list.construct(crate::encoding::list::CELL, &[bad, blocks], &mut store);
    let blocks = list.construct(crate::encoding::list::CELL, &[good, blocks], &mut store);
    let table = <Matrix<Fixed<4>, 1, 3>>::encode(&integers([[1, 2, 3]]), &mut store).term();
    let model = super::weights::MODEL.construct([table, table, blocks, table], &mut store);
    let error = <Transformer<4, 1, 1, 3, 1, 1>>::decode(&store, model).unwrap_err();
    assert_eq!(error.found, Found::Length { expected: 3, found: 2 });
    assert_eq!(
        error.path,
        [
            DecodeStep::Field { constructor: "model", position: 2 },
            DecodeStep::Element(1),
            DecodeStep::Field { constructor: "block", position: 1 },
            DecodeStep::Field { constructor: "feed-forward layer", position: 3 },
        ]
    );
}

#[test]
fn a_model_that_is_not_a_record_of_four_is_refused() {
    let mut store = TermStore::new();
    let table = <Matrix<Fixed<4>, 1, 3>>::encode(&integers([[1, 2, 3]]), &mut store).term();
    let two = super::weights::BLOCK.construct([table, table], &mut store);
    let error = <Transformer<4, 1, 1, 3, 1, 1>>::decode(&store, two).unwrap_err();
    assert_eq!(error.found, Found::Fields { alternative: 0, expected: 4, found: 2 });
    assert!(error.path.is_empty());
}

/// The weights of a head from machine numbers.
fn head(
    query: [[i64; 3]; 2],
    key: [[i64; 3]; 2],
    value: [[i64; 3]; 2],
    output: [[i64; 2]; 3],
) -> HeadWeights<3, 2> {
    HeadWeights {
        query: integers(query),
        key: integers(key),
        value: integers(value),
        output: integers(output),
    }
}

/// The weights of a block from machine numbers.
fn block(
    heads: Vec<HeadWeights<3, 2>>,
    hidden: [[i64; 3]; 2],
    output: [[i64; 2]; 3],
) -> BlockWeights<3, 2, 2> {
    BlockWeights {
        heads,
        feed_forward: FeedForwardWeights {
            hidden: integers(hidden),
            hidden_bias: [3, -5].map(Integer::from),
            output: integers(output),
            output_bias: [0, 1, -1].map(Integer::from),
        },
    }
}

/// A matrix of `M` rows of `N` entries between −40 and 40.
fn matrix<const N: usize, const M: usize>() -> impl Strategy<Value = [[i64; N]; M]> {
    proptest::array::uniform::<_, M>(proptest::array::uniform::<_, N>(-40_i64..40))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    #[test]
    fn a_model_of_two_blocks_agrees_with_its_reference_under_both_rules(
        embedding in matrix::<3, 4>(),
        positions in matrix::<3, 3>(),
        first in (matrix::<3, 2>(), matrix::<3, 2>(), matrix::<3, 2>(), matrix::<2, 3>(), matrix::<3, 2>(), matrix::<2, 3>()),
        second in (matrix::<3, 2>(), matrix::<3, 2>(), matrix::<3, 2>(), matrix::<2, 3>(), matrix::<3, 2>(), matrix::<2, 3>()),
        other in (matrix::<3, 2>(), matrix::<3, 2>(), matrix::<3, 2>(), matrix::<2, 3>()),
        unembedding in matrix::<3, 4>(),
        input in proptest::array::uniform3(0_u64..5),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let weights = Weights::<4, 3, 3, 2, 2> {
            embedding: integers(embedding),
            positions: integers(positions),
            blocks: vec![
                block(vec![head(first.0, first.1, first.2, first.3)], first.4, first.5),
                block(
                    vec![head(second.0, second.1, second.2, second.3), head(other.0, other.1, other.2, other.3)],
                    second.4,
                    second.5,
                ),
            ],
            unembedding: integers(unembedding),
        };
        for rule in SelectionRule::ALL {
            let store = library.store_mut();
            let chosen = components
                .model
                .transformer
                .forward::<4, 4, 3, 3, 2, 2>(rule)
                .apply_to(4, store)
                .apply_to(weights.clone(), store)
                .apply_to(tokens(input), store);
            prop_assert_eq!(chosen.reference(), Ok(&weights.forward::<4>(rule, &tokens(input))));
            agrees(&mut library, &chosen)?;
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    #[test]
    fn a_causal_model_of_two_blocks_agrees_with_its_reference_under_both_rules(
        embedding in matrix::<3, 4>(),
        positions in matrix::<3, 3>(),
        first in (matrix::<3, 2>(), matrix::<3, 2>(), matrix::<3, 2>(), matrix::<2, 3>(), matrix::<3, 2>(), matrix::<2, 3>()),
        second in (matrix::<3, 2>(), matrix::<3, 2>(), matrix::<3, 2>(), matrix::<2, 3>(), matrix::<3, 2>(), matrix::<2, 3>()),
        other in (matrix::<3, 2>(), matrix::<3, 2>(), matrix::<3, 2>(), matrix::<2, 3>()),
        unembedding in matrix::<3, 4>(),
        input in proptest::array::uniform3(0_u64..5),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let weights = Weights::<4, 3, 3, 2, 2> {
            embedding: integers(embedding),
            positions: integers(positions),
            blocks: vec![
                block(vec![head(first.0, first.1, first.2, first.3)], first.4, first.5),
                block(
                    vec![head(second.0, second.1, second.2, second.3), head(other.0, other.1, other.2, other.3)],
                    second.4,
                    second.5,
                ),
            ],
            unembedding: integers(unembedding),
        };
        for rule in SelectionRule::ALL {
            let store = library.store_mut();
            let chosen = components
                .model
                .transformer
                .forward_causal::<4, 4, 3, 3, 2, 2>(rule)
                .apply_to(4, store)
                .apply_to(weights.clone(), store)
                .apply_to(tokens(input), store);
            let expected = weights.forward_causal::<4>(rule, &tokens(input));
            prop_assert_eq!(chosen.reference(), Ok(&expected));
            agrees(&mut library, &chosen)?;
        }
    }

    #[test]
    fn a_causal_model_chooses_at_a_position_without_the_tokens_after_it(
        embedding in matrix::<3, 4>(),
        positions in matrix::<3, 3>(),
        first in (matrix::<3, 2>(), matrix::<3, 2>(), matrix::<3, 2>(), matrix::<2, 3>(), matrix::<3, 2>(), matrix::<2, 3>()),
        second in (matrix::<3, 2>(), matrix::<3, 2>(), matrix::<3, 2>(), matrix::<2, 3>(), matrix::<3, 2>(), matrix::<2, 3>()),
        other in (matrix::<3, 2>(), matrix::<3, 2>(), matrix::<3, 2>(), matrix::<2, 3>()),
        unembedding in matrix::<3, 4>(),
        input in proptest::array::uniform3(0_u64..4),
        later in proptest::array::uniform3(0_u64..4),
        position in 0_usize..3,
    ) {
        let weights = Weights::<4, 3, 3, 2, 2> {
            embedding: integers(embedding),
            positions: integers(positions),
            blocks: vec![
                block(vec![head(first.0, first.1, first.2, first.3)], first.4, first.5),
                block(
                    vec![head(second.0, second.1, second.2, second.3), head(other.0, other.1, other.2, other.3)],
                    second.4,
                    second.5,
                ),
            ],
            unembedding: integers(unembedding),
        };
        let mut changed = input;
        changed[position + 1..].copy_from_slice(&later[position + 1..]);
        for rule in SelectionRule::ALL {
            let [one, other] = [input, changed]
                .map(|input| weights.forward_causal::<4>(rule, &tokens(input)));
            prop_assert_eq!(&one[..=position], &other[..=position]);
        }
    }
}

#[test]
fn the_parts_of_the_reversal_pass_are_those_in_the_documentation() {
    let costs = super::PassCosts::reversal().unwrap();
    let parts: i64 = costs.parts.iter().map(|cost| cost.beta_steps).sum();
    assert_eq!(u64::try_from(parts), Ok(costs.total), "the parts add up to the pass");
    assert!(costs.parts.iter().all(|cost| cost.beta_steps >= 0), "{costs:?}");
    assert_eq!(
        super::PassCosts::documentation().unwrap(),
        include_str!("parts.md"),
        "regenerate with `cargo run -p lambda-library --example cost_table model-parts > \
         crates/library/src/components/model/transformer/parts.md` and say why the numbers moved"
    );
}

#[test]
#[should_panic(expected = "the parts are those of a model of one block")]
fn the_parts_are_measured_on_models_of_one_block_only() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let weights = Weights { blocks: Vec::new(), ..Demonstration::Reversal.weights() };
    let _ = super::PassCosts::measure::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(
        &mut library,
        &components,
        SelectionRule::Hard,
        &weights,
        &tokens([0, 1, 2, 3]),
        FUEL,
    );
}

/// The dense model of width 8 whose weights are drawn by `pattern`, as the
/// group's own function applied to typed weights and tokens.
fn dense(
    library: &mut Library,
    transformers: super::Transformers,
    pattern: Pattern,
) -> Specified<Vector<Binary, 8>> {
    let tokens = dense_tokens::<8>();
    let store = library.store_mut();
    transformers
        .forward::<{ DENSE_BITS as usize }, 8, 8, 8, 8, 8>(SelectionRule::Hard)
        .apply_to(DENSE_BITS, store)
        .apply_to(dense_weights::<8>(DENSE_BITS, pattern), store)
        .apply_to(tokens, store)
}

#[test]
fn a_dense_model_has_every_weight_between_a_half_and_one_and_runs_on_its_first_tokens() {
    for pattern in [Pattern::Random(Seed(1)), Pattern::Random(Seed(2)), Pattern::Power] {
        let weights = dense_weights::<8>(DENSE_BITS, pattern);
        let block = &weights.blocks[0];
        let matrices = [&weights.embedding, &weights.positions, &weights.unembedding]
            .into_iter()
            .chain(
                block
                    .heads
                    .iter()
                    .flat_map(|head| [&head.query, &head.key, &head.value, &head.output]),
            )
            .chain([&block.feed_forward.hidden, &block.feed_forward.output]);
        let all: Vec<&Integer> = matrices
            .flatten()
            .flatten()
            .chain(&block.feed_forward.hidden_bias)
            .chain(&block.feed_forward.output_bias)
            .collect();
        assert_eq!(all.len(), 9 * 64 + 2 * 8);
        // At the scale of the bits, a half is 8 and one is 16.
        let magnitudes = all.iter().map(|weight| {
            if weight < &&Integer::zero() { -(*weight).clone() } else { (*weight).clone() }
        });
        assert!(
            magnitudes
                .into_iter()
                .all(|magnitude| (Integer::from(8)..Integer::from(16)).contains(&magnitude)),
            "{pattern}"
        );
        let negative = all.iter().filter(|&&weight| *weight < Integer::zero()).count();
        assert!(
            (all.len() / 3..all.len() * 2 / 3).contains(&negative),
            "{pattern}: {negative} negative"
        );
    }
    assert_eq!(dense_tokens::<3>(), tokens([0, 1, 2]));
}

#[test]
#[should_panic(expected = "a weight of 33 bits")]
fn a_dense_weight_of_more_bits_than_drawn_is_refused() {
    let _ = dense_weights::<2>(33, Pattern::Random(Seed(1)));
}

#[test]
fn the_dense_models_of_the_laws_are_the_ones_whose_parts_are_documented() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    for pattern in [Pattern::Random(Seed(1)), Pattern::Random(Seed(2)), Pattern::Power] {
        let typed = dense(&mut library, components.model.transformer, pattern);
        let built = dense_forward(&mut library, 8, DENSE_BITS, pattern);
        assert_eq!(typed.term().term(), built, "{pattern}");
        assert_agrees(&mut library, &typed);
    }
}

/// The forward pass of one block of one head written out with its matrix
/// products given by `apply`, which is `matrix_apply_with integer_add
/// multiply integer_zero` for the `multiply` given: the model's own pass,
/// but for the weights being made into multipliers afresh for every
/// position.
fn written_out(multiply: &str) -> String {
    format!(
        "(λapply.
          (λproject.
           (λlinear.
            (λblock.
              λs weights tokens. weights (λembedding positions blocks unembedding.
                map (λrow. integer_vector_argmax (apply unembedding row))
                  (fix (λself blocks sequence.
                      blocks sequence (λb rest. self rest (block s b sequence)))
                    blocks (model_embed embedding positions tokens))))
            (λs b sequence. b (λheads layer. heads sequence (λhead others.
              head (λquery key value projection.
              layer (λhidden hidden_bias output output_bias.
                (λmixed. model_residual mixed
                    (linear s output output_bias
                      (model_positive_part (linear s hidden hidden_bias mixed))))
                (model_residual sequence
                  (project s projection
                    ((λqueries keys values.
                        model_attend_with model_select_hard s (model_scores queries keys) values)
                      (project s query sequence)
                      (project s key sequence)
                      (project s value sequence))))))))))
           (λs weights bias sequence.
              map (λx. fixed_vector_add x bias) (project s weights sequence)))
          (λs weights. map (λv. map (fixed_rescale_rounded s) (apply weights v))))
         (matrix_apply_with integer_add ({multiply}) integer_zero)"
    )
}

/// The pass of [`written_out`] on the scale, weights and tokens `model`
/// applies its function to, meaning what the model means.
fn written_out_pass(
    library: &mut Library,
    model: &Specified<Vector<Binary, 8>>,
    multiply: &str,
) -> Specified<Vector<Binary, 8>> {
    use lambda_term::Node;
    let pass = library.parse(&written_out(multiply)).unwrap();
    let store = library.store_mut();
    let Node::App(function, tokens) = store.node(model.term().term()) else { unreachable!() };
    let Node::App(function, weights) = store.node(function) else { unreachable!() };
    let Node::App(_, scale) = store.node(function) else { unreachable!() };
    let applied = store.app(pass, scale);
    let applied = store.app(applied, weights);
    let applied = store.app(applied, tokens);
    Specified::new(Typed::assume(applied), model.reference().unwrap().clone())
}

#[test]
fn a_weight_is_the_first_operand_of_its_products_and_made_a_multiplier_once() {
    // A product reads its first operand into signed digits and adds the
    // second once for every digit that is not zero: a weight that is a
    // power of two is better first than the entry it scales, and better
    // still made into a multiplier once for all the positions.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    for pattern in [Pattern::Power, Pattern::Random(Seed(1))] {
        let model = dense(&mut library, components.model.transformer, pattern);
        let weight_first = written_out_pass(&mut library, &model, "integer_multiply");
        let entry_first = written_out_pass(&mut library, &model, "λa b. integer_multiply b a");
        assert_agrees(&mut library, &weight_first);
        assert_agrees(&mut library, &entry_first);
        let staged = beta_steps(&library, model.term().term());
        let (weight_first, entry_first) = (
            beta_steps(&library, weight_first.term().term()),
            beta_steps(&library, entry_first.term().term()),
        );
        // On powers of two the accumulator's form costs 70 hundredths of
        // the form with the weights first, and the form with the entries
        // first 131 hundredths of it; on random weights of four bits 62 and
        // 107 hundredths, as the entries of the sequence have few more bits
        // than the weights.
        assert!(100 * staged <= 92 * weight_first, "{pattern}: {staged} and {weight_first}");
        assert!(weight_first < entry_first, "{pattern}: {weight_first} and {entry_first}");
        if pattern == Pattern::Power {
            assert!(100 * entry_first >= 125 * weight_first, "{entry_first} and {weight_first}");
        }
    }
}

#[test]
fn weights_with_one_one_bit_cost_seven_tenths_of_dense_random_ones() {
    // Powers of two cost 71 hundredths of random weights of the same four
    // bits, on the pass whose parts parts.md gives: a power of two is one
    // digit of base four to add where a random weight has one or two, and
    // the products, added up in accumulators, are less of the pass than
    // they were as products of integers.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let mut cost = |pattern| {
        let model = dense(&mut library, components.model.transformer, pattern);
        beta_steps(&library, model.term().term())
    };
    let (powers, random) = (cost(Pattern::Power), cost(Pattern::Random(Seed(1))));
    assert!(100 * powers <= 75 * random, "{powers} against {random}");
}
