//! Tests of the attention group.

use lambda_term::{Index, TermId, TermStore};
use proptest::prelude::*;

use super::{Head, HeadWeights};
use crate::components::model::attention;
use crate::components::model::layer::tests::{integers, tokens};
use crate::cost::law::Seed;
use crate::encoding::Encoding;
use crate::encoding::list::{CELL, CONSTRUCTORS, EMPTY};
use crate::number::Integer;
use crate::reference::Specified;
use crate::testing::{FUEL, agrees, assert_agrees};
use crate::typed::{Fixed, Matrix, Typed, Vector};
use crate::{DecodeStep, Found, StandardLibrary};

/// The list of the given terms.
fn list_of(elements: &[TermId], store: &mut TermStore) -> TermId {
    let mut list = CONSTRUCTORS.construct(EMPTY, &[], store);
    for &element in elements.iter().rev() {
        list = CONSTRUCTORS.construct(CELL, &[element, list], store);
    }
    list
}

/// `(λx. x x) (λx. x x)`, which has no normal form.
fn omega(store: &mut TermStore) -> TermId {
    let variable = store.var(Index::ZERO);
    let doubled = store.app(variable, variable);
    let self_application = store.abs(doubled);
    store.app(self_application, self_application)
}

/// A head of the given weights.
fn head<const D: usize, const K: usize>(
    query: [[i64; D]; K],
    key: [[i64; D]; K],
    value: [[i64; D]; K],
    output: [[i64; K]; D],
) -> HeadWeights<D, K> {
    HeadWeights {
        query: integers(query),
        key: integers(key),
        value: integers(value),
        output: integers(output),
    }
}

/// A head whose query reads the first entry of a position and whose key
/// the second, both at scale 4, and whose value and output projection
/// are the identity: a position receives the whole position it selects.
fn reading_first_and_second() -> HeadWeights<2, 2> {
    head([[16, 0], [0, 0]], [[0, 16], [0, 0]], [[16, 0], [0, 16]], [[16, 0], [0, 16]])
}

#[test]
fn the_hard_rule_takes_the_row_of_the_first_greatest_score() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let selected = components
        .model
        .attention
        .select_hard::<4, 4, 2>()
        .apply_to(4, store)
        .apply_to([3, 7, 7, -1].map(Integer::from), store)
        .apply_to(integers([[1, 2], [3, 4], [5, 6], [7, 8]]), store);
    assert_eq!(selected.reference(), Ok(&[3, 4].map(Integer::from)));
    assert_agrees(&mut library, &selected);
}

#[test]
fn the_hard_rule_computes_no_row_but_the_one_it_selects() {
    // The other rows have no normal form.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let row = <Vector<Fixed<4>, 2>>::encode(&[5, -6].map(Integer::from), store).term();
    let diverging = omega(store);
    let values = list_of(&[diverging, row, diverging], store);
    let rule = components
        .model
        .attention
        .select_hard::<4, 3, 2>()
        .apply_to(4, store)
        .apply_to([1, 5, -2].map(Integer::from), store);
    let selected = rule.term().apply(Typed::<Matrix<Fixed<4>, 3, 2>>::assume(values), store);
    assert_eq!(library.evaluate(selected, FUEL), Ok([5, -6].map(Integer::from)));
}

#[test]
fn the_normalised_rule_weighs_the_values_by_the_positive_parts_of_the_scores() {
    // Positive parts 1, 3 and 0 of a sum of 4: weights of a quarter, three
    // quarters and nothing.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let selected = components
        .model
        .attention
        .select_normalised::<4, 3, 2>()
        .apply_to(4, store)
        .apply_to([1, 3, -2].map(Integer::from), store)
        .apply_to(integers([[16, 0], [0, 16], [5, 5]]), store);
    assert_eq!(selected.reference(), Ok(&[4, 12].map(Integer::from)));
    assert_agrees(&mut library, &selected);
}

#[test]
fn the_normalised_rule_gives_zero_where_no_score_is_positive() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let selected = components
        .model
        .attention
        .select_normalised::<4, 2, 2>()
        .apply_to(4, store)
        .apply_to([0, -3].map(Integer::from), store)
        .apply_to(integers([[16, 3], [-2, 16]]), store);
    assert_eq!(selected.reference(), Ok(&[0, 0].map(Integer::from)));
    assert_agrees(&mut library, &selected);
}

#[test]
fn scores_are_the_exact_products_of_queries_and_keys() {
    // At scale 4 a sixteenth times a sixteenth is one unit of 2^-8, which
    // rounding to the scale would drop.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let scores = components
        .model
        .attention
        .scores::<4, 2, 2>()
        .apply_to(integers([[1, 0], [2, 3]]), store)
        .apply_to(integers([[1, 1], [0, -1]]), store);
    assert_eq!(scores.reference(), Ok(&integers([[1, 0], [5, -3]])));
    assert_agrees(&mut library, &scores);
}

#[test]
fn a_head_is_its_four_matrices_and_reads_back_as_written() {
    let mut store = TermStore::new();
    let weights = head([[1, -2]], [[0, 3]], [[4, 0]], [[-5], [6]]);
    let term = <Head<4, 2, 1>>::encode(&weights, &mut store).term();
    assert_eq!(<Head<4, 2, 1>>::decode(&store, term), Ok(weights));
}

#[test]
fn a_constructor_of_two_fields_is_no_head() {
    let mut store = TermStore::new();
    let matrix = <Matrix<Fixed<4>, 1, 2>>::encode(&integers([[1, 2]]), &mut store).term();
    let pair = crate::encoding::pair::CONSTRUCTORS.construct(0, &[matrix, matrix], &mut store);
    let error = <Head<4, 2, 1>>::decode(&store, pair).unwrap_err();
    assert_eq!(error.found, Found::Fields { alternative: 0, expected: 4, found: 2 });
    assert!(error.path.is_empty());
}

#[test]
fn a_head_whose_value_has_a_row_too_many_is_reported_at_its_value() {
    let mut store = TermStore::new();
    let projection = <Matrix<Fixed<4>, 1, 2>>::encode(&integers([[1, 2]]), &mut store).term();
    let tall = <Matrix<Fixed<4>, 3, 2>>::encode(&integers([[1, 2], [3, 4], [5, 6]]), &mut store);
    let output = <Matrix<Fixed<4>, 2, 1>>::encode(&integers([[1], [2]]), &mut store).term();
    let fields = [projection, projection, tall.term(), output];
    let term = super::head::RECORD.construct(fields, &mut store);
    let error = <Head<4, 2, 1>>::decode(&store, term).unwrap_err();
    assert_eq!(error.found, Found::Length { expected: 1, found: 3 });
    assert_eq!(error.path, [DecodeStep::Field { constructor: "head", position: 2 }]);
}

/// The head with the rule `rule`, as a term and natively, on a sequence
/// of three positions of width three with keys of width two, at scale 4.
fn attend(
    heads: attention::Attention,
    store: &mut TermStore,
    rule: &Specified<attention::Selection<4, 3, 2>>,
    weights: HeadWeights<3, 2>,
    sequence: &Specified<Matrix<Fixed<4>, 3, 3>>,
) -> Specified<Matrix<Fixed<4>, 3, 3>> {
    heads
        .attention_with::<4, 3, 3, 2>()
        .apply(rule, store)
        .apply_to(4, store)
        .apply_to(weights, store)
        .apply(sequence, store)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn a_head_agrees_with_its_reference_under_both_rules(
        query in proptest::array::uniform2(proptest::array::uniform3(-40_i64..40)),
        key in proptest::array::uniform2(proptest::array::uniform3(-40_i64..40)),
        value in proptest::array::uniform2(proptest::array::uniform3(-40_i64..40)),
        projection in proptest::array::uniform3(proptest::array::uniform2(-40_i64..40)),
        sequence in proptest::array::uniform3(proptest::array::uniform3(-40_i64..40)),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let heads = components.model.attention;
        let store = library.store_mut();
        let sequence = Specified::<Matrix<Fixed<4>, 3, 3>>::value(integers(sequence), store);
        let weights = head(query, key, value, projection);
        let hard = heads
            .attention_hard::<4, 3, 3, 2>()
            .apply_to(4, store)
            .apply_to(weights.clone(), store)
            .apply(&sequence, store);
        let normalised = heads
            .attention_normalised::<4, 3, 3, 2>()
            .apply_to(4, store)
            .apply_to(weights, store)
            .apply(&sequence, store);
        agrees(&mut library, &hard)?;
        agrees(&mut library, &normalised)?;
    }

    #[test]
    fn a_block_of_attention_and_a_feed_forward_layer_agrees_with_its_reference(
        table in proptest::array::uniform4(proptest::array::uniform3(-40_i64..40)),
        positions in proptest::array::uniform3(proptest::array::uniform3(-40_i64..40)),
        query in proptest::array::uniform2(proptest::array::uniform3(-40_i64..40)),
        key in proptest::array::uniform2(proptest::array::uniform3(-40_i64..40)),
        value in proptest::array::uniform2(proptest::array::uniform3(-40_i64..40)),
        projection in proptest::array::uniform3(proptest::array::uniform2(-40_i64..40)),
        hidden in proptest::array::uniform2(proptest::array::uniform3(-40_i64..40)),
        output in proptest::array::uniform3(proptest::array::uniform2(-40_i64..40)),
        unembedding in proptest::array::uniform4(proptest::array::uniform3(-40_i64..40)),
        input in proptest::array::uniform3(0_u64..5),
    ) {
        // Four tokens, three positions of width three, keys of width two
        // and a hidden layer of two, at scale 4, with the hard rule.
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let layers = components.model.layer;
        let rule = components.model.attention.select_hard::<4, 3, 2>();
        let store = library.store_mut();
        let embedded = layers
            .embed::<4, 4, 3, 3>()
            .apply_to(integers(table), store)
            .apply_to(integers(positions), store)
            .apply_to(tokens(input), store);
        let attended =
            attend(components.model.attention, store, &rule, head(query, key, value, projection), &embedded);
        let mixed = layers.residual::<4, 3, 3>().apply(&embedded, store).apply(&attended, store);
        let widened = layers
            .linear::<4, 2, 3, 3>()
            .apply_to(4, store)
            .apply_to(integers(hidden), store)
            .apply_to([1, -1].map(Integer::from), store)
            .apply(&mixed, store);
        let rectified = layers.positive_part::<4, 3, 2>().apply(&widened, store);
        let narrowed = layers
            .linear::<4, 3, 2, 3>()
            .apply_to(4, store)
            .apply_to(integers(output), store)
            .apply_to([0, 2, -2].map(Integer::from), store)
            .apply(&rectified, store);
        let block = layers.residual::<4, 3, 3>().apply(&mixed, store).apply(&narrowed, store);
        let chosen =
            layers.unembed::<4, 4, 3, 3>().apply_to(integers(unembedding), store).apply(&block, store);
        agrees(&mut library, &block)?;
        agrees(&mut library, &chosen)?;
    }
}

#[test]
fn every_position_receives_the_value_of_the_key_its_query_scores_highest() {
    // Queries 16 and 4 (1 and 0.25), keys −8 and 20: both positions score
    // the second key highest and receive its value, the second row itself.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let weights = reading_first_and_second();
    let attended = components
        .model
        .attention
        .attention_hard::<4, 2, 2, 2>()
        .apply_to(4, store)
        .apply_to(weights, store)
        .apply_to(integers([[16, -8], [4, 20]]), store);
    assert_eq!(attended.reference(), Ok(&integers([[4, 20], [4, 20]])));
    assert_agrees(&mut library, &attended);
}

#[test]
fn causal_scores_keep_every_position_and_the_ones_before_it() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let scores = [[1, 2, 3], [4, 5, 6], [7, 8, 9]].map(|row| row.map(Integer::from));
    let cut = components.model.attention.causal_scores::<3>().apply_to(scores, store);
    let expected = [vec![1], vec![4, 5], vec![7, 8, 9]]
        .map(|row| row.into_iter().map(Integer::from).collect::<Vec<_>>());
    assert_eq!(cut.reference(), Ok(&expected));
    assert_agrees(&mut library, &cut);
}

#[test]
fn causal_scores_never_compute_a_score_against_a_later_position() {
    // Every score above the diagonal has no normal form.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let entry = |value: i64, store: &mut TermStore| {
        <crate::typed::Signed>::encode(&Integer::from(value), store).term()
    };
    let rows: Vec<TermId> = (0..3)
        .map(|row| {
            let entries: Vec<TermId> = (0..3)
                .map(
                    |column| {
                        if column <= row { entry(10 * row + column, store) } else { omega(store) }
                    },
                )
                .collect();
            list_of(&entries, store)
        })
        .collect();
    let scores = list_of(&rows, store);
    let cut = components
        .model
        .attention
        .causal_scores::<3>()
        .term()
        .apply(Typed::<Matrix<crate::typed::Signed, 3, 3>>::assume(scores), store);
    let expected = [vec![0], vec![10, 11], vec![20, 21, 22]]
        .map(|row| row.into_iter().map(Integer::from).collect::<Vec<_>>());
    assert_eq!(library.evaluate(cut, FUEL), Ok(expected));
}

#[test]
fn a_causal_position_receives_the_best_of_itself_and_the_positions_before_it() {
    // Every query and every key is the second entry of its position, at
    // scale 4, and every value the whole position. Position 0 scores
    // highest against position 2, which it may not look at under the
    // causal mask, and keeps itself; the others are their own best.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let identity = [[16, 0, 0], [0, 16, 0], [0, 0, 16]];
    let weights = head([[0, 16, 0]; 3], [[0, 16, 0]; 3], identity, identity);
    let sequence = integers([[16, 4, 0], [32, -4, 0], [48, 8, 0]]);
    let causal = components
        .model
        .attention
        .attention_causal_hard::<4, 3, 3, 3>()
        .apply_to(4, store)
        .apply_to(weights.clone(), store)
        .apply_to(sequence.clone(), store);
    let unmasked = components
        .model
        .attention
        .attention_hard::<4, 3, 3, 3>()
        .apply_to(4, store)
        .apply_to(weights, store)
        .apply_to(sequence, store);
    let row = |entries: [i64; 3]| entries.map(Integer::from);
    let [first, second, third] = [row([16, 4, 0]), row([32, -4, 0]), row([48, 8, 0])];
    assert_eq!(causal.reference(), Ok(&[first, second.clone(), third.clone()]));
    assert_eq!(unmasked.reference(), Ok(&[third.clone(), second, third]));
    assert_agrees(&mut library, &causal);
    assert_agrees(&mut library, &unmasked);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn a_causal_head_agrees_with_its_reference_under_both_rules(
        query in proptest::array::uniform2(proptest::array::uniform3(-40_i64..40)),
        key in proptest::array::uniform2(proptest::array::uniform3(-40_i64..40)),
        value in proptest::array::uniform2(proptest::array::uniform3(-40_i64..40)),
        projection in proptest::array::uniform3(proptest::array::uniform2(-40_i64..40)),
        sequence in proptest::array::uniform3(proptest::array::uniform3(-40_i64..40)),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let heads = components.model.attention;
        let store = library.store_mut();
        let sequence = Specified::<Matrix<Fixed<4>, 3, 3>>::value(integers(sequence), store);
        let weights = head(query, key, value, projection);
        let hard = heads
            .attention_causal_hard::<4, 3, 3, 2>()
            .apply_to(4, store)
            .apply_to(weights.clone(), store)
            .apply(&sequence, store);
        let normalised = heads
            .attention_causal_normalised::<4, 3, 3, 2>()
            .apply_to(4, store)
            .apply_to(weights, store)
            .apply(&sequence, store);
        agrees(&mut library, &hard)?;
        agrees(&mut library, &normalised)?;
    }

    #[test]
    fn what_a_causal_position_receives_does_not_depend_on_the_positions_after_it(
        query in proptest::array::uniform2(proptest::array::uniform3(-40_i64..40)),
        key in proptest::array::uniform2(proptest::array::uniform3(-40_i64..40)),
        value in proptest::array::uniform2(proptest::array::uniform3(-40_i64..40)),
        projection in proptest::array::uniform3(proptest::array::uniform2(-40_i64..40)),
        sequence in proptest::array::uniform4(proptest::array::uniform3(-40_i64..40)),
        later in proptest::array::uniform4(proptest::array::uniform3(-40_i64..40)),
        position in 0_usize..4,
    ) {
        // The sequence with every row after `position` replaced.
        let weights = head(query, key, value, projection);
        let first = integers(sequence);
        let mut second = first.clone();
        for (row, replacement) in second.iter_mut().zip(integers(later)).skip(position + 1) {
            *row = replacement;
        }
        for rule in [true, false] {
            let select = |scores: &[Integer], values: &[[Integer; 2]]| {
                Ok(if rule {
                    attention::native::select_hard(scores, values)
                } else {
                    attention::native::select_normalised(4, scores, values)
                })
            };
            let mask = attention::native::Mask::Causal;
            let [one, other] = [&first, &second].map(|sequence| {
                attention::native::attention(select, mask, 4, &weights, sequence).unwrap()
            });
            prop_assert_eq!(&one[..=position], &other[..=position]);
        }
    }
}

/// The beta-steps of a term on the machine of the laws.
fn beta_steps(library: &crate::library::Library, term: TermId) -> u64 {
    let options = crate::cost::MeasureOptions::MACHINE_ONLY;
    crate::cost::measure_with(library.store(), term, FUEL, options)
        .expect("it terminates")
        .machine
        .beta_steps
}

/// `model_multi_head_hard` on the sequence drawn for the laws and on the
/// heads given, with its reference.
fn dense_heads(
    library: &mut crate::library::Library,
    attention: attention::Attention,
    heads: Vec<super::laws::DenseHead>,
) -> Specified<Matrix<Fixed<{ super::laws::BITS as usize }>, 4, 4>> {
    let (sequence, _) = super::laws::drawn(crate::cost::law::Pattern::Random(Seed(1)), 0);
    let store = library.store_mut();
    attention
        .multi_head_hard::<{ super::laws::BITS as usize }, 4, 4, 4>()
        .apply_to(super::laws::BITS, store)
        .apply_to(heads, store)
        .apply_to(sequence, store)
}

#[test]
fn two_heads_cost_what_each_costs_alone_and_the_sum_of_what_they_add() {
    // Nothing is shared between two heads but the sequence: what the
    // second adds to the cost of the first is its own cost, less the
    // rounding and the taking apart of the list a layer pays once, plus
    // the sum of two matrices.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let attention = components.model.attention;
    let (_, heads) = super::laws::drawn(crate::cost::law::Pattern::Random(Seed(1)), 3);
    let mut cost = |heads: &[super::laws::DenseHead]| {
        let layer = dense_heads(&mut library, attention, heads.to_vec());
        assert_agrees(&mut library, &layer);
        beta_steps(&library, layer.term().term())
    };
    let alone = [0, 1, 2].map(|index| cost(&heads[index..=index]));
    // Each pair costs under a hundredth more than its two heads alone.
    let mut extras = Vec::new();
    for (one, other) in [(0, 1), (1, 2), (0, 2)] {
        let pair = cost(&[heads[one].clone(), heads[other].clone()]);
        let extra = pair.checked_sub(alone[one] + alone[other]).expect("no work is shared");
        assert!(0 < extra && 50 * extra < pair, "{one} and {other}: {pair}, {alone:?}");
        extras.push(extra);
    }
    // Three heads are three alone and two sums.
    let all = cost(&heads);
    let extra = all - alone.iter().sum::<u64>();
    let most = extras.iter().max().expect("three pairs");
    assert!(extra > *most && extra < 2 * most, "{all}: {extra} more, against {extras:?}");
    // No heads add nothing: every entry of what they add is zero.
    let none = dense_heads(&mut library, attention, Vec::new());
    assert_eq!(none.reference(), Ok(&integers([[0; 4]; 4])));
    assert_agrees(&mut library, &none);
}

#[test]
fn a_head_given_twice_adds_what_it_adds_once_with_its_output_doubled() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let attention = components.model.attention;
    for seed in [1, 2] {
        let (_, heads) = super::laws::drawn(crate::cost::law::Pattern::Random(Seed(seed)), 1);
        let head = heads[0].clone();
        let twice = dense_heads(&mut library, attention, vec![head.clone(), head.clone()]);
        let doubled = dense_heads(&mut library, attention, vec![super::laws::doubled(head)]);
        assert_eq!(twice.reference(), doubled.reference());
        assert_agrees(&mut library, &twice);
        assert_agrees(&mut library, &doubled);
    }
}

#[test]
fn one_head_is_the_layer_of_that_head_alone() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let attention = components.model.attention;
    let (sequence, heads) = super::laws::drawn(crate::cost::law::Pattern::Random(Seed(1)), 1);
    let layer = dense_heads(&mut library, attention, heads.clone());
    let store = library.store_mut();
    let alone = attention
        .attention_hard::<{ super::laws::BITS as usize }, 4, 4, 4>()
        .apply_to(super::laws::BITS, store)
        .apply_to(heads[0].clone(), store)
        .apply_to(sequence, store);
    assert_eq!(alone.reference(), layer.reference());
    assert_agrees(&mut library, &alone);
    // Five beta-steps for making the list of one.
    let (alone, layer) =
        (beta_steps(&library, alone.term().term()), beta_steps(&library, layer.term().term()));
    assert_eq!(alone, layer + 5);
}
