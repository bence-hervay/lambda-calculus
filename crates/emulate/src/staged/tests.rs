//! Staged runs against the whole term and the native passes: the library's
//! transformers under every policy, a disagreement stopping a run, and
//! the integer pass with its products reduced.

use std::rc::Rc;

use lambda_library::components::model::transformer::{
    DEMONSTRATION_SCALE, DENSE_BITS, dense_tokens, dense_weights, indirection, period, reversal,
};
use lambda_library::cost::law::{Pattern, Seed};
use lambda_library::{Natural, SelectionRule, Specified, StandardLibrary};
use lambda_reduce::Fuel;

use super::*;
use crate::integer::{IntegerForward, IntegerModel, QuantiseOptions};
use crate::model::TokenId;
use crate::testing::random_model;

const POLICIES: [Policy; 4] =
    [Policy::Compare, Policy::Sample { one_in: 2 }, Policy::Lambda, Policy::Native];

fn runner(policy: Policy) -> Runner {
    Runner::new(RunOptions { policies: Policies::uniform(policy), ..RunOptions::DEFAULT })
}

#[test]
fn every_policy_stages_the_demonstrations_to_the_whole_terms_tokens() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    const S: usize = DEMONSTRATION_SCALE;
    for (name, weights) in
        [("reversal", reversal()), ("indirection", indirection()), ("period", period())]
    {
        for rule in [SelectionRule::Hard, SelectionRule::Normalised] {
            for tokens in [[3, 1, 2, 0], [0, 0, 3, 3]] {
                let tokens = tokens.map(Natural::from);
                let store = library.store_mut();
                let whole = components
                    .model
                    .transformer
                    .forward::<S, 4, 4, 12, 4, 4>(rule)
                    .apply_to(S as u64, store)
                    .apply_to(weights.clone(), store)
                    .apply_to(tokens.clone(), store);
                let expected =
                    library.evaluate(whole.term(), Fuel::steps(10_000_000)).expect("a value");
                assert_eq!(Ok(&expected), whole.reference(), "{name}");
                for policy in POLICIES {
                    let mut runner = runner(policy);
                    let staged = demonstration::forward::<S, 4, 4, 12, 4, 4>(
                        &mut runner,
                        &mut library,
                        &components,
                        rule,
                        &weights,
                        tokens.clone(),
                    );
                    assert_eq!(staged, Ok(expected.clone()), "{name}, {rule:?}, {policy}");
                }
            }
        }
    }
}

#[test]
fn a_dense_model_staged_is_the_whole_term() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    const S: usize = DENSE_BITS as usize;
    let weights = dense_weights::<3>(DENSE_BITS, Pattern::Random(Seed(1)));
    let tokens = dense_tokens::<3>();
    let store = library.store_mut();
    let whole = components
        .model
        .transformer
        .forward::<S, 3, 3, 3, 3, 3>(SelectionRule::Hard)
        .apply_to(DENSE_BITS, store)
        .apply_to(weights.clone(), store)
        .apply_to(tokens.clone(), store);
    let expected = library.evaluate(whole.term(), Fuel::steps(100_000_000)).expect("a value");
    let mut runner = runner(Policy::Compare);
    let staged = demonstration::forward::<S, 3, 3, 3, 3, 3>(
        &mut runner,
        &mut library,
        &components,
        SelectionRule::Hard,
        &weights,
        tokens,
    );
    assert_eq!(staged, Ok(expected));
    let report = runner.report();
    for (step, count) in
        [(Step::Embed, 1), (Step::Block, weights.blocks.len() as u64), (Step::Unembed, 1)]
    {
        let kind = report.get(step);
        assert_eq!((kind.steps, kind.reduced, kind.compared), (count, count, count), "{step}");
        assert!(kind.beta_steps > 0, "{step}");
    }
}

#[test]
fn the_policies_reduce_and_compare_what_they_say() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    const S: usize = DEMONSTRATION_SCALE;
    let tokens = [3, 1, 2, 0].map(Natural::from);
    let mut counts = |policy| {
        let mut runner = runner(policy);
        for _ in 0..8 {
            demonstration::forward::<S, 4, 4, 12, 4, 4>(
                &mut runner,
                &mut library,
                &components,
                SelectionRule::Hard,
                &reversal(),
                tokens.clone(),
            )
            .expect("the reversal");
        }
        let block = *runner.report().get(Step::Block);
        (block.steps, block.reduced, block.compared)
    };
    assert_eq!(counts(Policy::Compare), (8, 8, 8));
    assert_eq!(counts(Policy::Lambda), (8, 8, 0));
    assert_eq!(counts(Policy::Native), (8, 0, 0));
    let (steps, reduced, compared) = counts(Policy::Sample { one_in: 2 });
    assert_eq!((steps, reduced), (8, compared));
    assert!((1..8).contains(&reduced), "some of eight drawn, not {reduced}");
}

#[test]
fn a_disagreement_stops_the_run_with_its_application() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let embed = components
        .model
        .layer
        .embed::<2, 2, 1, 1>()
        .apply_to([[1], [2]].map(|row| row.map(lambda_library::Integer::from)), store)
        .apply_to([[0]].map(|row| row.map(lambda_library::Integer::from)), store);
    // The same term, said to mean something else.
    let wrong: Specified<_> =
        Specified::new(embed.term(), Rc::new(|_| Ok([[lambda_library::Integer::from(7)]])));
    let mut compare = runner(Policy::Compare);
    let mut tokens = Staged::native([Natural::from(1_u64)]);
    let error = compare.apply(store, Step::Embed, &wrong, &mut tokens).map(|_| ()).unwrap_err();
    let StagedError::Disagreement(disagreement) = error else { panic!("a disagreement: {error}") };
    assert_eq!((disagreement.step, disagreement.index), (Step::Embed, 0));
    assert_eq!(disagreement.reduced, "[[2]]");
    assert_eq!(disagreement.native, "[[7]]");
    assert_eq!(store.free_depth(disagreement.application), lambda_term::Depth::ZERO);
    assert_eq!(compare.report().get(Step::Embed).disagreements, 1);
    // The right meaning agrees, and a native policy never looks.
    let mut tokens = Staged::native([Natural::from(1_u64)]);
    assert!(compare.apply(store, Step::Embed, &embed, &mut tokens).is_ok());
    let mut tokens = Staged::native([Natural::from(1_u64)]);
    let native = runner(Policy::Native).apply(store, Step::Embed, &wrong, &mut tokens);
    assert_eq!(native.map(Staged::into_value), Ok([[lambda_library::Integer::from(7)]]));
}

#[test]
fn the_integer_pass_with_its_products_reduced_is_the_native_pass() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let model = IntegerModel::quantise(&random_model(3), QuantiseOptions::DEFAULT).expect("fits");
    let tokens = [1, 7, 19].map(TokenId::new);
    let mut native = IntegerForward::new(&model);
    let expected: Vec<Vec<i64>> =
        tokens.iter().map(|&token| native.step(token).expect("in range").to_vec()).collect();
    for policy in [Policy::Compare, Policy::Lambda] {
        let mut runner = runner(policy);
        let mut forward = IntegerForward::new(&model);
        let mut steps = TermSteps::new(&mut runner, library.store_mut(), &components);
        for (token, expected) in tokens.iter().zip(&expected) {
            let logits = forward.step_with(*token, &mut steps).expect("agreeing steps");
            assert_eq!(logits, expected.as_slice(), "{policy}");
        }
        let shapes = steps.shapes().clone();
        let report = runner.take_report();
        for step in Step::ALL {
            let kind = report.get(step);
            match step {
                Step::Embed | Step::Block | Step::Unembed => assert_eq!(kind.steps, 0),
                Step::WeightProduct | Step::Scores | Step::WeightedValues => {
                    assert_eq!(kind.reduced, kind.steps, "{step}");
                    let compared = if policy == Policy::Compare { kind.steps } else { 0 };
                    assert_eq!(kind.compared, compared, "{step}");
                    assert!(kind.products > 0 && kind.beta_steps > 0, "{step}");
                }
                _ => assert!(kind.steps > 0 && kind.reduced == 0, "{step}"),
            }
        }
        // Per token: seven weight matrices a layer of two, and the classifier.
        assert_eq!(report.get(Step::WeightProduct).steps, 3 * (2 * 7 + 1));
        let classifier = shapes[&(Step::WeightProduct, 20, 16)];
        assert_eq!(classifier.reduced, 3);
        assert!(report.to_string().contains("| softmax | 24 | native only: no term yet"));
    }
}

#[test]
fn a_policy_reads_back_what_it_writes() {
    for policy in POLICIES.into_iter().chain([Policy::Sample { one_in: 1_000 }]) {
        assert_eq!(policy.to_string().parse(), Ok(policy));
    }
    for wrong in ["", "Compare", "sample:", "sample:0", "sample:-1", "sample:x"] {
        assert_eq!(wrong.parse::<Policy>(), Err(UnknownPolicy { given: wrong.to_owned() }));
    }
}
