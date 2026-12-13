//! Staged runs against the whole term and the native passes: the library's
//! transformers under every policy, a disagreement stopping a run, the
//! integer and the float pass with their products reduced, llama2.c's
//! text through the library's tokenizer as terms, and the next token
//! chosen by the library's sampler.

use std::rc::Rc;

use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::model::transformer::{
    DEMONSTRATION_SCALE, DENSE_BITS, dense_tokens, dense_weights, indirection, period, reversal,
};
use lambda_library::components::text::token::specification::DecodeError;
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::cost::law::{Pattern, Seed};
use lambda_library::{Natural, SelectionRule, Specified, StandardLibrary};
use lambda_reduce::{Fuel, Outcome, ReadBackLimit};
use lambda_term::NodeLimit;

use super::*;
use crate::float::{FloatForward, Mathematics};
use crate::integer::{IntegerForward, IntegerModel, QuantiseOptions};
use crate::llama2c::{self, BEGINNING, EncodeOptions};
use crate::model::TokenId;
use crate::testing::{TEXTS, pieces, random_model};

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
    let tokens = [Natural::from(1_u64)];
    let mut compare = runner(Policy::Compare);
    let embed_component = components.model.layer.embed::<2, 2, 1, 1>();
    let function = |recipe: &mut Recipe<'_>| {
        let component = recipe.component("model_embed", embed_component.term())?;
        let table = recipe
            .argument(&component, &[[1], [2]].map(|row| row.map(lambda_library::Integer::from)))?;
        let partial = recipe.apply(component, table);
        let positions =
            recipe.argument(&partial, &[[0]].map(|row| row.map(lambda_library::Integer::from)))?;
        Ok(recipe.apply(partial, positions))
    };
    let error =
        compare.apply(&library, Step::Embed, function, &wrong, &tokens).map(|_| ()).unwrap_err();
    let StagedError::Disagreement(disagreement) = error else { panic!("a disagreement: {error}") };
    assert_eq!((disagreement.step, disagreement.index), (Step::Embed, 0));
    assert_eq!(disagreement.reduced, "[[2]]");
    assert_eq!(disagreement.native, "[[7]]");
    let application = &disagreement.application;
    assert!(application.store().is_closed(application.term()));
    // It is the term the step built, and reduces again to what it did.
    assert_eq!(application, &application.clone());
    let mut again = application.store().clone();
    let reduction = lambda_reduce::normalize(
        &mut again,
        application.term(),
        Fuel::DEFAULT,
        ReadBackLimit::UNLIMITED,
    );
    assert!(matches!(reduction.map(|reduction| reduction.outcome), Ok(Outcome::Finished(_))));
    assert_eq!(compare.report().get(Step::Embed).disagreements, 1);
    // The right meaning agrees, and a native policy never looks.
    assert!(compare.apply(&library, Step::Embed, function, &embed, &tokens).is_ok());
    let native = runner(Policy::Native).apply(&library, Step::Embed, function, &wrong, &tokens);
    assert_eq!(native, Ok([[lambda_library::Integer::from(7)]]));
}

#[test]
fn the_integer_pass_with_its_products_reduced_is_the_native_pass() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let model = IntegerModel::quantise(&random_model(3), QuantiseOptions::DEFAULT).expect("fits");
    let tokens = [1, 7, 19].map(TokenId::new);
    let mut native = IntegerForward::new(&model);
    let expected: Vec<Vec<i64>> =
        tokens.iter().map(|&token| native.step(token).expect("in range").to_vec()).collect();
    for policy in [Policy::Compare, Policy::Lambda] {
        let mut runner = runner(policy);
        let mut forward = IntegerForward::new(&model);
        let mut steps = IntegerTermSteps::new(&mut runner, &library, &components);
        for (token, expected) in tokens.iter().zip(&expected) {
            let logits = forward.step_with(*token, &mut steps).expect("agreeing steps");
            assert_eq!(logits, expected.as_slice(), "{policy}");
        }
        let report = runner.take_report();
        for step in Step::ALL {
            let kind = report.get(step);
            match step {
                Step::WeightProduct
                | Step::Scores
                | Step::WeightedValues
                | Step::SquareRoot
                | Step::Reciprocal => {
                    assert_eq!(kind.reduced, kind.steps, "{step}");
                    let compared = if policy == Policy::Compare { kind.steps } else { 0 };
                    assert_eq!(kind.compared, compared, "{step}");
                    assert!(kind.steps > 0 && kind.beta_steps > 0, "{step}");
                }
                Step::Embedding
                | Step::Normalisation
                | Step::Rescale
                | Step::Rotation
                | Step::Softmax
                | Step::Residual
                | Step::GatedUnit => assert!(kind.steps > 0 && kind.reduced == 0, "{step}"),
                _ => assert_eq!(kind.steps, 0, "{step}"),
            }
        }
        // Per token: a root and a reciprocal a normalisation, two a layer
        // and the last; a reciprocal a head of every layer.
        assert_eq!(report.get(Step::SquareRoot).steps, 3 * (2 * 2 + 1));
        assert_eq!(report.get(Step::Reciprocal).steps, 3 * (2 * 2 + 1 + 2 * 4));
        // Per token: seven weight matrices a layer of two, and the classifier.
        assert_eq!(report.get(Step::WeightProduct).steps, 3 * (2 * 7 + 1));
        let classifier = ProductShape { rows: 20, columns: 16 };
        assert_eq!(report.shapes()[&(Step::WeightProduct, classifier)].reduced, 3);
        let shapes: u64 = report.shapes().values().map(|cost| cost.beta_steps).sum();
        let kinds = [Step::WeightProduct, Step::Scores, Step::WeightedValues];
        assert_eq!(shapes, kinds.iter().map(|&step| report.get(step).beta_steps).sum());
        assert!(report.to_string().contains("| softmax | 24 | native only: no term yet"));
        // What was not reduced is what has no term, the most operations
        // first; a product is two operations a product of two numbers.
        let unreduced = report.unreduced();
        assert!(unreduced.iter().all(|(step, _)| !step.has_term()));
        let counts: Vec<u64> =
            unreduced.iter().map(|(_, kind)| kind.unreduced_operations).collect();
        assert!(counts.windows(2).all(|pair| pair[0] >= pair[1]), "{counts:?}");
        let products = report.get(Step::WeightProduct);
        assert_eq!(products.operations, 2 * products.products);
        let products: u64 = kinds.iter().map(|&step| report.get(step).products).sum();
        let single = report.get(Step::SquareRoot).steps + report.get(Step::Reciprocal).steps;
        assert_eq!(report.operations() - report.unreduced_operations(), 2 * products + single);
    }
}

#[test]
fn a_run_keeps_one_step_of_terms_however_many_positions_it_runs() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let model = IntegerModel::quantise(&random_model(7), QuantiseOptions::DEFAULT).expect("fits");
    let nodes = library.store().len();
    let peak = |positions: u32| {
        let mut runner = runner(Policy::Lambda);
        let mut forward = IntegerForward::new(&model);
        let mut steps = IntegerTermSteps::new(&mut runner, &library, &components);
        for token in (0..positions).map(|position| TokenId::new(position % 20)) {
            forward.step_with(token, &mut steps).expect("a step");
        }
        runner.report().peak_nodes()
    };
    let (short, long) = (peak(2), peak(10));
    // The largest step is a weight product at every position, whose store
    // differs from one position to the next only by the sizes of the
    // numbers in its vector and its result; a store kept for the run would
    // hold every position's.
    assert!(short > 0);
    assert!(long < short + short / 20, "{short} nodes over two positions, {long} over ten");
    // Steps build in stores of their own, never in the library's.
    assert_eq!(library.store().len(), nodes);
}

#[test]
fn the_float_pass_with_its_products_reduced_is_the_native_pass_bit_for_bit() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let model = random_model(5);
    let tokens = [3, 11].map(TokenId::new);
    let mut native = FloatForward::new_with(&model, Mathematics::Defined);
    let expected: Vec<Vec<u32>> = tokens
        .iter()
        .map(|&token| native.step(token).expect("in range").iter().map(|x| x.to_bits()).collect())
        .collect();
    for (policy, positions) in [(Policy::Compare, 2), (Policy::Lambda, 1)] {
        let mut runner = runner(policy);
        let mut forward = FloatForward::new_with(&model, Mathematics::Defined);
        let mut steps = FloatTermSteps::new(&mut runner, &library, &components);
        for (token, expected) in tokens.iter().zip(&expected).take(positions) {
            let logits = forward.step_with(*token, &mut steps).expect("agreeing steps");
            let logits: Vec<u32> = logits.iter().map(|x| x.to_bits()).collect();
            assert_eq!(&logits, expected, "{policy}");
        }
        let report = runner.take_report();
        let positions = positions as u64;
        assert_eq!(report.get(Step::FloatWeightProduct).reduced, positions * (2 * 7 + 1));
        // Every head of every layer at every position, over one position
        // and then two.
        let heads = 2 * 4 * if positions == 2 { 2 } else { 1 };
        assert_eq!(report.get(Step::Scores).reduced, heads);
        assert_eq!(report.get(Step::WeightedValues).reduced, heads);
        assert_eq!(report.get(Step::Softmax).reduced, 0);
        assert!(report.get(Step::Softmax).steps > 0);
    }
}

#[test]
fn the_token_steps_give_what_llama2c_gives() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let vocabulary = Rc::new(llama2c::vocabulary(&pieces(&TEXTS)).expect("a vocabulary"));
    let steps = TokenSteps::new(&vocabulary, store, &components, DEFAULT_NODE_LIMIT)
        .expect("a small vocabulary");
    let store = &library;
    let mut runner = runner(Policy::Compare);
    let options = [EncodeOptions::PROMPT, EncodeOptions { beginning: true, end: true }];
    for text in ["ab", "ba", "", "\u{e9}", "a b ab", "abba  ab\n"] {
        for options in options.into_iter().chain([EncodeOptions::default()]) {
            let staged = steps.encode(&mut runner, store, text.as_bytes(), options);
            assert_eq!(
                staged,
                Ok(llama2c::encode(&vocabulary, text.as_bytes(), options)),
                "{text:?}"
            );
        }
    }
    for previous in [BEGINNING, TokenId::new(259)] {
        for token in
            (0..vocabulary.token_count()).map(|index| TokenId::from_index(index).expect("a token"))
        {
            let (mut staged, mut native) = (b"so far".to_vec(), b"so far".to_vec());
            steps.decode(&mut runner, store, previous, token, &mut staged).expect("a token");
            llama2c::decode(&vocabulary, previous, token, &mut native).expect("a token");
            assert_eq!(staged, native, "{token} after {previous}");
        }
    }
    let past = TokenId::new(265);
    assert_eq!(
        steps.decode(&mut runner, store, BEGINNING, past, &mut Vec::new()),
        Err(StagedError::Token(DecodeError { position: 0, token: past, count: 265 }))
    );
    let report = runner.report();
    assert_eq!(report.get(Step::TokenEncode).compared, 5 * 3);
    assert_eq!(report.get(Step::TokenDecode).compared, 2 * 265);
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

/// A small table: weights of 8 bits, logits at a sixteenth, temperature
/// one, so that its term is small.
fn small_table() -> SamplingTable {
    let options = TableOptions { temperature: 1.0, logits: 4, power: 8 };
    SamplingTable::exponential(options, LengthLimit::DEFAULT).expect("a short table")
}

/// Logits at a sixteenth, a few within the table's reach of the greatest.
const LOGITS: [i64; 12] = [3, 40, 41, -200, 41, 0, 35, 12, -7, 38, 41, 20];

#[test]
fn the_greatest_logit_is_chosen_by_the_librarys_argmax() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let mut sampler =
        SampleSteps::new(Sampling::Greatest, 1, &components, DEFAULT_NODE_LIMIT).expect("no table");
    let mut runner = runner(Policy::Compare);
    // The first of three greatest.
    assert_eq!(sampler.choose(&mut runner, &library, &LOGITS), Ok(TokenId::new(2)));
    assert_eq!(sampler.choose(&mut runner, &library, &[-5]), Ok(TokenId::new(0)));
    let kind = *runner.report().get(Step::Sample);
    assert_eq!((kind.steps, kind.reduced, kind.compared), (2, 2, 2));
    assert!(kind.beta_steps > 0);
    // Choosing the greatest draws nothing.
    let start =
        lambda_library::components::control::random::MinimalStandard::seeded(&Natural::from(1_u64));
    assert_eq!(sampler.state(), &start.state);
}

#[test]
fn a_token_drawn_by_the_librarys_sampler_is_the_native_draw() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let table = small_table();
    let seed = 5;
    let mut native =
        lambda_library::components::control::random::MinimalStandard::seeded(&Natural::from(seed))
            .state;
    let logits: Vec<lambda_library::Integer> =
        LOGITS.iter().map(|&logit| lambda_library::Integer::from(logit)).collect();
    let mut sampler =
        SampleSteps::new(Sampling::Drawn(table.clone()), seed, &components, DEFAULT_NODE_LIMIT)
            .expect("a small table");
    let mut runner = runner(Policy::Compare);
    let mut drawn = Vec::new();
    for _ in 0..6 {
        let expected = table.draw(&logits, native);
        native = expected.state;
        let token = sampler.choose(&mut runner, &library, &LOGITS).expect("agreeing draws");
        assert_eq!(Natural::from(u64::from(token.get())), expected.index);
        assert_eq!(sampler.state(), &native);
        drawn.push(token.get());
    }
    // Only tokens within the table's reach of the greatest are drawn, and
    // not always the same one.
    let reach = table.entries().len() as i64;
    assert!(drawn.iter().all(|&token| 41 - LOGITS[token as usize] < reach), "{drawn:?}");
    assert!(drawn.windows(2).any(|pair| pair[0] != pair[1]), "{drawn:?}");
    let kind = *runner.report().get(Step::Sample);
    assert_eq!((kind.steps, kind.reduced, kind.compared), (6, 6, 6));
}

#[test]
fn a_native_draw_unpacks_to_the_token_and_the_state_it_recorded() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let mut sampler =
        SampleSteps::new(Sampling::Drawn(small_table()), 9, &components, DEFAULT_NODE_LIMIT)
            .expect("a small table");
    let mut runner = runner(Policy::Native);
    for _ in 0..3 {
        sampler.choose(&mut runner, &library, &LOGITS).expect("a draw");
    }
    let journal = runner.take_journal();
    assert_eq!(journal.len(), 3);
    let mut unpacker = crate::journal::Unpacker::new(journal.machine());
    for index in 0..3 {
        let entry = crate::journal::EntryIndex::new(index);
        let application = journal.entry(entry).application.expect("a term");
        let mut unpacked = unpacker.unpack(&journal, entry, &library, &sampler).expect("unpacked");
        let reached = unpacker.reduce(&mut unpacked, Fuel::UNLIMITED).expect("a reduction");
        let crate::journal::Reached::Finished { normal_form, .. } = reached else {
            panic!("a normal form")
        };
        assert_eq!(normal_form, journal.value(application.result).term(&mut unpacked.store));
    }
    // A choice of the greatest reads no table.
    let greatest =
        SampleSteps::new(Sampling::Greatest, 9, &components, DEFAULT_NODE_LIMIT).expect("no table");
    let entry = crate::journal::EntryIndex::new(0);
    let error = unpacker.unpack(&journal, entry, &library, &greatest).map(|_| ()).unwrap_err();
    assert!(matches!(error, crate::journal::UnpackError::NoWeights { .. }), "{error}");
}

#[test]
fn a_table_too_large_for_its_limit_makes_no_sampler() {
    let StandardLibrary { components, .. } = StandardLibrary::new();
    let table = small_table();
    let nodes = table.term_nodes();
    let made = SampleSteps::new(
        Sampling::Drawn(table),
        1,
        &components,
        NodeLimit::nodes(nodes as u64 - 1),
    );
    let error = made.map(|_| ()).unwrap_err();
    assert_eq!((error.nodes, error.limit.get()), (nodes, nodes as u64 - 1));
}
