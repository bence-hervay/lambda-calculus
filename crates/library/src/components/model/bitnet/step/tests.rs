//! The step against the forward pass, the step reduced against its native
//! definition at the first position and after it, the loops in a staged
//! run, a draw over the candidates against one over every token, and the
//! model's term.

use lambda_reduce::Fuel;

use super::checks::{SMALL, TEMPERATURE, chosen, logs, model, reach_of, table, table_options};
use super::{BitNetGeneration, EntryValue, ModelParts, Step, drawn, natively, windowed};
use crate::components::control::generate::{
    GenerateWindow, GenerateWindowDrawn, SampledGeneration, WindowedGeneration,
};
use crate::components::control::sample::SamplingTable;
use crate::components::model::bitnet::BitNetForward;
use crate::components::model::bitnet::classifier::Reach;
use crate::components::model::bitnet::components::{
    Choose, ClassifierStream, Draw, DrawError, DrawTable, Score,
};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::encoding::scott::Constructors;
use crate::encoding::{DecodeStep, Encoding, Found};
use crate::evaluation::{
    Component, ComponentIdentity, Evaluator, Held, HeldName, Kept, Stage, Staged, native,
};
use crate::number::{FixedExponential, Floating, Natural};
use crate::typed::Float;
use crate::{StandardLibrary, TokenId};

/// Enough for every run here, reduced whole.
const FUEL: Fuel = Fuel::steps(4_000_000_000);

/// The tokens the tests feed, as many as the small model has positions.
const TOKENS: [u32; 6] = [3, 1, 0, 4, 2, 3];

fn the_native_step_is_the_forward_pass<const P: usize, const W: usize>()
where
    Floating<P, W>: FixedExponential,
{
    let weights = model::<P, W>(Reach::BEST);
    let mut forward = BitNetForward::new(&weights);
    let mut log: Vec<EntryValue<P, W>> = Vec::new();
    for token in TOKENS.map(TokenId::new) {
        let predicted = forward.step(token).expect("a position inside the context");
        let (entry, scores) = natively(&weights, &log, token);
        assert_eq!(native::<Choose<P, W>>((&scores,)), predicted.token, "{token:?}");
        log.push(entry);
        assert_eq!(log.len(), forward.position());
        for layer in 0..SMALL.layers {
            for head in 0..SMALL.key_value_heads {
                let cache = forward.cache(layer, head);
                let keys: Vec<_> = log.iter().map(|entry| entry[layer][head].0.clone()).collect();
                let values: Vec<_> = log.iter().map(|entry| entry[layer][head].1.clone()).collect();
                assert_eq!(keys.as_slice(), cache.keys.entries(), "{layer} {head}");
                assert_eq!(values.as_slice(), cache.values.entries(), "{layer} {head}");
            }
        }
    }
}

#[test]
fn the_native_step_is_the_forward_pass_with_its_cache_held_as_a_log() {
    the_native_step_is_the_forward_pass::<53, 11>();
    the_native_step_is_the_forward_pass::<24, 8>();
}

#[test]
fn a_reach_adds_candidates_and_chooses_the_same_tokens() {
    let best = model::<53, 11>(Reach::BEST);
    let wide = model::<53, 11>(Reach { logits: 8, entries: 3_000 });
    let mut added = 0;
    for (log, token) in logs(&best, &TOKENS[..5]).iter().zip(TOKENS) {
        let (_, (tokens, (scores, _))) = natively(&best, log, TokenId::new(token));
        let (_, (more, (more_scores, _))) = natively(&wide, log, TokenId::new(token));
        assert_eq!(chosen(&best, log, token), chosen(&wide, log, token));
        for (candidate, score) in tokens.iter().zip(&scores) {
            let at = more.iter().position(|other| other == candidate).expect("still a candidate");
            assert_eq!(more_scores[at].to_bits(), score.to_bits());
        }
        added += more.len() - tokens.len();
    }
    assert!(added > 0, "a reach scores more tokens");
}

#[test]
#[should_panic(expected = "a position inside the context of 6")]
fn a_step_past_the_context_is_refused() {
    let weights = model::<24, 8>(Reach::BEST);
    let (entry, _) = natively(&weights, &[], TokenId::new(0));
    let _ = natively(&weights, &vec![entry; 6], TokenId::new(0));
}

#[test]
#[should_panic(expected = "a token of the vocabulary of 5")]
fn a_token_past_the_vocabulary_is_refused() {
    let _ = natively(&model::<24, 8>(Reach::BEST), &[], TokenId::new(5));
}

#[test]
#[should_panic(expected = "a key and a value for every key-value head of every layer")]
fn a_log_without_a_head_is_refused() {
    let weights = model::<24, 8>(Reach::BEST);
    let (mut entry, _) = natively(&weights, &[], TokenId::new(0));
    entry[1].clear();
    let _ = natively(&weights, &[entry], TokenId::new(0));
}

/// Every position of the small model reduced as a term and compared with
/// the native step, the log kept from one position to the next.
fn the_step_reduced_is_the_native_step<const P: usize, const W: usize>()
where
    Floating<P, W>: FixedExponential,
{
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = model::<P, W>(Reach::BEST);
    let expected = logs(&weights, &TOKENS);
    let held = Held::new(HeldName::new("model"), weights);
    let mut log = Kept::new(HeldName::new("log"));
    let policy = |component: &ComponentIdentity| match component.name {
        name if name == Step::<P, W>::NAME => Stage::Compare,
        _ => Stage::Native,
    };
    let mut staged = Staged::new(&mut library, policy, FUEL);
    for (position, token) in TOKENS.into_iter().enumerate() {
        let (entry, _) = staged
            .apply::<Step<P, W>>((&held, &log, &TokenId::new(token)))
            .unwrap_or_else(|error| panic!("position {position}: {error}"));
        staged.finish_step();
        log.push(entry);
        assert_eq!(log.entries(), &expected[position + 1][..], "position {position}");
    }
}

#[test]
fn the_step_reduced_at_the_first_position_and_after_the_cache_is_the_native_step() {
    the_step_reduced_is_the_native_step::<24, 8>();
    the_step_reduced_is_the_native_step::<53, 11>();
}

/// The loop of the small model in a staged run, the loop and the steps
/// native, compared or reduced, against the loop natively, rolling.
fn a_staged_loop_is_the_native_loop<const P: usize, const W: usize>()
where
    Floating<P, W>: FixedExponential,
{
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = model::<P, W>(Reach::BEST);
    let held = Held::new(HeldName::new("model"), weights.clone());
    let (count, end) = (Natural::from(5_u64), None);
    let size = (Natural::from(4_u64), Natural::from(2_u64));
    let prompt: Vec<TokenId> = [1, 4, 0].map(TokenId::new).into();
    let expected =
        windowed(weights, count.clone(), end, size.clone(), prompt.clone()).expect("no overflow");
    assert_eq!(expected.len(), 5);
    let stages = [
        (Stage::Descend, Stage::Native),
        (Stage::Descend, Stage::Compare),
        (Stage::Reduce, Stage::Native),
    ];
    for (whole, step) in stages {
        let policy = move |component: &ComponentIdentity| match component.name {
            name if name == BitNetGeneration::<P, W>::WINDOWED => whole,
            name if name == Step::<P, W>::NAME => step,
            "generate_window_place" | "generate_window_next" => Stage::Reduce,
            _ => Stage::Native,
        };
        let mut staged = Staged::new(&mut library, policy, FUEL);
        let tokens = staged
            .apply::<GenerateWindow<BitNetGeneration<P, W>>>((&held, &count, &end, &size, &prompt))
            .unwrap_or_else(|error| panic!("{whole:?} {step:?}: {error}"));
        assert_eq!(tokens, expected, "{whole:?} {step:?}");
    }
}

#[test]
fn a_staged_loop_steps_natively_and_reduces_its_window_as_terms() {
    a_staged_loop_is_the_native_loop::<24, 8>();
    a_staged_loop_is_the_native_loop::<53, 11>();
}

#[test]
fn the_model_goes_through_its_term_and_back_and_a_record_that_is_no_model_is_refused() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let store = library.store_mut();
    let weights = model::<24, 8>(Reach { logits: 6, entries: 40 });
    let term = ModelParts::<24, 8>::encode(&weights, store).term();
    let decoded = ModelParts::<24, 8>::decode(store, term).expect("a model");
    assert_eq!(ModelParts::<24, 8>::encode(&decoded, store).term(), term);
    assert_eq!(decoded.classifier().reach, Reach { logits: 6, entries: 40 });
    assert_eq!(decoded.layers()[1].feed_forward.gate.name().as_str(), "gate");
    // The record's fields, and records with one of them changed.
    let mut fields = Vec::new();
    Constructors::new(&[11]).inspect(store, term, &mut fields).expect("a record");
    let with = |field: usize, value, store: &mut _| {
        let mut changed = fields.clone();
        changed[field] = value;
        Constructors::new(&[11]).construct(0, &changed, store)
    };
    // A divisor of a head's scores that is not the root of its width.
    let constants = crate::components::model::bitnet::LayerConstants {
        head_scale: Floating::<53, 11>::from_f64(1.5).convert(),
        ..*weights.constants()
    };
    let constants =
        crate::components::model::bitnet::LayerConstantsTerm::encode(&constants, store).term();
    let wrong = with(0, constants, store);
    assert_eq!(ModelParts::<24, 8>::decode(store, wrong).unwrap_err().found, Found::Body);
    // 2^f of other bits than the reach's.
    let factor = Float::<24, 8>::encode(&Floating::<53, 11>::from_f64(2.0).convert(), store).term();
    let wrong = with(9, factor, store);
    assert_eq!(ModelParts::<24, 8>::decode(store, wrong).unwrap_err().found, Found::Body);
    // Three key-value heads, which do not divide two query heads' width.
    let heads = crate::typed::Church::encode(&3_u64, store).term();
    let wrong = with(1, heads, store);
    assert_eq!(ModelParts::<24, 8>::decode(store, wrong).unwrap_err().found, Found::Body);
    // A number where the layers are is named by its place.
    let wrong = with(2, factor, store);
    let error = ModelParts::<24, 8>::decode(store, wrong).unwrap_err();
    assert_eq!(error.path[0], DecodeStep::Field { constructor: "model", position: 2 });
}

#[test]
fn a_table_the_models_candidates_do_not_cover_is_refused() {
    let options = table_options(TEMPERATURE);
    let sampling = table(TEMPERATURE);
    let covered = model::<24, 8>(reach_of(TEMPERATURE));
    assert!(DrawTable::new(sampling.clone(), options.logits, &covered).is_ok());
    let wanted = Reach::of(&sampling, options.logits);
    let short = Reach { entries: wanted.entries - 1, ..wanted };
    let error = DrawTable::new(sampling.clone(), options.logits, &model::<24, 8>(short))
        .expect_err("a reach one entry short");
    assert_eq!(error, DrawError::Reach { model: short, table: wanted });
    assert_eq!(
        error.to_string(),
        format!(
            "a table of {} entries for logits of 8 bits after the point; the model's candidates \
             reach {} entries of logits of 8 bits",
            wanted.entries,
            wanted.entries - 1
        )
    );
    let greedy = model::<24, 8>(Reach::BEST);
    assert!(matches!(
        DrawTable::new(sampling.clone(), options.logits, &greedy),
        Err(DrawError::Reach { .. })
    ));
    // Logits of other bits are another reach.
    assert!(matches!(
        DrawTable::new(sampling, options.logits + 1, &covered),
        Err(DrawError::Reach { .. })
    ));
    // A table that gives the greatest logit no weight draws nothing.
    for nothing in [SamplingTable::new(Vec::new()), SamplingTable::new(vec![0, 3])] {
        assert_eq!(DrawTable::new(nothing, 8, &covered), Err(DrawError::NoWeight));
    }
    assert_eq!(DrawError::NoWeight.to_string(), "a table that gives the greatest logit no weight");
}

/// Draws by tables at `temperature` from the scores of the small model's
/// steps, their candidates covering the table, against draws over every
/// token's logits, each token scored natively from the forward pass's
/// stream: the same token and the same state from many states. And how
/// many tokens the candidates left out.
fn a_drawn_step_draws_over_every_token<const P: usize, const W: usize>(temperature: f64) -> usize
where
    Floating<P, W>: FixedExponential,
{
    let options = table_options(temperature);
    let weights = model::<P, W>(reach_of(temperature));
    let draw_table = DrawTable::new(table(temperature), options.logits, &weights).expect("covered");
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let held = draw_table
        .clone()
        .hold(HeldName::new("table"), library.store_mut(), DEFAULT_NODE_LIMIT)
        .expect("a table within the limit");
    let mut forward = BitNetForward::new(&weights);
    let mut log: Vec<EntryValue<P, W>> = Vec::new();
    let mut left_out = 0;
    for token in TOKENS.map(TokenId::new) {
        let predicted = forward.step(token).expect("a position inside the context");
        let (entry, scores) = natively(&weights, &log, token);
        log.push(entry);
        let embedding = weights.classifier().embedding.value();
        let every: Vec<Floating<P, W>> = (0..embedding.rows())
            .map(|row| native::<Score<P, W>>((&(), &embedding.row(row), &predicted.stream)))
            .collect();
        let logits =
            native::<ClassifierStream<P, W>>((&(), &weights.classifier().logit_factor, &every));
        left_out += every.len() - scores.0.len();
        for state in (1..=60_u64).map(|state| Natural::from(state * 104_729)) {
            let over_all = draw_table.table().draw(&logits, state.clone());
            let (drawn, after) = native::<Draw<P, W>>((&held, &scores, &state));
            assert_eq!(
                (drawn, after),
                (over_all.index, over_all.state),
                "{token:?} at {temperature}"
            );
        }
    }
    left_out
}

#[test]
fn a_draw_from_a_steps_candidates_is_the_draw_over_every_token() {
    let mut left_out = 0;
    for temperature in [0.01, TEMPERATURE, 2.0] {
        left_out += a_drawn_step_draws_over_every_token::<24, 8>(temperature);
        left_out += a_drawn_step_draws_over_every_token::<53, 11>(temperature);
    }
    assert!(left_out > 0, "a cold table leaves tokens out");
}

/// The drawn loop of the small model in a staged run, the loop, the steps
/// and the draws native, compared or reduced, against the loop natively,
/// rolling, the generator going on.
fn a_seed_draws_the_same_tokens<const P: usize, const W: usize>()
where
    Floating<P, W>: FixedExponential,
{
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let options = table_options(TEMPERATURE);
    let weights = model::<P, W>(reach_of(TEMPERATURE));
    let held = Held::new(HeldName::new("model"), weights.clone());
    let sampling = table(TEMPERATURE);
    let meaning = sampling.term(library.store_mut(), DEFAULT_NODE_LIMIT).expect("a table");
    let meaning = meaning.reference().expect("a table's meaning").clone();
    let held_table = DrawTable::new(sampling, options.logits, &weights)
        .expect("covered")
        .hold(HeldName::new("sampling"), library.store_mut(), DEFAULT_NODE_LIMIT)
        .expect("a table within the limit");
    let (count, end) = (Natural::from(5_u64), None);
    let size = (Natural::from(4_u64), Natural::from(2_u64));
    let prompt: Vec<TokenId> = [1, 4, 0].map(TokenId::new).into();
    let from = |seed: u64| {
        let (count, size, prompt) = (count.clone(), size.clone(), prompt.clone());
        let weights = weights.clone();
        drawn(weights, meaning.clone(), Natural::from(seed), count, end, size, prompt)
            .expect("no overflow")
    };
    let expected = from(2_026);
    assert_eq!(expected.len(), 5);
    let chosen = windowed(weights.clone(), count.clone(), end, size.clone(), prompt.clone())
        .expect("no overflow");
    assert_ne!(expected, chosen, "the draws are spread");
    assert_ne!(expected, from(7), "another seed draws other tokens");
    let seed = Natural::from(2_026_u64);
    let stages = [
        (Stage::Native, Stage::Native, Stage::Native),
        (Stage::Descend, Stage::Native, Stage::Compare),
        (Stage::Descend, Stage::Compare, Stage::Native),
        (Stage::Reduce, Stage::Native, Stage::Native),
    ];
    for (whole, step, draw) in stages {
        let policy = move |component: &ComponentIdentity| match component.name {
            name if name == BitNetGeneration::<P, W>::DRAWN => whole,
            name if name == Step::<P, W>::NAME => step,
            "model_bitnet_draw" => draw,
            "generate_window_place" | "generate_window_next" => Stage::Reduce,
            _ => Stage::Native,
        };
        let mut staged = Staged::new(&mut library, policy, FUEL);
        let tokens = staged
            .apply::<GenerateWindowDrawn<BitNetGeneration<P, W>>>((
                &held,
                &held_table,
                &seed,
                &count,
                &end,
                &size,
                &prompt,
            ))
            .unwrap_or_else(|error| panic!("{whole:?} {step:?} {draw:?}: {error}"));
        assert_eq!(tokens, expected, "{whole:?} {step:?} {draw:?}");
    }
}

#[test]
fn a_seed_draws_the_same_tokens_natively_and_as_terms_across_rolls() {
    a_seed_draws_the_same_tokens::<24, 8>();
    a_seed_draws_the_same_tokens::<53, 11>();
}
