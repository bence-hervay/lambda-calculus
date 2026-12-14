use std::rc::Rc;

use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::model::llama::LlamaGeneration;
use lambda_library::components::model::llama::components::Sample;
use lambda_library::evaluation::{ComponentIdentity, HeldName, Stage};
use lambda_library::{HeldTerm, StandardLibrary};
use lambda_reduce::Fuel;
use lambda_term::NodeLimit;

use lambda_library::components::model::bitnet::BitNetGeneration;
use lambda_library::components::model::bitnet::classifier::{ClassifyOptions, Reach};
use lambda_library::components::model::bitnet::components::DrawError;

use super::*;
use crate::bitnet::library::{HoldOptions, model_weights};
use crate::bitnet::tests::{small_model_file, with_model};
use crate::integer::{IntegerModel, QuantiseOptions};
use crate::model::TokenId;
use crate::testing::random_model;

/// The loop's bookkeeping, the choice and the draw reduced as terms, the
/// model's step native.
fn loop_reduced(component: &ComponentIdentity) -> Stage {
    match component.name {
        "model_llama_window" | "model_llama_drawn" => Stage::Descend,
        "generate_window_place"
        | "generate_window_next"
        | "model_llama_choose"
        | "sample_logits" => Stage::Reduce,
        _ => Stage::Native,
    }
}

fn tokens(ids: &[u32]) -> Vec<TokenId> {
    ids.iter().map(|&id| TokenId::new(id)).collect()
}

/// A window of four positions that keeps two, so that eight tokens after
/// a prompt of two roll it three times.
const OPTIONS: WindowOptions = WindowOptions { count: 8, end: None, width: 4, keep: 2 };

#[test]
fn a_window_run_with_its_loop_reduced_generates_as_the_native_pass_rolled_the_same_way() {
    let integer = IntegerModel::quantise(&random_model(2), QuantiseOptions::DEFAULT).expect("fits");
    let weights = Rc::new(integer.model_weights().expect("the library takes the model"));
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let model = hold_model(&mut library, Rc::clone(&weights));
    let prompt = tokens(&[1, 5]);
    let native =
        natively(IntegerPass::new(&integer), &prompt, OPTIONS, Drawing::Greatest).expect("runs");
    assert_eq!(native.tokens.len(), 8);
    assert_eq!(native.rolls, 3, "{native:?}");
    let mut run = staged::<LlamaGeneration>(
        &mut library,
        &model,
        &prompt,
        OPTIONS,
        Drawing::Greatest,
        loop_reduced,
        |_| (),
    )
    .expect("runs");
    assert_eq!(run.tokens, native.tokens);
    assert_eq!(run.steps, native.steps);
    let held = held_table(&model, Drawing::Greatest);
    let (entry, cost) =
        check_last_step::<LlamaGeneration>(&mut run.journal, &library, &held, Fuel::UNLIMITED)
            .expect("checks");
    assert!(cost.beta_steps > 0, "entry {entry:?}");
    let (reduced, _) =
        check_reduced(&mut run.journal, &library, &held, Fuel::UNLIMITED).expect("checks");
    assert!(reduced > 0);
}

#[test]
fn a_window_run_that_draws_carries_its_generator_across_the_rolls_as_the_native_pass_does() {
    let integer = IntegerModel::quantise(&random_model(3), QuantiseOptions::DEFAULT).expect("fits");
    let weights = Rc::new(integer.model_weights().expect("the library takes the model"));
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let model = hold_model(&mut library, Rc::clone(&weights));
    let table =
        SamplingTable::exponential(TableOptions::DEFAULT, LengthLimit::DEFAULT).expect("a table");
    let table =
        Sample::hold(HeldName::new("sampling"), table, library.store_mut(), NodeLimit::UNLIMITED)
            .expect("held");
    let drawing = Drawing::Drawn { table: &table, seed: 42 };
    let prompt = tokens(&[2]);
    let native =
        natively(IntegerPass::new(&integer), &prompt, OPTIONS, drawing.map(HeldTerm::value))
            .expect("runs");
    assert_eq!(native.rolls, 2, "{native:?}");
    let mut run = staged::<LlamaGeneration>(
        &mut library,
        &model,
        &prompt,
        OPTIONS,
        drawing,
        loop_reduced,
        |_| (),
    )
    .expect("runs");
    assert_eq!(run.tokens, native.tokens);
    assert_eq!(run.steps, native.steps);
    let held = held_table(&model, drawing);
    check_last_step::<LlamaGeneration>(&mut run.journal, &library, &held, Fuel::UNLIMITED)
        .expect("checks");
}

#[test]
fn a_window_stops_before_its_end_token() {
    let integer = IntegerModel::quantise(&random_model(2), QuantiseOptions::DEFAULT).expect("fits");
    let prompt = tokens(&[1, 5]);
    let all =
        natively(IntegerPass::new(&integer), &prompt, OPTIONS, Drawing::Greatest).expect("runs");
    let end = all.tokens[3];
    let first = all.tokens.iter().position(|&token| token == end).expect("there");
    let options = WindowOptions { end: Some(end), ..OPTIONS };
    let stopped =
        natively(IntegerPass::new(&integer), &prompt, options, Drawing::Greatest).expect("runs");
    assert_eq!(stopped.tokens, all.tokens[..first]);
}

#[test]
#[should_panic(expected = "fewer tokens than it has positions")]
fn a_window_that_keeps_all_its_positions_is_a_broken_contract() {
    let integer = IntegerModel::quantise(&random_model(2), QuantiseOptions::DEFAULT).expect("fits");
    let options = WindowOptions { keep: 4, ..OPTIONS };
    let _ = natively(IntegerPass::new(&integer), &tokens(&[1]), options, Drawing::Greatest);
}

/// The loop of `BitNet` in binary32, its bookkeeping, the choice and the
/// draw reduced as terms, the model's step native.
fn bitnet_loop_reduced(component: &ComponentIdentity) -> Stage {
    match component.name {
        "model_bitnet_float32_window" | "model_bitnet_float32_drawn" => Stage::Descend,
        "generate_window_place"
        | "generate_window_next"
        | "model_bitnet_choose"
        | "model_bitnet_draw" => Stage::Reduce,
        _ => Stage::Native,
    }
}

/// A window of four positions that keeps two, within the small `BitNet`'s
/// six: six tokens after a prompt of two roll it twice.
const BITNET_OPTIONS: WindowOptions = WindowOptions { count: 6, end: None, width: 4, keep: 2 };

/// The small `BitNet` of `seed` as the library holds it in binary32, its
/// candidates reaching as far as `reach`.
fn bitnet_weights(model: &crate::bitnet::BitNetModel<'_>, reach: Reach) -> BitNetWeights<24, 8> {
    let options = HoldOptions {
        classify: ClassifyOptions { reach, ..ClassifyOptions::DEFAULT },
        ..HoldOptions::DEFAULT
    };
    model_weights::<f32, 24, 8>(model, options).expect("the library takes the model")
}

#[test]
fn a_bitnet_window_with_its_loop_reduced_chooses_as_the_pass_rolled_the_same_way() {
    let file = small_model_file(7);
    with_model(&file, |model| {
        let weights = bitnet_weights(model, Reach::BEST);
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let held = Held::new(HeldName::new("model"), weights);
        let prompt = tokens(&[1, 5]);
        let pass = BitNetPass::<f32>::new(model, TableOptions::DEFAULT.logits);
        let native = natively(pass, &prompt, BITNET_OPTIONS, Drawing::Greatest).expect("runs");
        assert_eq!((native.tokens.len(), native.rolls), (6, 2), "{native:?}");
        let mut run = staged::<BitNetGeneration<24, 8>>(
            &mut library,
            &held,
            &prompt,
            BITNET_OPTIONS,
            Drawing::Greatest,
            bitnet_loop_reduced,
            |_| (),
        )
        .expect("runs");
        assert_eq!(run.tokens, native.tokens);
        assert_eq!(run.steps, native.steps);
        let table = bitnet_held_table(&held, Drawing::Greatest);
        let (reduced, _) =
            check_reduced(&mut run.journal, &library, &table, Fuel::UNLIMITED).expect("checks");
        assert!(reduced > 0);
    });
}

#[test]
fn a_bitnet_window_that_draws_draws_as_the_pass_does_over_every_token() {
    let file = small_model_file(11);
    with_model(&file, |model| {
        let options = TableOptions { temperature: 0.5, ..TableOptions::DEFAULT };
        let table = SamplingTable::exponential(options, LengthLimit::DEFAULT).expect("a table");
        let weights = bitnet_weights(model, Reach::of(&table, options.logits));
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let drawn = DrawTable::new(table.clone(), options.logits, &weights).expect("covered");
        let drawn = drawn
            .hold(HeldName::new("sampling"), library.store_mut(), NodeLimit::UNLIMITED)
            .expect("held");
        let held = Held::new(HeldName::new("model"), weights);
        let prompt = tokens(&[2]);
        let pass = BitNetPass::<f32>::new(model, options.logits);
        let seed = 42;
        let native =
            natively(pass, &prompt, BITNET_OPTIONS, Drawing::Drawn { table: &table, seed })
                .expect("runs");
        assert_eq!(native.rolls, 1, "{native:?}");
        let drawing = Drawing::Drawn { table: &drawn, seed };
        let mut told = Vec::new();
        let mut run = staged::<BitNetGeneration<24, 8>>(
            &mut library,
            &held,
            &prompt,
            BITNET_OPTIONS,
            drawing,
            bitnet_loop_reduced,
            |progress| told.push(progress),
        )
        .expect("runs");
        assert_eq!(run.tokens, native.tokens);
        assert_eq!(run.steps, native.steps);
        // Every step and every token drawn is told as it ends, in order.
        let picked: Vec<TokenId> = told
            .iter()
            .filter_map(|&progress| match progress {
                Progress::Picked(token) => Some(token),
                Progress::Stepped(_) => None,
            })
            .collect();
        assert_eq!(picked, native.tokens);
        let stepped = told.iter().filter(|progress| matches!(progress, Progress::Stepped(_)));
        assert_eq!(stepped.count() as u64, native.steps);
        assert_eq!(told.last(), Some(&Progress::Picked(native.tokens[5])));
        let table = bitnet_held_table(&held, drawing);
        check_last_step::<BitNetGeneration<24, 8>>(
            &mut run.journal,
            &library,
            &table,
            Fuel::UNLIMITED,
        )
        .expect("checks");
    });
}

#[test]
fn a_draw_table_the_candidates_do_not_cover_is_refused() {
    let file = small_model_file(11);
    with_model(&file, |model| {
        let options = TableOptions { temperature: 0.5, ..TableOptions::DEFAULT };
        let table = SamplingTable::exponential(options, LengthLimit::DEFAULT).expect("a table");
        let weights = bitnet_weights(model, Reach::BEST);
        let refused = DrawTable::new(table, options.logits, &weights);
        assert!(matches!(refused, Err(DrawError::Reach { .. })), "{refused:?}");
    });
}
