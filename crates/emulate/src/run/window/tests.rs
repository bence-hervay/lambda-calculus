use std::rc::Rc;

use lambda_library::StandardLibrary;
use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::model::llama::components::Sample;
use lambda_library::evaluation::{ComponentIdentity, HeldName, Stage};
use lambda_reduce::Fuel;
use lambda_term::NodeLimit;

use super::*;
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
    let native = natively(&integer, &prompt, OPTIONS, Drawing::Greatest).expect("runs");
    assert_eq!(native.tokens.len(), 8);
    assert_eq!(native.rolls, 3, "{native:?}");
    let mut run = staged(&mut library, &model, &prompt, OPTIONS, Drawing::Greatest, loop_reduced)
        .expect("runs");
    assert_eq!(run.tokens, native.tokens);
    assert_eq!(run.steps, native.steps);
    let held = held_table(&model, Drawing::Greatest);
    let (entry, cost) =
        check_last_step(&mut run.journal, &library, &held, Fuel::UNLIMITED).expect("checks");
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
    let native = natively(&integer, &prompt, OPTIONS, drawing).expect("runs");
    assert_eq!(native.rolls, 2, "{native:?}");
    let mut run =
        staged(&mut library, &model, &prompt, OPTIONS, drawing, loop_reduced).expect("runs");
    assert_eq!(run.tokens, native.tokens);
    assert_eq!(run.steps, native.steps);
    let held = held_table(&model, drawing);
    check_last_step(&mut run.journal, &library, &held, Fuel::UNLIMITED).expect("checks");
}

#[test]
fn a_window_stops_before_its_end_token() {
    let integer = IntegerModel::quantise(&random_model(2), QuantiseOptions::DEFAULT).expect("fits");
    let prompt = tokens(&[1, 5]);
    let all = natively(&integer, &prompt, OPTIONS, Drawing::Greatest).expect("runs");
    let end = all.tokens[3];
    let first = all.tokens.iter().position(|&token| token == end).expect("there");
    let options = WindowOptions { end: Some(end), ..OPTIONS };
    let stopped = natively(&integer, &prompt, options, Drawing::Greatest).expect("runs");
    assert_eq!(stopped.tokens, all.tokens[..first]);
}

#[test]
#[should_panic(expected = "fewer tokens than it has positions")]
fn a_window_that_keeps_all_its_positions_is_a_broken_contract() {
    let integer = IntegerModel::quantise(&random_model(2), QuantiseOptions::DEFAULT).expect("fits");
    let options = WindowOptions { keep: 4, ..OPTIONS };
    let _ = natively(&integer, &tokens(&[1]), options, Drawing::Greatest);
}
