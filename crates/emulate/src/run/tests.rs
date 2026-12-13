//! Runs of the library's Llama, their policies, and their text.

use std::rc::Rc;

use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::model::llama::ModelForward;
use lambda_library::components::model::llama::components::Sample;
use lambda_library::components::text::token::specification;
use lambda_library::evaluation::{ComponentIdentity, HeldName, Policy, Stage};
use lambda_library::number::Natural;
use lambda_library::{Integer, StandardLibrary};
use lambda_term::NodeLimit;

use super::journal::Argument;
use super::*;
use crate::model::TokenId;
use crate::run::journal::tests::weights;

/// The identity of the component named `name`, for a policy to be asked.
fn named(name: &'static str) -> ComponentIdentity {
    let StandardLibrary { library, .. } = StandardLibrary::new();
    let term = library.lookup(name).expect("defined");
    ComponentIdentity { name, digest: lambda_term::term_digest(library.store(), term) }
}

#[test]
fn a_policy_is_a_rule_for_the_rest_and_one_for_each_component_named() {
    let mut policy: ComponentPolicy =
        "native,model_llama_apply=descend,accumulator_dot=sample:3".parse().expect("a policy");
    assert_eq!(policy.rule("model_llama_residual"), Rule::Stage(Stage::Native));
    assert_eq!(policy.stage(&named("model_llama_apply")), Stage::Descend);
    let dot = named("accumulator_dot");
    let stages: Vec<Stage> = (0..7).map(|_| policy.stage(&dot)).collect();
    use Stage::{Compare, Native};
    assert_eq!(stages, [Compare, Native, Native, Compare, Native, Native, Compare]);
    for wrong in ["", "nonsense", "native,accumulator_dot", "native,x=sample:0", "sample:-1"] {
        let error = wrong.parse::<ComponentPolicy>().expect_err(wrong);
        assert_eq!(error.text, wrong);
    }
    assert_eq!("sample:0".parse::<Rule>(), Err(UnknownRule { text: "sample:0".to_owned() }));
}

#[test]
fn a_run_steps_and_chooses_as_the_native_pass_and_tells_its_journal_and_ledger_alike() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let policy: ComponentPolicy =
        "native,model_llama_apply=descend,accumulator_dot=compare,model_llama_rescale=compare,model_llama_choose=compare"
            .parse()
            .expect("a policy");
    let mut runner =
        Runner::new(&mut library, &weights, None, Choice::Greatest, policy, RunOptions::DEFAULT);
    let mut native = ModelForward::new(&weights);
    let mut token = TokenId::new(3);
    for _ in 0..3 {
        let logits = runner.step(token).expect("a step");
        assert_eq!(logits, native.step(token).expect("a step"));
        let chosen = runner.choose(&logits).expect("chosen");
        let greatest = logits
            .iter()
            .enumerate()
            .fold(0, |best, (index, logit)| if *logit > logits[best] { index } else { best });
        assert_eq!(chosen.index(), greatest);
        token = chosen;
    }
    assert_eq!(runner.position(), 3);
    assert_eq!(runner.encode(b"a"), Err(RunError::NoVocabulary));
    let (journal, ledger) = runner.finish();
    let applications: u64 =
        ledger.components().iter().map(|(_, evidence)| evidence.applications).sum();
    assert_eq!(journal.len() as u64, applications);
    let choose = ledger.get(&named("model_llama_choose")).expect("chose");
    assert_eq!((choose.agreements, choose.later_agreements), (3, 2));
}

#[test]
fn text_is_encoded_and_decoded_by_the_vocabulary_held_once() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let pieces = crate::testing::pieces(&[(" ", 0.0), ("ab", 2.0), ("abc", 3.0)]);
    let vocabulary = Rc::new(crate::llama2c::vocabulary(&pieces).expect("a vocabulary"));
    let name = HeldName::new("vocabulary");
    let held =
        hold_vocabulary(&mut library, name.clone(), Rc::clone(&vocabulary), NodeLimit::UNLIMITED)
            .expect("held");
    let policy = ComponentPolicy::new(Rule::Stage(Stage::Compare));
    let mut runner = Runner::new(
        &mut library,
        &weights,
        Some(held),
        Choice::Greatest,
        policy,
        RunOptions::DEFAULT,
    );
    let text = b"abcab";
    let tokens = runner.encode(text).expect("encoded");
    assert_eq!(tokens, specification::encode(&vocabulary, text));
    assert_eq!(runner.decode(&tokens).expect("decoded"), text);
    let (journal, _) = runner.finish();
    for entry in journal.entries() {
        match journal.arguments(entry)[0] {
            Argument::Built(held) => assert_eq!(journal.name(held), &name),
            other => panic!("the vocabulary passed as {other:?}"),
        }
    }
}

#[test]
fn a_drawn_token_is_the_samplers_and_moves_its_state_on() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let table =
        SamplingTable::exponential(TableOptions::DEFAULT, LengthLimit::DEFAULT).expect("a table");
    let held = Sample::hold(
        HeldName::new("sampling"),
        table.clone(),
        library.store_mut(),
        NodeLimit::UNLIMITED,
    )
    .expect("held");
    let state = Natural::from(20_261_213_u64);
    let choice = Choice::Drawn { table: held, state: state.clone() };
    let policy = ComponentPolicy::new(Rule::Stage(Stage::Compare));
    let mut runner = Runner::new(&mut library, &weights, None, choice, policy, RunOptions::DEFAULT);
    let logits: Vec<Integer> = [0, 300, -50, 299].map(Integer::from).to_vec();
    let first = table.draw(&logits, state);
    let second = table.draw(&logits, first.state.clone());
    let drawn = [runner.choose(&logits).expect("drawn"), runner.choose(&logits).expect("drawn")];
    let expected = [first.index, second.index].map(|index| usize::try_from(&index).expect("small"));
    assert_eq!(drawn.map(TokenId::index), expected);
}
