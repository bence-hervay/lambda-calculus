//! Runs of the library's Llama, their policies, and their text.

use std::rc::Rc;

use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::model::llama::ModelForward;
use lambda_library::components::model::llama::components::{HeldSamplingTable, Sample};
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
        Runner::new(&mut library, ModelForward::new(&weights), None, policy, RunOptions::DEFAULT);
    let mut native = ModelForward::new(&weights);
    let mut token = TokenId::new(3);
    for _ in 0..3 {
        let logits = runner.step(token).expect("a step");
        assert_eq!(logits, native.step(token).expect("a step"));
        let chosen = runner.choose(&logits, &mut IntegerChoice::Greatest).expect("chosen");
        let greatest = logits
            .iter()
            .enumerate()
            .fold(0, |best, (index, logit)| if *logit > logits[best] { index } else { best });
        assert_eq!(chosen.index(), greatest);
        token = chosen;
    }
    assert_eq!(runner.position(), 3);
    assert_eq!(runner.encode(b"a"), Err(RunError::NoTokenizer));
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
    let forward = ModelForward::new(&weights);
    let mut runner = Runner::new(
        &mut library,
        forward,
        Some(RunTokenizer::Vocabulary(&held)),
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
fn text_is_encoded_and_decoded_by_a_whole_tokenizer_held_once() {
    use lambda_library::components::text::pipeline::{Pipeline, PipelineParts};
    use lambda_library::components::text::split::SplitStep;
    use lambda_library::components::text::token::Shortcut;
    use lambda_reduce::Fuel;
    use lambda_reduce::MachineOptions;

    use crate::run::journal::{Checked, EntryIndex, HeldTable, Unpacker};

    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    // The 256 bytes; " t" (256), " th" (257), " the" (258) and the
    // special token "<|end|>" (259).
    let mut tokens: Vec<Vec<u8>> = (0..=u8::MAX).map(|byte| vec![byte]).collect();
    tokens.extend([&b" t"[..], b" th", b" the", b"<|end|>"].map(<[u8]>::to_vec));
    let byte = |byte: u8| TokenId::new(u32::from(byte));
    let pipeline = Pipeline::new(PipelineParts {
        tokens,
        merges: vec![
            (byte(b' '), byte(b't')),
            (TokenId::new(256), byte(b'h')),
            (TokenId::new(257), byte(b'e')),
        ],
        split: vec![SplitStep::Gpt2],
        special: vec![TokenId::new(259)],
        shortcut: Shortcut::Never,
        begin: None,
    })
    .expect("a tokenizer");
    let pipeline = Rc::new(pipeline);
    let name = HeldName::new("tokenizer");
    let held =
        hold_pipeline(&mut library, name.clone(), Rc::clone(&pipeline), NodeLimit::UNLIMITED)
            .expect("held");
    let policy = ComponentPolicy::new(Rule::Stage(Stage::Compare));
    let forward = ModelForward::new(&weights);
    let tokenizer = Some(RunTokenizer::Pipeline(&held));
    let mut runner = Runner::new(&mut library, forward, tokenizer, policy, RunOptions::DEFAULT);
    let text = " the theme<|end|> é";
    let tokens = runner.encode(text.as_bytes()).expect("encoded");
    assert_eq!(tokens, pipeline.encode(text));
    assert_eq!(tokens[..3], [TokenId::new(258), TokenId::new(258), byte(b'm')]);
    assert_eq!(runner.decode(&tokens).expect("decoded"), text.as_bytes());
    // Bytes that are no text are refused before anything is applied.
    let not_text = runner.encode(b" th\xC3(").expect_err("no text");
    assert_eq!(not_text, RunError::NotText { valid_up_to: 3 });
    assert_eq!(not_text.to_string(), "the bytes to encode are no UTF-8 text past their first 3");
    assert_eq!(runner.inputs().len(), 2);
    let (mut journal, _) = runner.finish();
    assert_eq!(journal.len(), 2);
    let mut table = HeldTable::new();
    table.pipeline(&held, NodeLimit::UNLIMITED);
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    for (index, component) in ["pipeline_encode", "pipeline_decode"].into_iter().enumerate() {
        let entry = EntryIndex::new(index);
        assert_eq!(journal.component(journal.entry(entry).component).name, component);
        match journal.arguments(journal.entry(entry))[0] {
            Argument::Built(held) => assert_eq!(journal.name(held), &name),
            other => panic!("the tokenizer passed as {other:?}"),
        }
        let checked = unpacker.check(&mut journal, &library, &table, entry, Fuel::UNLIMITED);
        assert!(matches!(checked, Ok(Checked::Agrees(_))), "{component}: {checked:?}");
    }
}

#[test]
fn a_run_made_again_from_its_inputs_with_another_policy_is_the_same_run() {
    use crate::run::journal::Journal;
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let pieces = crate::testing::pieces(&[(" ", 0.0), ("ab", 2.0), ("abc", 3.0)]);
    let vocabulary = Rc::new(crate::llama2c::vocabulary(&pieces).expect("a vocabulary"));
    let name = HeldName::new("vocabulary");
    let held = hold_vocabulary(&mut library, name, vocabulary, NodeLimit::UNLIMITED).expect("held");
    let table =
        SamplingTable::exponential(TableOptions::DEFAULT, LengthLimit::DEFAULT).expect("a table");
    let sampling = HeldName::new("sampling");
    let table = Sample::hold(sampling.clone(), table, library.store_mut(), NodeLimit::UNLIMITED)
        .expect("held");
    let native = || ComponentPolicy::new(Rule::Stage(Stage::Native));
    let forward = ModelForward::new(&weights);
    let mut runner = Runner::new(
        &mut library,
        forward,
        Some(RunTokenizer::Vocabulary(&held)),
        native(),
        RunOptions::DEFAULT,
    );
    let tokens = runner.encode(b"abcab").expect("encoded");
    let mut drawn = IntegerChoice::Drawn { table: &table, state: Natural::from(7_u64) };
    let mut token = TokenId::new(3);
    for step in 0..4 {
        let logits = runner.step(token).expect("a step");
        let mut greatest = IntegerChoice::Greatest;
        let choice = if step % 2 == 0 { &mut drawn } else { &mut greatest };
        token = runner.choose(&logits, choice).expect("chosen");
    }
    runner.decode(&tokens).expect("decoded");
    runner.reset();
    runner.step(TokenId::new(1)).expect("a step");
    let (first, _) = runner.finish();
    let inputs = first.inputs().to_vec();
    // The text encoded, four steps each with its choice, the tokens
    // decoded, and a new sequence of one step.
    assert_eq!(inputs.len(), 12);
    let drawn_first = Chosen::Drawn { table: sampling.clone(), state: Natural::from(7_u64) };
    assert!(
        matches!(&inputs[2], RunInput::Choose { chosen, from_last_step: true, .. } if *chosen == drawn_first)
    );
    assert_eq!(
        (&inputs[10], &inputs[11]),
        (&RunInput::Reset, &RunInput::Step { token: TokenId::new(1) })
    );
    // Made again with every product descended into and its rows
    // compared, it is the same run, journaled finer.
    let policy: ComponentPolicy =
        "native,model_llama_apply=descend,integer_matrix_row_apply=compare"
            .parse()
            .expect("a policy");
    let forward = ModelForward::new(&weights);
    let mut again = Runner::new(
        &mut library,
        forward,
        Some(RunTokenizer::Vocabulary(&held)),
        policy,
        RunOptions::DEFAULT,
    );
    again.replay(&inputs, &[&table]).expect("the same run");
    let (second, ledger) = again.finish();
    assert_eq!(second.inputs(), inputs.as_slice());
    assert!(ledger.get(&named("integer_matrix_row_apply")).expect("descended into").agreements > 0);
    let top = |journal: &Journal| -> Vec<_> {
        let top = journal.entries().iter().filter(|entry| entry.parent.is_none());
        top.map(|entry| {
            let result = entry.result.map(|result| journal.value(result).digest());
            (journal.component(entry.component).name, result)
        })
        .collect()
    };
    assert!(second.len() > first.len());
    assert_eq!(top(&second), top(&first));
    // Inputs it cannot make again stop it where they are.
    let replay = |inputs: &[RunInput], tables: &[&HeldSamplingTable], library: &mut _| {
        let forward = ModelForward::new(&weights);
        let mut runner = Runner::new(
            library,
            forward,
            Some(RunTokenizer::Vocabulary(&held)),
            native(),
            RunOptions::DEFAULT,
        );
        runner.replay(inputs, tables).map_err(|error| (error.input, error.problem))
    };
    let mut changed = inputs.clone();
    let RunInput::Choose { token, .. } = &mut changed[4] else { panic!("{:?}", changed[4]) };
    *token = TokenId::from_index(token.index() ^ 1).expect("a token");
    assert_eq!(replay(&changed, &[&table], &mut library), Err((4, ReplayProblem::Differs)));
    let missing = ReplayProblem::NoTable { name: sampling };
    assert_eq!(replay(&inputs, &[], &mut library), Err((2, missing)));
    let mut elsewhere = inputs.clone();
    let RunInput::Choose { from_last_step, .. } = &mut elsewhere[4] else { panic!("a choice") };
    *from_last_step = false;
    assert_eq!(replay(&elsewhere, &[&table], &mut library), Err((4, ReplayProblem::ScoresNotKept)));
    // A choice from scores other than the step's before it says so.
    let forward = ModelForward::new(&weights);
    let mut runner = Runner::new(&mut library, forward, None, native(), RunOptions::DEFAULT);
    let logits = runner.step(TokenId::new(2)).expect("a step");
    let other: Vec<Integer> = logits.iter().rev().cloned().collect();
    runner.choose(&other, &mut IntegerChoice::Greatest).expect("chosen");
    assert!(matches!(runner.inputs()[1], RunInput::Choose { from_last_step: false, .. }));
    // The float pass's scores have no component to choose from them.
    let model = crate::testing::random_model(5);
    let held_float = crate::float::HeldFloatModel::new(&model);
    let forward = crate::float::FloatComponentForward::new(&held_float);
    let mut float = Runner::new(&mut library, forward, None, native(), RunOptions::DEFAULT);
    let scores = float.step(TokenId::new(1)).expect("a step");
    assert_eq!(float.choose(&scores, &mut IntegerChoice::Greatest), Err(RunError::NoChoice));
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
    let mut choice = IntegerChoice::Drawn { table: &held, state: state.clone() };
    let policy = ComponentPolicy::new(Rule::Stage(Stage::Compare));
    let forward = ModelForward::new(&weights);
    let mut runner = Runner::new(&mut library, forward, None, policy, RunOptions::DEFAULT);
    let logits: Vec<Integer> = [0, 300, -50, 299].map(Integer::from).to_vec();
    let first = table.draw(&logits, state);
    let second = table.draw(&logits, first.state.clone());
    let drawn = [
        runner.choose(&logits, &mut choice).expect("drawn"),
        runner.choose(&logits, &mut choice).expect("drawn"),
    ];
    let expected = [first.index, second.index].map(|index| usize::try_from(&index).expect("small"));
    assert_eq!(drawn.map(TokenId::index), expected);
}

#[test]
fn a_float_run_is_journaled_and_every_application_unpacks_to_its_result() {
    use crate::float::{FloatComponentForward, FloatForward, HeldFloatModel, Mathematics};
    use crate::run::journal::{Checked, EntryIndex, HeldTable, Unpacker};
    use lambda_reduce::{Fuel, MachineOptions};
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let model = crate::testing::random_model(5);
    let held = HeldFloatModel::new(&model);
    let policy: ComponentPolicy = "native,float_rotate=compare".parse().expect("a policy");
    let forward = FloatComponentForward::new(&held);
    let mut runner = Runner::new(&mut library, forward, None, policy, RunOptions::DEFAULT);
    let mut pass = FloatForward::new_with(&model, Mathematics::Defined);
    for token in [3, 1] {
        let token = TokenId::new(token);
        let expected: Vec<u32> =
            pass.step(token).expect("a step").iter().map(|s| s.to_bits()).collect();
        let scores = runner.step(token).expect("a step");
        assert_eq!(scores.iter().map(|s| s.to_bits()).collect::<Vec<_>>(), expected);
    }
    let (mut journal, ledger) = runner.finish();
    assert_eq!(ledger.get(&named("float_rotate")).map(|evidence| evidence.agreements), Some(8));
    let table = HeldTable::float_llama(&held);
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    let tops: Vec<EntryIndex> = (0..journal.len())
        .map(EntryIndex::new)
        .filter(|&entry| journal.entry(entry).parent.is_none())
        .collect();
    // One application of each kind: a product, a normalisation, a
    // rotation, a head, a residual sum and a gated unit.
    let mut seen = std::collections::HashSet::new();
    for entry in tops {
        let name = journal.component(journal.entry(entry).component).name;
        if seen.insert(name) {
            let checked = unpacker.check(&mut journal, &library, &table, entry, Fuel::UNLIMITED);
            assert!(matches!(checked, Ok(Checked::Agrees(_))), "{name}: {checked:?}");
        }
    }
    assert_eq!(seen.len(), 6, "{seen:?}");
}

#[test]
fn a_session_whose_young_objects_are_collected_alone_runs_as_one_collected_whole() {
    let weights = weights();
    let run = |collection| {
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let options = RunOptions { collection, ..RunOptions::DEFAULT };
        let policy: ComponentPolicy =
            "native,model_llama_apply=descend,integer_matrix_row_apply=compare"
                .parse()
                .expect("a policy");
        let forward = ModelForward::new(&weights);
        let mut runner = Runner::new(&mut library, forward, None, policy, options);
        let logits = runner.step(TokenId::new(3)).expect("a step");
        (logits, runner.session_metrics().beta_steps)
    };
    let whole = run(lambda_reduce::CollectionPolicy::DEFAULT);
    let young = lambda_reduce::CollectionPolicy {
        minimum_objects: 0,
        young_objects: 64,
        ..lambda_reduce::CollectionPolicy::DEFAULT
    };
    assert_eq!(run(young), whole);
}

#[test]
fn a_session_compacted_at_every_reduction_runs_as_one_never_compacted_and_holds_less() {
    let weights = weights();
    let policy =
        || -> ComponentPolicy { "native,model_llama_residual=compare".parse().expect("a policy") };
    let run = |compaction| {
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let options = RunOptions { compaction, ..RunOptions::DEFAULT };
        let forward = ModelForward::new(&weights);
        let mut runner = Runner::new(&mut library, forward, None, policy(), options);
        let logits: Vec<Vec<Integer>> = [3, 1, 4]
            .iter()
            .map(|&token| runner.step(TokenId::new(token)).expect("a step"))
            .collect();
        (logits, runner.session_metrics().beta_steps, runner.session_size().nodes)
    };
    let (never, never_steps, never_nodes) = run(lambda_reduce::CompactionPolicy::NEVER);
    let (always, always_steps, always_nodes) = run(lambda_reduce::CompactionPolicy::STRESS);
    assert_eq!(always, never);
    assert_eq!(always_steps, never_steps);
    assert!(always_nodes < never_nodes, "{always_nodes} against {never_nodes}");
}

#[test]
fn a_run_written_as_its_term_and_read_back_reduces_on_the_plain_machine_to_its_results() {
    // One token from the start, every application reduced and the
    // products descended into, and the token chosen: the run's term in
    // packed binary lambda calculus, read back into a store of its own,
    // reduces with no staging to the run's results, in the run's
    // beta-steps and one a binding.
    let never =
        lambda_reduce::CollectionPolicy { minimum_objects: usize::MAX, ..Default::default() };
    let (exact, collected) = (written_and_reduced(never), written_and_reduced(Default::default()));
    assert_eq!(exact.0, exact.1);
    // A session that collects its whole heap may give up a computation
    // that a root entered later starts again; the one term, a single run,
    // keeps it, and so takes fewer.
    assert!(collected.0 < collected.1, "{collected:?}");
    assert_eq!(exact.0, collected.0);
}

/// The beta-steps the run's term, written and read back, takes on the
/// plain machine, and the run's beta-steps and one a binding, for a run
/// whose session collects its heap by `collection`.
fn written_and_reduced(collection: lambda_reduce::CollectionPolicy) -> (u64, u64) {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let policy: ComponentPolicy = "reduce,model_llama_apply=descend".parse().expect("a policy");
    let forward = ModelForward::new(&weights);
    let options = RunOptions { collection, ..RunOptions::DEFAULT };
    let mut runner = Runner::new(&mut library, forward, None, policy, options);
    let logits = runner.step(TokenId::new(3)).expect("a step");
    let _ = runner.choose(&logits, &mut IntegerChoice::Greatest).expect("chosen");
    let (journal, _) = runner.finish();
    let held = journal::HeldTable::llama(&weights);
    let sources = journal::Sources { journal: &journal, library: &library, held: &held };
    let mut unpacker = journal::Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    let chain = unpacker.chain(sources, NodeLimit::UNLIMITED).expect("built");
    let names: Vec<&str> = chain
        .applications
        .iter()
        .map(|&entry| journal.component(journal.entry(entry).component).name)
        .collect();
    assert!(names.contains(&"integer_matrix_row_apply") && names.contains(&"model_llama_choose"));
    let in_run: u64 = chain
        .applications
        .iter()
        .map(|&entry| journal.entry(entry).cost_in_run.expect("reduced").beta_steps)
        .sum();
    let mut bytes = Vec::new();
    lambda_syntax::blc::write(&chain.store, chain.term, &mut bytes).expect("written");
    let bits = lambda_syntax::blc::encoded_length(&chain.store, chain.term);
    assert_eq!(bytes.len() as u64, bits.div_ceil(8));
    let mut store = lambda_term::TermStore::new();
    let read = lambda_syntax::blc::Bits::from_bytes(&bytes);
    let (term, end) = lambda_syntax::blc::decode_prefix(&read, &mut store).expect("read back");
    assert_eq!(end.get(), bits);
    let mut normalizer = lambda_reduce::Normalizer::new(lambda_reduce::MachineOptions::DEFAULT);
    let unlimited = lambda_reduce::ReadBackLimit::UNLIMITED;
    let reduction = normalizer
        .normalize(&mut store, term, lambda_reduce::Fuel::UNLIMITED, unlimited)
        .expect("reduces");
    let results = unpacker.chain_result(sources, &mut store).expect("made");
    assert_eq!(reduction.outcome.finished(), Some(results));
    (reduction.metrics.beta_steps, chain.bindings as u64 + in_run)
}
