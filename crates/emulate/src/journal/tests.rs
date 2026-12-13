//! The journal against its runs: every step recorded, every recorded
//! application rebuilt and reduced to what the run found, at the cost the
//! run found, and the run written as one term that reduces to its results.

use std::rc::Rc;

use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::{Library, Natural, SelectionRule, StandardLibrary};
use lambda_reduce::{Fuel, MachineOptions, ReadBackLimit};
use lambda_syntax::blc;
use lambda_term::{NodeLimit, TermStore, term_digest};

use super::*;
use crate::integer::{IntegerForward, IntegerModel, QuantiseOptions};
use crate::llama2c::{self, EncodeOptions};
use crate::model::TokenId;
use crate::staged::{
    IntegerTermSteps, Policies, Policy, RunOptions, Runner, Step, TokenSteps, demonstration,
};
use crate::testing::{TEXTS, pieces, random_model};

fn runner(policy: Policy) -> Runner {
    Runner::new(RunOptions { policies: Policies::uniform(policy), ..RunOptions::DEFAULT })
}

/// A model in integers of the small random shape.
fn model() -> IntegerModel {
    IntegerModel::quantise(&random_model(3), QuantiseOptions::DEFAULT).expect("fits")
}

/// The journal of the integer pass of `model` over `positions` tokens,
/// every step under `policy`.
fn integer_journal(
    library: &Library,
    components: &lambda_library::Components,
    model: &IntegerModel,
    policy: Policy,
    positions: u32,
) -> Journal {
    let mut runner = runner(policy);
    let mut forward = IntegerForward::new(model);
    let mut steps = IntegerTermSteps::new(&mut runner, library, components);
    for position in 0..positions {
        forward.step_with(TokenId::new(position * 7 % 20), &mut steps).expect("a step");
    }
    runner.take_journal()
}

/// The entries that have an application.
fn applications(journal: &Journal) -> impl Iterator<Item = EntryIndex> + '_ {
    (0..journal.len())
        .map(EntryIndex::new)
        .filter(|&entry| journal.entry(entry).application.is_some())
}

#[test]
fn every_step_has_an_entry_in_the_order_it_ran() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let model = model();
    let mut runner = runner(Policy::Native);
    let mut forward = IntegerForward::new(&model);
    let mut steps = IntegerTermSteps::new(&mut runner, &library, &components);
    for token in [1, 7, 19].map(TokenId::new) {
        forward.step_with(token, &mut steps).expect("a step");
    }
    let report = runner.take_report();
    let journal = runner.take_journal();
    for step in Step::ALL {
        let entries = journal.entries().iter().filter(|entry| entry.step == step);
        assert_eq!(entries.clone().count() as u64, report.get(step).steps, "{step}");
        // A kind with a term records its application, whatever its policy.
        assert!(entries.clone().all(|entry| entry.application.is_some() == step.has_term()));
        assert!(
            entries.clone().all(|entry| entry.computed == Computed::Native && entry.cost.is_none())
        );
    }
    assert_eq!(journal.entries()[0].step, Step::Embedding);
    assert_eq!(journal.entries().last().map(|entry| entry.step), Some(Step::Rescale));
    // A result comes from the first entry that made it; and some steps
    // read what a step before them made, as a reciprocal reads its
    // normalisation's square root.
    let mut links = 0;
    for entry in applications(&journal) {
        let application = journal.entry(entry).application.expect("an application");
        let producer = journal.value(application.result).producer();
        assert!(producer.is_some_and(|producer| producer <= entry), "{entry:?}");
        for node in journal.recipe(&application) {
            if let RecipeNode::Leaf(Leaf::Value(value)) = node {
                let producer = journal.value(*value).producer();
                if producer.is_some_and(|producer| producer < entry) {
                    links += 1;
                }
            }
        }
    }
    // Values are found by content, so an equal value an unrelated step
    // made first counts as a link too: at least every reciprocal of a
    // normalisation reads its square root.
    assert!(links >= report.get(Step::SquareRoot).steps, "{links} links");
}

#[test]
fn a_native_run_unpacks_to_the_results_it_recorded() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let model = model();
    let mut journal = integer_journal(&library, &components, &model, Policy::Native, 2);
    let mut unpacker = Unpacker::new(journal.machine());
    let entries: Vec<EntryIndex> = applications(&journal).collect();
    assert!(entries.len() > 40);
    for entry in entries {
        let mut unpacked = unpacker.unpack(&journal, entry, &library, &model).expect("unpacked");
        assert!(unpacked.store.is_closed(unpacked.application));
        let Ok(Reached::Finished { normal_form, cost }) =
            unpacker.reduce(&mut unpacked, Fuel::UNLIMITED)
        else {
            panic!("entry {entry:?} reduces")
        };
        let result = journal.entry(entry).application.expect("an application").result;
        assert_eq!(normal_form, journal.value(result).term(&mut unpacked.store), "{entry:?}");
        assert!(cost.beta_steps > 0);
        assert_eq!(journal.record_cost(entry, cost), None);
        assert_eq!(journal.record_cost(entry, Cost::default()), Some(cost));
    }
}

#[test]
fn a_lambda_run_records_the_costs_its_entries_take_again() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let model = model();
    let journal = integer_journal(&library, &components, &model, Policy::Lambda, 2);
    let mut unpacker = Unpacker::new(journal.machine());
    for entry in applications(&journal) {
        let recorded = journal.entry(entry);
        assert_eq!(recorded.computed, Computed::Reduced);
        let mut unpacked = unpacker.unpack(&journal, entry, &library, &model).expect("unpacked");
        let reached = unpacker.reduce(&mut unpacked, Fuel::UNLIMITED).expect("a reduction");
        let Reached::Finished { cost, .. } = reached else { panic!("entry {entry:?} finishes") };
        assert_eq!(Some(cost), recorded.cost, "{:?} {entry:?}", recorded.step);
    }
}

#[test]
fn an_entry_unpacks_to_any_beta_step_of_its_reduction() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let model = model();
    let journal = integer_journal(&library, &components, &model, Policy::Lambda, 1);
    let mut unpacker = Unpacker::new(journal.machine());
    let entry = applications(&journal)
        .find(|&entry| journal.entry(entry).step == Step::WeightProduct)
        .expect("a weight product");
    let cost = journal.entry(entry).cost.expect("reduced").beta_steps;
    let result = journal.entry(entry).application.expect("an application").result;
    let mut unpacked = unpacker.unpack(&journal, entry, &library, &model).expect("unpacked");
    let application = unpacked.application;
    // No steps: the application itself.
    let Ok(Reached::Paused { term, cost: none }) = unpacker.reduce(&mut unpacked, Fuel::steps(0))
    else {
        panic!("a pause before the first step")
    };
    assert_eq!((term, none.beta_steps), (application, 0));
    // Halfway: a term between, which reduces on to the result.
    let Ok(Reached::Paused { term: between, cost: half }) =
        unpacker.reduce(&mut unpacked, Fuel::steps(cost / 2))
    else {
        panic!("a pause halfway")
    };
    assert_eq!(half.beta_steps, cost / 2);
    assert_ne!(between, application);
    let finished = lambda_reduce::normalize(
        &mut unpacked.store,
        between,
        Fuel::UNLIMITED,
        ReadBackLimit::UNLIMITED,
    )
    .expect("a reduction");
    let expected = journal.value(result).term(&mut unpacked.store);
    assert_eq!(finished.outcome.finished(), Some(expected));
    // One step short of the end, and the end.
    assert!(matches!(
        unpacker.reduce(&mut unpacked, Fuel::steps(cost - 1)),
        Ok(Reached::Paused { .. })
    ));
    let Ok(Reached::Finished { normal_form, .. }) =
        unpacker.reduce(&mut unpacked, Fuel::steps(cost))
    else {
        panic!("the end within the cost")
    };
    assert_eq!(normal_form, expected);
}

#[test]
fn a_journal_grows_with_the_applications_and_never_with_the_terms() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let model = model();
    let two = integer_journal(&library, &components, &model, Policy::Native, 2);
    let four = integer_journal(&library, &components, &model, Policy::Native, 4);
    let (two_size, four_size) = (two.size(), four.size());
    // Every position takes the same steps, each with a recipe of the same
    // few nodes.
    assert_eq!(four_size.entries, 2 * two_size.entries);
    assert_eq!(four_size.nodes, 2 * two_size.nodes);
    for entry in applications(&four) {
        let application = four.entry(entry).application.expect("an application");
        assert!(four.recipe(&application).len() <= 12, "{:?}", four.entry(entry).step);
    }
    // A run that built and reduced every term keeps exactly what a run
    // that built none keeps, but for the costs.
    let reduced = integer_journal(&library, &components, &model, Policy::Lambda, 2);
    assert_eq!(reduced.size(), two_size);
    // Weights are named, never copied: no value is as long as the term of
    // the smallest matrix of weights a product read.
    let mut shortest = u64::MAX;
    for entry in applications(&two) {
        let application = two.entry(entry).application.expect("an application");
        for node in two.recipe(&application) {
            if let RecipeNode::Leaf(Leaf::Weights(weights)) = node {
                let mut store = TermStore::new();
                let term = model.weights(*weights, &mut store).expect("the model's weights");
                shortest = shortest.min(blc::encoded_length(&store, term));
            }
        }
    }
    let longest = (0..two_size.values)
        .map(|index| {
            let entry = applications(&two).find_map(|entry| {
                let result = two.entry(entry).application?.result;
                (result.index() == index).then_some(result)
            });
            entry.map_or(0, |value| two.value(value).bits().len() as u64)
        })
        .max()
        .unwrap_or(0);
    assert!(0 < longest && longest < shortest, "{longest} bits against {shortest}");
    // The weights of every product are by reference.
    let products = two.entries().iter().filter(|entry| entry.step == Step::WeightProduct);
    for entry in products {
        let application = entry.application.expect("an application");
        assert!(
            two.recipe(&application)
                .iter()
                .any(|node| matches!(node, RecipeNode::Leaf(Leaf::Weights(_))))
        );
    }
}

#[test]
fn unpacking_fails_where_the_journal_cannot_be_followed() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let model = model();
    let journal = integer_journal(&library, &components, &model, Policy::Native, 1);
    let mut unpacker = Unpacker::new(journal.machine());
    let native = EntryIndex::new(0);
    assert_eq!(
        unpacker.unpack(&journal, native, &library, &model).map(|_| ()),
        Err(UnpackError::NoApplication { entry: native })
    );
    let product = applications(&journal)
        .find(|&entry| journal.entry(entry).step == Step::WeightProduct)
        .expect("a weight product");
    let nothing: [&dyn WeightSource; 0] = [];
    let error = unpacker.unpack(&journal, product, &library, &nothing).map(|_| ()).unwrap_err();
    assert!(matches!(error, UnpackError::NoWeights { .. }), "{error}");
    // A library without the component, and one whose component is another
    // term.
    let mut empty = Library::new();
    let error = unpacker.unpack(&journal, product, &empty, &model).map(|_| ()).unwrap_err();
    assert_eq!(error, UnpackError::UnknownComponent { name: "integer_matrix_apply".to_owned() });
    empty.define("integer_matrix_apply", "\\x. x").expect("a definition");
    let error = unpacker.unpack(&journal, product, &empty, &model).map(|_| ()).unwrap_err();
    assert!(matches!(error, UnpackError::ComponentChanged { .. }), "{error}");
    assert!(error.to_string().contains("integer_matrix_apply"));
}

#[test]
fn the_steps_of_text_read_the_vocabulary_by_reference() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let vocabulary = Rc::new(llama2c::vocabulary(&pieces(&TEXTS)).expect("a vocabulary"));
    let steps = TokenSteps::new(&vocabulary, library.store_mut(), &components, DEFAULT_NODE_LIMIT)
        .expect("a small vocabulary");
    let mut runner = runner(Policy::Native);
    let tokens =
        steps.encode(&mut runner, &library, b"ab ba", EncodeOptions::PROMPT).expect("tokens");
    let mut text = Vec::new();
    steps.decode(&mut runner, &library, tokens[0], tokens[1], &mut text).expect("bytes");
    let journal = runner.take_journal();
    assert_eq!(journal.len(), 2);
    let mut unpacker = Unpacker::new(journal.machine());
    for entry in applications(&journal) {
        let application = journal.entry(entry).application.expect("an application");
        assert!(journal.recipe(&application).contains(&RecipeNode::Leaf(Leaf::Weights(
            WeightsRef {
                part: ModelPart::Vocabulary,
                rows: RowRange::first(vocabulary.token_count()),
            }
        ))));
        let mut unpacked = unpacker.unpack(&journal, entry, &library, &steps).expect("unpacked");
        let Ok(Reached::Finished { normal_form, .. }) =
            unpacker.reduce(&mut unpacked, Fuel::UNLIMITED)
        else {
            panic!("a normal form")
        };
        assert_eq!(normal_form, journal.value(application.result).term(&mut unpacked.store));
    }
}

/// The journal of the reversal demonstration under `policy`.
fn demonstration_journal(
    library: &mut Library,
    components: &lambda_library::Components,
    policy: Policy,
) -> Journal {
    use lambda_library::components::model::transformer::{DEMONSTRATION_SCALE, reversal};
    const S: usize = DEMONSTRATION_SCALE;
    let mut runner = runner(policy);
    demonstration::forward::<S, 4, 4, 12, 4, 4>(
        &mut runner,
        library,
        components,
        SelectionRule::Hard,
        &reversal(),
        [3, 1, 2, 0].map(Natural::from),
    )
    .expect("the reversal");
    runner.take_journal()
}

#[test]
fn the_chain_of_a_run_reduces_to_the_results_of_all_its_steps() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let journal = demonstration_journal(&mut library, &components, Policy::Lambda);
    let nothing: [&dyn WeightSource; 0] = [];
    let mut unpacker = Unpacker::new(journal.machine());
    let mut chain =
        unpacker.chain(&journal, &library, &nothing, DEFAULT_NODE_LIMIT).expect("a chain");
    assert_eq!((chain.bindings.len(), chain.finished), (journal.len(), 0));
    let nodes = unpacker.chain_nodes(&journal, &library, &nothing).expect("measured");
    assert!(chain.store.len() as u64 <= nodes, "{} nodes, at most {nodes} said", chain.store.len());
    let reduction = lambda_reduce::normalize(
        &mut chain.store,
        chain.term,
        Fuel::UNLIMITED,
        ReadBackLimit::UNLIMITED,
    )
    .expect("a reduction");
    let result = Unpacker::chain_result(&journal, &mut chain.store);
    assert_eq!(reduction.outcome.finished(), Some(result));
    // Each block reads the sequence the step before made through its
    // variable, never its value written out.
    for (place, &entry) in chain.bindings.iter().enumerate().skip(1) {
        let application = journal.entry(entry).application.expect("an application");
        let reads_before = journal.recipe(&application).iter().any(|node| match node {
            RecipeNode::Leaf(Leaf::Value(value)) => {
                journal.value(*value).producer() == Some(chain.bindings[place - 1])
            }
            _ => false,
        });
        assert!(reads_before, "binding {place}");
    }
    // Too small a limit builds nothing.
    let error =
        unpacker.chain(&journal, &library, &nothing, NodeLimit::nodes(10)).map(|_| ()).unwrap_err();
    assert!(
        matches!(error, UnpackError::ChainTooLarge { nodes: measured, .. } if measured == nodes),
        "{error}"
    );
}

#[test]
fn the_chain_at_any_beta_step_reduces_to_the_same_results() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let journal = demonstration_journal(&mut library, &components, Policy::Lambda);
    let nothing: [&dyn WeightSource; 0] = [];
    let mut unpacker = Unpacker::new(journal.machine());
    let costs: Vec<u64> =
        journal.entries().iter().map(|entry| entry.cost.expect("reduced").beta_steps).collect();
    let total: u64 = costs.iter().sum();
    let start = unpacker.chain(&journal, &library, &nothing, DEFAULT_NODE_LIMIT).expect("a chain");
    let start = term_digest(&start.store, start.term);
    let first = costs[0];
    for beta_steps in [0, 1, first / 2, first, first + 1, total / 2, total - 1, total, total + 5] {
        let mut chain = unpacker
            .chain_at(&journal, &library, &nothing, DEFAULT_NODE_LIMIT, beta_steps)
            .expect("a chain");
        let finished = costs
            .iter()
            .scan(0, |sum, cost| {
                *sum += cost;
                Some(*sum)
            })
            .take_while(|&sum| sum <= beta_steps)
            .count();
        assert_eq!(chain.finished, finished, "at {beta_steps}");
        let result = Unpacker::chain_result(&journal, &mut chain.store);
        if beta_steps == 0 {
            assert_eq!(term_digest(&chain.store, chain.term), start);
        }
        if beta_steps >= total {
            assert_eq!(chain.term, result, "at {beta_steps}");
        }
        let reduction = lambda_reduce::normalize(
            &mut chain.store,
            chain.term,
            Fuel::UNLIMITED,
            ReadBackLimit::UNLIMITED,
        )
        .expect("a reduction");
        assert_eq!(reduction.outcome.finished(), Some(result), "at {beta_steps}");
    }
}

#[test]
fn the_chain_of_the_integer_pass_needs_the_costs_of_its_native_steps() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let model = model();
    let mut journal = integer_journal(&library, &components, &model, Policy::Native, 1);
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    let first = applications(&journal).next().expect("an application");
    let error = unpacker
        .chain_at(&journal, &library, &model, NodeLimit::UNLIMITED, 1)
        .map(|_| ())
        .unwrap_err();
    assert_eq!(error, UnpackError::CostUnknown { entry: first });
    let mut total = 0;
    for entry in applications(&journal).collect::<Vec<_>>() {
        let mut unpacked = unpacker.unpack(&journal, entry, &library, &model).expect("unpacked");
        let Ok(Reached::Finished { cost, .. }) = unpacker.reduce(&mut unpacked, Fuel::UNLIMITED)
        else {
            panic!("a normal form")
        };
        journal.record_cost(entry, cost);
        total += cost.beta_steps;
    }
    for beta_steps in [0, total / 3, total] {
        let mut chain = unpacker
            .chain_at(&journal, &library, &model, NodeLimit::UNLIMITED, beta_steps)
            .expect("a chain");
        let result = Unpacker::chain_result(&journal, &mut chain.store);
        let reduction = lambda_reduce::normalize(
            &mut chain.store,
            chain.term,
            Fuel::UNLIMITED,
            ReadBackLimit::UNLIMITED,
        )
        .expect("a reduction");
        assert_eq!(reduction.outcome.finished(), Some(result), "at {beta_steps}");
    }
}

#[test]
fn a_digest_names_a_term_in_every_store() {
    let mut first = TermStore::new();
    let mut second = TermStore::new();
    let identity = |store: &mut TermStore| {
        let x = store.var(lambda_term::Index::new(0));
        store.abs(x)
    };
    let (a, b) = (identity(&mut first), identity(&mut second));
    assert_eq!(term_digest(&first, a), term_digest(&second, b));
    let applied = first.app(a, a);
    assert_ne!(term_digest(&first, applied), term_digest(&first, a));
    let k = {
        let x = first.var(lambda_term::Index::new(1));
        let inner = first.abs(x);
        first.abs(inner)
    };
    let swapped = first.app(k, a);
    let other = first.app(a, k);
    assert_ne!(term_digest(&first, swapped), term_digest(&first, other));
    assert_eq!(term_digest(&first, a).to_string().len(), 32);
}
