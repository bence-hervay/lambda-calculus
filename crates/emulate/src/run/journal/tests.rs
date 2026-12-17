//! The journal of runs of the library's Llama.

use lambda_library::components::model::llama::{ModelForward, ModelWeights};
use lambda_library::evaluation::{
    Application, Component, ComponentIdentity, Descents, Evaluator, Held, HeldName, Lifetime,
    Observer, Passed, Passing, Policy, Preparation, PreparedBy, PreparedValue, Shared, SharedValue,
    Stage, Staged, TermCell,
};
use lambda_library::typed::{List, Signed};
use lambda_library::{Integer, Library, StandardLibrary};
use lambda_reduce::{Fuel, ReadBackLimit};
use lambda_syntax::graph::ByteLimit;
use lambda_term::{Digester, NodeLimit, TermStore};

use super::value::PackedSigned;
use super::*;
use crate::integer::{IntegerModel, QuantiseOptions};
use crate::model::TokenId;
use crate::testing::random_model;

/// The weights of a small random model in the library's terms.
pub(crate) fn weights() -> ModelWeights {
    let integer = IntegerModel::quantise(&random_model(2), QuantiseOptions::DEFAULT).expect("fits");
    integer.model_weights().expect("the library takes the model")
}

/// Every product descended into and its rows compared, the rest native.
pub(crate) fn rows_compared(component: &ComponentIdentity) -> Stage {
    match component.name {
        "model_llama_apply" => Stage::Descend,
        "integer_matrix_row_apply" | "model_llama_rescale" => Stage::Compare,
        _ => Stage::Native,
    }
}

/// Everything native.
pub(crate) fn native(_: &ComponentIdentity) -> Stage {
    Stage::Native
}

/// Runs `tokens` through `forward` with `policy` into `journal`, each
/// position noted, and gives the last logits.
pub(crate) fn run_into(
    library: &mut Library,
    forward: &mut ModelForward<'_>,
    policy: impl Policy,
    journal: &mut Journal,
    tokens: &[u32],
) -> Vec<Integer> {
    let taken = std::mem::replace(journal, Journal::new(ByteLimit::DEFAULT));
    let mut staged = Staged::with_observer(library, policy, taken, Fuel::UNLIMITED);
    let mut logits = Vec::new();
    for &token in tokens {
        let position = u32::try_from(forward.position()).expect("small");
        staged.observer().set_position(Position(position));
        logits = forward.step_with(&mut staged, TokenId::new(token)).expect("agrees");
    }
    *journal = staged.into_observer();
    logits
}

/// A journal of `tokens` run from the start with `policy`.
pub(crate) fn journal_of(
    library: &mut Library,
    weights: &ModelWeights,
    policy: impl Policy,
    tokens: &[u32],
) -> Journal {
    let mut journal = Journal::new(ByteLimit::DEFAULT);
    run_into(library, &mut ModelForward::new(weights), policy, &mut journal, tokens);
    journal
}

/// The entries of the component named `name`.
fn entries_of<'j>(journal: &'j Journal, name: &str) -> Vec<(EntryIndex, &'j Entry)> {
    journal
        .entries()
        .iter()
        .enumerate()
        .filter(|(_, entry)| journal.component(entry.component).name == name)
        .map(|(index, entry)| (EntryIndex::new(index), entry))
        .collect()
}

#[test]
fn every_application_is_an_entry_under_the_one_it_was_descended_from() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let journal = journal_of(&mut library, &weights, rows_compared, &[3]);
    assert!(journal.failure().is_none());
    let shape = weights.shape();
    let products = entries_of(&journal, "model_llama_apply");
    // Query, key, value, output, gate, up and down in every block, and the
    // classifier.
    assert_eq!(products.len(), 7 * shape.layers() + 1);
    let rows: usize = products
        .iter()
        .map(|&(product, entry)| {
            assert_eq!(
                (entry.stage, entry.descents, entry.parent),
                (Stage::Descend, Descents::NONE, None)
            );
            let children: Vec<_> = journal.children(product).collect();
            for &child in &children {
                let child = journal.entry(child);
                assert_eq!((child.parent, child.descents.get()), (Some(product), 1));
                assert_eq!(child.stage, Stage::Compare);
                assert!(child.result.is_some() && child.cost_in_run.is_some());
            }
            // A dot product and a rescale a row.
            children.len() / 2
        })
        .sum();
    let block = 3 * shape.width() + 2 * shape.key_value_width() + 2 * shape.hidden();
    assert_eq!(rows, shape.layers() * block + shape.vocabulary());
    // Everything else was computed natively, its children unseen.
    for entry in journal.entries() {
        let name = journal.component(entry.component).name;
        if !matches!(name, "model_llama_apply" | "integer_matrix_row_apply" | "model_llama_rescale")
        {
            assert_eq!(
                (entry.stage, entry.descents, entry.cost_in_run),
                (Stage::Native, Descents::NONE, None)
            );
        }
        assert!(entry.result.is_some() && entry.cost_alone.is_none());
    }
}

#[test]
fn a_value_passed_many_times_is_kept_once_and_comes_from_the_entry_that_made_it() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let journal = journal_of(&mut library, &weights, native, &[3]);
    let normalised = entries_of(&journal, "model_llama_normalise")[0];
    let result = normalised.1.result.expect("finished");
    assert_eq!(journal.value(result).producer(), Some(normalised.0));
    // The query, the key and the value of the first block read it, as
    // the normalisation's result.
    let products = entries_of(&journal, "model_llama_apply");
    for &(_, product) in &products[..3] {
        assert_eq!(journal.arguments(product)[1], Argument::Result(normalised.0));
    }
    // Each reads its matrix by name.
    let names: Vec<&str> = products[..3]
        .iter()
        .map(|(_, product)| match journal.arguments(product)[0] {
            Argument::Constant(name) => journal.name(name).as_str(),
            other => panic!("a matrix passed as {other:?}"),
        })
        .collect();
    assert_eq!(names, ["layer 0 query", "layer 0 key", "layer 0 value"]);
}

/// The products and the heads descended into, their dot products
/// compared, every sum of the stream reduced, the rest native.
pub(crate) fn heads_and_rows_compared(component: &ComponentIdentity) -> Stage {
    match component.name {
        "model_llama_apply" | "model_llama_attend" => Stage::Descend,
        "accumulator_dot" | "integer_matrix_row_apply" => Stage::Compare,
        "model_llama_residual" => Stage::Reduce,
        _ => Stage::Native,
    }
}

#[test]
fn how_each_argument_reached_its_reduction_is_recorded() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let mut journal = journal_of(&mut library, &weights, heads_and_rows_compared, &[3, 1]);
    // Every application the run reduced rebuilds, an entry of a cache
    // from the list the journal keeps.
    let held = HeldTable::llama(&weights);
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    for index in 0..journal.len() {
        let entry = EntryIndex::new(index);
        if journal.entry(entry).cost_in_run.is_some() {
            let checked = unpacker.check(&mut journal, &library, &held, entry, Fuel::UNLIMITED);
            assert!(matches!(checked, Ok(Checked::Agrees(_))), "entry {index}: {checked:?}");
        }
    }
    let (root, entered) = (Some(Passing::Root), Some(Passing::Entered));
    for entry in journal.entries() {
        match entry.passings {
            Some(passings) => {
                assert!(entry.cost_in_run.is_some());
                assert_eq!(passings.len(), journal.arguments(entry).len());
            }
            None => assert!(entry.cost_in_run.is_none()),
        }
    }
    let passed = |entry: &Entry, index: usize| entry.passings.and_then(|p| p.get(index));
    let parent = |entry: &Entry| entry.parent.map(|parent| journal.entry(parent).component);
    let rows = entries_of(&journal, "integer_matrix_row_apply");
    let product = |entry: &Entry| {
        parent(entry).is_some_and(|c| journal.component(c).name == "model_llama_apply")
    };
    let in_product: Vec<&Entry> =
        rows.iter().map(|(_, entry)| *entry).filter(|entry| product(entry)).collect();
    let (row, next) = (in_product[0], in_product[1]);
    let Argument::Prepared { from, .. } = journal.arguments(row)[0] else {
        panic!("{:?}", journal.arguments(row))
    };
    assert!(matches!(from, Source::Row { .. }), "{from:?}");
    // A row of a product is made of its row for its application alone;
    // the vector its product prepared is made by its first row and found
    // held by the rest.
    assert_eq!((passed(row, 0), passed(row, 1)), (entered, Some(Passing::Made)));
    assert_eq!((passed(next, 0), passed(next, 1)), (entered, root));
    // A head's score reads its query as a root of the step and its key
    // as an entry of the cache, held since the key was made.
    let dots = entries_of(&journal, "accumulator_dot");
    let scores: Vec<&Entry> = dots.iter().map(|(_, entry)| *entry).collect();
    assert!(!scores.is_empty());
    for score in &scores {
        let Argument::Entry { list, entry } = journal.arguments(score)[1] else {
            panic!("{:?}", journal.arguments(score))
        };
        let (name, entries) = journal.kept(list);
        assert!(name.as_str().ends_with("keys") && (entry as usize) < entries.len(), "{name}");
        assert_eq!((passed(score, 0), passed(score, 1)), (root, root));
    }
    // At the second position a head reads two keys.
    let last = scores.iter().filter(|score| score.position == Position(1)).count();
    assert_eq!(last, 2 * scores.iter().filter(|score| score.position == Position::ZERO).count());
    // A sum of the stream is given its two vectors for itself alone.
    let (_, sum) = entries_of(&journal, "model_llama_residual")[0];
    assert_eq!((passed(sum, 0), passed(sum, 1)), (entered, entered));
}

#[test]
fn a_cache_costs_the_journal_one_entry_a_position() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let tokens = [3, 1, 4, 1, 5];
    let journal = journal_of(&mut library, &weights, native, &tokens);
    let shape = weights.shape();
    let attentions = entries_of(&journal, "model_llama_attend");
    assert_eq!(attentions.len(), tokens.len() * shape.layers() * shape.heads());
    for (_, attention) in &attentions {
        let position = attention.position.0 as usize;
        let lists: Vec<(KeptId, u32)> = journal
            .arguments(attention)
            .iter()
            .filter_map(|argument| match *argument {
                Argument::Kept { list, length } => Some((list, length)),
                _ => None,
            })
            .collect();
        // Its head's keys and values, as long as the positions so far.
        assert_eq!(lists.len(), 2);
        for (list, length) in lists {
            assert_eq!(length as usize, position + 1);
            let (name, entries) = journal.kept(list);
            assert!(name.as_str().ends_with("keys") || name.as_str().ends_with("values"));
            assert_eq!(entries.len(), tokens.len(), "every position's entry, kept once");
        }
    }
    // One history a list: two a key-value head of a block.
    assert_eq!(journal.kept.len(), 2 * shape.layers() * shape.key_value_heads());
}

#[test]
fn a_cache_started_again_starts_a_new_history() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let mut journal = Journal::new(ByteLimit::DEFAULT);
    let mut forward = ModelForward::new(&weights);
    run_into(&mut library, &mut forward, native, &mut journal, &[3, 1]);
    let before = journal.len();
    forward.reset();
    run_into(&mut library, &mut forward, native, &mut journal, &[4]);
    let list_of = |entry: &Entry| {
        journal.arguments(entry).iter().find_map(|argument| match *argument {
            Argument::Kept { list, length } => Some((list, length)),
            _ => None,
        })
    };
    let first = entries_of(&journal, "model_llama_attend")[0].1;
    let again = entries_of(&journal, "model_llama_attend")
        .into_iter()
        .find(|(index, _)| index.index() >= before)
        .expect("attended again")
        .1;
    let (first_list, _) = list_of(first).expect("a cache");
    let (again_list, length) = list_of(again).expect("a cache");
    assert_eq!(length, 1);
    assert_ne!(first_list, again_list);
    assert_ne!(journal.kept(first_list).1[0], journal.kept(again_list).1[0]);
}

#[test]
fn an_application_left_unfinished_has_no_result() {
    use lambda_library::components::model::llama::components::{Dot, Residual};
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    // The identities and the descents of a sum and of a dot product below
    // it, as a run gives them.
    let weights = weights();
    let run = journal_of(&mut library, &weights, rows_compared, &[0]);
    let (_, dot) = entries_of(&run, "integer_matrix_row_apply")[0];
    let (_, residual) = entries_of(&run, "model_llama_residual")[0];
    let outer = Application {
        component: run.component(residual.component),
        stage: Stage::Descend,
        descents: Descents::NONE,
        reduction: None,
        passings: None,
    };
    let inner = Application {
        component: run.component(dot.component),
        stage: Stage::Compare,
        descents: dot.descents,
        reduction: None,
        passings: None,
    };
    let (x, y) = (vec![Integer::from(2)], vec![Integer::from(5)]);
    let mut journal = Journal::new(ByteLimit::DEFAULT);
    journal.entered::<Residual>(&outer, &(&x, &y));
    let cells = (TermCell::new(), TermCell::new());
    let shared = (SharedValue::new(&x, &cells.0), SharedValue::new(&y, &cells.1));
    journal.entered::<Dot>(&inner, &shared);
    // The dot product disagreed, and the sum was finished without it.
    journal.finished::<Residual>(&outer, &vec![Integer::from(7)]);
    let entries = journal.entries();
    assert_eq!(entries.len(), 2);
    assert!(entries[0].result.is_some());
    assert_eq!((entries[1].result, entries[1].parent), (None, Some(EntryIndex::new(0))));
}

#[test]
fn a_value_longer_than_the_journal_keeps_is_its_failure() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let mut journal = Journal::new(ByteLimit::bytes(8));
    run_into(&mut library, &mut ModelForward::new(&weights), native, &mut journal, &[3]);
    match journal.failure() {
        Some(RecordError::ValueTooLong { component, error }) => {
            assert_eq!(component.name, "model_llama_embed");
            assert!(error.to_string().contains("8 bytes"), "{error}");
        }
        other => panic!("a vector of the stream kept in 8 bytes: {other:?}"),
    }
}

/// `test_prepare x`: `x`, after two beta-steps of its own.
pub(crate) struct Delayed;

impl Preparation for Delayed {
    const NAME: &'static str = "test_prepare";
    type Input = Signed;
}

/// `integer_add p y` with `p` prepared by [`Delayed`].
pub(crate) struct AddPrepared;

impl Component for AddPrepared {
    const NAME: &'static str = "integer_add";
    type Arguments = (PreparedBy<Delayed>, Signed);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (p, y): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(p.value() + y)
    }
}

/// The standard library with the preparation [`Delayed`] defined.
pub(crate) fn library_with_a_preparation() -> Library {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    library.define(Delayed::NAME, "λx. (λy. y) ((λy. y) x)").expect("a definition");
    library
}

/// The application of the component named `name` at its `nth` entry.
fn nth_entry(journal: &Journal, name: &str, nth: usize) -> EntryIndex {
    entries_of(journal, name)[nth].0
}

#[test]
fn every_entry_rebuilt_alone_reduces_to_its_recorded_result_at_no_less_than_the_runs_cost() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let mut journal = journal_of(&mut library, &weights, rows_compared, &[3]);
    let held = HeldTable::llama(&weights);
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    for index in 0..journal.len() {
        let entry = EntryIndex::new(index);
        let checked = unpacker.check(&mut journal, &library, &held, entry, Fuel::UNLIMITED);
        let Ok(Checked::Agrees(cost)) = checked else { panic!("entry {index}: {checked:?}") };
        let recorded = journal.entry(entry);
        assert_eq!(recorded.cost_alone, Some(cost));
        // Alone, an application forces again what the run's session had
        // forced before it: its term, the constants it reads.
        if let Some(in_run) = recorded.cost_in_run {
            assert!(cost.beta_steps >= in_run.beta_steps, "entry {index}: {cost:?}, {in_run:?}");
        }
    }
}

#[test]
fn an_application_computed_natively_and_one_descended_into_unpack_to_the_same_result() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let mut native_run = journal_of(&mut library, &weights, native, &[3]);
    // The products descended into their rows, those reduced.
    let descend = |component: &ComponentIdentity| match component.name {
        "model_llama_apply" => Stage::Descend,
        "integer_matrix_row_apply" | "model_llama_rescale" => Stage::Reduce,
        _ => Stage::Native,
    };
    let mut descended_run = journal_of(&mut library, &weights, descend, &[3]);
    let held = HeldTable::llama(&weights);
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    let computed = nth_entry(&native_run, "model_llama_apply", 0);
    let descended = nth_entry(&descended_run, "model_llama_apply", 0);
    assert_eq!(native_run.entry(computed).stage, Stage::Native);
    assert_eq!(descended_run.entry(descended).stage, Stage::Descend);
    for (journal, entry) in [(&mut native_run, computed), (&mut descended_run, descended)] {
        let checked = unpacker.check(journal, &library, &held, entry, Fuel::UNLIMITED);
        assert!(matches!(checked, Ok(Checked::Agrees(_))), "{checked:?}");
    }
    let result = |journal: &Journal, entry: EntryIndex| {
        journal.value(journal.entry(entry).result.expect("finished")).digest()
    };
    assert_eq!(result(&native_run, computed), result(&descended_run, descended));
    // Every row and every rescaling, reduced in the run, reduces alone to
    // what the run recorded, at the cost the run paid.
    let children: Vec<EntryIndex> = descended_run.children(descended).collect();
    // A row reads its row of the matrix by name and number, made by its
    // form's row, and the vector as the result of the normalisation that
    // made it, prepared by the form's preparation.
    let normalised = nth_entry(&descended_run, "model_llama_normalise", 0);
    let is_row = |entry: &EntryIndex| {
        descended_run.component(descended_run.entry(*entry).component).name
            == "integer_matrix_row_apply"
    };
    let rows: Vec<EntryIndex> = children.iter().copied().filter(is_row).collect();
    assert_eq!(rows.len(), weights.shape().width());
    for (number, &row) in rows.iter().enumerate() {
        let arguments = descended_run.arguments(descended_run.entry(row));
        let Argument::Prepared { from: Source::Row { matrix, row }, .. } = arguments[0] else {
            panic!("{arguments:?}")
        };
        assert_eq!((descended_run.name(matrix).as_str(), row as usize), ("layer 0 query", number));
        let Argument::Prepared { from, .. } = arguments[1] else { panic!("{arguments:?}") };
        assert_eq!(from, Source::Result(normalised));
    }
    for entry in children {
        assert_eq!(descended_run.children(entry).count(), 0);
        let checked = unpacker.check(&mut descended_run, &library, &held, entry, Fuel::UNLIMITED);
        let Ok(Checked::Agrees(cost)) = checked else { panic!("{checked:?}") };
        if let Some(in_run) = descended_run.entry(entry).cost_in_run {
            assert!(cost.beta_steps >= in_run.beta_steps, "{cost:?}, {in_run:?}");
        }
    }
}

#[test]
fn a_reduction_paused_at_a_beta_step_goes_on_where_it_stopped() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let journal = journal_of(&mut library, &weights, rows_compared, &[3]);
    let held = HeldTable::llama(&weights);
    let dot = nth_entry(&journal, "integer_matrix_row_apply", 0);
    let total = journal.entry(dot).cost_in_run.expect("reduced").beta_steps;
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    let mut store = TermStore::new();
    let sources = Sources { journal: &journal, library: &library, held: &held };
    let mut at = |beta_steps, store: &mut TermStore, limit| {
        unpacker.term_at(sources, dot, beta_steps, store, limit)
    };
    let half = at(total / 2, &mut store, NodeLimit::UNLIMITED).expect("reached");
    assert_eq!((half.beta_steps, half.finished), (total / 2, false));
    // Too few nodes to build it: nothing built, the machine kept.
    let refused = at(total / 2 + 1, &mut store, NodeLimit::nodes(1));
    assert!(matches!(refused, Err(UnpackError::Machine(_))), "{refused:?}");
    let end = at(total, &mut store, NodeLimit::UNLIMITED).expect("reached");
    let result = journal.entry(dot).result.expect("finished");
    assert!(end.finished);
    assert_eq!(Some(end.term), journal.value(result).term(&mut store));
    // An earlier beta-step starts again, and reaches the same term.
    let again = at(total / 2, &mut store, NodeLimit::UNLIMITED).expect("reached");
    assert_eq!(again.term, half.term);
}

#[test]
fn an_entry_that_cannot_be_rebuilt_says_why() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let mut journal = journal_of(&mut library, &weights, native, &[3]);
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    let product = nth_entry(&journal, "model_llama_apply", 0);
    let checked =
        unpacker.check(&mut journal, &library, &HeldTable::new(), product, Fuel::UNLIMITED);
    assert_eq!(
        checked,
        Err(UnpackError::Held(HeldError::Unknown { name: HeldName::new("layer 0 query") }))
    );
    // Too little fuel is an outcome, not an error.
    let held = HeldTable::llama(&weights);
    let checked = unpacker.check(&mut journal, &library, &held, product, Fuel::steps(10));
    assert!(
        matches!(checked, Ok(Checked::OutOfFuel(cost)) if cost.beta_steps == 10),
        "{checked:?}"
    );
    assert_eq!(journal.entry(product).cost_alone, None);
    // A row past the matrix, a row of a constant not held by rows, and a
    // row of no constant.
    let mut store = TermStore::new();
    let query = HeldName::new("layer 0 query");
    let past = weights.shape().width();
    let error = HeldError::NoRow { name: query.clone(), row: past };
    assert_eq!(held.row_term(&query, past, &mut store), Err(error));
    let powers = HeldName::new("powers");
    let error = HeldError::NoRow { name: powers.clone(), row: 0 };
    assert_eq!(held.row_term(&powers, 0, &mut store), Err(error));
    let nothing = HeldName::new("nothing");
    let error = HeldError::Unknown { name: nothing.clone() };
    assert_eq!(held.row_term(&nothing, 0, &mut store), Err(error));
}

/// Reduces `chain` whole, checks it reaches the tuple of the results of
/// the applications the run reduced, and gives its beta-steps.
fn reduce_chain(unpacker: &mut Unpacker, sources: Sources<'_, '_>, chain: &mut Chain) -> u64 {
    let mut normalizer = lambda_reduce::Normalizer::new(lambda_reduce::MachineOptions::DEFAULT);
    let reduction = normalizer
        .normalize(&mut chain.store, chain.term, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED)
        .expect("reduces");
    let lambda_reduce::Outcome::Finished(normal) = reduction.outcome else { panic!("finished") };
    assert_eq!(Ok(normal), unpacker.chain_result(sources, &mut chain.store));
    reduction.metrics.beta_steps
}

#[test]
fn the_run_as_one_term_is_the_program_its_session_ran() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let mut journal = journal_of(&mut library, &weights, heads_and_rows_compared, &[3, 1]);
    let held = HeldTable::llama(&weights);
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    // What the run's reductions took, and what each takes rebuilt alone.
    let (mut in_run, mut alone, mut roots_alone) = (0, 0, 0);
    let mut reduced = Vec::new();
    for index in 0..journal.len() {
        let entry = EntryIndex::new(index);
        let Some(cost) = journal.entry(entry).cost_in_run else { continue };
        in_run += cost.beta_steps;
        roots_alone += 2 + journal.arguments(journal.entry(entry)).len();
        let checked = unpacker.check(&mut journal, &library, &held, entry, Fuel::UNLIMITED);
        let Ok(Checked::Agrees(cost)) = checked else { panic!("{checked:?}") };
        alone += cost.beta_steps;
        reduced.push(entry);
    }
    assert!(alone >= in_run, "{alone} alone, {in_run} in the run");
    let sources = Sources { journal: &journal, library: &library, held: &held };
    let mut chain = unpacker.chain(sources, NodeLimit::UNLIMITED).expect("built");
    assert_eq!((chain.applications.as_slice(), chain.finished), (reduced.as_slice(), 0));
    // A component's term, a constant, a row, an entry of the cache and a
    // vector a step shares are each one root, however many read it.
    assert!(chain.bindings < roots_alone, "{} bindings", chain.bindings);
    // Whole, it takes a beta-step to put each root in place, and then
    // what the run's reductions took.
    assert_eq!(reduce_chain(&mut unpacker, sources, &mut chain), chain.bindings as u64 + in_run);
    // Part of the way, some applications have their normal forms, and
    // the rest still reduces to the results.
    let mut middle = unpacker.chain_at(sources, NodeLimit::UNLIMITED, in_run / 2).expect("built");
    assert!(0 < middle.finished && middle.finished < middle.applications.len());
    assert!(reduce_chain(&mut unpacker, sources, &mut middle) < chain.bindings as u64 + in_run);
    let mut end = unpacker.chain_at(sources, NodeLimit::UNLIMITED, in_run).expect("built");
    assert_eq!(end.finished, end.applications.len());
    assert_eq!(Ok(end.term), unpacker.chain_result(sources, &mut end.store));
    // Frame after frame in one store, the machine goes on where it
    // stopped, and reaches the terms the chain has at those steps.
    let mut store = TermStore::new();
    for beta_steps in [in_run / 4, in_run / 2, in_run] {
        let reached = unpacker
            .run_term_at(sources, beta_steps, &mut store, NodeLimit::UNLIMITED)
            .expect("ran");
        assert_eq!(reached.beta_steps, beta_steps);
        let at = unpacker.chain_at(sources, NodeLimit::UNLIMITED, beta_steps).expect("built");
        assert_eq!(
            lambda_term::term_digest(&store, reached.term),
            lambda_term::term_digest(&at.store, at.term)
        );
        assert_eq!(reached.finished, beta_steps == in_run);
    }
    // Too few nodes for it: refused before anything is built.
    let refused = unpacker.chain(sources, NodeLimit::nodes(10));
    assert!(matches!(refused, Err(UnpackError::ChainTooLarge { .. })), "{refused:?}");
}

#[test]
fn a_run_computed_natively_binds_nothing_and_one_that_hides_its_passings_is_refused() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let held = HeldTable::llama(&weights);
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    let journal = journal_of(&mut library, &weights, native, &[3]);
    let sources = Sources { journal: &journal, library: &library, held: &held };
    let mut chain = unpacker.chain(sources, NodeLimit::UNLIMITED).expect("built");
    assert_eq!((chain.bindings, chain.applications.len()), (0, 0));
    assert_eq!(reduce_chain(&mut unpacker, sources, &mut chain), 0);
    let mut journal = journal_of(&mut library, &weights, rows_compared, &[3]);
    let first = (0..journal.len()).find(|&index| journal.entries[index].passings.is_some());
    let first = first.expect("a row reduced");
    journal.entries[first].passings = None;
    let sources = Sources { journal: &journal, library: &library, held: &held };
    let refused = unpacker.chain(sources, NodeLimit::UNLIMITED).map(|chain| chain.bindings);
    assert_eq!(refused, Err(UnpackError::NoPassings { entry: EntryIndex::new(first) }));
}

#[test]
fn a_prepared_value_is_journaled_by_its_definition_and_bound_once_a_step() {
    let mut library = library_with_a_preparation();
    let (x, one) = (Integer::from(5), Integer::from(1));
    let (value, prepared) = (TermCell::new(), TermCell::new());
    let p = PreparedValue::new(SharedValue::new(&x, &value), &prepared);
    let compare = |_: &ComponentIdentity| Stage::Compare;
    let journal = Journal::new(ByteLimit::DEFAULT);
    let mut staged = Staged::with_observer(&mut library, compare, journal, Fuel::UNLIMITED);
    // Two sums of a step read one preparation; the next step makes it
    // again.
    for position in [0, 0, 1] {
        staged.observer().set_position(Position(position));
        assert_eq!(staged.apply::<AddPrepared>((p, &one)), Ok(Integer::from(6)));
        if position == 1 {
            staged.finish_step();
        }
        if staged.observer().len() == 2 {
            staged.finish_step();
        }
    }
    let mut journal = staged.into_observer();
    for entry in journal.entries() {
        let Argument::Prepared { by, from: Source::Value(_) } = journal.arguments(entry)[0] else {
            panic!("{:?}", journal.arguments(entry))
        };
        assert_eq!(journal.definition(by), "test_prepare");
    }
    // The first sum of a step makes the preparation, the second finds it.
    let passings: Vec<Option<Passing>> = journal
        .entries()
        .iter()
        .map(|entry| entry.passings.and_then(|passings| passings.get(0)))
        .collect();
    let (made, root) = (Some(Passing::Made), Some(Passing::Root));
    assert_eq!(passings, [made, root, made]);
    // The second sum of the step found the preparation forced, which the
    // next step makes again (the first also forced the sum's own term):
    // by the preparation's three beta-steps.
    let costs: Vec<u64> = journal
        .entries()
        .iter()
        .map(|entry| entry.cost_in_run.expect("reduced").beta_steps)
        .collect();
    assert!(costs[1] < costs[0] && costs[2] == costs[1] + 3, "{costs:?}");
    // Rebuilt alone, each applies the preparation itself.
    let held = HeldTable::new();
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    for (index, &in_run) in costs.iter().enumerate() {
        let entry = EntryIndex::new(index);
        let checked = unpacker.check(&mut journal, &library, &held, entry, Fuel::UNLIMITED);
        let Ok(Checked::Agrees(alone)) = checked else { panic!("{checked:?}") };
        assert!(alone.beta_steps >= in_run, "{alone:?}, {in_run}");
    }
    // In the run's term the sum's term and the preparation's are one
    // binding each, the value and its preparation one a step, and each sum
    // has its second argument and its application: it takes what the run
    // took, and one beta-step a binding.
    let sources = Sources { journal: &journal, library: &library, held: &held };
    let mut chain = unpacker.chain(sources, NodeLimit::UNLIMITED).expect("built");
    assert_eq!(chain.bindings, 2 + 2 * 2 + 3 * 2);
    let in_run: u64 = costs.iter().sum();
    assert_eq!(reduce_chain(&mut unpacker, sources, &mut chain), chain.bindings as u64 + in_run);
}

/// `accumulator_dot u v`, a row of a held matrix and a vector shared by
/// the step.
struct RowDot;

impl Component for RowDot {
    const NAME: &'static str = "accumulator_dot";
    type Arguments = (Shared<List<Signed>>, Shared<List<Signed>>);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (u, v): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(u.value().iter().zip(v.value()).map(|(x, y)| x * y).sum())
    }
}

/// A matrix of three rows held for `lifetime`.
fn three_rows(lifetime: Lifetime) -> Held<Vec<Vec<Integer>>> {
    let rows = (0..3)
        .map(|row: i64| [10 + row, -20, 30 - row].into_iter().map(Integer::from).collect())
        .collect();
    Held::with_lifetime(HeldName::new("m"), rows, lifetime)
}

/// A journal of two steps, each of which passes a vector of its own to a
/// dot product with every row of `matrix`, every product reduced.
fn over_rows(matrix: &Held<Vec<Vec<Integer>>>) -> (Library, Journal) {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let compare = |_: &ComponentIdentity| Stage::Compare;
    let journal = Journal::new(ByteLimit::DEFAULT);
    let mut staged = Staged::with_observer(&mut library, compare, journal, Fuel::UNLIMITED);
    for position in 0..2 {
        staged.observer().set_position(Position(position));
        let vector: Vec<Integer> =
            [7 + i64::from(position), -5, 3].into_iter().map(Integer::from).collect();
        let cell = TermCell::new();
        for row in 0..3 {
            let shared = SharedValue::new(&vector, &cell);
            assert!(staged.apply::<RowDot>((matrix.row(row).shared(), shared)).is_ok());
        }
        staged.finish_step();
    }
    let journal = staged.into_observer();
    (library, journal)
}

#[test]
fn a_row_entered_for_each_application_is_bound_for_each_in_the_runs_term() {
    let mut bindings = Vec::new();
    for lifetime in [Lifetime::Session, Lifetime::Application] {
        let matrix = three_rows(lifetime);
        let (library, mut journal) = over_rows(&matrix);
        let mut held = HeldTable::new();
        held.constant_with_rows::<List<List<Signed>>, List<Signed>>(&matrix);
        // The row is named the same way either way; only how it was
        // passed differs.
        let passed = if lifetime == Lifetime::Session { Passing::Root } else { Passing::Entered };
        for entry in journal.entries() {
            assert!(matches!(journal.arguments(entry)[0], Argument::Row { .. }));
            let passings = entry.passings.expect("reduced");
            assert_eq!((passings.get(0), passings.get(1)), (Some(passed), Some(Passing::Root)));
        }
        let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
        for index in 0..journal.len() {
            let entry = EntryIndex::new(index);
            let checked = unpacker.check(&mut journal, &library, &held, entry, Fuel::UNLIMITED);
            assert!(matches!(checked, Ok(Checked::Agrees(_))), "{checked:?}");
        }
        let in_run: u64 =
            journal.entries().iter().map(|entry| entry.cost_in_run.expect("run").beta_steps).sum();
        let sources = Sources { journal: &journal, library: &library, held: &held };
        let mut chain = unpacker.chain(sources, NodeLimit::UNLIMITED).expect("built");
        assert_eq!(
            reduce_chain(&mut unpacker, sources, &mut chain),
            chain.bindings as u64 + in_run
        );
        bindings.push(chain.bindings);
    }
    // The component once, the vector once a step and each application;
    // the three rows once for the run held for the session, and once an
    // application entered for each.
    assert_eq!(bindings, [1 + 2 + 6 + 3, 1 + 2 + 6 + 6]);
}

#[test]
fn a_value_interned_again_right_after_itself_is_encoded_once() {
    let mut journal = Journal::new(ByteLimit::DEFAULT);
    let (five, other) = (Integer::from(5), Integer::from(-9));
    let first = journal.intern_value::<Signed>(&five).expect("kept");
    assert_eq!(journal.intern_value::<Signed>(&five).expect("kept"), first);
    assert_eq!(journal.size().encodings, 1);
    assert_ne!(journal.intern_value::<Signed>(&other).expect("kept"), first);
    // Seen before but not last: encoded again, and found by its digest.
    assert_eq!(journal.intern_value::<Signed>(&five).expect("kept"), first);
    assert_eq!((journal.size().encodings, journal.size().values), (3, 2));
}

#[test]
fn a_list_of_signed_numbers_is_kept_packed_at_its_widest_and_made_its_canonical_term() {
    let numbers: Vec<Integer> = [0, 1, -1, 1000, -1001, 3].map(Integer::from).to_vec();
    let mut journal = Journal::new(ByteLimit::DEFAULT);
    let place = journal.intern_value::<List<Signed>>(&numbers).expect("kept");
    // Ten bits and a sign each, and nothing encoded as a term.
    assert_eq!((journal.size().encodings, journal.size().value_bits), (0, 6 * 11));
    let mut store = TermStore::new();
    let term = journal.value(place).term(&mut store).expect("kept");
    assert_eq!(term, <List<Signed>>::encode(&numbers, &mut store).term());
    let mut digester = Digester::new();
    assert_eq!(journal.value(place).digest(), digester.digest(&store, term));
    assert_eq!(journal.intern_value::<List<Signed>>(&numbers.clone()).expect("kept"), place);
    let other: Vec<Integer> = [0, 1].map(Integer::from).to_vec();
    assert_ne!(journal.intern_value::<List<Signed>>(&other).expect("kept"), place);
    assert_eq!(journal.intern_value::<List<Signed>>(&numbers).expect("kept"), place);
}

#[test]
fn packed_numbers_come_back_at_every_width_and_wider_ones_are_not_packed() {
    let lists: [Vec<i64>; 5] =
        [vec![], vec![0], vec![-1, 0], vec![i64::MIN, i64::MAX, 0, -1], (-70..70).collect()];
    for numbers in lists {
        let numbers: Vec<Integer> = numbers.into_iter().map(Integer::from).collect();
        let packed = PackedSigned::new(&numbers).expect("within 64 bits");
        assert_eq!(packed.numbers(), numbers);
    }
    let wide = Integer::from(i64::MAX) + Integer::from(1);
    assert_eq!(PackedSigned::new(&[wide]), None);
}

#[test]
fn a_packed_list_longer_than_the_journal_keeps_is_kept_as_a_term_or_its_failure() {
    let numbers: Vec<Integer> = (0..100).map(Integer::from).collect();
    let mut journal = Journal::new(ByteLimit::bytes(8));
    assert!(journal.intern_value::<List<Signed>>(&numbers).is_err());
}

#[test]
fn a_list_of_floats_is_kept_packed_as_their_bits_and_made_its_canonical_term() {
    use lambda_library::Floating;
    use lambda_library::typed::Float;
    let mut journal = Journal::new(ByteLimit::DEFAULT);
    let numbers: Vec<Floating<8, 8>> = [0.0, -1.5, 3.25, 1e-3, -7e4]
        .iter()
        .map(|&x| Floating::<53, 11>::from_f64(x).convert())
        .collect();
    let place = journal.intern_value::<List<Float<8, 8>>>(&numbers).expect("kept");
    let wide: Vec<Floating<53, 11>> =
        [0.1, -2.0, 1e300, f64::MIN_POSITIVE].iter().map(|&x| Floating::from_f64(x)).collect();
    let wide_place = journal.intern_value::<List<Float<53, 11>>>(&wide).expect("kept");
    // Kept as their bits, sixteen and sixty-four a number, not as terms.
    assert_eq!(journal.value(place).stored_bits(), 5 * 16);
    assert_eq!(journal.value(wide_place).stored_bits(), 4 * 64);
    assert_eq!(journal.size().encodings, 0);
    // Read, each is its canonical term.
    let mut store = TermStore::new();
    let term = journal.value(place).term(&mut store).expect("kept");
    assert_eq!(term, <List<Float<8, 8>>>::encode(&numbers, &mut store).term());
    let mut store = TermStore::new();
    let term = journal.value(wide_place).term(&mut store).expect("kept");
    assert_eq!(term, <List<Float<53, 11>>>::encode(&wide, &mut store).term());
    // The same list again, after another value, is the same value.
    journal.intern_value::<List<Float<53, 11>>>(&wide).expect("kept");
    assert_eq!(journal.intern_value::<List<Float<8, 8>>>(&numbers).expect("kept"), place);
}

#[test]
fn a_church_numeral_is_kept_as_its_count_and_made_its_canonical_term() {
    // A row's index into a vocabulary of a hundred thousand, and a list of
    // candidates: kept as 64 bits a count, not as terms of a node a unit.
    use lambda_library::typed::Church;
    let mut journal = Journal::new(ByteLimit::DEFAULT);
    let index = 100_000_u64;
    let place = journal.intern_value::<Church>(&index).expect("kept");
    let counts = vec![3, 99_999, 0, 3];
    let list = journal.intern_value::<List<Church>>(&counts).expect("kept");
    assert_eq!(journal.value(place).stored_bits(), 64);
    assert_eq!(journal.value(list).stored_bits(), 4 * 64);
    assert_eq!(journal.size().encodings, 0);
    let mut store = TermStore::new();
    let term = journal.value(place).term(&mut store).expect("kept");
    assert_eq!(term, Church::encode(&index, &mut store).term());
    let term = journal.value(list).term(&mut store).expect("kept");
    assert_eq!(term, <List<Church>>::encode(&counts, &mut store).term());
    assert_eq!(journal.intern_value::<Church>(&index).expect("kept"), place);
    assert_ne!(journal.intern_value::<Church>(&(index + 1)).expect("kept"), place);
}

#[test]
fn reduced_twice_an_application_costs_less_again_only_if_it_touched_its_session() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let journal = journal_of(&mut library, &weights, heads_and_rows_compared, &[3, 1]);
    let held = HeldTable::llama(&weights);
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    let sources = Sources { journal: &journal, library: &library, held: &held };
    let reduced = unpacker.reduce_twice(sources, NodeLimit::UNLIMITED).expect("reduced");
    // Every application the run reduced, in order, the first time at its
    // cost in the run, the second at no more.
    let applications: Vec<EntryIndex> = (0..journal.len())
        .map(EntryIndex::new)
        .filter(|&entry| journal.entry(entry).cost_in_run.is_some())
        .collect();
    let entries: Vec<EntryIndex> = reduced.iter().map(|twice| twice.entry).collect();
    assert_eq!(entries, applications);
    for twice in &reduced {
        let in_run = journal.entry(twice.entry).cost_in_run.map(|cost| cost.beta_steps);
        assert_eq!(Some(twice.first.beta_steps), in_run, "{twice:?}");
        assert!(twice.again.beta_steps <= twice.first.beta_steps, "{twice:?}");
        assert_eq!(twice.touched(), twice.again.beta_steps < twice.first.beta_steps);
    }
    // The first application of a component forces what its term computes
    // once; the same component again finds it forced.
    let touched: Vec<&ReducedTwice> = reduced.iter().filter(|twice| twice.touched()).collect();
    assert!(!touched.is_empty() && touched.len() < reduced.len(), "{reduced:?}");
    // A constant larger than the limit is refused.
    let refused = unpacker.reduce_twice(sources, NodeLimit::nodes(10));
    assert!(matches!(refused, Err(UnpackError::ChainTooLarge { .. })), "{refused:?}");
}

#[test]
fn a_value_is_kept_written_the_shorter_way_as_a_tree_or_as_its_graph() {
    use lambda_library::typed::Church;
    use lambda_syntax::{blc, graph};
    use lambda_term::TermId;

    use super::value::Values;
    let mut store = TermStore::new();
    // A numeral shares nothing: as a tree, every node takes a few bits.
    let numeral = Church::encode(&30, &mut store).term();
    // The numeral applied to itself, and that to itself, twenty times: a
    // tree of millions of numerals and a graph of a few dozen nodes.
    let doubled = (0..20).fold(numeral, |term, _| store.app(term, term));
    let tree = blc::encoded_length(&store, numeral);
    let graph = graph::encoded_length(&store, doubled);
    assert!(tree < 8 * graph::encoded_length(&store, numeral));
    assert!(8 * graph < blc::encoded_length(&store, doubled));

    let mut values = Values::default();
    let mut digester = Digester::new();
    let mut keep = |values: &mut Values, term: TermId, limit: ByteLimit| {
        values.intern(&store, term, &mut digester, limit).map(|value| values.get(value).clone())
    };
    let kept = keep(&mut values, numeral, ByteLimit::bytes(tree.div_ceil(8))).expect("kept");
    assert_eq!(kept.stored_bits(), tree);
    let kept = keep(&mut values, doubled, ByteLimit::bytes(graph)).expect("kept");
    assert_eq!(kept.stored_bits(), 8 * graph);
    assert_eq!(kept.nodes(), lambda_term::analysis::measure(&store, doubled).distinct_nodes as u64);
    // Read, each is the term it was.
    let mut read = TermStore::new();
    let term = kept.term(&mut read).expect("kept");
    assert_eq!(lambda_term::term_digest(&read, term), lambda_term::term_digest(&store, doubled));
    // A limit holds the shorter of the two.
    let mut values = Values::default();
    let error = keep(&mut values, doubled, ByteLimit::bytes(graph - 1)).expect_err("too long");
    assert_eq!(error.length, graph);
    let error = keep(&mut values, numeral, ByteLimit::bytes(tree.div_ceil(8) - 1));
    assert_eq!(error.expect_err("too long").length, tree.div_ceil(8));
}

#[test]
fn the_list_has_a_line_an_entry_with_its_parent_and_its_cost_in_the_run() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let journal = journal_of(&mut library, &weights, rows_compared, &[3]);
    let mut list = Vec::new();
    journal.write_list(&mut list).expect("a list in memory");
    let list = String::from_utf8(list).expect("text");
    let lines: Vec<Vec<&str>> = list.lines().map(|line| line.split('\t').collect()).collect();
    assert_eq!(lines[0], ["entry", "component", "stage", "parent", "beta-steps"]);
    assert_eq!(lines.len(), journal.len() + 1);
    for (index, (line, entry)) in lines[1..].iter().zip(journal.entries()).enumerate() {
        let parent = entry.parent.map_or("-".to_owned(), |parent| parent.index().to_string());
        let cost = entry.cost_in_run.map_or("-".to_owned(), |cost| cost.beta_steps.to_string());
        let name = journal.component(entry.component).name;
        let stage = entry.stage.to_string();
        assert_eq!(*line, [index.to_string().as_str(), name, &stage, &parent, &cost]);
    }
}
