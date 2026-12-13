//! The journal of runs of the library's Llama.

use lambda_library::components::model::llama::{ModelForward, ModelWeights};
use lambda_library::evaluation::{
    Application, Component, ComponentIdentity, Descents, Evaluator, Observer, Passed, Policy,
    Preparation, PreparedBy, PreparedValue, SharedValue, Stage, Staged, TermCell,
};
use lambda_library::typed::Signed;
use lambda_library::{Integer, Library, StandardLibrary};
use lambda_reduce::Fuel;
use lambda_syntax::blc::BitLimit;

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
        "accumulator_dot" | "model_llama_rescale" => Stage::Compare,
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
    let taken = std::mem::replace(journal, Journal::new(BitLimit::DEFAULT));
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
    let mut journal = Journal::new(BitLimit::DEFAULT);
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
        if !matches!(name, "model_llama_apply" | "accumulator_dot" | "model_llama_rescale") {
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
    // The query, the key and the value of the first block read it.
    let products = entries_of(&journal, "model_llama_apply");
    for &(_, product) in &products[..3] {
        assert_eq!(journal.arguments(product)[1], Argument::Value(result));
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
    let mut journal = Journal::new(BitLimit::DEFAULT);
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
    let (_, dot) = entries_of(&run, "accumulator_dot")[0];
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
    let mut journal = Journal::new(BitLimit::DEFAULT);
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
    let mut journal = Journal::new(BitLimit::bits(64));
    run_into(&mut library, &mut ModelForward::new(&weights), native, &mut journal, &[3]);
    match journal.failure() {
        Some(RecordError::ValueTooLong { component, error }) => {
            assert_eq!(component.name, "model_llama_embed");
            assert!(error.to_string().contains("64"), "{error}");
        }
        other => panic!("a vector of the stream kept in 64 bits: {other:?}"),
    }
}

/// `test_prepare x`: `x`, after two beta-steps of its own.
struct Delayed;

impl Preparation for Delayed {
    const NAME: &'static str = "test_prepare";
    type Input = Signed;
}

/// `integer_add p y` with `p` prepared by [`Delayed`].
struct AddPrepared;

impl Component for AddPrepared {
    const NAME: &'static str = "integer_add";
    type Arguments = (PreparedBy<Delayed>, Signed);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (p, y): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(p.value() + y)
    }
}

/// The standard library with the preparation [`Delayed`] defined.
fn library_with_a_preparation() -> Library {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    library.define(Delayed::NAME, "λx. (λy. y) ((λy. y) x)").expect("a definition");
    library
}

#[test]
fn a_prepared_argument_is_a_failure_the_journal_names() {
    let mut library = library_with_a_preparation();
    let (x, one) = (Integer::from(5), Integer::from(1));
    let (value, prepared) = (TermCell::new(), TermCell::new());
    let p = PreparedValue::new(SharedValue::new(&x, &value), &prepared);
    let journal = Journal::new(BitLimit::DEFAULT);
    let mut staged = Staged::with_observer(&mut library, native, journal, Fuel::UNLIMITED);
    assert_eq!(staged.apply::<AddPrepared>((p, &one)), Ok(Integer::from(6)));
    let journal = staged.into_observer();
    match journal.failure() {
        Some(RecordError::Prepared { component, definition }) => {
            assert_eq!((component.name, *definition), ("integer_add", "test_prepare"));
        }
        other => panic!("{other:?}"),
    }
}
