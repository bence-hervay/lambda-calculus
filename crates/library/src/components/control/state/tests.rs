use lambda_term::{Index, TermId};

use super::as_statement;
use super::store::{StoreLayout, TupleTree, Variable};
use crate::StandardLibrary;
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::reference::Specified;
use crate::testing::{FUEL, assert_agrees};
use crate::typed::Typed;
use crate::typed::control::Statement;
use crate::typed::number::Binary;

#[test]
fn statements_run_in_the_order_they_are_sequenced() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let statements = components.control.state;
    let numerals = components.natural.binary;
    let successor = as_statement(&numerals.successor());
    let double = as_statement(&numerals.double());
    let store = library.store_mut();
    let sequence = statements.sequence::<Binary>();
    let add_then_double = sequence.apply(&successor, store).apply(&double, store);
    let double_then_add = sequence.apply(&double, store).apply(&successor, store);
    let skipped = sequence.apply(&statements.skip(), store).apply(&successor, store);
    for (statement, expected) in [(add_then_double, 12_u64), (double_then_add, 11), (skipped, 6)] {
        let ran = statement.representation().apply_to(5, library.store_mut());
        assert_eq!(ran.reference(), Ok(&Natural::from(expected)));
        assert_agrees(&mut library, &ran);
    }
}

#[test]
fn a_choice_runs_only_the_statement_it_chooses() {
    // The statement not chosen never ends; it is never run.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let statements = components.control.state;
    let numerals = components.natural.binary;
    let endless = library.parse("λn. (λx. x x) (λx. x x)").unwrap();
    let endless: Typed<Statement<Binary>> = Typed::assume(endless);
    let store = library.store_mut();
    let if_else = statements.if_else::<Binary>().term();
    let odd = numerals.is_odd().term();
    let double = as_statement(&numerals.double()).term();
    let chosen = if_else.apply(odd, store).apply(double, store).apply(endless, store);
    let three = Binary::encode(&Natural::from(3), store);
    let ran = chosen.representation().apply(three, store);
    assert_eq!(library.evaluate(ran, FUEL), Ok(Natural::from(6)));
}

#[test]
fn a_while_statement_is_the_loop_of_loop_while() {
    let StandardLibrary { components, .. } = StandardLibrary::new();
    assert_eq!(
        components.control.state.while_loop::<Binary>().term().term(),
        components.control.iteration.loop_while::<Binary>().term().term()
    );
}

/// `λs. set (get s) s`: the statement that copies `from` into `to`.
fn copy(layout: &TupleTree, from: Variable, to: Variable, library: &mut Library) -> TermId {
    let store = library.store_mut();
    let getter = layout.getter(from, store).unwrap();
    let setter = layout.setter(to, store).unwrap();
    let state = store.var(Index::ZERO);
    let read = store.app(getter, state);
    let body = store.app_many(setter, [read, state]);
    store.abs(body)
}

#[test]
fn a_program_of_statements_on_a_store_swaps_two_variables() {
    // t := a; a := b; b := t, in a store of six variables where a, b and t
    // are in different tuples.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let sequence = components.control.state.sequence::<Binary>().term().term();
    let layout = TupleTree::new(6);
    let [a, b, t] = [0, 5, 3].map(Variable::new);
    let statements = [copy(&layout, a, t, &mut library), copy(&layout, b, a, &mut library)];
    let last = copy(&layout, t, b, &mut library);
    let store = library.store_mut();
    let program = store.app_many(sequence, [statements[1], last]);
    let program = store.app_many(sequence, [statements[0], program]);
    let values: Vec<Specified<Binary>> =
        (10..16_u64).map(|value| Specified::value(Natural::from(value), store)).collect();
    let start = layout.construct(&values, store).unwrap();
    let swapped = store.app(program, start.term().term());
    let read = |variable, library: &mut Library| {
        let store = library.store_mut();
        let getter = layout.getter(variable, store).unwrap();
        let read: Typed<Binary> = Typed::assume(store.app(getter, swapped));
        library.evaluate(read, FUEL).unwrap()
    };
    assert_eq!(read(a, &mut library), 15);
    assert_eq!(read(b, &mut library), 10);
    assert_eq!(read(t, &mut library), 10);
}
