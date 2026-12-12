use lambda_term::{Index, TermId};

use crate::StandardLibrary;
use crate::components::control::state::{Nesting, as_statement, chain};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::testing::{FUEL, assert_agrees};
use crate::typed::number::Binary;
use crate::typed::{Boolean, Typed};

/// `escape_run statement n`, evaluated.
fn run(library: &mut Library, run: TermId, statement: TermId, start: u64) -> Natural {
    let store = library.store_mut();
    let start = Binary::encode(&Natural::from(start), store).term();
    let ran = store.app_many(run, [statement, start]);
    library.evaluate::<Binary>(Typed::assume(ran), FUEL).unwrap()
}

#[test]
fn an_exit_skips_everything_sequenced_after_it() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let escapes = components.control.escape;
    let numerals = components.natural.binary;
    let store = library.store_mut();
    let statement = escapes.statement::<Binary>();
    let add_one = statement.apply(&as_statement(&numerals.successor()), store);
    let double = statement.apply(&as_statement(&numerals.double()), store);
    let sequence = escapes.sequence::<Binary>();
    let rest = sequence.apply(&escapes.exit(), store).apply(&double, store);
    let program = sequence.apply(&add_one, store).apply(&rest, store);
    let ran = escapes.run().apply(&program, store).representation().apply_to(5, store);
    assert_eq!(ran.reference(), Ok(&Natural::from(6)));
    assert_agrees(&mut library, &ran);
}

/// The term of `name`, a component of the standard library.
fn component(library: &Library, name: &str) -> TermId {
    library.lookup(name).unwrap()
}

#[test]
fn leave_goes_on_after_its_own_block_and_no_further_out() {
    // escape_block (λouter. escape_sequence
    //     (escape_block (λinner. escape_sequence (+1) (escape_sequence inner (×2))))
    //     (+1))
    // then ×2: the inner leave skips the inner ×2 only.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let text = "escape_sequence \
        (escape_block (λouter. escape_sequence \
            (escape_block (λinner. escape_sequence (escape_statement binary_successor) \
                (escape_sequence inner (escape_statement binary_double)))) \
            (escape_statement binary_successor))) \
        (escape_statement binary_double)";
    let program = library.parse(text).unwrap();
    let run_term = component(&library, "escape_run");
    // (5 + 1) left, + 1, × 2.
    assert_eq!(run(&mut library, run_term, program, 5), 14);
    // The outer leave skips the rest of the outer block, and nothing after.
    let text = "escape_sequence \
        (escape_block (λouter. escape_sequence outer (escape_statement binary_successor))) \
        (escape_statement binary_double)";
    let program = library.parse(text).unwrap();
    assert_eq!(run(&mut library, run_term, program, 5), 10);
}

#[test]
fn leave_inside_a_loop_breaks_out_of_it() {
    // A loop whose condition always holds, left from inside once the state
    // reaches the bound: the state goes on after the loop, here doubled.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let run_term = component(&library, "escape_run");
    for bound in [1_u64, 7, 40] {
        let bound_term = Binary::encode(&Natural::from(bound), library.store_mut()).term();
        let condition = {
            let equal = component(&library, "binary_equal");
            let store = library.store_mut();
            let n = store.var(Index::ZERO);
            let compared = store.app_many(equal, [n, bound_term]);
            store.abs(compared)
        };
        let check = library.parse(
            "λcondition. escape_sequence \
                (escape_block (λleave. escape_while (λn. true) \
                    (escape_sequence (escape_statement binary_successor) \
                        (escape_if condition leave escape_skip)))) \
                (escape_statement binary_double)",
        );
        let program = library.store_mut().app(check.unwrap(), condition);
        assert_eq!(run(&mut library, run_term, program, 0), 2 * bound);
    }
}

#[test]
fn an_escapable_statement_costs_two_beta_steps_more_than_the_statement() {
    // k negations of a boolean in sequence, nested to the right, from two
    // on: five beta-steps each as statements (three for the negation, two
    // for the sequence), seven as escapable statements.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let escapes = components.control.escape;
    let statements = components.control.state;
    let not = components.logic.boolean.not().term().term();
    let beta_steps =
        |library: &mut Library, term| library.normalize(term, FUEL).unwrap().metrics.beta_steps;
    for count in 2_u64..=20 {
        let store = library.store_mut();
        let truth = Boolean::encode(&true, store).term();
        let plain = chain(
            store,
            statements.sequence::<Boolean>().term().term(),
            not,
            count,
            Nesting::Right,
        );
        let plain = store.app(plain, truth);
        let lifted = store.app(escapes.statement::<Boolean>().term().term(), not);
        let escapable = chain(
            store,
            escapes.sequence::<Boolean>().term().term(),
            lifted,
            count,
            Nesting::Right,
        );
        let escapable = store.app_many(escapes.run::<Boolean>().term().term(), [escapable, truth]);
        let (plain, escapable) =
            (beta_steps(&mut library, plain), beta_steps(&mut library, escapable));
        assert_eq!(plain, 5 * count - 1, "{count} statements");
        assert_eq!(escapable, plain + 2 * count + 3, "{count} escapable statements");
    }
}
