//! What a collection keeps of the shared computations, found through the
//! reach of the code that can still run, and what finding it costs.

use lambda_corpus::{Expectation, Origin, SUITES, Suite};

use super::*;

/// Every collection keeping as little as it can.
const STRESSED: [MachineOptions; 2] = [
    MachineOptions { share_closed_subterms: true, collection: CollectionPolicy::STRESS },
    MachineOptions { share_closed_subterms: false, collection: CollectionPolicy::STRESS },
];

/// Runs `term`, and checks at every collection that the shared
/// computations kept are those that following the code instruction by
/// instruction finds live code can start. Returns the machine.
fn run_checked(
    store: &mut TermStore,
    term: TermId,
    options: MachineOptions,
    fuel: Fuel,
) -> Machine {
    let mut machine = Machine::new(store, term, options).unwrap();
    machine.tracing.requests = Some(Vec::new());
    machine.run(store, fuel, ReadBackLimit::DEFAULT).unwrap();
    machine
}

/// A matrix as a model writes it, `rows` rows of two chunks each, folded
/// over: every row is a closed function, different from the others, that
/// passes on two closed chunks, and every chunk calls the same function,
/// which reaches a shared computation, `(λi. i) (λi. i)`. So every row,
/// and the matrix, can start that computation.
fn matrix(rows: u32) -> String {
    let function = "(λa b. (λi. i) (λi. i) a b)";
    let chunk = |number: u32| format!("(λx. {function} (λd. x) {})", church(number));
    let mut matrix = String::from("(λc n. ");
    for row in 0..rows {
        matrix.push_str(&format!("c (λg. g {} {}) (", chunk(row), chunk(row + 1)));
    }
    matrix.push('n');
    matrix.push_str(&")".repeat(rows as usize + 1));
    format!("{matrix} (λrow rest. row (λu v. u rest)) q")
}

/// A list of `entries` shared computations, each different from the
/// others, folded over: the code of the list can start more of them than a
/// reach holds.
fn many_computations(entries: u32) -> String {
    let mut list = String::from("(λc n. ");
    for entry in 0..entries {
        list.push_str(&format!("c ((λi. i) {}) (", church(entry)));
    }
    list.push('n');
    list.push_str(&")".repeat(entries as usize + 1));
    format!("{list} (λx rest. x (λy. y) rest) q")
}

#[test]
fn every_collection_keeps_what_following_the_code_finds_on_every_case() {
    for suite in SUITES.iter().filter(|suite| suite.origin() == Origin::HandWritten) {
        for case in Suite::cases(suite) {
            let case = case.unwrap_or_else(|error| panic!("{error}"));
            for options in STRESSED {
                let mut store = TermStore::new();
                let decoded = case.decode(&mut store).unwrap_or_else(|error| panic!("{error}"));
                let fuel = match decoded.expectation {
                    Expectation::NormalForm(_) => 20_000,
                    Expectation::Diverges => 500,
                };
                run_checked(&mut store, decoded.term, options, Fuel::steps(fuel));
            }
        }
    }
}

#[test]
fn every_collection_keeps_what_following_the_code_finds_in_a_matrix_and_a_long_list() {
    let sources = [
        matrix(30),
        many_computations(crate::machine::code::reach::MOST as u32 * 2),
        loop_beside_a_table(),
    ];
    for source in sources {
        for options in STRESSED {
            let mut store = TermStore::new();
            let term = parse(&mut store, &source);
            let machine = run_checked(&mut store, term, options, Fuel::UNLIMITED);
            assert!(machine.result().is_some(), "{source} under {options:?}");
            assert!(machine.metrics().collections > 10, "{:?}", machine.metrics());
        }
    }
}

/// The table of `memory.rs` beside a loop, small.
fn loop_beside_a_table() -> String {
    let flip = "(λk s. s (k (λa b. b)) (k (λa b. a)))";
    let table: String = (0..20).map(|entry| format!("c {} (", church(entry))).collect();
    format!(
        "(λt. {} {flip} (λs. s) (λa b. a) {IDENTITY} (t {IDENTITY} t)) (λc n. {table}n{})",
        church(200),
        ")".repeat(20)
    )
}

#[test]
fn a_collection_costs_what_the_live_code_can_start_and_not_the_rows_of_the_matrix() {
    let options =
        MachineOptions { share_closed_subterms: true, collection: CollectionPolicy::STRESS };
    // What the collections of a run looked at, the collections, the
    // instructions whose reach was found, and the size of the program.
    let traced = |rows: u32| {
        let mut store = TermStore::new();
        let term = parse(&mut store, &matrix(rows));
        let mut machine = Machine::new(&store, term, options).unwrap();
        assert!(
            machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
        let collections = machine.metrics.collections;
        (
            machine.tracing.visited(),
            collections,
            machine.tracing.reaches_found(),
            machine.code.len(),
        )
    };
    let (small_visits, small_collections, small_found, small_program) = traced(20);
    let (large_visits, large_collections, large_found, large_program) = traced(80);
    assert!(large_program > small_program + 500, "{large_program} and {small_program}");
    assert!(small_collections > 20, "{small_collections} collections");
    assert!(large_collections > 80, "{large_collections} collections");
    // Following the rows still to come at every collection would look at
    // hundreds of instructions each time; the reach of the code that can
    // still run is one set, the same however many rows there are.
    assert!(small_visits < 16 * small_collections, "{small_visits} in {small_collections}");
    assert!(large_visits < 16 * large_collections, "{large_visits} in {large_collections}");
    assert!(
        large_visits * small_collections <= (small_visits + small_collections) * large_collections,
        "{large_visits} in {large_collections} against {small_visits} in {small_collections}"
    );
    // The reach of an instruction is found once in a run.
    assert!(small_found <= small_program as u64, "{small_found} of {small_program}");
    assert!(large_found <= large_program as u64, "{large_found} of {large_program}");
}
