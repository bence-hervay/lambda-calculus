use super::*;

/// A loop in continuation-passing style that flips a Church boolean
/// `iterations` times. Each iteration picks its continuation by applying
/// the boolean to two suspended branches, so the rest of the loop always
/// runs as the value of a thunk: the worst case for stack growth.
fn flipping_loop(iterations: u32) -> String {
    let flip = "(λk s. s (k (λa b. b)) (k (λa b. a)))";
    format!("{} {flip} (λs. s) (λa b. a)", church(iterations))
}

#[test]
fn a_long_loop_runs_in_constant_space() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &flipping_loop(2_000));
    let options = MachineOptions {
        share_closed_subterms: true,
        collection: CollectionPolicy { minimum_objects: 64, growth_factor: 2 },
    };
    let mut machine = Machine::new(&store, term, options).unwrap();
    assert!(machine.run(&mut store, Fuel::UNLIMITED).unwrap().is_finished());
    assert_eq!(named::print(&store, machine.result().unwrap()), "λa b. a");

    let metrics = machine.metrics();
    assert!(metrics.beta_steps > 6_000, "{metrics:?}");
    assert!(metrics.collections > 10, "{metrics:?}");
    assert!(metrics.peak_survivors < 64, "live data must not grow: {metrics:?}");
    assert!(metrics.peak_heap_objects < 256, "garbage must be reclaimed: {metrics:?}");
}

/// The flipping loop in a program that also holds a table of `entries`
/// closed terms, each different from the others, which the loop does
/// not use: its result picks between the identity and something made
/// from the table at the end.
fn loop_beside_a_table(iterations: u32, entries: u32) -> String {
    let mut table = String::from("λc n. ");
    for entry in 0..entries {
        table.push_str(&format!("c {} (", church(entry)));
    }
    table.push('n');
    table.push_str(&")".repeat(entries as usize));
    format!("(λt. {} {IDENTITY} (t {IDENTITY} t)) ({table})", flipping_loop(iterations))
}

#[test]
fn a_collection_costs_what_can_still_run_and_not_what_the_program_holds() {
    let options = MachineOptions {
        share_closed_subterms: true,
        collection: CollectionPolicy { minimum_objects: 64, growth_factor: 2 },
    };
    // What the collections of a run looked at, the collections, and the
    // size of the program.
    let traced = |entries: u32| {
        let mut store = TermStore::new();
        let term = parse(&mut store, &loop_beside_a_table(2_000, entries));
        let mut machine = Machine::new(&store, term, options).unwrap();
        assert!(machine.run(&mut store, Fuel::UNLIMITED).unwrap().is_finished());
        assert_eq!(machine.result(), Some(parse(&mut store, IDENTITY)));
        let instructions = machine.code.len();
        let globals = machine.code.global_count();
        (machine.tracing.visited(), machine.metrics.collections, instructions, globals)
    };
    let (small_visits, small_collections, small_program, small_globals) = traced(2);
    let (large_visits, large_collections, large_program, large_globals) = traced(200);
    assert!(large_program >= small_program + 500, "{large_program} and {small_program}");
    assert!(large_globals >= small_globals + 198, "{large_globals} and {small_globals}");
    assert!(small_collections > 10, "{small_collections} collections");
    assert_eq!(large_collections, small_collections);

    // Two hundred more constants in the program, and not one more
    // instruction or global to look at: the table cannot run while the
    // loop does.
    assert_eq!(large_visits, small_visits);
    // And what there is to look at is a handful of things each time.
    assert!(small_visits < 64 * small_collections, "{small_visits} visits");
}

/// The work a run did, which must not depend on when memory was
/// reclaimed.
fn work(source: &str, options: MachineOptions) -> (u64, u64, u64, u64) {
    let mut store = TermStore::new();
    let term = parse(&mut store, source);
    let reduction = reduced(options, &mut store, term, Fuel::UNLIMITED);
    assert!(reduction.is_finished(), "{source} under {options:?}");
    let metrics = reduction.metrics;
    (metrics.beta_steps, metrics.instructions, metrics.thunks_created, metrics.thunks_forced)
}

#[test]
fn a_collection_does_not_lose_the_normal_form_of_a_closed_abstraction() {
    // λd. I d is closed: one thunk stands for all its occurrences, and
    // its normal form λd. d is found once, with one beta-step. Each use
    // of b mentions it again, with collections in between.
    let source = format!("(λb. b b (b b)) (λc. p (λd. {IDENTITY} d))");
    assert_normalizes(&source, "p (λd. d) (p (λd. d))");
    for share_closed_subterms in [true, false] {
        let relaxed =
            MachineOptions { share_closed_subterms, collection: CollectionPolicy::default() };
        let stressed =
            MachineOptions { share_closed_subterms, collection: CollectionPolicy::STRESS };
        assert_eq!(work(&source, relaxed).0, 4);
        assert_eq!(work(&source, stressed), work(&source, relaxed));
    }
}

#[test]
fn a_costly_closed_abstraction_is_normalised_once_however_often_memory_is_reclaimed() {
    // The constant takes many beta-steps to normalise, and the loop
    // mentions it ten times: p K (p K (… q)).
    let constant = format!("(λd. (λt. t t t d) {})", church(2));
    let source = format!("{} (λr. p {constant} r) q", church(10));
    let relaxed = MachineOptions::default();
    let stressed = MachineOptions { collection: CollectionPolicy::STRESS, ..relaxed };
    let once = work(&format!("p {constant}"), relaxed).0;
    assert!(once > 20, "the constant costs {once} beta-steps");
    assert!(work(&source, relaxed).0 < 2 * once, "the constant is normalised once");
    assert_eq!(work(&source, stressed), work(&source, relaxed));
}

#[test]
fn tail_calls_through_thunks_do_not_grow_the_stack() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &flipping_loop(1_000));
    let mut machine = Machine::new(&store, term, MachineOptions::default()).unwrap();
    let mut deepest = 0;
    while !machine.run(&mut store, Fuel::steps(50)).unwrap().is_finished() {
        deepest = deepest.max(machine.stack.len());
    }
    assert!(deepest < 16, "stack reached {deepest} frames");
}

#[test]
fn results_do_not_depend_on_when_collection_happens() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &flipping_loop(37));
    let expected = normalized(&mut store, term, Fuel::UNLIMITED);
    for minimum_objects in [0, 1, 2, 3, 5, 8, 13, 100] {
        let collection = CollectionPolicy { minimum_objects, growth_factor: 2 };
        let options = MachineOptions { share_closed_subterms: true, collection };
        let reduction = reduced(options, &mut store, term, Fuel::UNLIMITED);
        assert_eq!(reduction.term(), expected.term());
        assert_eq!(reduction.metrics.beta_steps, expected.metrics.beta_steps);
    }
}

#[test]
fn deep_results_do_not_exhaust_the_host_stack() {
    // 2^16 as a Church numeral: a normal form 65 536 applications deep.
    let source = format!("{} {}", church(16), church(2));
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || {
            let mut store = TermStore::new();
            let term = parse(&mut store, &source);
            let reduction = normalized(&mut store, term, Fuel::UNLIMITED);
            assert!(reduction.is_finished());
            let height = lambda_term::analysis::measure(&store, reduction.term()).height;
            assert_eq!(height, 65_536 + 2);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn the_peak_of_the_heap_is_counted_whether_or_not_a_collection_ran() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &flipping_loop(200));
    let run = |store: &mut TermStore, collection: CollectionPolicy| {
        let options = MachineOptions { share_closed_subterms: true, collection };
        let mut machine = Machine::new(store, term, options).unwrap();
        assert_eq!(machine.metrics().peak_heap_objects, 0, "nothing is allocated before a run");
        assert!(!machine.run(store, Fuel::steps(100)).unwrap().is_finished());
        let paused = *machine.metrics();
        assert!(machine.run(store, Fuel::UNLIMITED).unwrap().is_finished());
        (paused, *machine.metrics())
    };

    // No collection: everything the run allocated is still on the heap, at
    // the pause and at the end.
    let (paused, finished) = run(&mut store, CollectionPolicy::DEFAULT);
    assert_eq!(finished.collections, 0);
    assert!(paused.peak_heap_objects >= paused.thunks_created as usize, "{paused:?}");
    assert!(paused.peak_heap_objects > 100, "a hundred steps bind a hundred variables");
    assert!(finished.peak_heap_objects > paused.peak_heap_objects);
    assert!(finished.peak_heap_objects >= finished.thunks_created as usize, "{finished:?}");
    // What survives is only looked at by a collection.
    assert_eq!((paused.peak_survivors, finished.peak_survivors), (0, 0));

    // Collections keep the peak far below that, and never above it.
    let small = CollectionPolicy { minimum_objects: 64, growth_factor: 2 };
    let (_, collected) = run(&mut store, small);
    assert!(collected.collections > 0);
    assert!(collected.peak_heap_objects < finished.peak_heap_objects / 4, "{collected:?}");
    assert!((1..=collected.peak_heap_objects).contains(&collected.peak_survivors));
    assert_eq!(collected.beta_steps, finished.beta_steps);
}
