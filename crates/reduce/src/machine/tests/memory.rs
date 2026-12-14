use lambda_term::Index;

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
        collection: CollectionPolicy {
            minimum_objects: 64,
            growth_factor: 2,
            young_objects: usize::MAX,
        },
    };
    let mut machine = Machine::new(&store, term, options).unwrap();
    assert!(
        machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap().is_finished()
    );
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
        collection: CollectionPolicy {
            minimum_objects: 64,
            growth_factor: 2,
            young_objects: usize::MAX,
        },
    };
    // What the collections of a run looked at, the collections, and the
    // size of the program.
    let traced = |entries: u32| {
        let mut store = TermStore::new();
        let term = parse(&mut store, &loop_beside_a_table(2_000, entries));
        let mut machine = Machine::new(&store, term, options).unwrap();
        assert!(
            machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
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
    // It reaches no computation, so a collection keeps it only for the
    // normal form its thunk carries.
    let mut store = TermStore::new();
    let term = parse(&mut store, &source);
    let machine = Machine::new(&store, term, MachineOptions::default()).unwrap();
    let constant = parse(&mut store, &format!("λd. {IDENTITY} d"));
    let kinds: Vec<_> = (0..machine.code.global_count())
        .map(crate::machine::code::GlobalId::new)
        .filter(|&global| machine.code.source(machine.code.global_body(global)) == constant)
        .map(|global| machine.code.global_kind(global))
        .collect();
    assert_eq!(kinds, [crate::machine::code::GlobalKind::PlainConstant]);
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
fn a_constant_whose_normal_form_was_found_is_kept_when_nothing_else_holds_it() {
    // λd. I d is read back, with one beta-step, before the second use of b
    // mentions it again. In between, twenty rounds of work give the
    // collector every chance to drop it, and nothing but the table of
    // constants refers to it.
    let source = format!("(λb. b b ({} {IDENTITY} b b)) (λc. p (λd. {IDENTITY} d))", church(20));
    assert_normalizes(&source, "p (λd. d) (p (λd. d))");
    let relaxed = MachineOptions::default();
    let stressed = MachineOptions { collection: CollectionPolicy::STRESS, ..relaxed };
    let mut store = TermStore::new();
    let term = parse(&mut store, &source);
    let collections = reduced(stressed, &mut store, term, Fuel::UNLIMITED).metrics.collections;
    assert!(collections > 5, "{collections} collections");
    assert_eq!(work(&source, stressed), work(&source, relaxed));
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
    while !machine.run(&mut store, Fuel::steps(50), ReadBackLimit::DEFAULT).unwrap().is_finished() {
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
        let collection =
            CollectionPolicy { minimum_objects, growth_factor: 2, young_objects: usize::MAX };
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
        assert!(
            !machine.run(store, Fuel::steps(100), ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
        let paused = *machine.metrics();
        assert!(machine.run(store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap().is_finished());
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
    let small =
        CollectionPolicy { minimum_objects: 64, growth_factor: 2, young_objects: usize::MAX };
    let (_, collected) = run(&mut store, small);
    assert!(collected.collections > 0);
    assert!(collected.peak_heap_objects < finished.peak_heap_objects / 4, "{collected:?}");
    assert!((1..=collected.peak_heap_objects).contains(&collected.peak_survivors));
    assert_eq!(collected.beta_steps, finished.beta_steps);
}

/// A walk to the end of a Scott list, letting go of each cell as it
/// passes it: `(λs. s s) (λs l. l I (λh t. s s t))`.
const WALK: &str = "((λs. s s) (λs l. l (λa. a) (λh t. s s t)))";

/// A list of `cells` cells built by the program, `n (cons true) nil` with
/// `n` a Church numeral.
fn built_list(cells: u32) -> String {
    format!("({} (λt n c. c (λa b. a) t) (λn c. n))", church(cells))
}

/// The most objects that survived a collection while `source` was
/// normalised, on a machine that collects from 256 objects on.
fn peak_survivors(source: &str) -> usize {
    let options = MachineOptions {
        share_closed_subterms: true,
        collection: CollectionPolicy {
            minimum_objects: 256,
            growth_factor: 2,
            young_objects: usize::MAX,
        },
    };
    let mut store = TermStore::new();
    let term = parse(&mut store, source);
    let reduction = reduced(options, &mut store, term, Fuel::UNLIMITED);
    assert!(reduction.is_finished(), "{source}");
    assert!(reduction.metrics.collections > 10, "{:?}", reduction.metrics);
    reduction.metrics.peak_survivors
}

#[test]
fn a_thunk_being_evaluated_keeps_nothing_its_code_mentions() {
    // The program is closed, so it is one shared thunk, evaluated from the
    // first step to the last. Its code mentions the list, whose head would
    // hold every cell the walk has built if the thunk kept its code while
    // it ran.
    let short = peak_survivors(&format!("{WALK} {}", built_list(500)));
    let long = peak_survivors(&format!("{WALK} {}", built_list(4_000)));
    assert!(long < 32, "{long} objects survived at 4000 cells");
    assert!(long <= short + 4, "{short} objects survived at 500 cells, {long} at 4000");
}

/// A list of `cells` cells written out in the program. Each cell is a
/// closed term, so a constant of its own.
fn written_list(cells: usize) -> String {
    let mut list = "(λn c. c (λa b. a) ".repeat(cells);
    list.push_str("(λn c. n)");
    list.push_str(&")".repeat(cells));
    list
}

#[test]
fn a_constant_the_run_has_passed_is_not_kept() {
    // The walk makes a thunk for each cell it comes to, and lets go of it
    // when it moves on. Nothing about the cell is worth keeping: it is
    // made again, for free, if it is ever mentioned again.
    let short = peak_survivors(&format!("{WALK} {}", written_list(500)));
    let long = peak_survivors(&format!("{WALK} {}", written_list(4_000)));
    assert!(long < 32, "{long} objects survived at 4000 cells");
    assert!(long <= short + 4, "{short} objects survived at 500 cells, {long} at 4000");
}

#[test]
fn a_closure_keeps_only_the_bindings_its_code_can_look_up() {
    // A loop over a Scott numeral that the program builds. Inside the loop
    // the numeral it started from is still in scope, as `n` outside the
    // loop's own counter, but no code mentions it after the start. Every
    // closure the body makes is made in that scope, and the numeral's
    // first cell holds every cell built after it.
    let counting = |rounds| {
        format!(
            "(λforce n f. (λs. s s) (λs n x. n x (λp. (λy. force y (s s p y)) (f x))) n) \
             (λv k. v k k) ({} (λp z s. s p) (λz s. z)) (λp. p (λa b. b) (λa b. a)) (λa b. a)",
            church(rounds)
        )
    };
    let short = peak_survivors(&counting(1_000));
    let long = peak_survivors(&counting(8_000));
    assert!(long < 40, "{long} objects survived at 8000 rounds");
    assert!(long <= short + 4, "{short} objects survived at 1000 rounds, {long} at 8000");
}

#[test]
fn a_record_written_out_in_place_keeps_nothing_of_the_one_it_replaces() {
    // `set t x = t (λv0 v1 v2 v3 f. f x v1 v2 v3)` sets the first field of
    // a record of four. The new record is made where the old one, `t`, and
    // its old first field are in scope, though it mentions neither. Run
    // strictly, each record would otherwise hold the one before it.
    let set = "(λt x. t (λv0 v1 v2 v3 f. f x v1 v2 v3))";
    let not = "(λp. p (λa b. b) (λa b. a))";
    let flip_first = format!("(λt. {set} t (t (λv0 v1 v2 v3. {not} v0)))");
    let force_first = "(λt k. t (λv0 v1 v2 v3. v0 k k))";
    let repeat_strict = "(λforce n f. n (λcontinue x. force x (continue (f x))) (λx. x))";
    let start = "(λf. f (λa b. a) (λa b. a) (λa b. a) (λa b. a))";
    let flipping =
        |rounds| format!("{repeat_strict} {force_first} {} {flip_first} {start}", church(rounds));
    let short = peak_survivors(&flipping(1_000));
    let long = peak_survivors(&flipping(8_000));
    assert!(long < 48, "{long} objects survived at 8000 rounds");
    assert!(long <= short + 4, "{short} objects survived at 1000 rounds, {long} at 8000");
}

#[test]
fn a_record_wider_than_the_exact_indices_keeps_nothing_of_the_one_it_replaces() {
    // The record of four above with seventy fields: the new record, made
    // where the old one and all its fields are in scope, finds `x` at
    // index seventy and the old record past it. A collector that keeps
    // every binding from some index on keeps every record ever made.
    const FIELDS: usize = 70;
    let fields: Vec<String> = (0..FIELDS).map(|field| format!("v{field}")).collect();
    let binders = fields.join(" ");
    let kept = fields[1..].join(" ");
    let set = format!("(λt x. t (λ{binders} f. f x {kept}))");
    let not = "(λp. p (λa b. b) (λa b. a))";
    let flip_first = format!("(λt. {set} t (t (λ{binders}. {not} v0)))");
    let force_first = format!("(λt k. t (λ{binders}. v0 k k))");
    let repeat_strict = "(λforce n f. n (λcontinue x. force x (continue (f x))) (λx. x))";
    let start = format!("(λf. f{})", " (λa b. a)".repeat(FIELDS));
    let flipping =
        |rounds| format!("{repeat_strict} {force_first} {} {flip_first} {start}", church(rounds));
    let short = peak_survivors(&flipping(500));
    let long = peak_survivors(&flipping(4_000));
    assert!(long < 4 * FIELDS, "{long} objects survived at 4000 rounds");
    assert!(long <= short + 4, "{short} objects survived at 500 rounds, {long} at 4000");
}

/// `(λr₀. (λr₁. … (λf. f r₀ r₁₀ r₂₀ …) d) … d) (λx. x)`, `bindings` deep,
/// with `d = r r` binding each result to the one before applied to itself:
/// a straight-line program whose results are named every tenth at its end.
fn chain(store: &mut TermStore, bindings: u32) -> TermId {
    let f = store.var(Index::ZERO);
    let mut tuple = f;
    for result in (0..bindings).step_by(10) {
        let named = store.var(Index::new(bindings - result));
        tuple = store.app(tuple, named);
    }
    let mut term = store.abs(tuple);
    let previous = store.var(Index::ZERO);
    let step = store.app(previous, previous);
    for _ in 1..bindings {
        let binder = store.abs(term);
        term = store.app(binder, step);
    }
    let identity = store.abs(previous);
    let binder = store.abs(term);
    store.app(binder, identity)
}

/// What the free-variable table holds after `chain(bindings)` is reduced
/// with a collection every few hundred objects, in bytes for each
/// instruction of the program.
fn table_bytes_an_instruction(bindings: u32) -> usize {
    let options = MachineOptions {
        share_closed_subterms: true,
        collection: CollectionPolicy {
            minimum_objects: 256,
            growth_factor: 2,
            young_objects: usize::MAX,
        },
    };
    let mut store = TermStore::new();
    let term = chain(&mut store, bindings);
    let mut machine = Machine::new(&store, term, options).unwrap();
    assert!(
        machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap().is_finished()
    );
    let metrics = machine.metrics();
    assert!(metrics.collections >= 5, "{metrics:?}");
    assert!(machine.free_variables.gone_into() > 0, "the chain's binders are gone into");
    machine.free_variables.bytes() / machine.code.len()
}

#[test]
fn the_free_variables_of_a_long_chain_of_bindings_take_memory_in_proportion_to_its_code() {
    // Below the binders of the chain every instruction is far, and each
    // binder's set of far indices skips the nine results between two the
    // tuple names: kept apart as runs, they would take memory with the
    // square of the chain, some four gigabytes at a hundred thousand.
    // The table keeps a few runs of an instruction at most, and goes into
    // the code for the others.
    let short = table_bytes_an_instruction(10_000);
    let long = table_bytes_an_instruction(100_000);
    assert!(long <= 64, "{long} bytes an instruction at a hundred thousand bindings");
    assert!(long <= short + 8, "{short} bytes an instruction at ten thousand, {long} at a hundred");
}
