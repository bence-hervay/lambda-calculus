use lambda_syntax::named;
use lambda_term::{TermId, TermStore};

use super::{CollectionPolicy, Machine, MachineConfig, Normalizer, normalize};
use crate::fuel::Fuel;
use crate::reduction::{Outcome, Reducer};

const IDENTITY: &str = "(λx. x)";
const OMEGA: &str = "((λx. x x) (λx. x x))";

/// Every combination of settings; results must never depend on them.
fn configurations() -> [MachineConfig; 4] {
    let relaxed = CollectionPolicy::default();
    let stress = CollectionPolicy::STRESS;
    [
        MachineConfig { share_closed_subterms: true, collection: relaxed },
        MachineConfig { share_closed_subterms: false, collection: relaxed },
        MachineConfig { share_closed_subterms: true, collection: stress },
        MachineConfig { share_closed_subterms: false, collection: stress },
    ]
}

fn parse(store: &mut TermStore, source: &str) -> TermId {
    let options = named::ParseOptions { free_variables: &["p", "q"], ..Default::default() };
    named::parse_with(source, store, &options).unwrap_or_else(|error| {
        panic!("test term does not parse:\n{}", error.render(source));
    })
}

/// Normalises `source` under every configuration and checks the result.
#[track_caller]
fn assert_normalizes(source: &str, expected: &str) {
    for config in configurations() {
        let mut store = TermStore::new();
        let term = parse(&mut store, source);
        let expected_term = parse(&mut store, expected);
        let reduction = Normalizer { config }.reduce(&mut store, term, Fuel::steps(1_000_000));
        assert_eq!(reduction.outcome, Outcome::Finished, "{source} under {config:?}");
        assert_eq!(
            named::print(&store, reduction.term),
            named::print(&store, expected_term),
            "{source} under {config:?}"
        );
        assert!(store.is_normal(reduction.term));
    }
}

fn church(number: u32) -> String {
    format!("(λf x. {}x{})", "f (".repeat(number as usize), ")".repeat(number as usize))
}

mod results {
    use super::*;

    #[test]
    fn values_are_their_own_normal_forms() {
        assert_normalizes("λx. x", "λx. x");
        assert_normalizes("λx y. x", "λx y. x");
        assert_normalizes("λf x. f (f x)", "λf x. f (f x)");
    }

    #[test]
    fn redexes_are_contracted_wherever_they_are() {
        assert_normalizes("(λx. x) (λy. y)", "λy. y");
        assert_normalizes("λz. (λx. x) z", "λz. z");
        assert_normalizes("λz. z ((λx. x) z)", "λz. z z");
        assert_normalizes("λz. (λx. λy. x) z", "λz y. z");
        assert_normalizes("(λx y z. x z (y z)) (λx y. x) (λx y. x)", "λz. z");
    }

    #[test]
    fn an_unused_diverging_argument_is_never_evaluated() {
        assert_normalizes(&format!("(λx y. y) {OMEGA}"), "λy. y");
        assert_normalizes(&format!("(λx. λy. y) {OMEGA} {IDENTITY}"), "λx. x");
    }

    #[test]
    fn free_variables_pass_through_unchanged() {
        assert_normalizes("p", "p");
        assert_normalizes("p q", "p q");
        assert_normalizes("(λx. x q) p", "p q");
        assert_normalizes("(λx. λy. x y p) q", "λy. q y p");
        assert_normalizes("p ((λx. x) q) (λz. (λx. x) (q z))", "p q (λz. q z)");
    }

    #[test]
    fn variables_bound_at_different_depths_are_renumbered_correctly() {
        // The same shared argument lands under zero, one and two extra binders.
        assert_normalizes(
            "λa. (λx. a x (λb. x) (λb c. x)) (a a)",
            "λa. a (a a) (λb. a a) (λb c. a a)",
        );
        assert_normalizes(
            "λa. (λx. λb. b x (λc. c x)) (λd. a d)",
            "λa b. b (λd. a d) (λc. c (λd. a d))",
        );
    }

    #[test]
    fn church_arithmetic_computes() {
        let add = "(λm n f x. m f (n f x))";
        let multiply = "(λm n f. m (n f))";
        let power = "(λm n. n m)";
        assert_normalizes(&format!("{add} {} {}", church(2), church(3)), &church(5));
        assert_normalizes(&format!("{multiply} {} {}", church(3), church(4)), &church(12));
        assert_normalizes(&format!("{power} {} {}", church(2), church(5)), &church(32));
        assert_normalizes(&format!("{add} {} {}", church(0), church(0)), &church(0));
    }

    #[test]
    fn recursion_through_a_fixed_point_combinator_terminates_when_the_function_does() {
        let y = "(λf. (λx. f (x x)) (λx. f (x x)))";
        let is_zero = "(λn. n (λx. λa b. b) (λa b. a))";
        let predecessor = "(λn f x. n (λg h. h (g f)) (λu. x) (λu. u))";
        let multiply = "(λm n f. m (n f))";
        // factorial n = if n = 0 then 1 else n * factorial (n - 1)
        let factorial = format!(
            "({y} (λself n. {is_zero} n {one} ({multiply} n (self ({predecessor} n)))))",
            one = church(1)
        );
        assert_normalizes(&format!("{factorial} {}", church(4)), &church(24));
    }
}

mod cost {
    use super::*;

    fn beta_steps(source: &str, share_closed_subterms: bool) -> u64 {
        let mut store = TermStore::new();
        let term = parse(&mut store, source);
        let config = MachineConfig { share_closed_subterms, ..MachineConfig::default() };
        let reduction = Normalizer { config }.reduce(&mut store, term, Fuel::steps(1_000_000));
        assert_eq!(reduction.outcome, Outcome::Finished);
        reduction.metrics.beta_steps
    }

    #[test]
    fn a_shared_argument_is_evaluated_once() {
        // Normal order needs four steps here, because it copies `I I`.
        let source = format!("(λx. x x) ({IDENTITY} {IDENTITY})");
        assert_eq!(beta_steps(&source, false), 3);
        assert_eq!(beta_steps(&source, true), 3);
    }

    #[test]
    fn an_argument_used_many_times_still_costs_one_evaluation() {
        let expensive = format!("({} {})", church(8), church(2));
        let once = beta_steps(&format!("(λx. p x) {expensive}"), false);
        let four_times = beta_steps(&format!("(λx. p x x x x) {expensive}"), false);
        assert_eq!(once, four_times);
    }

    #[test]
    fn closed_subterms_are_shared_only_when_asked() {
        // The same closed computation appears twice, not passed as an argument.
        let closed = format!("({IDENTITY} {IDENTITY} {IDENTITY})");
        let source = format!("λz. z {closed} {closed}");
        assert_eq!(beta_steps(&source, false), 4);
        assert_eq!(beta_steps(&source, true), 2);
    }

    #[test]
    fn a_closed_subterm_inside_a_loop_is_computed_once() {
        // `sixteen` is rebuilt on each of the eight iterations unless shared.
        let sixteen = format!("({} {})", church(4), church(2));
        let source = format!("{} (λacc. {sixteen} p acc) q", church(8));
        let plain = beta_steps(&source, false);
        let shared = beta_steps(&source, true);
        assert!(shared < plain, "sharing must save work: {shared} vs {plain}");
    }

    #[test]
    fn a_normal_form_shared_under_binders_is_read_back_once() {
        // The body normalises `x` at two different depths; the second time
        // must reuse the first result rather than recompute it.
        let mut store = TermStore::new();
        let work = format!("({} (λw. w) a)", church(64));
        let term = parse(&mut store, &format!("λa. (λx. p x (λb. x)) {work}"));
        let reduction = normalize(&mut store, term, Fuel::UNLIMITED);
        let expected = parse(&mut store, "λa. p a (λb. a)");
        assert_eq!(reduction.term, expected);
        assert!(reduction.metrics.beta_steps < 80, "{:?}", reduction.metrics);
    }

    #[test]
    fn metrics_describe_the_run() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &format!("(λx. x x) ({IDENTITY} {IDENTITY})"));
        let config = MachineConfig { share_closed_subterms: false, ..MachineConfig::default() };
        let reduction = Normalizer { config }.reduce(&mut store, term, Fuel::UNLIMITED);
        let metrics = reduction.metrics;
        assert_eq!(metrics.beta_steps, 3);
        assert_eq!(metrics.thunks_created, 1, "only `I I` needs suspending");
        assert_eq!(metrics.thunks_forced, 1);
        assert!(metrics.instructions >= metrics.beta_steps);
        assert_eq!(metrics.collections, 0);
    }
}

mod limits {
    use super::*;

    #[test]
    fn a_diverging_term_runs_out_of_fuel_under_every_configuration() {
        for config in configurations() {
            let mut store = TermStore::new();
            let term = parse(&mut store, OMEGA);
            let reduction = Normalizer { config }.reduce(&mut store, term, Fuel::steps(10_000));
            assert_eq!(reduction.outcome, Outcome::OutOfFuel);
            assert_eq!(reduction.metrics.beta_steps, 10_000);
            assert_eq!(reduction.finished(), None);
            assert_eq!(reduction.term, term, "omega reduces to itself");
        }
    }

    #[test]
    fn fuel_is_counted_exactly() {
        let source = format!("(λx. x x) ({IDENTITY} {IDENTITY})");
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        assert_eq!(normalize(&mut store, term, Fuel::steps(2)).outcome, Outcome::OutOfFuel);
        assert_eq!(normalize(&mut store, term, Fuel::steps(3)).outcome, Outcome::Finished);
    }

    #[test]
    fn zero_fuel_suffices_for_a_normal_form() {
        let mut store = TermStore::new();
        let term = parse(&mut store, "λf x. f (f x)");
        let reduction = normalize(&mut store, term, Fuel::steps(0));
        assert_eq!(reduction.finished(), Some(term));
        assert_eq!(reduction.metrics.beta_steps, 0);
    }

    #[test]
    fn a_paused_machine_resumes_where_it_stopped() {
        let multiply = "(λm n f. m (n f))";
        let source = format!("{multiply} {} {}", church(6), church(7));
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        let whole = normalize(&mut store, term, Fuel::UNLIMITED);

        let mut machine = Machine::new(&store, term, MachineConfig::default());
        let mut pauses = 0;
        while machine.run(&mut store, Fuel::steps(1)) == Outcome::OutOfFuel {
            assert_eq!(machine.result(), None);
            pauses += 1;
        }
        assert_eq!(machine.result(), Some(whole.term));
        assert_eq!(machine.metrics().beta_steps, whole.metrics.beta_steps);
        assert_eq!(pauses + 1, whole.metrics.beta_steps, "the last step runs to the end");
        assert_eq!(
            machine.run(&mut store, Fuel::steps(5)),
            Outcome::Finished,
            "running again is harmless"
        );
    }
}

mod free_variables {
    use lambda_term::Index;

    use super::*;

    #[test]
    #[should_panic(expected = "at most 2^29 binders")]
    fn a_free_depth_beyond_the_numbering_is_refused_before_anything_is_allocated() {
        // One node. Without the check the machine would set out to
        // represent each of the 2^31 - 1 binders the variable reaches past.
        let mut store = TermStore::new();
        let term = store.var(Index::MAX);
        let _ = Machine::new(&store, term, MachineConfig::default());
    }

    #[test]
    #[should_panic(expected = "at most 2^29 binders")]
    fn the_first_free_depth_that_does_not_fit_is_refused() {
        let mut store = TermStore::new();
        let term = store.var(Index::new((1 << 29) - 1));
        let _ = Machine::new(&store, term, MachineConfig::default());
    }

    #[test]
    fn free_variables_far_apart_keep_their_indices() {
        let mut store = TermStore::new();
        let near = store.var(Index::new(3));
        let far = store.var(Index::new(70_000));
        let variable = store.var(Index::ZERO);
        let identity = store.abs(variable);
        // (λx. x) far near → far near
        let applied = store.app(identity, far);
        let term = store.app(applied, near);
        let expected = store.app(far, near);
        for config in configurations() {
            let reduction = Normalizer { config }.reduce(&mut store, term, Fuel::steps(5));
            assert_eq!(reduction.finished(), Some(expected), "{config:?}");
        }
    }
}

mod pauses {
    use super::*;

    #[test]
    fn an_instruction_the_fuel_did_not_reach_is_not_counted() {
        // I I: five instructions, the second of which is the beta-step.
        let mut store = TermStore::new();
        let term = parse(&mut store, &format!("{IDENTITY} {IDENTITY}"));
        let whole = normalize(&mut store, term, Fuel::UNLIMITED);

        let mut machine = Machine::new(&store, term, MachineConfig::default());
        assert_eq!(machine.run(&mut store, Fuel::steps(0)), Outcome::OutOfFuel);
        let at_the_pause = machine.metrics().instructions;
        // Standing in front of the step any number of times changes nothing.
        assert_eq!(machine.run(&mut store, Fuel::steps(0)), Outcome::OutOfFuel);
        assert_eq!(machine.metrics().instructions, at_the_pause);
        assert_eq!(machine.run(&mut store, Fuel::steps(1)), Outcome::Finished);
        assert_eq!(machine.metrics().instructions, whole.metrics.instructions);
    }

    #[test]
    fn pausing_changes_no_metric_of_the_work_done() {
        let multiply = "(λm n f. m (n f))";
        let sources = [
            format!("{multiply} {} {}", church(4), church(5)),
            format!("λz. {} (λx. z x) ({IDENTITY} z)", church(3)),
            format!("(λx. x x p) ({IDENTITY} {IDENTITY}) q"),
        ];
        for config in configurations() {
            for source in &sources {
                let mut store = TermStore::new();
                let term = parse(&mut store, source);
                let whole = Normalizer { config }.reduce(&mut store, term, Fuel::UNLIMITED);
                for slice in 1..4 {
                    let mut machine = Machine::new(&store, term, config);
                    while machine.run(&mut store, Fuel::steps(slice)) == Outcome::OutOfFuel {}
                    let paused = machine.metrics();
                    assert_eq!(machine.result(), Some(whole.term));
                    assert_eq!(paused.beta_steps, whole.metrics.beta_steps);
                    assert_eq!(paused.instructions, whole.metrics.instructions, "{source}");
                    assert_eq!(paused.thunks_created, whole.metrics.thunks_created);
                    assert_eq!(paused.thunks_forced, whole.metrics.thunks_forced);
                }
            }
        }
    }
}

mod memory {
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
        let config = MachineConfig {
            share_closed_subterms: true,
            collection: CollectionPolicy { minimum_objects: 64, growth_factor: 2 },
        };
        let mut machine = Machine::new(&store, term, config);
        assert_eq!(machine.run(&mut store, Fuel::UNLIMITED), Outcome::Finished);
        assert_eq!(named::print(&store, machine.result().unwrap()), "λa b. a");

        let metrics = machine.metrics();
        assert!(metrics.beta_steps > 6_000, "{metrics:?}");
        assert!(metrics.collections > 10, "{metrics:?}");
        assert!(metrics.peak_live_objects < 64, "live data must not grow: {metrics:?}");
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
        let config = MachineConfig {
            share_closed_subterms: true,
            collection: CollectionPolicy { minimum_objects: 64, growth_factor: 2 },
        };
        // What the collections of a run looked at, the collections, and the
        // size of the program.
        let traced = |entries: u32| {
            let mut store = TermStore::new();
            let term = parse(&mut store, &loop_beside_a_table(2_000, entries));
            let mut machine = Machine::new(&store, term, config);
            assert_eq!(machine.run(&mut store, Fuel::UNLIMITED), Outcome::Finished);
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
    fn work(source: &str, config: MachineConfig) -> (u64, u64, u64, u64) {
        let mut store = TermStore::new();
        let term = parse(&mut store, source);
        let reduction = Normalizer { config }.reduce(&mut store, term, Fuel::UNLIMITED);
        assert_eq!(reduction.outcome, Outcome::Finished, "{source} under {config:?}");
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
                MachineConfig { share_closed_subterms, collection: CollectionPolicy::default() };
            let stressed =
                MachineConfig { share_closed_subterms, collection: CollectionPolicy::STRESS };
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
        let relaxed = MachineConfig::default();
        let stressed = MachineConfig { collection: CollectionPolicy::STRESS, ..relaxed };
        let once = work(&format!("p {constant}"), relaxed).0;
        assert!(once > 20, "the constant costs {once} beta-steps");
        assert!(work(&source, relaxed).0 < 2 * once, "the constant is normalised once");
        assert_eq!(work(&source, stressed), work(&source, relaxed));
    }

    #[test]
    fn tail_calls_through_thunks_do_not_grow_the_stack() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &flipping_loop(1_000));
        let mut machine = Machine::new(&store, term, MachineConfig::default());
        let mut deepest = 0;
        while machine.run(&mut store, Fuel::steps(50)) == Outcome::OutOfFuel {
            deepest = deepest.max(machine.stack.len());
        }
        assert!(deepest < 16, "stack reached {deepest} frames");
    }

    #[test]
    fn results_do_not_depend_on_when_collection_happens() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &flipping_loop(37));
        let expected = normalize(&mut store, term, Fuel::UNLIMITED);
        for minimum_objects in [0, 1, 2, 3, 5, 8, 13, 100] {
            let collection = CollectionPolicy { minimum_objects, growth_factor: 2 };
            let config = MachineConfig { share_closed_subterms: true, collection };
            let reduction = Normalizer { config }.reduce(&mut store, term, Fuel::UNLIMITED);
            assert_eq!(reduction.term, expected.term);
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
                let reduction = normalize(&mut store, term, Fuel::UNLIMITED);
                assert_eq!(reduction.outcome, Outcome::Finished);
                let height = lambda_term::analysis::measure(&store, reduction.term).height;
                assert_eq!(height, 65_536 + 2);
            })
            .unwrap()
            .join()
            .unwrap();
    }
}

mod snapshots {
    use super::*;

    #[test]
    fn before_the_first_step_the_snapshot_is_the_term_itself() {
        let sources = [
            "λx. x".to_owned(),
            format!("(λx. x x) ({IDENTITY} {IDENTITY})"),
            format!("λz. z ({IDENTITY} z) (λw. {IDENTITY} {IDENTITY} w)"),
            "p (λx. q x) ((λy. y) q)".to_owned(),
            OMEGA.to_owned(),
        ];
        for config in configurations() {
            for source in &sources {
                let mut store = TermStore::new();
                let term = parse(&mut store, source);
                let mut machine = Machine::new(&store, term, config);
                assert_eq!(machine.snapshot(&mut store), term, "{source} under {config:?}");
            }
        }
    }

    #[test]
    fn after_the_last_step_the_snapshot_is_the_normal_form() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &format!("{} {}", church(3), church(2)));
        let mut machine = Machine::new(&store, term, MachineConfig::default());
        assert_eq!(machine.run(&mut store, Fuel::UNLIMITED), Outcome::Finished);
        let result = machine.result().unwrap();
        assert_eq!(machine.snapshot(&mut store), result);
    }

    #[test]
    fn every_intermediate_snapshot_is_a_term_with_the_same_normal_form() {
        let add = "(λm n f x. m f (n f x))";
        let multiply = "(λm n f. m (n f))";
        let source = format!("λz. {add} ({multiply} {} {}) {} z", church(3), church(2), church(1));
        for config in configurations() {
            let mut store = TermStore::new();
            let term = parse(&mut store, &source);
            let expected = normalize(&mut store, term, Fuel::UNLIMITED).term;

            let mut machine = Machine::new(&store, term, config);
            let mut snapshots = 0;
            loop {
                let snapshot = machine.snapshot(&mut store);
                let from_snapshot = normalize(&mut store, snapshot, Fuel::UNLIMITED);
                assert_eq!(from_snapshot.term, expected, "snapshot {snapshots} under {config:?}");
                snapshots += 1;
                if machine.run(&mut store, Fuel::steps(1)) == Outcome::Finished {
                    break;
                }
            }
            assert!(snapshots > 10);
            assert_eq!(machine.result(), Some(expected));
        }
    }

    #[test]
    fn taking_a_snapshot_does_not_disturb_the_run() {
        let source = format!("{} {}", church(5), church(2));
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        let undisturbed = normalize(&mut store, term, Fuel::UNLIMITED);

        let mut machine = Machine::new(&store, term, MachineConfig::default());
        while machine.run(&mut store, Fuel::steps(3)) == Outcome::OutOfFuel {
            machine.snapshot(&mut store);
            machine.snapshot(&mut store);
        }
        assert_eq!(machine.result(), Some(undisturbed.term));
        assert_eq!(machine.metrics().beta_steps, undisturbed.metrics.beta_steps);
        assert_eq!(machine.metrics().thunks_created, undisturbed.metrics.thunks_created);
    }

    /// A term that binds `x` to a closure and stops, after two steps, in
    /// front of `uses` nested abstractions that each mention `x` once:
    ///
    /// ```text
    /// (λc. (λx. (λy. λa. a x (λa. a x (… y))) c) (λz. z c c … c)) I
    /// ```
    ///
    /// The closure's code is open, because it mentions `c`, but the term it
    /// stands for is closed, because `c` is the identity: it is the same
    /// term at every depth it is used at.
    fn closure_used_at_many_depths(uses: usize, closure_size: usize) -> String {
        let nest = format!("{}y{}", "(λa. a x ".repeat(uses), ")".repeat(uses));
        let closure = format!("(λz. z{})", " c".repeat(closure_size));
        format!("(λc. (λx. (λy. {nest}) c) {closure}) {IDENTITY}")
    }

    #[test]
    fn a_closure_used_at_many_depths_is_decoded_once() {
        use crate::stepper::{Stepper, Strategy};

        let source = closure_used_at_many_depths(100, 400);
        for config in configurations() {
            let mut store = TermStore::new();
            let term = parse(&mut store, &source);
            let size = lambda_term::analysis::measure(&store, term).distinct_nodes as u64;
            // The machine's first two steps are normal order's first two.
            let expected =
                Stepper::new(Strategy::NormalOrder).reduce(&mut store, term, Fuel::steps(2)).term;

            let mut machine = Machine::new(&store, term, config);
            assert_eq!(machine.run(&mut store, Fuel::steps(2)), Outcome::OutOfFuel);
            let (snapshot, effort) = machine.snapshot_with_effort(&mut store);
            assert_eq!(snapshot, expected, "{config:?}");
            // Decoding the closure anew for each of its hundred uses would
            // cost a hundred times the size of the term.
            assert!(
                effort <= 8 * size,
                "decoding a state of a term of {size} nodes took {effort} tasks under {config:?}"
            );
        }
    }

    #[test]
    fn the_cost_of_a_snapshot_does_not_grow_with_the_depth_of_the_uses() {
        let effort = |uses: usize| {
            let mut store = TermStore::new();
            let term = parse(&mut store, &closure_used_at_many_depths(uses, 300));
            let mut machine = Machine::new(&store, term, MachineConfig::default());
            assert_eq!(machine.run(&mut store, Fuel::steps(2)), Outcome::OutOfFuel);
            machine.snapshot_with_effort(&mut store).1
        };
        let (few, many) = (effort(10), effort(110));
        // A hundred more uses are a hundred more small pieces of term to
        // decode, not a hundred more copies of the closure.
        assert!(many - few <= 100 * 30, "{few} tasks for 10 uses, {many} for 110");
    }

    #[test]
    fn a_snapshot_of_a_diverging_term_is_still_a_term() {
        let mut store = TermStore::new();
        // Grows forever: (λx. x x p) (λx. x x p).
        let term = parse(&mut store, "(λx. x x p) (λx. x x p)");
        let mut machine = Machine::new(&store, term, MachineConfig::default());
        assert_eq!(machine.run(&mut store, Fuel::steps(3)), Outcome::OutOfFuel);
        let snapshot = machine.snapshot(&mut store);
        let expected = parse(&mut store, "(λx. x x p) (λx. x x p) p p p");
        assert_eq!(snapshot, expected);
    }
}
