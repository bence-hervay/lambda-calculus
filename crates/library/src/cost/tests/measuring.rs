//! How a measurement behaves: what it reports, what it leaves alone, and
//! what happens at each of its limits.

use lambda_reduce::{CollectionPolicy, MachineOptions, StepperMetrics};
use lambda_term::TermId;
use lambda_term::analysis::measure as measure_term;

use super::*;

const DEFAULT: Fuel = DEFAULT_FUEL;

fn library_with(source: &str) -> (Library, TermId) {
    let mut library = Library::new();
    let term = library.parse(source).expect("the test term parses");
    (library, term)
}

#[test]
fn a_measurement_reports_the_term_both_engines_and_the_result() {
    // (λn f x. f (n f x)) (λf x. f x): the successor of one.
    let (library, term) = library_with("(λn f x. f (n f x)) (λf x. f x)");
    let cost = measure(library.store(), term, DEFAULT).unwrap();
    assert_eq!(cost.term, measure_term(library.store(), term));
    assert_eq!(cost.machine.beta_steps, 3);
    assert!(cost.machine.instructions > cost.machine.beta_steps);
    let normal_order = cost.normal_order.measured().expect("three steps fit any limit");
    assert_eq!((normal_order.beta_steps, normal_order.substitutions), (3, 3));
    assert!(normal_order.nodes_created > 0);
    // λf x. f (f x) has seven nodes.
    assert_eq!(cost.result.tree_nodes, 7);
}

#[test]
fn measuring_leaves_the_store_as_it_was() {
    let mut bench = Bench::new();
    let term =
        Operation::Multiply.term(Numerals::Binary, 77, &mut bench.library, &bench.components);
    let nodes = bench.library.store().len();
    let cost = measure(bench.library.store(), term, DEFAULT).unwrap();
    assert!(cost.machine.beta_steps > 100);
    assert_eq!(bench.library.store().len(), nodes);
}

#[test]
fn a_normal_form_costs_nothing() {
    let (library, term) = library_with("λf x. f (f x)");
    let cost = measure(library.store(), term, DEFAULT).unwrap();
    assert_eq!(cost.machine.beta_steps, 0);
    assert_eq!(
        cost.normal_order,
        NormalOrderCost::Measured(StepperMetrics::default()),
        "no step, no substitution, no node"
    );
    assert_eq!(cost.result, cost.term);
    // Nor does it need fuel.
    assert!(measure(library.store(), term, Fuel::steps(0)).is_ok());
}

#[test]
fn a_term_without_a_normal_form_exhausts_the_fuel_of_the_machine() {
    let (library, omega) = library_with("(λx. x x) (λx. x x)");
    let fuel = Fuel::steps(300);
    let error = measure(library.store(), omega, fuel).unwrap_err();
    assert_eq!(error, CostError::OutOfFuel { fuel });
    assert_eq!(error.to_string(), "no normal form within 300 beta-steps");
    // Without the stepper as well.
    let machine_only = measure_with(library.store(), omega, fuel, MeasureOptions::MACHINE_ONLY);
    assert_eq!(machine_only, Err(error));
}

#[test]
fn the_fuel_of_the_machine_is_exact() {
    let (library, term) = library_with("(λn f x. f (n f x)) (λf x. f x)");
    let options = MeasureOptions::MACHINE_ONLY;
    assert!(measure_with(library.store(), term, Fuel::steps(3), options).is_ok());
    assert_eq!(
        measure_with(library.store(), term, Fuel::steps(2), options),
        Err(CostError::OutOfFuel { fuel: Fuel::steps(2) })
    );
}

#[test]
fn a_workload_beyond_the_limits_of_normal_order_is_measured_on_the_machine_and_says_why() {
    let mut bench = Bench::new();
    let fuel = Fuel::steps(100_000);
    let within = |fuel: Fuel, nodes: NodeLimit| MeasureOptions {
        normal_order: NormalOrder::Within { fuel, nodes },
        ..MeasureOptions::DEFAULT
    };
    let mut compare = |options: MeasureOptions| {
        bench.measure(Operation::Compare, Numerals::Church, 12, fuel, options)
    };
    let generous = within(Fuel::steps(5_000), NodeLimit::nodes(100_000));
    let full = compare(generous);
    let steps = full.normal_order.measured().expect("the limits are generous").beta_steps;
    assert!(steps > 100);

    // Exactly enough steps, and one too few.
    assert_eq!(compare(within(Fuel::steps(steps), NodeLimit::nodes(100_000))), full);
    let short = Fuel::steps(steps - 1);
    let partial = compare(within(short, NodeLimit::nodes(100_000)));
    assert_eq!(partial.normal_order, NormalOrderCost::OutOfFuel { fuel: short });
    assert_eq!(partial.normal_order.measured(), None);
    assert_eq!((partial.machine, partial.result), (full.machine, full.result));

    // Enough steps, but too little room for the intermediate terms.
    let cramped = NodeLimit::nodes(10);
    let crowded = compare(within(Fuel::steps(5_000), cramped));
    assert_eq!(crowded.normal_order, NormalOrderCost::TooLarge { limit: cramped });
    assert_eq!((crowded.machine, crowded.result), (full.machine, full.result));

    // No stepper at all.
    let skipped = compare(MeasureOptions::MACHINE_ONLY);
    assert_eq!(skipped.normal_order, NormalOrderCost::Skipped);
    assert_eq!((skipped.machine, skipped.result), (full.machine, full.result));
    // And no limit but the steps.
    let unlimited = compare(within(Fuel::steps(steps), NodeLimit::UNLIMITED));
    assert_eq!(unlimited, full);
}

#[test]
fn the_older_shape_of_a_cost_drops_the_reason_normal_order_is_missing() {
    let (library, term) = library_with("(λn f x. f (n f x)) (λf x. f x)");
    let measured = measure(library.store(), term, DEFAULT).unwrap();
    let cost = Cost::from(measured);
    assert_eq!(
        (cost.term, cost.machine, cost.result),
        (measured.term, measured.machine, measured.result)
    );
    assert_eq!(cost.normal_order, measured.normal_order.measured());
    assert!(cost.normal_order.is_some());
    let skipped =
        measure_with(library.store(), term, DEFAULT, MeasureOptions::MACHINE_ONLY).unwrap();
    assert_eq!(Cost::from(skipped).normal_order, None);
    for missing in [
        NormalOrderCost::Skipped,
        NormalOrderCost::OutOfFuel { fuel: Fuel::steps(1) },
        NormalOrderCost::TooLarge { limit: NodeLimit::nodes(1) },
    ] {
        assert_eq!(missing.measured(), None);
    }
}

#[test]
fn the_options_of_the_machine_reach_the_machine() {
    // A closed argument used twice: a machine that shares closed subterms
    // evaluates it once.
    let (library, term) =
        library_with("(λn. n (n (λx. x))) ((λa b. b) (λx. x x) (λf x. f (f (f x))))");
    let options = |machine: MachineOptions| MeasureOptions { machine, ..MeasureOptions::DEFAULT };
    let shared = measure(library.store(), term, DEFAULT).unwrap();
    let default = measure_with(library.store(), term, DEFAULT, MeasureOptions::DEFAULT).unwrap();
    assert_eq!(default, shared, "`measure` uses the default options");
    let unshared = MachineOptions { share_closed_subterms: false, ..MachineOptions::DEFAULT };
    let copied = measure_with(library.store(), term, DEFAULT, options(unshared)).unwrap();
    assert_eq!(copied.result, shared.result);
    assert_eq!(copied.normal_order, shared.normal_order, "the stepper is not the machine");
    assert_ne!(copied.machine, shared.machine, "the option made a difference");
    // When the machine collects garbage changes none of the counts.
    let stressed =
        MachineOptions { collection: CollectionPolicy::STRESS, ..MachineOptions::DEFAULT };
    let collected = measure_with(library.store(), term, DEFAULT, options(stressed)).unwrap();
    assert_eq!(
        (collected.machine.beta_steps, collected.machine.instructions),
        (shared.machine.beta_steps, shared.machine.instructions)
    );
    assert_eq!(collected.machine.thunks_created, shared.machine.thunks_created);
}

#[test]
fn the_defaults_let_the_machine_go_much_further_than_the_stepper() {
    let NormalOrder::Within { fuel, nodes } = NormalOrder::DEFAULT else {
        panic!("normal order is measured by default");
    };
    assert_eq!(MeasureOptions::default(), MeasureOptions::DEFAULT);
    assert_eq!(MeasureOptions::DEFAULT.normal_order, NormalOrder::default());
    assert_eq!(MeasureOptions::DEFAULT.machine, MachineOptions::DEFAULT);
    assert_eq!(MeasureOptions::MACHINE_ONLY.normal_order, NormalOrder::Skipped);
    assert!(DEFAULT_FUEL.get() >= 100 * fuel.get());
    assert_eq!(nodes, NodeLimit::DEFAULT);
    assert_eq!(NodeLimit::default().get(), 500_000);
    assert_eq!(NodeLimit::nodes(7).get(), 7);
    assert!(NodeLimit::UNLIMITED > NodeLimit::DEFAULT);
}

#[test]
fn the_bundle_of_limits_says_the_same_as_fuel_and_options() {
    let budget = Budget::default();
    assert_eq!(budget, Budget::DEFAULT);
    assert_eq!(budget.options(), (DEFAULT_FUEL, MeasureOptions::DEFAULT));
    let skipping = Budget { normal_order: Fuel::steps(0), ..budget };
    assert_eq!(skipping.options(), (DEFAULT_FUEL, MeasureOptions::MACHINE_ONLY));
    let other =
        Budget { machine: Fuel::steps(9), normal_order: Fuel::steps(4), normal_order_nodes: 77 };
    let (fuel, options) = other.options();
    assert_eq!(fuel, Fuel::steps(9));
    assert_eq!(
        options.normal_order,
        NormalOrder::Within { fuel: Fuel::steps(4), nodes: NodeLimit::nodes(77) }
    );
}

#[test]
fn a_disagreement_of_the_engines_shows_both_normal_forms() {
    let error = CostError::EnginesDisagree {
        machine: "λa b. a".to_owned(),
        normal_order: "λa b. b".to_owned(),
    };
    assert_eq!(
        error.to_string(),
        "the machine and the stepper reached different normal forms: λa b. a on the machine, \
         λa b. b in normal order"
    );
}
