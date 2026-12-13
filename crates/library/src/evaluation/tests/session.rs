//! A staged evaluator reducing in one session: what it enters, what it
//! holds and for how long, and what each application records of it.

use std::borrow::Cow;

use lambda_reduce::{
    CollectionPolicy, CompactionPolicy, Fuel, MachineOptions, SessionOptions, SessionSize,
};

use super::super::{
    Application, Arguments, Component, Evaluator, Held, HeldName, Kept, Lifetime, Observer, Output,
    Passed, Passing, Passings, Rows, SharedValue, Stage, Staged, StagedError, TermCell, native,
};
use super::{Apply, Dot, SharedApply, SharedDot, always, integers};
use crate::StandardLibrary;
use crate::components::data::matrix::RowApply;
use crate::components::model::llama::{Multiplier, WeightMatrix};
use crate::library::NormalizeError;
use crate::number::{Integer, Natural};

/// Every application finished, in order.
#[derive(Default)]
struct Applications(Vec<Application>);

impl Observer for Applications {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        self.0.push(*application);
    }
}

/// A matrix of three rows held by name.
fn held_matrix() -> Held<WeightMatrix> {
    let multiplier = |m: u64, s: u64| Multiplier { multiplier: Natural::from(m), shift: s };
    let rows = vec![integers(&[1, 2, -3]), integers(&[0, 4, 5]), integers(&[-6, 0, 7])];
    let multipliers = vec![multiplier(3, 1), multiplier(1, 0), multiplier(181, 7)];
    Held::new(HeldName::new("m"), WeightMatrix::new(rows, multipliers).unwrap())
}

#[test]
fn a_held_matrix_applied_again_finds_what_its_first_application_forced() {
    // The first application stands for its term alone, and counts what a
    // machine made for that term counts; the second shares the matrix's
    // root, and what the first forced of it, and takes fewer beta-steps.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let matrix = held_matrix();
    let x = integers(&[5, -6, 7]);
    let fuel = Fuel::steps(1_000_000);
    let mut staged =
        Staged::with_observer(&mut library, always(Stage::Reduce), Applications::default(), fuel);
    let first = staged.apply::<Apply>((&matrix, &x)).expect("a product");
    let second = staged.apply::<Apply>((&matrix, &x)).expect("a product");
    assert_eq!((&first, &second), (&native::<Apply>((&matrix, &x)), &first));
    let session = *staged.session_metrics();
    let applications = staged.into_observer().0;
    let reductions: Vec<_> = applications.iter().filter_map(|done| done.reduction).collect();
    assert_eq!(reductions.len(), 2);
    assert!(reductions[1].beta_steps < reductions[0].beta_steps, "{reductions:?}");
    assert_eq!(session.beta_steps, reductions[0].beta_steps + reductions[1].beta_steps);
    let function = library.lookup(Apply::NAME).expect("the model family");
    let terms =
        <<Apply as Component>::Arguments as Arguments>::encode(&(&matrix, &x), &mut library);
    let applied = library.store_mut().app_many(function, terms);
    let fresh = library.normalize(applied, fuel).expect("a normal form");
    assert_eq!(reductions[0].beta_steps, fresh.metrics.beta_steps);
}

#[test]
fn an_application_records_which_argument_was_entered_and_which_was_a_held_root() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let matrix = held_matrix();
    let x = integers(&[5, -6, 7]);
    let mut staged = Staged::with_observer(
        &mut library,
        always(Stage::Compare),
        Applications::default(),
        Fuel::steps(1_000_000),
    );
    let _ = staged.apply::<Apply>((&matrix, &x)).expect("a product");
    let _ = staged.apply::<Dot>((&x, &x)).expect("a dot product");
    let passings: Vec<_> =
        staged.into_observer().0.iter().map(|done| done.passings.expect("reduced")).collect();
    assert_eq!(
        passings,
        [
            Passings::new(&[Passing::Root, Passing::Entered]),
            Passings::new(&[Passing::Entered, Passing::Entered])
        ]
    );
    assert_eq!(passings[0].get(0), Some(Passing::Root));
    assert_eq!((passings[0].len(), passings[0].get(2)), (2, None));
}

#[test]
fn a_native_application_records_no_passings() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let x = integers(&[5, -6, 7]);
    let mut staged = Staged::with_observer(
        &mut library,
        always(Stage::Native),
        Applications::default(),
        Fuel::steps(1_000),
    );
    let _ = staged.apply::<Dot>((&x, &x)).expect("a dot product");
    assert_eq!(staged.into_observer().0[0].passings, None);
}

#[test]
fn a_value_passed_to_many_applications_is_one_root_until_the_cell_that_holds_it_is_dropped() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let matrix = held_matrix();
    let x = integers(&[5, -6, 7]);
    let policy = |component: &super::ComponentIdentity| match component.name {
        "model_llama_apply" => Stage::Descend,
        _ => Stage::Reduce,
    };
    let mut staged =
        Staged::with_observer(&mut library, policy, Applications::default(), Fuel::steps(100_000));
    let product = staged.apply::<SharedApply>((&matrix, &x)).expect("a product");
    assert_eq!(product, native::<Apply>((&matrix, &x)));
    // The rows are held for the session; the vector and its preparation,
    // passed to every row as one root, are given up once the product that
    // holds their cell is done, before the step is.
    assert_eq!(staged.roots_held_for_the_step(), 0);
    let again = staged.apply::<SharedApply>((&matrix, &x)).expect("a product");
    assert_eq!((again, staged.roots_held_for_the_step()), (product, 0));
    let dots: Vec<Passings> = staged
        .into_observer()
        .0
        .iter()
        .filter(|done| done.component.name == RowApply::NAME)
        .map(|done| done.passings.expect("reduced"))
        .collect();
    // Every row is made with its definition at the first product and
    // found at the second; each product's first row makes the vector's
    // preparation, the rest find it.
    let (made, root) = (Passing::Made, Passing::Root);
    let passings =
        [[made, made], [made, root], [made, root], [root, made], [root, root], [root, root]];
    assert_eq!(dots, passings.map(|passing| Passings::new(&passing)));
}

#[test]
fn a_row_of_a_held_matrix_and_an_entry_kept_are_held_for_the_session() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let matrix = Held::new(HeldName::new("m"), vec![integers(&[1, 2]), integers(&[3, 4])]);
    let kept = Kept::with_entries(HeldName::new("k"), vec![integers(&[5, 6])]);
    let mut staged = Staged::with_observer(
        &mut library,
        always(Stage::Reduce),
        Applications::default(),
        Fuel::steps(100_000),
    );
    let product =
        staged.apply::<SharedDot>((matrix.row(1).shared(), kept.entry(0))).expect("a product");
    assert_eq!(product, integers(&[39])[0]);
    assert_eq!(staged.roots_held_for_the_step(), 0);
    let applications = staged.into_observer().0;
    assert_eq!(applications[0].passings, Some(Passings::new(&[Passing::Root, Passing::Root])));
}

#[test]
fn a_run_out_of_fuel_is_abandoned_and_the_session_keeps_what_it_held() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let matrix = held_matrix();
    let x = integers(&[5, -6, 7]);
    let long = integers(&[9_999; 40]);
    let mut staged = Staged::with_observer(
        &mut library,
        always(Stage::Reduce),
        Applications::default(),
        Fuel::steps(5_000),
    );
    let first = staged.apply::<Apply>((&matrix, &x)).expect("a product within the fuel");
    let error = staged.apply::<Dot>((&long, &long)).expect_err("past the fuel");
    assert!(
        matches!(&error, StagedError::Reduction { error, .. }
            if matches!(**error, NormalizeError::OutOfFuel(_))),
        "{error}"
    );
    let cell = TermCell::new();
    let shared = SharedValue::new(&x, &cell);
    assert_eq!(
        staged.apply::<SharedDot>((shared, shared)).expect("a dot product"),
        integers(&[110])[0]
    );
    let again = staged.apply::<Apply>((&matrix, &x)).expect("a product within the fuel");
    assert_eq!((&again, &first), (&native::<Apply>((&matrix, &x)), &again));
    // The matrix's root, and what the first product forced of it, outlived
    // the run abandoned.
    let products: Vec<_> = staged
        .into_observer()
        .0
        .iter()
        .filter(|done| done.component.name == Apply::NAME)
        .map(|done| done.reduction.expect("reduced").beta_steps)
        .collect();
    assert!(products[1] < products[0], "{products:?}");
}

/// The most a session held after each step of `steps` steps, each of
/// which passes a vector of its own to a dot product with every row of a
/// held matrix, in a session compacting by `compaction`.
fn largest_session(steps: i64, compaction: CompactionPolicy) -> SessionSize {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let rows = vec![integers(&[3, -1, 4]), integers(&[1, 5, -9]), integers(&[-2, 6, 5])];
    let matrix = Held::new(HeldName::new("m"), rows);
    let mut staged = Staged::new(&mut library, always(Stage::Reduce), Fuel::steps(100_000))
        .compacting(compaction);
    let mut largest = SessionSize { nodes: 0, instructions: 0, root_entries: 0, heap_objects: 0 };
    for step in 0..steps {
        // Distinct values of one size: a session that kept them would grow.
        let x = integers(&[1_024 + step, -1_024 - 2 * step, 2_048 - step]);
        let cell = TermCell::new();
        for row in 0..3 {
            let _ =
                staged.apply::<SharedDot>((matrix.row(row).shared(), SharedValue::new(&x, &cell)));
        }
        staged.finish_step();
        let size = staged.session_size();
        largest.nodes = largest.nodes.max(size.nodes);
        largest.instructions = largest.instructions.max(size.instructions);
        largest.root_entries = largest.root_entries.max(size.root_entries);
    }
    largest
}

#[test]
fn a_long_staged_run_holds_a_session_bounded_by_what_a_step_reaches() {
    // Compacting whenever the store has doubled, a run of 400 steps holds
    // at most a quarter more at any moment than a run of 40, as where the
    // largest falls between two compactions varies; never compacting, it
    // holds about ten times as much.
    let doubling = CompactionPolicy { minimum_nodes: 0, growth_factor: 2 };
    let (short, long) = (largest_session(40, doubling), largest_session(400, doubling));
    let bounded = |long: usize, short: usize| 4 * long <= 5 * short;
    assert!(bounded(long.nodes, short.nodes), "{long:?} against {short:?}");
    assert!(bounded(long.instructions, short.instructions), "{long:?} against {short:?}");
    assert!(long.root_entries <= short.root_entries, "{long:?} against {short:?}");
    let never = CompactionPolicy::NEVER;
    let (short, long) = (largest_session(40, never), largest_session(400, never));
    assert!(long.nodes > 4 * short.nodes, "{long:?} against {short:?}");
}

/// What a run held and cost: `steps` steps, each of which passes a vector
/// of its own to a dot product with every one of `rows` rows of a matrix
/// held for `lifetime`, compacting at every doubling.
struct OverRows {
    /// The most the session held after any step.
    largest: SessionSize,
    /// The nodes the library's store gained over the run.
    library_growth: usize,
    /// The beta-steps of every application, in order.
    beta_steps: Vec<u64>,
    /// How each application's row was passed.
    rows_passed: Vec<Passing>,
}

fn run_over_rows(rows: i64, steps: i64, lifetime: Lifetime) -> OverRows {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let values: Vec<Vec<Integer>> =
        (0..rows).map(|row| integers(&[1_000 + row, -2_000 - row, 3_000 + row])).collect();
    let matrix = Held::with_lifetime(HeldName::new("m"), values, lifetime);
    let before = library.store().len();
    let doubling = CompactionPolicy { minimum_nodes: 0, growth_factor: 2 };
    let mut staged = Staged::with_observer(
        &mut library,
        always(Stage::Reduce),
        Applications::default(),
        Fuel::steps(100_000),
    )
    .compacting(doubling);
    let mut largest = SessionSize { nodes: 0, instructions: 0, root_entries: 0, heap_objects: 0 };
    for step in 0..steps {
        let x = integers(&[7 + step, -5 - step, 3 + step]);
        let cell = TermCell::new();
        for row in 0..rows as usize {
            let _ = staged
                .apply::<SharedDot>((matrix.row(row).shared(), SharedValue::new(&x, &cell)))
                .expect("a dot product");
        }
        staged.finish_step();
        let size = staged.session_size();
        largest.nodes = largest.nodes.max(size.nodes);
        largest.instructions = largest.instructions.max(size.instructions);
        largest.root_entries = largest.root_entries.max(size.root_entries);
    }
    let applications = staged.into_observer().0;
    OverRows {
        largest,
        library_growth: library.store().len() - before,
        beta_steps: applications
            .iter()
            .map(|done| done.reduction.expect("reduced").beta_steps)
            .collect(),
        rows_passed: applications
            .iter()
            .map(|done| done.passings.and_then(|passings| passings.get(0)).expect("reduced"))
            .collect(),
    }
}

#[test]
fn a_matrix_entered_for_each_application_holds_stores_that_do_not_grow_with_its_rows() {
    // Entered for each application, ten times the rows leave the library's
    // store as it was and the session at most a quarter larger, where held
    // for the session they grow both with the rows; the beta-steps are the
    // held form's exactly, and each row is passed entered, not as a root.
    let (few, many) =
        (run_over_rows(8, 3, Lifetime::Application), run_over_rows(80, 3, Lifetime::Application));
    assert_eq!((few.library_growth, many.library_growth), (0, 0));
    let bounded = |many: usize, few: usize| 4 * many <= 5 * few;
    assert!(
        bounded(many.largest.nodes, few.largest.nodes),
        "{:?} against {:?}",
        many.largest,
        few.largest
    );
    assert!(bounded(many.largest.instructions, few.largest.instructions));
    assert!(many.rows_passed.iter().all(|&passing| passing == Passing::Entered));
    let (held_few, held) =
        (run_over_rows(8, 3, Lifetime::Session), run_over_rows(80, 3, Lifetime::Session));
    assert!(
        held.largest.nodes > 2 * held_few.largest.nodes && held.largest.root_entries > 80,
        "{:?} against {:?}",
        held.largest,
        held_few.largest
    );
    assert!(held.library_growth > 4 * held_few.library_growth);
    assert_eq!(many.beta_steps, held.beta_steps);
    assert!(held.rows_passed.iter().all(|&passing| passing == Passing::Root));
}

/// A matrix that keeps its weights in sixteen bits and makes a row of
/// integers only when one is asked for.
#[derive(PartialEq, Debug)]
struct Compact(Vec<Vec<i16>>);

impl Rows for Compact {
    type Row = Vec<Integer>;

    fn count(&self) -> usize {
        self.0.len()
    }

    fn row(&self, index: usize) -> Cow<'_, Vec<Integer>> {
        Cow::Owned(self.0[index].iter().map(|&weight| Integer::from(i64::from(weight))).collect())
    }
}

/// The sums of two steps of dot products with every row of `matrix`, and
/// the beta-steps and the row's passing of every application.
fn sums_over_rows<T: Rows<Row = Vec<Integer>>>(
    matrix: &Held<T>,
) -> (Vec<Integer>, Vec<(u64, Passing)>) {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let x = integers(&[2, 7, -1]);
    let mut staged = Staged::with_observer(
        &mut library,
        always(Stage::Reduce),
        Applications::default(),
        Fuel::steps(1_000_000),
    );
    let mut sums = Vec::new();
    for _ in 0..2 {
        let cell = TermCell::new();
        for row in 0..matrix.value().count() {
            let row = matrix.row(row);
            sums.push(
                staged
                    .apply::<SharedDot>((row.shared(), SharedValue::new(&x, &cell)))
                    .expect("a dot product"),
            );
        }
        staged.finish_step();
    }
    let applications = staged.into_observer().0;
    let passed = applications
        .iter()
        .map(|done| {
            let passing = done.passings.and_then(|passings| passings.get(0)).expect("reduced");
            (done.reduction.expect("reduced").beta_steps, passing)
        })
        .collect();
    (sums, passed)
}

#[test]
fn a_row_made_on_demand_is_passed_as_one_kept_as_a_row() {
    // A row the matrix makes when asked for is the row of integers a
    // matrix that keeps it would lend, and is entered and held as that
    // one is, the same beta-steps and the same passings.
    let weights = vec![vec![3, -4, 5], vec![-32_768, 0, 32_767]];
    let lent: Vec<Vec<Integer>> = weights
        .iter()
        .map(|row| row.iter().map(|&weight| Integer::from(i64::from(weight))).collect())
        .collect();
    let compact = Held::new(HeldName::new("m"), Compact(weights));
    let lent = Held::new(HeldName::new("m"), lent);
    assert_eq!(compact.row(1).value(), lent.row(1).value());
    assert_eq!(format!("{:?}", compact.row(0).value()), "[3, -4, 5]");
    let made = sums_over_rows(&compact);
    assert_eq!(made, sums_over_rows(&lent));
    assert_eq!(made.0, integers(&[-27, -98_303, -27, -98_303]));
    assert!(made.1.iter().all(|&(_, passing)| passing == Passing::Root));
}

/// The nodes the scratch store gained in each of five applications of a
/// dot product with a row of a matrix entered for each application, whose
/// rows are made of the same few weights, and what it held after the last,
/// replaced once it holds more than `bound`.
fn scratch_over_rows(bound: usize) -> (Vec<usize>, usize) {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let alphabet = [1_000_003, -2_000_029, 3_000_017, -4_000_037];
    let values: Vec<Vec<Integer>> = (0..5)
        .map(|row| {
            let weights: Vec<i64> = (0..12).map(|column| alphabet[(row + column) % 4]).collect();
            integers(&weights)
        })
        .collect();
    let matrix = Held::with_lifetime(HeldName::new("m"), values, Lifetime::Application);
    let x = integers(&[1; 12]);
    let cell = TermCell::new();
    let mut staged = Staged::new(&mut library, always(Stage::Reduce), Fuel::steps(1_000_000))
        .bounding_scratch(bound);
    let mut gained = Vec::new();
    for row in 0..5 {
        let before = staged.scratch_len();
        let sum = staged
            .apply::<SharedDot>((matrix.row(row).shared(), SharedValue::new(&x, &cell)))
            .expect("a dot product");
        assert_eq!(
            sum,
            native::<SharedDot>((matrix.row(row).shared(), SharedValue::new(&x, &cell)))
        );
        gained.push(staged.scratch_len().saturating_sub(before));
    }
    (gained, staged.scratch_len())
}

#[test]
fn rows_entered_for_each_application_build_what_they_share_once() {
    // The first row builds the terms of the weights, the vector and the
    // normal form it reads back; the later rows find the weights and the
    // vector built and add little more than their spines and their sums.
    let (gained, _) = scratch_over_rows(usize::MAX);
    assert!(gained[1..].iter().all(|&later| 3 * later < gained[0]), "{gained:?}");
}

#[test]
fn a_scratch_store_grown_past_its_bound_is_replaced_after_the_application() {
    // A bound of no nodes replaces the store after every application, and
    // every row builds what it shares again; the sums are the same.
    let (gained, last) = scratch_over_rows(0);
    assert_eq!(last, 0);
    assert!(gained.iter().all(|&nodes| nodes == 0), "{gained:?}");
    let (kept, last) = scratch_over_rows(usize::MAX);
    assert!(last >= kept.iter().sum::<usize>());
}

#[test]
fn every_lifetime_is_known_by_its_name() {
    for lifetime in Lifetime::ALL {
        assert_eq!(lifetime.name().parse::<Lifetime>(), Ok(lifetime));
        assert_eq!(lifetime.to_string(), lifetime.name());
    }
    assert!("forever".parse::<Lifetime>().is_err());
    assert_eq!(Lifetime::default(), Lifetime::Session);
}

#[test]
fn products_of_matrices_held_for_one_application_are_given_back() {
    // Many matrices, each held for one application and taken by one
    // product, reduced and compared at every level as a token is: the
    // session stays under a bound that does not grow with them.
    const MATRICES: usize = 48;
    const SIZE: usize = 24;
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let multiplier = Multiplier { multiplier: Natural::from(3_u64), shift: 1 };
    let matrices: Vec<Held<WeightMatrix>> = (0..MATRICES)
        .map(|matrix| {
            let entry = |row: usize, column: usize| {
                ((matrix * 131 + row * 31 + column * 17) % 4_001) as i64 - 2_000
            };
            let rows = (0..SIZE)
                .map(|row| (0..SIZE).map(|column| Integer::from(entry(row, column))).collect())
                .collect();
            let weights = WeightMatrix::new(rows, vec![multiplier.clone(); SIZE]).unwrap();
            Held::with_lifetime(HeldName::new(format!("m{matrix}")), weights, Lifetime::Application)
        })
        .collect();
    let x: Vec<Integer> = (0..SIZE).map(|column| Integer::from(column as i64 * 37 - 400)).collect();
    let compaction = CompactionPolicy { minimum_nodes: 1 << 15, growth_factor: 2 };
    let mut staged = Staged::with_observer(
        &mut library,
        always(Stage::Compare),
        Applications::default(),
        Fuel::UNLIMITED,
    )
    .compacting(compaction);
    let mut largest = (0, 0);
    for matrix in &matrices {
        let product = staged.apply::<SharedApply>((matrix, &x)).expect("a product");
        assert_eq!(product, native::<Apply>((matrix, &x)));
        let size = staged.session_size();
        largest = (largest.0.max(size.nodes), largest.1.max(size.instructions));
    }
    // The definitions take some twenty thousand nodes, and every product
    // a few thousand more until the session compacts.
    assert!(largest.0 < 1 << 16 && largest.1 < 1 << 16, "{largest:?}");
    assert!(staged.compactions() > 0);
}

#[test]
fn a_session_given_its_options_collects_as_they_say_at_the_same_beta_steps() {
    // The same products on the default machine, which a run this small
    // never collects, and on one that collects its young objects early:
    // the same results at the same beta-steps, and the second collects.
    let young = CollectionPolicy { minimum_objects: 0, growth_factor: 2, young_objects: 64 };
    let options = SessionOptions {
        machine: MachineOptions { collection: young, ..MachineOptions::DEFAULT },
        compaction: CompactionPolicy::DEFAULT,
    };
    let matrix = held_matrix();
    let x = integers(&[5, -6, 7]);
    let run = |options: Option<SessionOptions>| {
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let staged = Staged::new(&mut library, always(Stage::Reduce), Fuel::steps(100_000));
        let mut staged = match options {
            Some(options) => staged.in_session(options),
            None => staged,
        };
        let products: Vec<Vec<Integer>> =
            (0..2).map(|_| staged.apply::<Apply>((&matrix, &x)).expect("a product")).collect();
        let metrics = *staged.session_metrics();
        (products, metrics.beta_steps, metrics.collections)
    };
    let (default, young) = (run(None), run(Some(options)));
    assert_eq!((&young.0, young.1), (&default.0, default.1));
    assert_eq!(default.2, 0);
    assert!(young.2 > 0, "{young:?}");
}
