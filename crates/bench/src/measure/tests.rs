//! Tests of measuring: what a measurement holds, and what becomes of a
//! workload that cannot be built, does not finish or gives the wrong result.

use std::time::Duration;

use lambda_reduce::Fuel;
use lambda_reduce::machine::CollectionPolicy;

use super::*;
use crate::workload::terms::Builder;
use crate::workload::{Expectation, Problem, church};

/// A workload on `engine` that adds two Church numerals and expects their
/// sum to be `expected`.
fn addition(engine: Engine, expected: u64, fuel: Fuel) -> Workload {
    Workload {
        name: "test/addition".to_owned(),
        family: Family::Church,
        engine,
        summary: "three plus the size".to_owned(),
        size_unit: "the second summand",
        size: Size::new(4),
        quick_size: Size::new(1),
        build: Box::new(move |size| {
            let source =
                format!("add three ({})", crate::workload::terms::church_numeral(size.get()));
            let expectation = Expectation::ChurchNumeral(expected);
            Ok(vec![Builder::new()?.problem(&source, fuel, expectation)?])
        }),
    }
}

fn fast() -> MeasureOptions {
    MeasureOptions {
        warm_up: 1,
        repetitions: Repetitions::Count(3),
        minimum_time: Duration::ZERO,
        ..Default::default()
    }
}

/// The engines that reduce a term; the frames engine draws the frames of
/// a run instead.
const REDUCING: [Engine; 2] = [Engine::Machine, Engine::NormalOrder];

#[test]
fn the_frames_engine_given_a_term_to_reduce_fails_and_says_so() {
    let entry = measure_with(&addition(Engine::Frames, 7, Fuel::UNLIMITED), fast());
    let failure = entry.outcome.unwrap_err();
    let message = "the problem has no frames to draw".to_owned();
    assert_eq!(failure, Failure::Frames { problem: "add three (four)".to_owned(), message });
    assert_eq!(
        failure.to_string(),
        "the frames of `add three (four)` are wrong: the problem has no frames to draw"
    );
}

#[test]
fn a_measurement_has_one_time_per_repetition_and_the_counts_of_one_pass() {
    for engine in REDUCING {
        let entry = measure_with(&addition(engine, 7, Fuel::UNLIMITED), fast());
        assert_eq!(entry.name, "test/addition");
        assert_eq!((entry.family, entry.engine), (Family::Church, engine));
        assert_eq!((entry.size, entry.size_unit), (Size::new(4), "the second summand"));
        let measurement = entry.outcome.unwrap_or_else(|failure| panic!("{engine}: {failure}"));
        assert_eq!(measurement.times.samples().len(), 3);
        assert_eq!((measurement.rounds, measurement.terms), (1, 1));
        assert_eq!(measurement.disturbances.len(), 3, "one for each repetition");
        assert!(measurement.elapsed() >= measurement.times.samples().iter().sum());
        let beta_steps = measurement.counts.get(Counter::BetaSteps).expect("every engine counts");
        assert!(beta_steps > 0, "{engine}");
        match engine {
            Engine::Machine => {
                assert!(measurement.counts.get(Counter::Instructions) > Some(beta_steps));
                assert_eq!(measurement.counts.get(Counter::Substitutions), None);
            }
            Engine::NormalOrder => {
                assert!(measurement.counts.get(Counter::Substitutions).is_some());
                assert_eq!(measurement.counts.get(Counter::Instructions), None);
            }
            Engine::Frames | Engine::Store => unreachable!("not among the engines measured"),
        }
    }
}

#[test]
fn the_size_is_the_workloads_own_its_quick_one_or_a_chosen_one() {
    let sizes = [
        (SizeChoice::Full, 4, 7),
        (SizeChoice::Quick, 1, 4),
        (SizeChoice::Fixed(Size::new(30)), 30, 33),
    ];
    for (choice, size, sum) in sizes {
        let options = MeasureOptions { size: choice, ..fast() };
        let entry = measure_with(&addition(Engine::Machine, sum, Fuel::UNLIMITED), options);
        assert_eq!(entry.size, Size::new(size));
        assert!(entry.outcome.is_ok(), "{choice:?}: {:?}", entry.outcome);
    }
}

#[test]
fn a_wrong_result_is_a_failure_and_not_a_time() {
    for engine in REDUCING {
        let entry = measure_with(&addition(engine, 8, Fuel::UNLIMITED), fast());
        let failure = entry.outcome.unwrap_err();
        let Failure::WrongResult { problem, mismatch } = &failure else {
            panic!("expected a wrong result, found {failure:?}");
        };
        assert_eq!(problem, "add three (four)");
        assert_eq!(mismatch.expected, "the Church numeral 8");
        assert_eq!(mismatch.found, "the Church numeral 7");
        assert_eq!(
            failure.to_string(),
            "`add three (four)` has the wrong result: expected the Church numeral 8, found the \
             Church numeral 7"
        );
    }
}

#[test]
fn a_term_that_does_not_finish_within_its_fuel_is_a_failure() {
    for engine in REDUCING {
        let entry = measure_with(&addition(engine, 7, Fuel::steps(2)), fast());
        let failure = entry.outcome.unwrap_err();
        assert_eq!(
            failure,
            Failure::OutOfFuel { problem: "add three (four)".to_owned(), fuel: Fuel::steps(2) }
        );
        assert_eq!(
            failure.to_string(),
            "`add three (four)` has no normal form within 2 beta-steps"
        );
    }
}

#[test]
fn a_workload_that_cannot_be_built_is_a_failure() {
    let size = Size::new(94);
    let options = MeasureOptions { size: SizeChoice::Fixed(size), ..fast() };
    let entry = measure_with(&church::fibonacci::workload(), options);
    let failure = entry.outcome.unwrap_err();
    assert_eq!(
        failure,
        Failure::Build(WorkloadError::SizeTooLarge { size, maximum: church::fibonacci::MAXIMUM })
    );
    assert_eq!(
        failure.to_string(),
        "the workload cannot be built: size 94 is past the largest this workload accepts, 93"
    );
}

#[test]
fn runs_that_count_differently_are_told_apart_counter_by_counter() {
    let first = Counts::default().with(Counter::BetaSteps, 5).with(Counter::Collections, 1);
    assert_eq!(Failure::unless_steady(&first, &first), Ok(()));
    let later = Counts::default().with(Counter::BetaSteps, 6).with(Counter::Instructions, 9);
    let failure = Failure::unless_steady(&first, &later).unwrap_err();
    assert_eq!(
        failure.to_string(),
        "two runs of the same terms counted differently: beta-steps 5 then 6, instructions \
         nothing then 9, collections 1 then nothing"
    );
}

#[test]
fn every_problem_of_a_workload_is_reduced_and_their_counts_are_combined() {
    let problems = |sizes: &'static [u64]| -> Workload {
        Workload {
            build: Box::new(move |_| {
                let mut problems = Vec::new();
                for &size in sizes {
                    let source =
                        format!("add three ({})", crate::workload::terms::church_numeral(size));
                    let expectation = Expectation::ChurchNumeral(3 + size);
                    problems.push(Builder::new()?.problem(
                        &source,
                        Fuel::UNLIMITED,
                        expectation,
                    )?);
                }
                Ok::<Vec<Problem>, WorkloadError>(problems)
            }),
            ..addition(Engine::Machine, 0, Fuel::UNLIMITED)
        }
    };
    let steps = |sizes: &'static [u64]| {
        let measurement = measure_with(&problems(sizes), fast()).outcome.unwrap();
        assert_eq!(measurement.terms, sizes.len());
        measurement.counts.get(Counter::BetaSteps).unwrap()
    };
    assert_eq!(steps(&[1, 2, 5]), steps(&[1]) + steps(&[2]) + steps(&[5]));
}

#[test]
fn a_short_run_is_repeated_in_rounds_until_a_repetition_is_long_enough() {
    let millisecond = Duration::from_millis(1);
    assert_eq!(rounds_for(millisecond, Duration::ZERO), 1);
    assert_eq!(rounds_for(millisecond, millisecond), 1);
    assert_eq!(rounds_for(millisecond * 3, millisecond), 1);
    assert_eq!(rounds_for(millisecond, millisecond * 10), 10);
    assert_eq!(rounds_for(Duration::from_micros(300), millisecond), 4, "rounded up");
    assert_eq!(rounds_for(Duration::ZERO, millisecond), MAXIMUM_ROUNDS);
    assert_eq!(rounds_for(Duration::from_nanos(1), Duration::from_secs(3_600)), MAXIMUM_ROUNDS);

    // A real run, whose times depend on the load: what holds at any load
    // is how the rounds follow from the first pass, and that a repetition's
    // time is that of one pass, not of all its rounds.
    let options = MeasureOptions { minimum_time: Duration::from_millis(2), ..fast() };
    let measurement =
        measure_with(&addition(Engine::Machine, 7, Fuel::UNLIMITED), options).outcome.unwrap();
    assert_eq!(measurement.rounds, rounds_for(measurement.first_pass, options.minimum_time));
    let repetitions = measurement.times.samples().iter().zip(&measurement.disturbances);
    for (&time, disturbance) in repetitions {
        assert!(time * measurement.rounds <= disturbance.elapsed);
    }
}

#[test]
fn rates_are_work_per_second_of_the_fastest_repetition() {
    let times = Times::new(vec![Duration::from_millis(500), Duration::from_millis(250)]).unwrap();
    let counts = Counts::default()
        .with(Counter::BetaSteps, 1_000)
        .with(Counter::Collections, 4)
        .with(Counter::PeakSurvivors, 100);
    let measurement = Measurement {
        times,
        rounds: 1,
        first_pass: Duration::ZERO,
        terms: 1,
        counts,
        disturbances: vec![],
        page_faults: None,
    };
    assert_eq!(measurement.per_second(Counter::BetaSteps), Some(4_000.0));
    assert_eq!(measurement.per_second(Counter::Instructions), None, "not counted");
    assert_eq!(measurement.per_second(Counter::Collections), None, "not work");
    assert_eq!(measurement.per_second(Counter::PeakSurvivors), None, "not work");

    let instant = Measurement { times: Times::new(vec![Duration::ZERO]).unwrap(), ..measurement };
    assert_eq!(instant.per_second(Counter::BetaSteps), None);
}

#[test]
fn the_disturbances_of_the_repetitions_add_up() {
    let milliseconds = Duration::from_millis;
    let disturbance = |elapsed, waited: Option<u64>, others: Option<u64>| Disturbance {
        elapsed: milliseconds(elapsed),
        waited: waited.map(milliseconds),
        others: others.map(milliseconds),
        others_runnable: waited.map(|_| 0),
    };
    let measurement = |disturbances: Vec<Disturbance>| Measurement {
        times: Times::new(vec![milliseconds(1); disturbances.len()]).unwrap(),
        rounds: 1,
        first_pass: Duration::ZERO,
        terms: 1,
        counts: Counts::default(),
        disturbances,
        page_faults: None,
    };
    let known = measurement(vec![
        disturbance(100, Some(0), Some(1)),
        disturbance(100, Some(40), Some(0)),
        disturbance(300, Some(1), Some(250)),
        disturbance(100, Some(2), Some(5)),
    ]);
    assert_eq!(known.elapsed(), milliseconds(600));
    assert_eq!(known.waited(), Some(milliseconds(43)));
    assert_eq!(known.others(), Some(milliseconds(256)));
    assert_eq!(known.quiet_repetitions(), Some(2), "the first and the last");

    // One repetition the system said nothing about leaves the sums open.
    let partly =
        measurement(vec![disturbance(100, Some(0), Some(1)), disturbance(100, None, None)]);
    assert_eq!(partly.elapsed(), milliseconds(200));
    assert_eq!((partly.waited(), partly.others()), (None, None));
    assert_eq!(partly.quiet_repetitions(), None);
}

#[test]
fn the_machine_is_configured_as_the_options_say() {
    let collections = |collection: CollectionPolicy| {
        let mut options = fast();
        options.machine.collection = collection;
        let entry = measure_with(
            &church::fibonacci::workload(),
            MeasureOptions { size: SizeChoice::Fixed(Size::new(10)), ..options },
        );
        entry.outcome.unwrap().counts.get(Counter::Collections).unwrap()
    };
    assert_eq!(collections(CollectionPolicy::default()), 0);
    assert!(
        collections(CollectionPolicy {
            minimum_objects: 64,
            growth_factor: 2,
            young_objects: usize::MAX
        }) > 0
    );
}

#[test]
fn a_machine_that_keeps_its_memory_counts_what_fresh_ones_count() {
    // Collected often, so that every run but the very first starts on
    // memory an earlier one left behind.
    let mut options = fast();
    options.size = SizeChoice::Fixed(Size::new(10));
    options.machine.collection = CollectionPolicy::STRESS;
    let workloads =
        [church::fibonacci::workload(), addition(Engine::NormalOrder, 13, Fuel::UNLIMITED)];
    for workload in &workloads {
        let counts = |machine_memory| {
            let entry = measure_with(workload, MeasureOptions { machine_memory, ..options });
            let measurement = entry.outcome.unwrap_or_else(|failure| panic!("{failure}"));
            assert_eq!(measurement.times.samples().len(), 3);
            measurement.counts
        };
        let fresh = counts(MachineMemory::Fresh);
        assert_eq!(counts(MachineMemory::Kept), fresh, "{}", workload.name);
        if workload.engine == Engine::Machine {
            assert!(fresh.get(Counter::Collections) > Some(10));
        }
    }
}

#[test]
fn a_report_has_an_entry_per_workload_in_order_and_knows_its_failures() {
    let workloads = [
        addition(Engine::Machine, 7, Fuel::UNLIMITED),
        addition(Engine::NormalOrder, 9, Fuel::UNLIMITED),
        addition(Engine::NormalOrder, 7, Fuel::UNLIMITED),
    ];
    let mut announced = Vec::new();
    let report = measure_all_with(&workloads, fast(), |workload| announced.push(workload.engine));
    assert_eq!(announced, [Engine::Machine, Engine::NormalOrder, Engine::NormalOrder]);
    assert_eq!(report.entries.len(), 3);
    assert_eq!(report.conditions.options, fast());
    assert_eq!(report.conditions.load_after.is_some(), report.conditions.load_before.is_some());
    let failed: Vec<bool> = report.entries.iter().map(|entry| entry.outcome.is_err()).collect();
    assert_eq!(failed, [false, true, false]);
    assert_eq!(report.failures().count(), 1);
    assert_eq!(measure(&workloads[0]).outcome.unwrap().times.samples().len(), 7);
    assert_eq!(measure_all(&workloads[..1]).entries.len(), 1);
}

#[test]
fn page_faults_are_counted_before_the_clock_starts_wherever_the_system_counts_them() {
    let counted = std::fs::read_to_string("/proc/thread-self/stat").is_ok();
    // With a pass to warm up and, at the quick size, without one.
    for (options, sum) in [(fast(), 7), (MeasureOptions::quick(), 4)] {
        let entry = measure_with(&addition(Engine::Machine, sum, Fuel::UNLIMITED), options);
        let measurement = entry.outcome.unwrap();
        assert_eq!(measurement.page_faults.is_some(), counted);
        // Adding three and four takes a few hundred bytes.
        assert!(measurement.page_faults.is_none_or(|faults| faults < 1_000));
    }
}

#[test]
fn waiting_for_quiet_repetitions_stops_at_the_time_limit_where_there_are_none() {
    // No time at all to wait in: the one repetition there always is.
    let impatient = MeasureOptions {
        repetitions: Repetitions::UntilQuiet { quiet: 1_000_000, maximum_time: Duration::ZERO },
        ..fast()
    };
    let entry = measure_with(&addition(Engine::Machine, 7, Fuel::UNLIMITED), impatient);
    let measurement = entry.outcome.unwrap();
    assert_eq!(measurement.times.samples().len(), 1);
    assert_eq!(measurement.disturbances.len(), 1);
}

#[test]
fn waiting_for_quiet_repetitions_goes_on_until_there_are_enough() {
    let wanted = 3;
    let patient = MeasureOptions {
        repetitions: Repetitions::UntilQuiet {
            quiet: wanted,
            maximum_time: Duration::from_secs(2),
        },
        ..fast()
    };
    let entry = measure_with(&addition(Engine::Machine, 7, Fuel::UNLIMITED), patient);
    let measurement = entry.outcome.unwrap();
    let repetitions = measurement.times.samples().len();
    assert_eq!(measurement.disturbances.len(), repetitions);
    let quiet = measurement.disturbances.iter().filter(|d| d.is_quiet() == Some(true)).count();
    // Whatever else this machine is doing while the test runs: either the
    // quiet repetitions were found, and the last repetition was the one
    // that completed them, or the time ran out first.
    assert!(repetitions >= wanted as usize || measurement.elapsed() >= Duration::from_secs(1));
    if quiet >= wanted as usize {
        assert_eq!(quiet, wanted as usize, "it stopped as soon as it had them");
        assert_eq!(measurement.disturbances.last().and_then(Disturbance::is_quiet), Some(true));
        assert_eq!(measurement.quiet_times().map(|times| times.samples().len()), Some(quiet));
    }
}

#[test]
fn the_quiet_times_are_those_of_the_quiet_repetitions_in_order() {
    let milliseconds = |times: &[u64]| -> Vec<Duration> {
        times.iter().map(|&time| Duration::from_millis(time)).collect()
    };
    let disturbance = |waited: Option<u64>| Disturbance {
        elapsed: Duration::from_millis(100),
        waited: waited.map(Duration::from_millis),
        others: waited.map(|_| Duration::ZERO),
        others_runnable: waited.map(|_| 0),
    };
    let measurement = |disturbances: Vec<Disturbance>| Measurement {
        times: Times::new(milliseconds(&[30, 10, 20, 40])).unwrap(),
        rounds: 1,
        first_pass: Duration::ZERO,
        terms: 1,
        counts: Counts::default(),
        disturbances,
        page_faults: None,
    };
    let mixed = measurement(vec![
        disturbance(Some(0)),
        disturbance(Some(50)),
        disturbance(Some(1)),
        disturbance(None),
    ]);
    // The shortest repetition was disturbed and is not among them.
    let quiet = mixed.quiet_times().unwrap();
    assert_eq!(quiet.samples(), milliseconds(&[30, 20]));
    assert_eq!(quiet.minimum(), Duration::from_millis(20));
    let unknown = measurement(vec![disturbance(None); 4]);
    assert_eq!(unknown.quiet_times(), None);
    let busy = measurement(vec![disturbance(Some(50)); 4]);
    assert_eq!(busy.quiet_times(), None);
}
