//! Tests of comparing: how the reports of a side are pooled, what a row
//! says about a change, and that a report read back from its JSON is the
//! report that was written.

use std::time::Duration;

use super::*;
use crate::report::{self, Format};

/// A sample of so many microseconds.
pub(crate) fn sample(microseconds: u64, quiet: Option<bool>) -> Sample {
    Sample { time: Duration::from_micros(microseconds), quiet }
}

/// A workload measured at size 10 with 100 beta-steps a pass.
pub(crate) fn measured(name: &str, samples: &[Sample]) -> RecordedWorkload {
    RecordedWorkload {
        name: name.to_owned(),
        size: 10,
        outcome: Ok(Recorded {
            samples: samples.to_vec(),
            counts: vec![("beta-steps".to_owned(), 100), ("thunks-created".to_owned(), 7)],
            page_faults: Some(40),
        }),
    }
}

/// A report called `label` with these workloads and one condition.
pub(crate) fn source(label: &str, load: &str, workloads: Vec<RecordedWorkload>) -> Source {
    let condition =
        |name: &str, value: &str| Condition { name: name.to_owned(), value: value.to_owned() };
    Source {
        label: label.to_owned(),
        record: Record {
            conditions: vec![condition("profile", "release"), condition("load", load)],
            workloads,
        },
    }
}

const QUIET: Option<bool> = Some(true);
const BUSY: Option<bool> = Some(false);

/// The row of the workload `w` when its samples are these on each side.
fn row(before: &[Sample], after: &[Sample]) -> Row {
    let before = [source("b", "0", vec![measured("w", before)])];
    let after = [source("a", "0", vec![measured("w", after)])];
    compare(&before, &after).rows.remove(0)
}

fn pooled(standing: &Standing) -> &Pooled {
    match standing {
        Standing::Measured(pooled) => pooled,
        other => panic!("expected a measurement, found {other:?}"),
    }
}

#[test]
fn a_side_is_judged_by_its_quiet_repetitions() {
    let row = row(
        &[sample(90, BUSY), sample(120, QUIET), sample(100, QUIET), sample(400, None)],
        &[sample(50, QUIET)],
    );
    let before = pooled(&row.before);
    // The shortest repetition of all was disturbed, and is left out.
    assert!(before.quiet);
    assert_eq!(before.times.samples(), [Duration::from_micros(120), Duration::from_micros(100)]);
    assert_eq!(before.repetitions, 4);
    assert_eq!(before.beta_steps_per_second(), Some(1e6));
    assert_eq!(row.ratio(), Some(0.5));
    assert_eq!(row.verdict(), Verdict::Faster);
}

#[test]
fn a_side_without_a_quiet_repetition_is_judged_by_all_and_decides_nothing() {
    let row = row(&[sample(100, BUSY), sample(90, None)], &[sample(10, QUIET)]);
    let before = pooled(&row.before);
    assert!(!before.quiet);
    assert_eq!(before.times.minimum(), Duration::from_micros(90));
    assert_eq!(before.repetitions, 2);
    // Nine times shorter, and still no finding.
    assert_eq!(row.verdict(), Verdict::Disturbed);
    assert!(row.ratio().is_some());
}

#[test]
fn only_sides_that_do_not_overlap_are_faster_or_slower() {
    let quiet =
        |times: &[u64]| -> Vec<Sample> { times.iter().map(|&time| sample(time, QUIET)).collect() };
    let verdict = |before: &[u64], after: &[u64]| row(&quiet(before), &quiet(after)).verdict();
    assert_eq!(verdict(&[100, 104], &[90, 99]), Verdict::Faster);
    assert_eq!(verdict(&[100, 104], &[105, 120]), Verdict::Slower);
    // The shortest time after is five percent shorter, and one repetition
    // after took as long as the shortest before.
    assert_eq!(verdict(&[100, 104], &[95, 100]), Verdict::InsideTheNoise);
    assert_eq!(verdict(&[100, 104], &[104, 110]), Verdict::InsideTheNoise);
    assert_eq!(verdict(&[100], &[100]), Verdict::InsideTheNoise);
    assert_eq!(verdict(&[100, 200], &[150]), Verdict::InsideTheNoise);
}

#[test]
fn the_reports_of_a_side_are_pooled() {
    let before = [
        source("b1", "0", vec![measured("w", &[sample(100, QUIET), sample(70, BUSY)])]),
        source("b2", "0", vec![measured("w", &[sample(98, QUIET)])]),
        source("b3", "0", vec![measured("other", &[sample(5, QUIET)])]),
    ];
    let mut fewer_faults = measured("w", &[sample(60, QUIET)]);
    if let Ok(recorded) = &mut fewer_faults.outcome {
        recorded.page_faults = Some(3);
    }
    let after = [
        source("a1", "0", vec![measured("w", &[sample(61, QUIET)])]),
        source("a2", "0", vec![fewer_faults]),
    ];
    let comparison = compare(&before, &after);
    assert_eq!(comparison.before, ["b1", "b2", "b3"]);
    assert_eq!(comparison.after, ["a1", "a2"]);
    let names: Vec<&str> = comparison.rows.iter().map(|row| row.name.as_str()).collect();
    assert_eq!(names, ["w", "other"]);

    let row = &comparison.rows[0];
    let (before, after) = row.sides().unwrap();
    assert_eq!(before.times.samples(), [Duration::from_micros(100), Duration::from_micros(98)]);
    assert_eq!(before.repetitions, 3);
    assert_eq!(after.times.samples(), [Duration::from_micros(61), Duration::from_micros(60)]);
    assert_eq!((before.page_faults, after.page_faults), (Some(40), Some(3)));
    assert_eq!(row.verdict(), Verdict::Faster);

    // The other workload has no second side.
    let other = &comparison.rows[1];
    assert_eq!(other.after, Standing::Absent);
    assert_eq!((other.verdict(), other.ratio()), (Verdict::NoComparison, None));
    assert!(other.moved_counts().is_empty());
}

#[test]
fn a_workload_that_failed_or_changed_between_reports_has_no_measurement() {
    let failed = RecordedWorkload {
        name: "w".to_owned(),
        size: 10,
        outcome: Err("it has the wrong result".to_owned()),
    };
    let larger = RecordedWorkload { size: 11, ..measured("w", &[sample(1, QUIET)]) };
    let mut other_work = measured("w", &[sample(1, QUIET)]);
    if let Ok(recorded) = &mut other_work.outcome {
        recorded.counts[0].1 = 99;
    }
    let good = || measured("w", &[sample(1, QUIET)]);
    let standing = |second: RecordedWorkload| {
        let before = [source("b1", "0", vec![good()]), source("b2", "0", vec![second])];
        let after = [source("a", "0", vec![good()])];
        let row = compare(&before, &after).rows.remove(0);
        assert_eq!((row.verdict(), row.ratio()), (Verdict::NoComparison, None));
        row.before
    };
    assert_eq!(standing(failed), Standing::Failed("it has the wrong result".to_owned()));
    assert_eq!(
        standing(larger),
        Standing::Unsteady("its reports have it at sizes 10 and 11".to_owned())
    );
    assert_eq!(
        standing(other_work),
        Standing::Unsteady("its reports disagree on the counts".to_owned())
    );
}

#[test]
fn sizes_that_differ_between_the_sides_are_not_compared() {
    let before = [source("b", "0", vec![measured("w", &[sample(10, QUIET)])])];
    let larger = RecordedWorkload { size: 20, ..measured("w", &[sample(10, QUIET)]) };
    let after = [source("a", "0", vec![larger])];
    let row = compare(&before, &after).rows.remove(0);
    assert!(matches!((&row.before, &row.after), (Standing::Measured(_), Standing::Measured(_))));
    assert_eq!((row.sides(), row.ratio(), row.verdict()), (None, None, Verdict::NoComparison));
}

#[test]
fn counts_that_the_change_moved_are_listed_with_both_values() {
    let before = [source("b", "0", vec![measured("w", &[sample(10, QUIET)])])];
    let mut changed = measured("w", &[sample(10, QUIET)]);
    if let Ok(recorded) = &mut changed.outcome {
        recorded.counts = vec![("beta-steps".to_owned(), 90), ("collections".to_owned(), 2)];
    }
    let after = [source("a", "0", vec![changed])];
    let row = compare(&before, &after).rows.remove(0);
    assert_eq!(
        row.moved_counts(),
        [
            ("beta-steps".to_owned(), Some(100), Some(90)),
            ("thunks-created".to_owned(), Some(7), None),
            ("collections".to_owned(), None, Some(2)),
        ]
    );
    // The times are still times of the same term.
    assert_eq!(row.ratio(), Some(1.0));
}

#[test]
fn conditions_are_listed_where_any_report_differs() {
    let workloads = || vec![measured("w", &[sample(1, QUIET)])];
    let mut extra = source("a2", "0.5", workloads());
    extra.record.conditions.push(Condition { name: "new".to_owned(), value: "x".to_owned() });
    let before = [source("b1", "0.5", workloads()), source("b2", "2.0", workloads())];
    let after = [source("a1", "0.5", workloads()), extra];
    let difference = |name: &str, before: &[&str], after: &[&str]| ConditionDifference {
        name: name.to_owned(),
        before: before.iter().map(|&value| value.to_owned()).collect(),
        after: after.iter().map(|&value| value.to_owned()).collect(),
    };
    assert_eq!(
        compare(&before, &after).conditions,
        [
            // The same value on both sides is still listed when a side
            // has two.
            difference("load", &["0.5", "2.0"], &["0.5"]),
            // A report without a condition counts as `-`.
            difference("new", &["-"], &["-", "x"]),
        ]
    );
    let same = compare(&before[..1], &after[..1]);
    assert!(same.conditions.is_empty(), "{:?}", same.conditions);
}

#[test]
fn the_mean_ratio_is_geometric_and_over_the_rows_asked_for() {
    let quiet = |time| vec![sample(time, QUIET)];
    let before = [source(
        "b",
        "0",
        vec![
            measured("halved", &quiet(100)),
            measured("doubled", &quiet(100)),
            measured("same", &quiet(100)),
            measured("disturbed", &[sample(100, BUSY)]),
            measured("gone", &quiet(100)),
        ],
    )];
    let after = [source(
        "a",
        "0",
        vec![
            measured("halved", &quiet(50)),
            measured("doubled", &quiet(200)),
            measured("same", &quiet(100)),
            measured("disturbed", &quiet(1)),
        ],
    )];
    let comparison = compare(&before, &after);
    let counts: Vec<usize> =
        Verdict::ALL.iter().map(|&verdict| comparison.count(verdict)).collect();
    assert_eq!(counts, [1, 1, 1, 1, 1]);
    let (decided, rows) = comparison.mean_ratio(&[Verdict::Faster, Verdict::Slower]).unwrap();
    assert!((decided - 1.0).abs() < 1e-12, "a half and a double: {decided}");
    assert_eq!(rows, 2);
    let (faster, rows) = comparison.mean_ratio(&[Verdict::Faster]).unwrap();
    assert!((faster - 0.5).abs() < 1e-12);
    assert_eq!(rows, 1);
    // A row without a ratio is not counted, whatever its verdict.
    assert_eq!(comparison.mean_ratio(&[Verdict::NoComparison]), None);
    assert_eq!(compare(&[], &[]).mean_ratio(&Verdict::ALL), None);
}

#[test]
fn verdicts_have_distinct_names() {
    let names: Vec<String> = Verdict::ALL.iter().map(ToString::to_string).collect();
    assert_eq!(names, ["faster", "slower", "inside the noise", "disturbed", "no comparison"]);
    assert_eq!(format!("[{:>8}]", Verdict::Faster), "[  faster]");
}

#[test]
fn a_report_read_back_from_its_json_is_the_report_that_was_written() {
    let report = report::tests::sample();
    let record = Record::read(&report::render(&report, Format::Json)).unwrap();

    let value = |name: &str| {
        let condition = record.conditions.iter().find(|condition| condition.name == name);
        condition.map(|condition| condition.value.as_str())
    };
    assert_eq!(value("profile"), Some("release"));
    assert_eq!(value("repetitions"), Some("3"));
    assert_eq!(value("quiet_repetitions"), Some("-"));
    assert_eq!(value("machine.collection_growth_factor"), Some("3"));
    assert_eq!(value("machine.memory"), Some("fresh"));
    assert_eq!(value("processor"), Some("Example \"Fast\" Processor"));
    assert_eq!(value("load_average_after"), Some("1.00, 0.50, 0.25"));

    assert_eq!(record.workloads.len(), report.entries.len());
    for (workload, entry) in record.workloads.iter().zip(&report.entries) {
        assert_eq!(workload.name, entry.name);
        assert_eq!(workload.size, entry.size.get());
        match (&workload.outcome, &entry.outcome) {
            (Ok(recorded), Ok(measurement)) => {
                let times: Vec<Duration> =
                    recorded.samples.iter().map(|sample| sample.time).collect();
                assert_eq!(times, measurement.times.samples());
                let quiet: Vec<Option<bool>> =
                    recorded.samples.iter().map(|sample| sample.quiet).collect();
                let expected: Vec<Option<bool>> = measurement
                    .disturbances
                    .iter()
                    .map(crate::measure::Disturbance::is_quiet)
                    .collect();
                assert_eq!(quiet, expected);
                assert_eq!(recorded.page_faults, measurement.page_faults);
                for (name, count) in &recorded.counts {
                    let counter = crate::measure::Counter::ALL
                        .into_iter()
                        .find(|counter| counter.name() == name)
                        .unwrap_or_else(|| panic!("{name} is no counter"));
                    assert_eq!(measurement.counts.get(counter), Some(*count), "{name}");
                }
                let kept = crate::measure::Counter::ALL
                    .into_iter()
                    .filter(|&counter| measurement.counts.get(counter).is_some())
                    .count();
                assert_eq!(recorded.counts.len(), kept);
                // And the quiet repetitions are the ones the measurement
                // itself would be judged by.
                let quiet: Vec<Duration> = recorded
                    .samples
                    .iter()
                    .filter(|sample| sample.quiet == Some(true))
                    .map(|sample| sample.time)
                    .collect();
                let expected = measurement.quiet_times();
                assert_eq!(quiet, expected.as_ref().map_or(&[][..], Times::samples));
            }
            (Err(failure), Err(expected)) => assert_eq!(*failure, expected.to_string()),
            (recorded, measured) => panic!("{recorded:?} for {measured:?}"),
        }
    }
}
