//! Tests of the report formats, on one report with a row of each kind: a
//! workload measured on the machine, one measured on the stepper, and one
//! that failed.

use std::time::Duration;

use lambda_reduce::MachineOptions;
use lambda_reduce::machine::CollectionPolicy;

use super::*;
use crate::measure::{
    Conditions, Counter, Counts, Disturbance, Entry, Failure, LoadAverage, MachineMemory,
    MeasureOptions, Measurement, Profile, Repetitions, SizeChoice, Times,
};
use crate::workload::{Engine, Family, Mismatch, Size};

fn milliseconds(times: &[u64]) -> Times {
    Times::new(times.iter().map(|&time| Duration::from_millis(time)).collect()).unwrap()
}

/// A repetition that took `elapsed` milliseconds from start to end, in
/// which the thread waited and the others ran for so many milliseconds, if
/// the system said.
fn disturbance(elapsed: u64, waited_and_others: Option<(u64, u64)>) -> Disturbance {
    Disturbance {
        elapsed: Duration::from_millis(elapsed),
        waited: waited_and_others.map(|(waited, _)| Duration::from_millis(waited)),
        others: waited_and_others.map(|(_, others)| Duration::from_millis(others)),
        others_runnable: waited_and_others.map(|_| 0),
    }
}

/// A report whose every number is chosen, so that the text is known.
pub(crate) fn sample() -> Report {
    let machine = Measurement {
        times: milliseconds(&[50, 40, 60]),
        rounds: 1,
        first_pass: Duration::from_millis(55),
        terms: 1,
        counts: Counts::default()
            .with(Counter::BetaSteps, 4_000_000)
            .with(Counter::Instructions, 10_000_000)
            .with(Counter::ReadBackSteps, 7_000_001)
            .with(Counter::ThunksCreated, 3_000_013)
            .with(Counter::ThunksForced, 2_000_000)
            .with(Counter::Collections, 6)
            .with(Counter::PeakSurvivors, 38)
            .with(Counter::PeakHeapObjects, 1_048_576),
        // The first repetition waited, the third had company, the second
        // was left alone.
        disturbances: vec![
            disturbance(60, Some((5, 0))),
            disturbance(50, Some((0, 1))),
            disturbance(90, Some((0, 30))),
        ],
        page_faults: Some(12_345),
    };
    let stepper = Measurement {
        times: Times::new(vec![Duration::from_micros(2_500), Duration::from_micros(2_600)])
            .unwrap(),
        rounds: 4,
        first_pass: Duration::from_micros(2_700),
        terms: 2,
        counts: Counts::default()
            .with(Counter::BetaSteps, 10_556)
            .with(Counter::Substitutions, 12_555)
            .with(Counter::NodesCreated, 26_172),
        disturbances: vec![disturbance(14, None), disturbance(16, None)],
        page_faults: None,
    };
    let failure = Failure::WrongResult {
        problem: "fib (a | b)".to_owned(),
        mismatch: Mismatch {
            expected: "the Church numeral 8".to_owned(),
            found: "the Church numeral 7".to_owned(),
        },
    };
    let entry = |name: &str, family, engine, size, size_unit, outcome| Entry {
        name: name.to_owned(),
        family,
        engine,
        size: Size::new(size),
        size_unit,
        outcome,
    };
    Report {
        conditions: Conditions {
            profile: Profile::Release,
            options: MeasureOptions {
                size: SizeChoice::Full,
                warm_up: 1,
                repetitions: Repetitions::Count(3),
                minimum_time: Duration::from_millis(10),
                machine: MachineOptions {
                    share_closed_subterms: true,
                    collection: CollectionPolicy::DEFAULT,
                },
                machine_memory: MachineMemory::Fresh,
            },
            processor: Some("Example \"Fast\" Processor".to_owned()),
            logical_processors: Some(2),
            load_before: Some(LoadAverage {
                one_minute: 0.5,
                five_minutes: 0.25,
                fifteen_minutes: 0.125,
            }),
            load_after: Some(LoadAverage {
                one_minute: 1.0,
                five_minutes: 0.5,
                fifteen_minutes: 0.25,
            }),
        },
        entries: vec![
            entry("loop/flip", Family::Loop, Engine::Machine, 1_000_000, "iterations", Ok(machine)),
            entry(
                "side-by-side/flip/normal-order",
                Family::SideBySide,
                Engine::NormalOrder,
                2_000,
                "iterations",
                Ok(stepper),
            ),
            entry(
                "church/fibonacci",
                Family::Church,
                Engine::Machine,
                6,
                "the argument",
                Err(failure),
            ),
        ],
    }
}

/// The sample report without its failed workload.
fn sample_without_failures() -> Report {
    let mut report = sample();
    report.entries.retain(|entry| entry.outcome.is_ok());
    report
}

#[test]
fn format_names_are_distinct_and_read_back() {
    for format in Format::ALL {
        match format {
            // A new variant that is missing from `ALL` breaks this match.
            Format::Table | Format::Json | Format::Markdown => {}
        }
        assert_eq!(format.name().parse(), Ok(format));
        assert_eq!(format.to_string(), format.name());
    }
    assert_eq!(Format::default(), Format::Table);
    let error = "yaml".parse::<Format>().unwrap_err();
    assert_eq!(error, UnknownFormat { name: "yaml".to_owned() });
    assert_eq!(
        error.to_string(),
        "there is no format called `yaml`; the formats are table, json, markdown"
    );
    assert!("Table".parse::<Format>().is_err(), "names are lower case");
}

#[test]
fn the_table_lines_up_and_puts_failures_last() {
    let text = render(&sample(), Format::Table);
    let expected_times = "\
workload                           size  rounds   min ms  median ms   spread  quiet  M beta/s  M instr/s  frames/s  M pixels/s  M seg/s  M nodes/s
------------------------------  -------  ------  -------  ---------  -------  -----  --------  ---------  --------  ----------  -------  ---------
loop/flip                       1000000       1  40.0000    50.0000  50.0% !    1/3    100.00     250.00         -           -        -          -
side-by-side/flip/normal-order     2000       4   2.5000     2.5500     4.0%      -      4.22          -         -           -        -      10.47
church/fibonacci                      6  FAILED
";
    let expected_work = "\
workload                           size  terms  beta-steps  instructions  read-back     thunks  collections  survivors  substitutions  nodes created  page faults
------------------------------  -------  -----  ----------  ------------  ---------  ---------  -----------  ---------  -------------  -------------  -----------
loop/flip                       1000000      1   4,000,000    10,000,000  7,000,001  3,000,013            6         38              -              -       12,345
side-by-side/flip/normal-order     2000      2      10,556             -          -          -            -          -         12,555         26,172            -
church/fibonacci                      6  FAILED
";
    assert!(text.contains(expected_times), "{text}");
    assert!(text.contains(expected_work), "{text}");
    let head = "\
Build: release.
Sizes: each workload's own.
Repetitions: 3 timed after 1 to warm up, each at least 10 ms long, on one thread.
Machine: closed subterms shared; first collection of the whole heap at 1,048,576 objects, then at 3 times the survivors; never the young objects alone.
Machine memory: fresh, a new machine for every run.
Processor: Example \"Fast\" Processor (2 logical processors).
Load average over 1, 5 and 15 minutes: 0.50 0.25 0.12 before, 1.00 0.50 0.25 after.

workload ";
    assert!(text.starts_with(head), "{text}");
    let tail = "\n\nFailed: 1 of 3 workloads.\n  church/fibonacci (size 6): `fib (a | b)` has the \
                wrong result: expected the Church numeral 8, found the Church numeral 7\n";
    assert!(text.ends_with(tail), "{text}");
    assert!(text.lines().all(|line| line == line.trim_end()), "no trailing spaces");
}

#[test]
fn a_report_without_failures_does_not_mention_any() {
    for format in [Format::Table, Format::Markdown] {
        let text = render(&sample_without_failures(), format);
        assert!(!text.contains("FAILED") && !text.contains("Failed"), "{text}");
    }
}

#[test]
fn the_conditions_say_what_differs_from_a_full_release_run() {
    let mut report = sample_without_failures();
    report.conditions.profile = Profile::Debug;
    report.conditions.options.size = SizeChoice::Quick;
    report.conditions.options.machine.share_closed_subterms = false;
    report.conditions.options.machine_memory = MachineMemory::Kept;
    report.conditions.processor = None;
    report.conditions.load_after = None;
    let text = render(&report, Format::Table);
    assert!(text.starts_with("Build: DEBUG. "), "{text}");
    assert!(text.contains("\nSizes: each workload's quick size.\n"), "{text}");
    assert!(text.contains("\nMachine: closed subterms not shared; "), "{text}");
    let kept =
        "\nMachine memory: kept, one machine for every run of a workload, warm-up included.\n";
    assert!(text.contains(kept), "{text}");
    assert!(render(&report, Format::Json).contains("\"memory\": \"kept\""));
    assert!(!text.contains("Processor"), "{text}");
    assert!(text.contains("\nLoad average over 1, 5 and 15 minutes: 0.50 0.25 0.12 before.\n"));

    report.conditions.options.size = SizeChoice::Fixed(Size::new(12));
    report.conditions.load_before = None;
    let text = render(&report, Format::Table);
    assert!(text.contains("\nSizes: 12 for every workload.\n"), "{text}");
    assert!(!text.contains("Load average"), "{text}");
}

#[test]
fn markdown_has_the_same_rows_as_tables_with_every_cell() {
    let text = render(&sample(), Format::Markdown);
    let expected_times = "\
| workload | size | rounds | min ms | median ms | spread | quiet | M beta/s | M instr/s | frames/s | M pixels/s | M seg/s | M nodes/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| loop/flip | 1000000 | 1 | 40.0000 | 50.0000 | 50.0% ! | 1/3 | 100.00 | 250.00 | - | - | - | - |
| side-by-side/flip/normal-order | 2000 | 4 | 2.5000 | 2.5500 | 4.0% | - | 4.22 | - | - | - | - | 10.47 |
| church/fibonacci | 6 | FAILED |  |  |  |  |  |  |  |  |  |  |
";
    assert!(text.contains(expected_times), "{text}");
    assert!(text.starts_with("- Build: release.\n- Sizes: each workload's own.\n"), "{text}");
    let tail = "\n\n**Failed: 1 of 3 workloads.**\n\n- `church/fibonacci` (size 6): `fib (a \\| b)` \
                has the wrong result: expected the Church numeral 8, found the Church numeral 7\n";
    assert!(text.ends_with(tail), "{text}");
    // Every row of a table has as many cells as its heading.
    let mut columns = 0;
    for line in text.lines().filter(|line| line.starts_with('|')) {
        let cells = line.replace("\\|", "").matches('|').count();
        if line.starts_with("| workload") {
            columns = cells;
        }
        assert_eq!(cells, columns, "{line}");
    }
}

#[test]
fn json_has_every_number_of_the_report() {
    let text = render(&sample(), Format::Json);
    let expected = r#"{
  "conditions": {
    "profile": "release",
    "threads": 1,
    "size": "full",
    "warm_up": 1,
    "repetitions": 3,
    "quiet_repetitions": null,
    "maximum_seconds": null,
    "minimum_seconds": 0.010000000,
    "machine": {
      "share_closed_subterms": true,
      "collection_minimum_objects": 1048576,
      "collection_growth_factor": 3,
      "collection_young_objects": null,
      "memory": "fresh"
    },
    "processor": "Example \"Fast\" Processor",
    "logical_processors": 2,
    "load_average_before": [0.50, 0.25, 0.12],
    "load_average_after": [1.00, 0.50, 0.25],
    "timed": "the engine's run on a term already in a store; building the term, copying the store and checking the result are not timed"
  },
  "workloads": [
    {
      "name": "loop/flip",
      "family": "loop",
      "engine": "machine",
      "size": 1000000,
      "size_unit": "iterations",
      "status": "measured",
      "terms": 1,
      "rounds": 1,
      "seconds": {
        "minimum": 0.040000000,
        "median": 0.050000000,
        "maximum": 0.060000000,
        "spread": 0.500000,
        "samples": [0.050000000, 0.040000000, 0.060000000],
        "quiet": [false, true, false]
      },
      "quiet_repetitions": 1,
      "elapsed_seconds": 0.200000000,
      "waited_seconds": 0.005000000,
      "others_seconds": 0.031000000,
      "page_faults": 12345,
      "counts": {
        "beta-steps": 4000000,
        "instructions": 10000000,
        "read-back-steps": 7000001,
        "thunks-created": 3000013,
        "thunks-forced": 2000000,
        "collections": 6,
        "peak-survivors": 38,
        "peak-heap-objects": 1048576
      },
      "per_second": {
        "beta-steps": 100000000.0,
        "instructions": 250000000.0,
        "read-back-steps": 175000025.0
      }
    },
    {
      "name": "side-by-side/flip/normal-order",
      "family": "side-by-side",
      "engine": "normal-order",
      "size": 2000,
      "size_unit": "iterations",
      "status": "measured",
      "terms": 2,
      "rounds": 4,
      "seconds": {
        "minimum": 0.002500000,
        "median": 0.002550000,
        "maximum": 0.002600000,
        "spread": 0.040000,
        "samples": [0.002500000, 0.002600000],
        "quiet": [null, null]
      },
      "quiet_repetitions": null,
      "elapsed_seconds": 0.030000000,
      "waited_seconds": null,
      "others_seconds": null,
      "page_faults": null,
      "counts": {
        "beta-steps": 10556,
        "substitutions": 12555,
        "nodes-created": 26172
      },
      "per_second": {
        "beta-steps": 4222400.0,
        "substitutions": 5022000.0,
        "nodes-created": 10468800.0
      }
    },
    {
      "name": "church/fibonacci",
      "family": "church",
      "engine": "machine",
      "size": 6,
      "size_unit": "the argument",
      "status": "failed",
      "failure": "`fib (a | b)` has the wrong result: expected the Church numeral 8, found the Church numeral 7"
    }
  ]
}
"#;
    assert_eq!(text, expected);
}

#[test]
fn json_writes_what_the_system_did_not_say_as_null() {
    let mut report = sample_without_failures();
    report.conditions.processor = None;
    report.conditions.logical_processors = None;
    report.conditions.load_before = None;
    report.conditions.load_after = None;
    report.conditions.options.size = SizeChoice::Fixed(Size::new(12));
    let text = render(&report, Format::Json);
    for member in [
        "\"size\": 12,",
        "\"processor\": null,",
        "\"logical_processors\": null,",
        "\"load_average_before\": null,",
        "\"load_average_after\": null,",
    ] {
        assert!(text.contains(member), "{member} in {text}");
    }
    report.conditions.options.size = SizeChoice::Quick;
    assert!(render(&report, Format::Json).contains("\"size\": \"quick\","));
}

#[test]
fn json_stays_balanced_whatever_the_names_contain() {
    let mut report = sample();
    report.entries[0].name = "odd \"name\" with {braces}, [brackets]: and a \\".to_owned();
    let text = render(&report, Format::Json);
    let mut depth = 0_i64;
    let mut in_string = false;
    let mut escaped = false;
    for character in text.chars() {
        match character {
            _ if escaped => escaped = false,
            '\\' if in_string => escaped = true,
            '"' => in_string = !in_string,
            '{' | '[' if !in_string => depth += 1,
            '}' | ']' if !in_string => depth -= 1,
            _ => {}
        }
        assert!(depth >= 0);
    }
    assert!(!in_string);
    assert_eq!(depth, 0);
    assert!(text.contains(r#""name": "odd \"name\" with {braces}, [brackets]: and a \\","#));
}
