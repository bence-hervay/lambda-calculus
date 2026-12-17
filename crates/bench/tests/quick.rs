//! Every workload at its quick size: the benchmark itself, kept working.
//!
//! This is what `lambda-bench --quick` does. It takes no time to speak of
//! and fails as soon as a workload no longer builds, no longer finishes or
//! no longer arrives at its stated result, whichever engine or component
//! is to blame.

use lambda_bench::command::{Status, execute};
use lambda_bench::measure::{Counter, MeasureOptions, measure_all_with};
use lambda_bench::workload::{self, Engine, Family};

#[test]
fn every_workload_runs_and_gives_the_right_result_at_its_quick_size() {
    let workloads = workload::all();
    let report = measure_all_with(&workloads, MeasureOptions::quick(), |_| {});
    assert_eq!(report.entries.len(), workloads.len());
    for (entry, workload) in report.entries.iter().zip(&workloads) {
        assert_eq!(entry.name, workload.name);
        assert_eq!(entry.size, workload.quick_size, "{}", entry.name);
        let measurement = match &entry.outcome {
            Ok(measurement) => measurement,
            Err(failure) => panic!("{} (size {}): {failure}", entry.name, entry.size),
        };
        assert_eq!(measurement.times.samples().len(), 1, "{}", entry.name);
        let beta_steps = measurement.counts.get(Counter::BetaSteps);
        let instructions = measurement.counts.get(Counter::Instructions);
        match entry.engine {
            Engine::Machine => assert!(instructions.is_some(), "{}", entry.name),
            Engine::NormalOrder => assert!(instructions.is_none(), "{}", entry.name),
            Engine::Frames => {
                assert!(instructions.is_none(), "{}", entry.name);
                assert!(measurement.counts.get(Counter::Frames) > Some(0), "{}", entry.name);
                assert!(measurement.counts.get(Counter::Pixels) > Some(0), "{}", entry.name);
            }
            Engine::Store => {
                assert_eq!(beta_steps, None, "{}", entry.name);
                assert!(measurement.counts.get(Counter::NodesCreated) > Some(0), "{}", entry.name);
                continue;
            }
        }
        assert!(beta_steps > Some(0), "{}", entry.name);
    }
}

#[test]
fn every_family_and_every_engine_is_measured() {
    let workloads = workload::all();
    for family in Family::ALL {
        assert!(workloads.iter().any(|workload| workload.family == family), "{family}");
    }
    for engine in Engine::ALL {
        assert!(workloads.iter().any(|workload| workload.engine == engine), "{engine}");
    }
}

#[test]
fn the_command_reports_a_quick_run_of_everything_as_a_success() {
    let mut output = Vec::new();
    let mut progress = Vec::new();
    let status = execute(["--quick".to_owned()], &mut output, &mut progress);
    assert_eq!(status.ok(), Some(Status::Succeeded));
    let output = String::from_utf8(output).unwrap();
    let progress = String::from_utf8(progress).unwrap();
    let workloads = workload::all();
    assert_eq!(progress.lines().count(), workloads.len());
    for workload in &workloads {
        // Once in each of the two tables.
        let rows = output.lines().filter(|line| line.starts_with(&format!("{} ", workload.name)));
        assert_eq!(rows.count(), 2, "{}", workload.name);
    }
    assert!(output.contains("\nSizes: each workload's quick size.\n"), "{output}");
    assert!(!output.contains("FAILED"), "{output}");
}
