use std::time::Duration;

use lambda_term::Index;

use super::{Format, render};
use crate::json::{Json, parse};
use crate::measure::{Failure, Times};
use crate::reference::{
    Agreement, Beside, ReferenceEntry, ReferenceFailure, ReferenceProblem, ReferenceReport,
    ReferenceTimes, Unmeasured,
};
use crate::workload::Size;

fn milliseconds(times: &[u64]) -> Times {
    Times::new(times.iter().map(|&time| Duration::from_millis(time)).collect()).unwrap()
}

fn beside(agreement: Agreement) -> Beside {
    Beside {
        terms: 1,
        machine: milliseconds(&[50, 55]),
        machine_quiet: true,
        repetitions: 3,
        reference: Ok(ReferenceTimes {
            wall: milliseconds(&[110, 120]),
            own: Some(milliseconds(&[100, 104])),
            steps: Some(12_345_678),
            agreement,
        }),
    }
}

/// A report with one workload of every kind of row.
fn sample() -> ReferenceReport {
    let entry = |name: &str, outcome| ReferenceEntry {
        name: name.to_owned(),
        size: Size::new(18),
        outcome,
    };
    let failed = Beside {
        reference: Err(ReferenceProblem {
            problem: "deep".to_owned(),
            failure: ReferenceFailure::Ended {
                status: "signal: 11 (SIGSEGV)".to_owned(),
                message: None,
            },
        }),
        ..beside(Agreement::Same)
    };
    ReferenceReport {
        conditions: super::super::tests::sample().conditions,
        reference: "/opt/nf".to_owned(),
        entries: vec![
            entry("church/fibonacci", Ok(beside(Agreement::Same))),
            entry(
                "church/odd",
                Ok(beside(Agreement::Different { problem: "fibonacci 18".to_owned() })),
            ),
            entry(
                "church/wide",
                Ok(beside(Agreement::NotComparable {
                    problem: "wide".to_owned(),
                    index: Index::new(50),
                })),
            ),
            entry("church/deep", Ok(failed)),
            entry("side-by-side/flip/normal-order", Err(Unmeasured::NotOnTheMachine)),
            entry(
                "church/broken",
                Err(Unmeasured::Failed(Failure::OutOfFuel {
                    problem: "broken".to_owned(),
                    fuel: lambda_reduce::Fuel::steps(2),
                })),
            ),
        ],
    }
}

#[test]
fn a_table_has_a_row_for_every_workload_and_a_note_where_a_row_needs_one() {
    let text = render(&sample(), Format::Table);
    assert!(text.starts_with("Reference: /opt/nf.\n"), "{text}");
    let row = |name: &str| {
        text.lines().find(|line| line.starts_with(name)).unwrap_or_else(|| panic!("{name}: {text}"))
    };
    let cells: Vec<&str> = row("church/fibonacci ").split_whitespace().collect();
    assert_eq!(
        cells,
        [
            "church/fibonacci",
            "18",
            "1",
            "50.0000",
            "2/3",
            "10.0%",
            "110.0000",
            "100.0000",
            "12,345,678",
            "0.500",
            "same"
        ]
    );
    assert!(row("church/odd ").ends_with("different"));
    assert!(row("church/wide ").ends_with("not comparable"));
    assert!(row("church/deep ").ends_with("nf failed"));
    assert!(row("side-by-side/flip/normal-order ").ends_with("not compared"));
    assert!(text.contains("  church/odd: `fibonacci 18`: nf arrived at a different normal form\n"));
    assert!(text.contains("  church/deep: nf on `deep`: it ended with signal: 11 (SIGSEGV)\n"));
    assert!(text.contains("  side-by-side/flip/normal-order: not on the machine\n"));
    assert!(text.contains("  church/broken: failed on the machine: "));
    assert!(!text.contains("  church/fibonacci:"), "a row that says it all has no note");
    assert!(text.contains("`machine/nf` is `machine ms` over `nf own ms`"));
}

#[test]
fn markdown_has_the_same_rows_as_a_table() {
    let text = render(&sample(), Format::Markdown);
    assert!(text.starts_with("- Reference: /opt/nf.\n"), "{text}");
    assert!(text.contains(
        "| church/fibonacci | 18 | 1 | 50.0000 | 2/3 | 10.0% | 110.0000 | 100.0000 | \
         12,345,678 | 0.500 | same |"
    ));
    assert!(text.contains("- `church/odd`: `fibonacci 18`: nf arrived at a different normal form"));
}

#[test]
fn json_has_every_sample_and_says_why_a_workload_was_not_compared() {
    let text = render(&sample(), Format::Json);
    let document = parse(&text).unwrap();
    assert_eq!(document.member("reference"), Some(&Json::String("/opt/nf".to_owned())));
    let Some(Json::Array(workloads)) = document.member("workloads") else {
        panic!("{text}");
    };
    assert_eq!(workloads.len(), 6);
    let first = &workloads[0];
    assert_eq!(first.member("status"), Some(&Json::String("compared".to_owned())));
    let nf = first.member("nf").unwrap();
    assert_eq!(nf.member("normal_form"), Some(&Json::String("same".to_owned())));
    assert_eq!(nf.member("disagreement"), Some(&Json::Null));
    assert_eq!(nf.member("steps"), Some(&Json::Number("12345678".to_owned())));
    let wall = nf.member("wall_seconds").unwrap();
    assert_eq!(wall.member("minimum"), Some(&Json::Number("0.110000000".to_owned())));
    let failed = &workloads[3];
    assert!(failed.member("nf").unwrap().member("failure").is_some());
    let other = &workloads[4];
    assert_eq!(other.member("status"), Some(&Json::String("not-compared".to_owned())));
    assert_eq!(other.member("reason"), Some(&Json::String("not on the machine".to_owned())));
}
