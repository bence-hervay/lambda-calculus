//! The machine beside `nf`, as JSON.
//!
//! One object: `reference`, the path `nf` was run from; `conditions`, as
//! in a report; and `workloads`, with for each its `name` and `size`, and
//! its `status`. A workload that was set beside `nf` has `"status":
//! "compared"`, its `terms`, the `machine` (the `seconds` it is judged by,
//! as in a report, whether those are `quiet`, and how many `repetitions`
//! were timed) and `nf`: either its `wall_seconds`, `own_seconds` (`null`
//! where it did not report them), `steps` and the `normal_form` agreement,
//! or the `failure` of a run. Any other workload has the status
//! `not-compared` and the `reason`.

use std::io::{self, Write};

use crate::json::write::{array, decimal, indented, null, object, seconds, string};
use crate::measure::Times;
use crate::reference::{Beside, ReferenceEntry, ReferenceReport};

/// Writes `report` as JSON, indented, with a final line break.
pub(super) fn write(report: &ReferenceReport, writer: &mut impl Write) -> io::Result<()> {
    let workloads: Vec<String> = report.entries.iter().map(entry).collect();
    let document = object(&[
        ("reference", string(&report.reference)),
        ("conditions", super::super::json::conditions(&report.conditions)),
        ("workloads", array(&workloads)),
    ]);
    writeln!(writer, "{}", indented(&document))
}

fn entry(entry: &ReferenceEntry) -> String {
    let mut members = vec![("name", string(&entry.name)), ("size", entry.size.get().to_string())];
    match &entry.outcome {
        Ok(beside) => {
            members.push(("status", string("compared")));
            members.extend(beside_members(beside));
        }
        Err(unmeasured) => {
            members.push(("status", string("not-compared")));
            members.push(("reason", string(&unmeasured.to_string())));
        }
    }
    object(&members)
}

fn beside_members(beside: &Beside) -> [(&'static str, String); 3] {
    let machine = object(&[
        ("seconds", times(&beside.machine)),
        ("quiet", beside.machine_quiet.to_string()),
        ("repetitions", beside.repetitions.to_string()),
    ]);
    let reference = match &beside.reference {
        Ok(reference) => object(&[
            ("wall_seconds", times(&reference.wall)),
            ("own_seconds", reference.own.as_ref().map_or_else(null, times)),
            ("steps", reference.steps.map_or_else(null, |steps| steps.to_string())),
            ("normal_form", string(reference.agreement.name())),
            (
                "disagreement",
                if reference.agreement.is_same() {
                    null()
                } else {
                    string(&reference.agreement.to_string())
                },
            ),
        ]),
        Err(problem) => object(&[("failure", string(&problem.to_string()))]),
    };
    [("terms", beside.terms.to_string()), ("machine", machine), ("nf", reference)]
}

fn times(times: &Times) -> String {
    let samples: Vec<String> = times.samples().iter().map(|&time| seconds(time)).collect();
    object(&[
        ("minimum", seconds(times.minimum())),
        ("median", seconds(times.median())),
        ("maximum", seconds(times.maximum())),
        ("spread", decimal(times.spread(), 6)),
        ("samples", array(&samples)),
    ])
}
