//! Comparisons as JSON.
//!
//! One object: `before` and `after`, the names of the reports of each
//! side; `conditions`, those the reports do not agree on, with the values
//! of each side; `summary`, how many workloads have each verdict and the
//! geometric means of the ratios; and `workloads`, with for each its
//! `verdict`, its `ratio` (after over before, `null` where there is none),
//! the counts the change `moved`, and both sides. A side that was measured
//! has `"status": "measured"`, its `size`, the `seconds` it is judged by
//! (`minimum`, `median`, `maximum`, `spread` and the `samples`), whether
//! those are its `quiet` repetitions, how many `repetitions` were timed in
//! all, its `counts` and its `page_faults`. Any other side has its status
//! (`failed`, `unsteady` or `absent`) and, where there is one, the `reason`.

use std::io::{self, Write};

use crate::compare::{Comparison, Pooled, Row, Standing, Verdict};
use crate::json::write::{array, decimal, indented, null, object, seconds, string};

/// Writes `comparison` as JSON, indented, with a final line break.
pub(super) fn write(comparison: &Comparison, writer: &mut impl Write) -> io::Result<()> {
    let strings = |texts: &[String]| {
        let texts: Vec<String> = texts.iter().map(|text| string(text)).collect();
        array(&texts)
    };
    let conditions: Vec<String> = comparison
        .conditions
        .iter()
        .map(|difference| {
            object(&[
                ("name", string(&difference.name)),
                ("before", strings(&difference.before)),
                ("after", strings(&difference.after)),
            ])
        })
        .collect();
    let workloads: Vec<String> = comparison.rows.iter().map(row).collect();
    let document = object(&[
        ("before", strings(&comparison.before)),
        ("after", strings(&comparison.after)),
        ("conditions", array(&conditions)),
        ("summary", summary(comparison)),
        ("workloads", array(&workloads)),
    ]);
    writeln!(writer, "{}", indented(&document))
}

fn summary(comparison: &Comparison) -> String {
    let verdicts: Vec<(&str, String)> = Verdict::ALL
        .into_iter()
        .map(|verdict| (verdict.name(), comparison.count(verdict).to_string()))
        .collect();
    let mean = |verdicts: &[Verdict]| {
        comparison.mean_ratio(verdicts).map_or_else(null, |(mean, _)| decimal(mean, 6))
    };
    object(&[
        ("verdicts", object(&verdicts)),
        ("mean_ratio_faster_or_slower", mean(&[Verdict::Faster, Verdict::Slower])),
        ("mean_ratio_in_quiet", mean(&[Verdict::Faster, Verdict::Slower, Verdict::InsideTheNoise])),
    ])
}

fn row(row: &Row) -> String {
    let count = |count: Option<u64>| count.map_or_else(null, |count| count.to_string());
    let moved: Vec<String> = row
        .moved_counts()
        .into_iter()
        .map(|(counter, before, after)| {
            object(&[
                ("counter", string(&counter)),
                ("before", count(before)),
                ("after", count(after)),
            ])
        })
        .collect();
    object(&[
        ("name", string(&row.name)),
        ("verdict", string(row.verdict().name())),
        ("ratio", row.ratio().map_or_else(null, |ratio| decimal(ratio, 6))),
        ("moved", array(&moved)),
        ("before", standing(&row.before)),
        ("after", standing(&row.after)),
    ])
}

fn standing(standing: &Standing) -> String {
    match standing {
        Standing::Measured(pooled) => measured(pooled),
        Standing::Failed(reason) => {
            object(&[("status", string("failed")), ("reason", string(reason))])
        }
        Standing::Unsteady(reason) => {
            object(&[("status", string("unsteady")), ("reason", string(reason))])
        }
        Standing::Absent => object(&[("status", string("absent"))]),
    }
}

fn measured(pooled: &Pooled) -> String {
    let Pooled { size, times, quiet, repetitions, counts, page_faults } = pooled;
    let samples: Vec<String> = times.samples().iter().map(|&time| seconds(time)).collect();
    let counts: Vec<(&str, String)> =
        counts.iter().map(|(name, count)| (name.as_str(), count.to_string())).collect();
    object(&[
        ("status", string("measured")),
        ("size", size.to_string()),
        (
            "seconds",
            object(&[
                ("minimum", seconds(times.minimum())),
                ("median", seconds(times.median())),
                ("maximum", seconds(times.maximum())),
                ("spread", decimal(times.spread(), 6)),
                ("samples", array(&samples)),
            ]),
        ),
        ("quiet", quiet.to_string()),
        ("repetitions", repetitions.to_string()),
        ("counts", object(&counts)),
        ("page_faults", page_faults.map_or_else(null, |faults| faults.to_string())),
    ])
}
