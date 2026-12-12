//! Tests of the comparison's formats, on one comparison with a row of
//! each kind.

use super::*;
use crate::compare::tests::{measured, sample, source};
use crate::compare::{RecordedWorkload, compare};
use crate::json;

/// A comparison with a workload that became faster, one inside the noise,
/// one that was disturbed, one whose work changed and that became slower,
/// one that failed after, and one that only the side after has.
fn comparison() -> Comparison {
    let quiet =
        |times: &[u64]| -> Vec<_> { times.iter().map(|&time| sample(time, Some(true))).collect() };
    let failed = RecordedWorkload {
        name: "broken | pipe".to_owned(),
        size: 10,
        outcome: Err("it has the wrong result".to_owned()),
    };
    let mut reworked = measured("reworked", &quiet(&[2_500]));
    if let Ok(recorded) = &mut reworked.outcome {
        recorded.counts[1].1 = 1_234_567;
    }
    let before = [
        source(
            "before-1.json",
            "0.10",
            vec![
                measured("church/faster", &quiet(&[2_000, 2_100])),
                measured("noise", &quiet(&[1_000, 1_100])),
                measured("disturbed", &[sample(3_000, Some(false)), sample(3_300, None)]),
                measured("reworked", &quiet(&[2_000])),
                measured("broken | pipe", &quiet(&[1_000])),
            ],
        ),
        source("before-2.json", "0.30", vec![measured("church/faster", &quiet(&[2_050]))]),
    ];
    let after = [source(
        "after.json",
        "0.10",
        vec![
            measured("church/faster", &[sample(1_000, Some(true)), sample(900, Some(false))]),
            measured("noise", &quiet(&[990, 1_050])),
            measured("disturbed", &quiet(&[1_500])),
            reworked,
            failed,
            measured("new", &quiet(&[10])),
        ],
    )];
    compare(&before, &after)
}

#[test]
fn the_table_has_a_row_per_workload_and_says_what_the_rows_come_to() {
    let expected = "\
Before: before-1.json, before-2.json.
After: after.json.

conditions that differ  before       after
----------------------  -----------  -----
load                    0.10 | 0.30  0.10

workload       size  before ms  after ms  after/before  verdict           quiet before  quiet after  spread before  spread after  M beta/s before  M beta/s after
-------------  ----  ---------  --------  ------------  ----------------  ------------  -----------  -------------  ------------  ---------------  --------------
church/faster    10     2.0000    1.0000         0.500  faster                     3/3          1/2           5.0%          0.0%             0.05            0.10
noise            10     1.0000    0.9900         0.990  inside the noise           2/2          2/2          10.0%          6.1%             0.10            0.10
disturbed        10     3.0000    1.5000         0.500  disturbed                  0/2          1/1          10.0%          0.0%             0.03            0.07
reworked         10     2.0000    2.5000         1.250  slower                     1/1          1/1           0.0%          0.0%             0.05            0.04
broken | pipe    10     1.0000         -             -  no comparison              1/1            -           0.0%             -             0.10               -
new              10          -    0.0100             -  no comparison                -          1/1              -          0.0%                -           10.00

6 workloads: 1 faster, 1 slower, 1 inside the noise, 1 disturbed, 2 no comparison.
Geometric mean of after/before: 0.852 over the 3 compared in quiet, and 0.791 over the 2 of them that are faster or slower.

  reworked: counts moved: thunks-created 7 before and 1,234,567 after
  broken | pipe: failed after: it has the wrong result
  new: not in the reports before
";
    let text = render(&comparison(), Format::Table);
    let (table, legend) = text.split_at(expected.len().min(text.len()));
    assert_eq!(table, expected);
    assert_eq!(legend.lines().count(), 1 + LEGEND.len());
    assert!(legend.starts_with("\nA side is judged by its quiet repetitions"));
}

#[test]
fn a_comparison_in_the_same_conditions_says_so_and_has_no_notes() {
    let quiet = [sample(1_000, Some(true))];
    let before = [source("b.json", "0.10", vec![measured("only", &quiet)])];
    let after = [source("a.json", "0.10", vec![measured("only", &quiet)])];
    let text = render(&compare(&before, &after), Format::Table);
    assert!(text.contains("\nConditions: the same in every report.\n"), "{text}");
    assert!(text.contains("\n1 workload: 1 inside the noise.\n"), "{text}");
    assert!(
        text.contains("\nGeometric mean of after/before: 1.000 over the 1 compared in quiet.\n"),
        "{text}"
    );
    assert!(!text.contains("\n  only:"), "{text}");

    let markdown = render(&compare(&before, &after), Format::Markdown);
    assert!(markdown.contains("- Conditions: the same in every report.\n"), "{markdown}");
}

#[test]
fn an_empty_comparison_is_written_without_a_mean() {
    let text = render(&compare(&[], &[]), Format::Table);
    assert!(text.contains("\n0 workloads.\n"), "{text}");
    assert!(!text.contains("Geometric mean"), "{text}");
}

#[test]
fn markdown_has_the_same_cells_and_keeps_bars_out_of_them() {
    let text = render(&comparison(), Format::Markdown);
    let expected_start = "\
- Before: before-1.json, before-2.json.
- After: after.json.

| conditions that differ | before | after |
| :--- | :--- | :--- |
| load | 0.10 \\| 0.30 | 0.10 |

| workload | size | before ms | after ms | after/before | verdict | quiet before | quiet after | spread before | spread after | M beta/s before | M beta/s after |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| church/faster | 10 | 2.0000 | 1.0000 | 0.500 | faster | 3/3 | 1/2 | 5.0% | 0.0% | 0.05 | 0.10 |
";
    assert!(text.starts_with(expected_start), "{text}");
    assert!(
        text.contains("| broken \\| pipe | 10 | 1.0000 | - | - | no comparison | 1/1 | - | 0.0% | - | 0.10 | - |\n"),
        "{text}"
    );
    assert!(
        text.contains("\n- `broken | pipe`: failed after: it has the wrong result\n"),
        "{text}"
    );
    assert!(text.contains("\n6 workloads: 1 faster, 1 slower"), "{text}");
    // Every row of the two tables has as many cells as its heading.
    for line in text.lines().filter(|line| line.starts_with("| ")) {
        let bars = line.replace("\\|", "").matches('|').count();
        assert!(bars == 4 || bars == 13, "{line}");
    }
}

#[test]
fn json_has_every_row_with_both_sides() {
    let text = render(&comparison(), Format::Json);
    let document = json::parse(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    let texts = |value: &json::Json| match value {
        json::Json::Array(items) => items
            .iter()
            .map(|item| match item {
                json::Json::String(text) => text.clone(),
                other => panic!("{other:?}"),
            })
            .collect::<Vec<String>>(),
        other => panic!("{other:?}"),
    };
    let number = |value: Option<&json::Json>| match value {
        Some(json::Json::Number(number)) => number.clone(),
        other => panic!("{other:?}"),
    };
    assert_eq!(texts(document.member("before").unwrap()), ["before-1.json", "before-2.json"]);
    assert_eq!(texts(document.member("after").unwrap()), ["after.json"]);

    let summary = document.member("summary").unwrap();
    let verdicts = summary.member("verdicts").unwrap();
    assert_eq!(number(verdicts.member("faster")), "1");
    assert_eq!(number(verdicts.member("no comparison")), "2");
    assert_eq!(number(summary.member("mean_ratio_faster_or_slower")), "0.790569");
    assert_eq!(number(summary.member("mean_ratio_in_quiet")), "0.852128");

    let json::Json::Array(workloads) = document.member("workloads").unwrap() else {
        panic!("{text}");
    };
    assert_eq!(workloads.len(), 6);
    let faster = &workloads[0];
    assert_eq!(faster.member("name"), Some(&json::Json::String("church/faster".to_owned())));
    assert_eq!(faster.member("verdict"), Some(&json::Json::String("faster".to_owned())));
    assert_eq!(number(faster.member("ratio")), "0.500000");
    let before = faster.member("before").unwrap();
    assert_eq!(before.member("status"), Some(&json::Json::String("measured".to_owned())));
    assert_eq!(before.member("quiet"), Some(&json::Json::Boolean(true)));
    assert_eq!(number(before.member("repetitions")), "3");
    let seconds = before.member("seconds").unwrap();
    assert_eq!(number(seconds.member("minimum")), "0.002000000");
    assert_eq!(number(seconds.member("maximum")), "0.002100000");
    assert_eq!(number(before.member("counts").unwrap().member("beta-steps")), "100");

    let reworked = &workloads[3];
    let json::Json::Array(moved) = reworked.member("moved").unwrap() else {
        panic!("{text}");
    };
    assert_eq!(moved.len(), 1);
    assert_eq!(number(moved[0].member("after")), "1234567");

    let broken = &workloads[4];
    assert_eq!(broken.member("ratio"), Some(&json::Json::Null));
    let after = broken.member("after").unwrap();
    assert_eq!(after.member("status"), Some(&json::Json::String("failed".to_owned())));
    assert_eq!(
        after.member("reason"),
        Some(&json::Json::String("it has the wrong result".to_owned()))
    );
    let new = &workloads[5];
    let absent =
        json::Json::Object(vec![("status".to_owned(), json::Json::String("absent".to_owned()))]);
    assert_eq!(new.member("before"), Some(&absent));
}
