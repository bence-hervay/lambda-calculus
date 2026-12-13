//! `lambda measure`.

use lambda_cli::ExitStatus;

use crate::support::{lambda, output, refusal, usage_error, without_peak_heap};

const TWO_SIZES: &str = "\
tree nodes         7
graph nodes        6
variables          3
height             4
free depth         0
normal form        yes
named bytes        14
de bruijn 0 bytes  13
de bruijn 1 bytes  13
blc bits           16
blc bytes          2
diagram width      11
diagram height     9
diagram segments   9
";

#[test]
fn the_sizes_of_a_term_are_reported_as_aligned_text() {
    assert_eq!(output(&["measure", "λf x. f (f x)"]), TWO_SIZES);
    // The sizes are those the other commands produce.
    assert_eq!(output(&["convert", "λf x. f (f x)"]).len(), 14 + 1);
    assert_eq!(output(&["convert", "--to", "de-bruijn-0", "λf x. f (f x)"]).len(), 13 + 1);
    assert_eq!(output(&["convert", "--to", "blc", "λf x. f (f x)"]).len(), 16 + 1);
    assert_eq!(
        output(&["diagram", "--extent", "λf x. f (f x)"]),
        "width     11\nheight    9\nsegments  9\n"
    );
}

#[test]
fn the_same_sizes_are_reported_as_json_under_the_same_names() {
    let json = output(&["measure", "--json", "λf x. f (f x)"]);
    let expected: String = TWO_SIZES
        .lines()
        .map(|line| {
            let (label, value) = line.rsplit_once(' ').unwrap();
            let key = label.trim_end().replace(' ', "_");
            let value = match value {
                "yes" => "true",
                number => number,
            };
            format!("  \"{key}\": {value}")
        })
        .collect::<Vec<_>>()
        .join(",\n");
    assert_eq!(json, format!("{{\n{expected}\n}}\n"));
}

#[test]
fn sharing_shows_in_the_difference_between_tree_and_graph() {
    let report = output(&["measure", "(λx. x x) (λx. x x)"]);
    assert!(report.contains("tree nodes         9\ngraph nodes        4\n"), "{report}");
    assert!(report.contains("normal form        no\n"), "{report}");
}

#[test]
fn an_open_term_reports_its_free_depth() {
    let report = output(&["measure", "--from", "de-bruijn-0", "--free-depth", "3", "λ 3 0"]);
    assert!(report.contains("free depth         3\n"), "{report}");
    assert!(report.contains("named bytes        8\n"), "λd. c d, counted in bytes: {report}");
    let named = output(&["measure", "--free", "first,second", "second"]);
    assert!(named.contains("free depth         1\n"), "only the innermost is used: {named}");
    assert!(named.contains("named bytes        6\n"), "{named}");
}

#[test]
fn the_diagram_is_measured_in_the_style_asked_for() {
    let alternative = output(&["measure", "--style", "alternative", "λf x. f (f x)"]);
    assert!(
        alternative
            .ends_with("diagram width      11\ndiagram height     7\ndiagram segments   10\n"),
        "{alternative}"
    );
    assert!(
        usage_error(&["measure", "--style", "cubist", "λx. x"])
            .contains("[possible values: standard, alternative]")
    );
}

#[test]
fn the_costs_of_reducing_are_reported_for_every_engine() {
    let report = output(&["measure", "--reduce", "--fuel", "20", "(λx. x x) (λx. x x)"]);
    let (sizes, reductions) = report.split_once("\n\n").unwrap();
    assert!(sizes.starts_with("tree nodes         9\n"), "{sizes}");
    assert_eq!(
        without_peak_heap(reductions),
        "\
reduction by the machine
  fuel               20
  read back limit    50000000
  outcome            out-of-fuel
  beta steps         20
  instructions       43
  thunks created     1
  thunks forced      1
  read back steps    0
  collections        0
  peak survivors     0
  peak heap objects  …

reduction by the stepper normal-order
  fuel           20
  outcome        out-of-fuel
  beta steps     20
  substitutions  40
  nodes created  0

reduction by the stepper applicative-order
  fuel           20
  outcome        out-of-fuel
  beta steps     20
  substitutions  40
  nodes created  0

reduction by the stepper call-by-name
  fuel           20
  outcome        out-of-fuel
  beta steps     20
  substitutions  40
  nodes created  0

reduction by the stepper call-by-value
  fuel           20
  outcome        out-of-fuel
  beta steps     20
  substitutions  40
  nodes created  0

reduction by the specification
  fuel        20
  outcome     out-of-fuel
  beta steps  20
"
    );
}

#[test]
fn the_machine_measured_runs_out_of_read_back_where_it_is_told_to() {
    let report =
        output(&["measure", "--reduce", "--read-back", "1", "(λf x. f (f x)) (λf x. f (f x))"]);
    let machine = report.split("\n\n").nth(1).unwrap();
    assert!(machine.starts_with("reduction by the machine\n  fuel               1000000\n  read back limit    1\n  outcome            out-of-read-back\n"), "{machine}");
    assert!(machine.contains("\n  read back steps    1\n"), "{machine}");
    // The other engines do not read back and run as they would.
    let stepper = report.split("\n\n").nth(2).unwrap();
    assert!(stepper.contains("\n  outcome        finished\n"), "{stepper}");
    let alone = usage_error(&["measure", "--read-back", "1", "λx. x"]);
    assert!(alone.contains("--reduce"), "{alone}");
}

#[test]
fn every_engine_has_its_default_fuel_and_its_own_copy_of_the_term() {
    let json = output(&["measure", "--reduce", "--json", "(λf x. f (f x)) (λf x. f (f x))"]);
    let reductions = json.split_once("\"reductions\": [").unwrap().1;
    assert_eq!(reductions.matches("\"outcome\": \"finished\"").count(), 6);
    assert!(reductions.contains(
        "    {\n      \"engine\": \"stepper\",\n      \"strategy\": \"normal-order\",\n      \
         \"fuel\": 10000,\n      \"outcome\": \"finished\",\n      \"metrics\": {\n        \
         \"beta_steps\": 6,\n        \"substitutions\": 10,\n        \"nodes_created\": 19\n      }\n    }"
    ));
    assert!(reductions.contains("\"engine\": \"machine\",\n      \"fuel\": 1000000,"));
    assert!(reductions.contains(
        "\"engine\": \"specification\",\n      \"fuel\": 10000,\n      \"outcome\": \"finished\",\n      \
         \"metrics\": {\n        \"beta_steps\": 6\n      }"
    ));
    // The order of the runs changes nothing: each counts the nodes it built itself.
    let alone =
        lambda(&["reduce", "-e", "stepper", "--metrics", "(λf x. f (f x)) (λf x. f (f x))"]);
    assert!(alone.error.ends_with("substitutions  10\nnodes created  19\n"), "{}", alone.error);
}

#[test]
fn an_engine_that_does_not_take_the_term_or_stops_early_is_part_of_the_report() {
    let growing = lambda(&["measure", "--reduce", "--fuel", "300", "(λx. x x x) (λx. x x x)"]);
    assert_eq!(growing.status, ExitStatus::Success, "a run that does not finish is a measurement");
    let report = growing.text();
    // The specification ran as far as it is run: what it counted is there.
    assert!(
        report.ends_with(
            "reduction by the specification\n  fuel        300\n  outcome     outgrown\n  \
             reason      the next term has 2001 nodes, and the specification is run on at most \
             2000\n  beta steps  283\n"
        ),
        "{report}"
    );
    let large = format!("{}λx. x{}", "(".repeat(667), " (λx. x))".repeat(667));
    let json = output(&["measure", "--reduce", "--json", &large]);
    assert!(json.contains(
        "\"engine\": \"specification\",\n      \"fuel\": 10000,\n      \"outcome\": \"refused\",\n      \
         \"reason\": \"the term has 2003 nodes, and the specification is run on at most 2000; \
         the other engines have no such bound\",\n      \"metrics\": {}\n"
    ), "{json}");
}

#[test]
fn fuel_is_for_reductions() {
    let alone = usage_error(&["measure", "--fuel", "3", "λx. x"]);
    assert!(alone.contains("required arguments were not provided:\n  --reduce"), "{alone}");
}

#[test]
fn a_malformed_term_is_refused() {
    assert_eq!(
        refusal(&["measure", "--from", "blc", "0011"]),
        "error: <argument>:1:5: the term is incomplete at bit 4\n0011\n    ^\n"
    );
}
