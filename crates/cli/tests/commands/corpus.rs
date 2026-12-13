//! `lambda corpus`.

use lambda_cli::ExitStatus;

use crate::support::{lambda, output, refusal, usage_error};

#[test]
fn the_list_names_every_suite_with_its_number_of_cases() {
    assert_eq!(
        output(&["corpus", "list"]),
        "\
suite                   cases
combinators                36
booleans                   31
numerals                   44
data                       35
recursion                  24
strategies                 20
binders                    35
capture                    28
sharing                    16
divergence                 20
strong-reduction-tests   1197
"
    );
    let json = output(&["corpus", "list", "--json"]);
    assert!(json.starts_with("[\n  {\n    \"suite\": \"combinators\",\n    \"cases\": 36\n  },\n"));
    assert!(json.ends_with(
        "  {\n    \"suite\": \"strong-reduction-tests\",\n    \"cases\": 1197\n  }\n]\n"
    ));
}

#[test]
fn the_machine_passes_the_suites_it_is_run_on() {
    assert_eq!(
        output(&["corpus", "run", "combinators", "booleans"]),
        "\
suite        cases  passed  failed  unfinished
combinators     36      36       0           0
booleans        31      31       0           0
total           67      67       0           0
"
    );
}

#[test]
fn every_engine_that_normalises_passes_a_small_suite() {
    let engines: [&[&str]; 4] = [
        &["-e", "machine"],
        &["-e", "stepper"],
        &["-e", "stepper", "-s", "normal-order"],
        &["-e", "specification"],
    ];
    for engine in engines {
        let arguments: Vec<&str> =
            ["corpus", "run", "booleans"].into_iter().chain(engine.iter().copied()).collect();
        assert_eq!(
            output(&arguments),
            "suite     cases  passed  failed  unfinished\n\
             booleans     31      31       0           0\n\
             total        31      31       0           0\n",
            "{engine:?}"
        );
    }
}

#[test]
fn the_whole_corpus_passes_on_the_machine() {
    let report = output(&["corpus", "run"]);
    let total = report.lines().last().unwrap();
    let cells: Vec<&str> = total.split_whitespace().collect();
    assert_eq!(cells, ["total", "1486", "1486", "0", "0"]);
    assert_eq!(report.lines().count(), 1 + 11 + 1, "a heading, every suite, and the total");
}

#[test]
fn cases_that_run_out_of_fuel_are_listed_and_change_the_status() {
    let run = lambda(&["corpus", "run", "sharing", "--engine", "stepper", "--fuel", "30"]);
    assert_eq!(run.status, ExitStatus::Unfinished);
    assert_eq!(run.error, "");
    let report = run.text();
    assert!(
        report.starts_with(
            "suite    cases  passed  failed  unfinished\n\
         sharing     16       6       0          10\n\
         total       16       6       0          10\n\
         \n\
         verdict     beta steps  suite    case\n\
         unfinished          30  sharing  a duplicated argument that takes work\n\
         unfinished          30  sharing  ten duplications\n"
        ),
        "{report}"
    );
    assert_eq!(report.lines().count(), 3 + 1 + 1 + 10);
    // With enough fuel the same engine passes more of them.
    let more = lambda(&["corpus", "run", "sharing", "--engine", "stepper", "--fuel", "3000"]);
    assert!(
        more.text().contains("sharing     16      15       0           1\n"),
        "{}",
        more.text()
    );
}

#[test]
fn a_case_that_ought_to_diverge_passes_by_using_up_its_fuel() {
    let report = output(&["corpus", "run", "divergence", "--divergence-fuel", "3", "--cases"]);
    let lines: Vec<&str> = report.lines().collect();
    assert_eq!(lines[1], "divergence     20      20       0           0");
    assert_eq!(lines[4], "verdict  beta steps  suite       case");
    assert_eq!(
        lines[5],
        "passed            3  divergence  omega applied to itself reduces to itself"
    );
    assert_eq!(lines.len(), 5 + 20, "every case is listed");
    assert!(lines[5..].iter().all(|line| line.starts_with("passed ")));
}

#[test]
fn the_report_as_json_has_the_task_the_suites_the_total_and_the_cases() {
    assert_eq!(
        output(&["corpus", "run", "booleans", "--json"]),
        r#"{
  "engine": "machine",
  "fuel": 1000000,
  "read_back_limit": 50000000,
  "divergence_fuel": 500,
  "suites": [
    {
      "suite": "booleans",
      "cases": 31,
      "passed": 31,
      "failed": 0,
      "unfinished": 0
    }
  ],
  "total": {
    "cases": 31,
    "passed": 31,
    "failed": 0,
    "unfinished": 0
  },
  "cases": []
}
"#
    );
    let unfinished =
        lambda(&["corpus", "run", "sharing", "-e", "stepper", "--fuel", "30", "--json"]);
    assert_eq!(unfinished.status, ExitStatus::Unfinished);
    let json = unfinished.text();
    assert!(json.contains(
        "\"engine\": \"stepper\",\n  \"strategy\": \"normal-order\",\n  \"fuel\": 30,\n"
    ));
    assert!(
        json.ends_with(
            "    {\n      \"verdict\": \"unfinished\",\n      \"beta_steps\": 30,\n      \
         \"suite\": \"sharing\",\n      \"case\": \"four to the power four\"\n    }\n  ]\n}\n"
        ),
        "{json}"
    );
}

#[test]
fn an_unknown_suite_is_answered_with_the_suites_there_are() {
    assert_eq!(
        refusal(&["corpus", "run", "numbers"]),
        "error: the corpus has no suite `numbers`: expected combinators, booleans, numerals, \
         data, recursion, strategies, binders, capture, sharing, divergence or \
         strong-reduction-tests\n"
    );
    assert!(refusal(&["corpus", "run", "booleans", "numbers"]).contains("no suite `numbers`"));
}

#[test]
fn a_strategy_that_stops_before_the_normal_form_cannot_be_checked() {
    for strategy in ["call-by-name", "call-by-value"] {
        assert_eq!(
            usage_error(&["corpus", "run", "booleans", "-e", "stepper", "-s", strategy]),
            format!(
                "error: the corpus states normal forms, and the stepper {strategy} stops before \
                 it has reached one: choose a strategy that reduces everywhere\n"
            )
        );
    }
    let machine = usage_error(&["corpus", "run", "booleans", "-s", "normal-order"]);
    assert!(machine.contains("--strategy normal-order is for the stepper"), "{machine}");
}

#[test]
fn the_corpus_command_needs_a_subcommand() {
    let message = lambda(&["corpus"]).failed(ExitStatus::Usage);
    assert!(message.contains("Usage: lambda corpus <COMMAND>"), "{message}");
}

#[test]
fn the_help_of_the_fuel_gives_the_default_of_every_engine() {
    let help = output(&["corpus", "run", "--help"]);
    let fuel = help.split("--fuel <STEPS>").nth(1).expect("the help has --fuel");
    let paragraph = fuel.split("\n\n  ").next().unwrap_or(fuel);
    assert!(paragraph.contains("The most beta-steps a case with a normal form may take"), "{fuel}");
    for engine in ["machine", "stepper", "specification"] {
        assert!(paragraph.contains(&format!(" for the {engine}")), "{engine}: {paragraph}");
    }
}
