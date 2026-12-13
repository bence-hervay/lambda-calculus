//! `lambda library`.

use lambda_cli::ExitStatus;
use lambda_library::StandardLibrary;
use lambda_library::cost::law::{LawKind, Unit};

use crate::support::{Scratch, lambda, output, refusal, usage_error};

/// The cells of a line of a table: what lies between runs of two spaces or
/// more.
fn columns(line: &str) -> Vec<String> {
    line.split("  ").filter(|cell| !cell.is_empty()).map(|cell| cell.trim().to_owned()).collect()
}

#[test]
fn the_list_has_every_component_with_its_type_and_its_sizes() {
    let list = output(&["library", "list"]);
    let lines: Vec<&str> = list.lines().collect();
    assert_eq!(
        columns(lines[0]),
        ["group", "name", "type", "tree nodes", "graph nodes", "blc bits"]
    );
    assert_eq!(columns(lines[1]), ["boolean", "true", "Boolean", "3", "3", "7"]);
    assert_eq!(columns(lines[2]), ["boolean", "false", "Boolean", "3", "3", "6"]);
    assert_eq!(columns(lines[3]), ["boolean", "if", "Boolean → A → A → A", "8", "8", "19"]);
    assert!(lines.len() > 60, "{} lines", lines.len());
    assert!(lines.iter().all(|line| !line.ends_with(' ')), "no line ends in white space");
    let names: Vec<String> = lines[1..].iter().map(|line| columns(line)[1].clone()).collect();
    for name in ["church_add", "binary_add", "fix", "pair", "map"] {
        assert!(names.iter().any(|listed| listed == name), "{name}");
    }
}

#[test]
fn the_list_as_json_has_the_same_rows_under_the_same_names() {
    let json = output(&["library", "list", "--json"]);
    assert!(json.starts_with(
        "[\n  {\n    \"group\": \"boolean\",\n    \"name\": \"true\",\n    \"type\": \"Boolean\",\n    \
         \"tree_nodes\": 3,\n    \"graph_nodes\": 3,\n    \"blc_bits\": 7\n  },\n"
    ), "{json}");
    assert!(json.ends_with("  }\n]\n"));
    let rows = output(&["library", "list"]).lines().count() - 1;
    assert_eq!(json.matches("\"name\": ").count(), rows);
}

#[test]
fn the_sizes_in_the_list_are_those_measure_reports() {
    let list = output(&["library", "list"]);
    let row = list.lines().find(|line| line.contains(" church_add ")).unwrap();
    let numbers: Vec<&str> = row.split_whitespace().rev().take(3).collect();
    let measured = output(&["measure", "--library", "church_add"]);
    assert!(measured.contains(&format!("tree nodes         {}\n", numbers[2])), "{row}");
    assert!(measured.contains(&format!("graph nodes        {}\n", numbers[1])), "{row}");
    assert!(measured.contains(&format!("blc bits           {}\n", numbers[0])), "{row}");
}

#[test]
fn a_component_is_shown_as_a_term_in_any_format() {
    assert_eq!(output(&["library", "show", "church_add"]), "λa b c d. a c (b c d)\n");
    assert_eq!(
        output(&["library", "show", "church_add", "--to", "de-bruijn-1"]),
        "λ λ λ λ 4 2 (3 2 1)\n"
    );
    assert_eq!(
        output(&["library", "show", "--to", "blc", "church_add"]),
        "000000000101111101100101111011010\n"
    );
    assert_eq!(output(&["library", "show", "true", "--lambda", "backslash"]), "\\a b. a\n");
    let packed = lambda(&["library", "show", "true", "--to", "blc-bytes"]);
    assert_eq!(
        (packed.status, packed.output.as_slice()),
        (ExitStatus::Success, &[0b0000_1100][..])
    );
    // What is shown is what the name stands for in named text.
    assert_eq!(
        output(&["convert", "--library", "church_add"]),
        output(&["library", "show", "church_add"])
    );
}

#[test]
fn a_linked_component_binds_what_it_uses_once_and_means_the_same() {
    let show = |arguments: &[&str]| {
        let words: Vec<&str> = ["library", "show", "church_equal"]
            .into_iter()
            .chain(arguments.iter().copied())
            .collect();
        output(&words)
    };
    let (spliced, linked) = (show(&[]), show(&["--linked"]));
    assert!(linked.starts_with("(λa"), "the uses are bound around the term: {linked}");
    assert!(linked.len() < spliced.len(), "{linked}");
    assert!(show(&["--linked", "--to", "blc"]).len() < show(&["--to", "blc"]).len());
    assert_eq!(output(&["reduce", linked.trim_end()]), output(&["reduce", spliced.trim_end()]));
    // A component that uses no other is written as it is.
    assert_eq!(
        output(&["library", "show", "church_add", "--linked"]),
        output(&["library", "show", "church_add"])
    );
}

/// `lambda library show life_step_small` with `arguments`: a component in
/// which linking by nodes binds definitions whose variables, deep inside
/// the term, cost more bits than the copies they save.
fn show_life_step(arguments: &[&str]) -> String {
    let words: Vec<&str> = ["library", "show", "life_step_small"]
        .into_iter()
        .chain(arguments.iter().copied())
        .collect();
    output(&words)
}

#[test]
fn linked_text_binds_the_definitions_that_save_nodes() {
    let (spliced, linked) = (show_life_step(&[]), show_life_step(&["--linked"]));
    assert!(linked.starts_with("(λa"), "the uses are bound around the term: {linked}");
    assert!(linked.len() < spliced.len(), "{} against {}", linked.len(), spliced.len());
}

#[test]
fn a_linked_encoding_binds_only_what_saves_bits() {
    let spliced = show_life_step(&["--to", "blc"]);
    assert_eq!(show_life_step(&["--linked", "--to", "blc"]), spliced, "no binding saves bits here");
    // The same term linked by nodes, as text is, would be longer in bits.
    let by_nodes = output(&["convert", "--to", "blc", show_life_step(&["--linked"]).trim_end()]);
    assert!(by_nodes.len() > spliced.len(), "{} against {}", by_nodes.len(), spliced.len());
}

#[test]
fn a_component_goes_to_a_file_within_the_limits() {
    let scratch = Scratch::new("library-show");
    let path = scratch.path("add.txt");
    assert_eq!(output(&["library", "show", "church_add", "-o", &path]), "");
    assert_eq!(scratch.read("add.txt"), "λa b c d. a c (b c d)\n".as_bytes());
    assert_eq!(
        refusal(&["library", "show", "church_add", "--text-limit", "21"]),
        "error: the text of the term is 22 bytes long, more than the limit of 21; \
         --text-limit sets the limit\n"
    );
    assert_eq!(output(&["library", "show", "church_add", "--text-limit", "22"]).len(), 23);
}

#[test]
fn an_unknown_component_is_refused() {
    for command in ["show", "draw"] {
        assert_eq!(
            refusal(&["library", command, "church_ad"]),
            "error: the standard library has no component `church_ad`; \
             `lambda library list` shows them\n"
        );
    }
    let missing = usage_error(&["library", "show"]);
    assert!(missing.contains("required arguments were not provided:\n  <NAME>"), "{missing}");
}

#[test]
fn a_component_is_drawn_like_any_term() {
    let drawn = output(&["library", "draw", "pair"]);
    assert_eq!(drawn, "▀▀▀▀▀█▀▀▀▀▀\n▀▀▀▀▀█▀▀▀█▀\n▀█▀▀▀█▀▀▀█▀\n █▀▀▀▀   █\n █▀▀▀▀▀▀▀▀\n ▀\n");
    assert_eq!(drawn, output(&["diagram", "--library", "pair"]));
    let ascii =
        output(&["library", "draw", "church_add", "--format", "ascii", "--style", "alternative"]);
    assert_eq!(
        ascii,
        output(&[
            "diagram",
            "--library",
            "--format",
            "ascii",
            "--style",
            "alternative",
            "church_add"
        ])
    );
    let scratch = Scratch::new("library-draw");
    let path = scratch.path("pair.png");
    assert_eq!(output(&["library", "draw", "pair", "--output", &path, "--scale", "4"]), "");
    assert!(scratch.read("pair.png").starts_with(b"\x89PNG\r\n\x1a\n"));
    assert_eq!(
        usage_error(&["library", "draw", "pair", "--scale", "4"]),
        "error: --scale is not for the format blocks: \
         it is for pbm, plain-pbm, pgm, plain-pgm, bmp, png, svg\n"
    );
    assert!(
        refusal(&["library", "draw", "pair", "--pixel-limit", "5"])
            .contains("--pixel-limit sets the limit")
    );
}

#[test]
fn the_cost_table_compares_the_numerals() {
    let table = output(&["library", "costs"]);
    let lines: Vec<&str> = table.lines().collect();
    let cells = |line: &str| -> Vec<String> {
        line.split("  ")
            .filter(|cell| !cell.is_empty())
            .map(|cell| cell.trim().to_owned())
            .collect()
    };
    assert_eq!(
        cells(lines[0]),
        [
            "operation",
            "n",
            "numerals",
            "machine beta steps",
            "instructions",
            "thunks created",
            "normal order beta steps",
            "substitutions",
            "result tree nodes"
        ]
    );
    assert_eq!(cells(lines[1])[..3], ["n + 1", "15", "church"]);
    assert_eq!(cells(lines[2])[..3], ["n + 1", "15", "binary"]);
    assert!(lines.len() > 40, "{} lines", lines.len());
    // Where normal order does not finish within its budget there is a dash.
    assert!(lines.iter().any(|line| cells(line).iter().any(|cell| cell == "-")), "{table}");

    let json = output(&["library", "costs", "--json"]);
    assert!(json.starts_with(
        "[\n  {\n    \"operation\": \"n + 1\",\n    \"n\": 15,\n    \"numerals\": \"church\",\n"
    ));
    assert_eq!(json.matches("\"operation\": ").count(), lines.len() - 1);
    assert!(json.contains("\"normal_order_beta_steps\": null,"), "a dash in text is null in JSON");
}

#[test]
fn the_laws_are_those_the_library_states_in_its_order() {
    let StandardLibrary { components, .. } = StandardLibrary::new();
    let laws = components.laws();
    let rows: Vec<Vec<String>> = output(&["library", "laws"]).lines().map(columns).collect();
    let header =
        ["group", "key", "kind", "inputs", "least size", "greatest size", "unit", "statement"];
    assert_eq!(rows[0], header);
    let listed: Vec<(&str, &str)> =
        rows[1..].iter().map(|row| (row[0].as_str(), row[1].as_str())).collect();
    let stated: Vec<(&str, &str)> =
        laws.iter().map(|listed| (listed.group, listed.key.as_str())).collect();
    assert_eq!(listed, stated);
    for row in &rows[1..] {
        assert_eq!(row.len(), 8, "{row:?}");
        assert!(LawKind::NAMES.contains(&row[2].as_str()), "{row:?}");
        assert!(Unit::NAMES.contains(&row[6].as_str()), "{row:?}");
    }
    // The kinds and units are those of the laws, in their order.
    let kinds: Vec<&str> = laws.iter().map(|listed| listed.law.kind().name()).collect();
    assert_eq!(rows[1..].iter().map(|row| row[2].as_str()).collect::<Vec<_>>(), kinds);
    let units: Vec<&str> = laws.iter().map(|listed| listed.law.unit().name()).collect();
    assert_eq!(rows[1..].iter().map(|row| row[6].as_str()).collect::<Vec<_>>(), units);
    assert_eq!(rows[1][6], "beta-steps");
    // A law stated once per pattern is keyed by its first pattern.
    assert!(rows.iter().any(|row| row[1] == "binary_multiply x x on power(k)"), "{rows:?}");
    // A law on random inputs says which patterns bound its costs.
    assert!(rows.iter().any(|row| row[7] == "between power(k) and ones(k)"), "{rows:?}");
    // A sharing pair says how much dearer the form against its rule is.
    assert!(
        rows.iter().any(|row| row[2] == "sharing"
            && row[7].starts_with("the form against the rule takes at least ")),
        "{rows:?}"
    );
    let json = output(&["library", "laws", "--json"]);
    assert_eq!(json.matches("\"key\": ").count(), laws.len());
    assert!(
        json.contains(
            "\n    \"least_size\": 2,\n    \"greatest_size\": 24,\n    \"unit\": \"beta-steps\",\n"
        ),
        "{json}"
    );
}

#[test]
fn the_library_command_needs_a_subcommand() {
    let message = lambda(&["library"]).failed(ExitStatus::Usage);
    assert!(message.contains("Usage: lambda library <COMMAND>"), "{message}");
    assert!(usage_error(&["library", "erase"]).contains("unrecognized subcommand 'erase'"));
}
