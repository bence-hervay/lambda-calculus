//! `lambda reduce`.

use lambda_cli::ExitStatus;

use crate::support::{
    Scratch, lambda, lambda_reading, output, refusal, usage_error, without_peak_heap,
};

/// Church two applied to Church two, and the four it reduces to.
const TWO_TWO: &str = "(λf x. f (f x)) (λf x. f (f x))";
const FOUR: &str = "λa b. a (a (a (a b)))\n";
const OMEGA: &str = "(λx. x x) (λx. x x)";

/// The start and the end of what a run of the machine that took every step
/// of reading back it was allowed says on the error stream; between them
/// is the number of beta-steps it took.
const OUT_OF_READ_BACK: [&str; 2] = [
    "note: out of read-back after ",
    " beta-steps: the machine has taken every step of reading back it may take, the \
     reduction is not finished, and the term written is the one it had reached; --read-back \
     sets the limit\n",
];

/// The steps the machine takes reading back the normal form of `term`, as
/// its metrics report them.
fn read_back_steps(term: &str) -> u64 {
    let run = lambda(&["reduce", "--metrics", term]);
    assert_eq!(run.status, ExitStatus::Success, "{}", run.error);
    let line = run.error.lines().find(|line| line.starts_with("read back steps")).unwrap();
    line["read back steps".len()..].trim().parse().unwrap()
}

/// What a run that used up its fuel says on the error stream.
fn out_of_fuel(beta_steps: u64) -> String {
    format!(
        "note: out of fuel after {beta_steps} beta-steps: the reduction is not finished, and the \
         term written is the one it had reached; --fuel sets the limit\n"
    )
}

#[test]
fn every_engine_reduces_to_the_normal_form() {
    assert_eq!(output(&["reduce", TWO_TWO]), FOUR, "the machine is the default");
    let engines: [&[&str]; 4] = [
        &["--engine", "machine"],
        &["--engine", "stepper"],
        &["-e", "stepper", "-s", "normal-order"],
        &["-e", "stepper", "--strategy", "applicative-order"],
    ];
    for engine in engines {
        let arguments: Vec<&str> =
            ["reduce"].into_iter().chain(engine.iter().copied()).chain([TWO_TWO]).collect();
        assert_eq!(output(&arguments), FOUR, "{engine:?}");
    }
    assert_eq!(output(&["reduce", "-e", "specification", TWO_TWO]), FOUR);
}

#[test]
fn the_weak_strategies_stop_where_they_are_defined_to() {
    let term = "(λx y. (λz. z) x) ((λa. a) (λb. b))";
    let by_name = ["reduce", "-e", "stepper", "-s", "call-by-name", term];
    assert_eq!(output(&by_name), "λa. (λb. b) ((λb. b) (λb. b))\n");
    let by_value = ["reduce", "-e", "stepper", "-s", "call-by-value", term];
    assert_eq!(output(&by_value), "λa. (λb. b) (λb. b)\n");
    assert_eq!(output(&["reduce", "-e", "stepper", term]), "λa b. b\n");
}

#[test]
fn the_result_is_written_in_any_format() {
    assert_eq!(output(&["reduce", "--to", "de-bruijn-0", TWO_TWO]), "λ λ 1 (1 (1 (1 0)))\n");
    assert_eq!(output(&["reduce", "--to", "de-bruijn-1", TWO_TWO]), "λ λ 2 (2 (2 (2 1)))\n");
    assert_eq!(output(&["reduce", "--to", "blc", TWO_TWO]), "00000111001110011100111010\n");
    assert_eq!(output(&["reduce", "--lambda", "backslash", TWO_TWO]), "\\a b. a (a (a (a b)))\n");
    let packed = lambda(&["reduce", "--to", "blc-bytes", "(λx. x) (λy. y)"]);
    assert_eq!((packed.status, packed.output.as_slice()), (ExitStatus::Success, &[0x20][..]));
    let from_bits = ["reduce", "--from", "blc", "--to", "blc", "0100100010"];
    assert_eq!(output(&from_bits), "0010\n");
}

#[test]
fn free_variables_survive_reduction_with_their_names() {
    assert_eq!(output(&["reduce", "--free", "y,z", "(λx. x z) y"]), "y z\n");
    let nameless = [
        "reduce",
        "--from",
        "de-bruijn-0",
        "--free-depth",
        "2",
        "--to",
        "de-bruijn-0",
        "(λ 0 1) 1",
    ];
    assert_eq!(output(&nameless), "1 0\n");
}

#[test]
fn the_library_names_reduce_like_the_terms_they_stand_for() {
    let sum = ["reduce", "--library", "church_add church_one church_one"];
    assert_eq!(output(&sum), "λa b. a (a b)\n");
}

#[test]
fn the_term_is_read_from_standard_input() {
    let reduced = lambda_reading(&["reduce"], "(λx. x) (λy. y)\n".as_bytes());
    assert_eq!(reduced.succeeded(), "λa. a\n");
}

#[test]
fn running_out_of_fuel_has_a_status_of_its_own_and_says_what_was_reached() {
    for engine in ["machine", "stepper", "specification"] {
        let run = lambda(&["reduce", "-e", engine, "--fuel", "10", OMEGA]);
        assert_eq!(run.status, ExitStatus::Unfinished, "{engine}");
        assert_eq!(run.text(), "(λa. a a) (λa. a a)\n", "{engine}");
        assert_eq!(run.error, out_of_fuel(10), "{engine}");
    }
    assert_eq!(ExitStatus::Unfinished.code(), 3);
}

#[test]
fn fuel_that_is_exactly_enough_succeeds_and_one_step_less_does_not() {
    // The machine takes two beta-steps here.
    let term = "(λx. x x) (λy. y)";
    assert_eq!(output(&["reduce", "--fuel", "2", term]), "λa. a\n");
    let short = lambda(&["reduce", "--fuel", "1", term]);
    assert_eq!(short.status, ExitStatus::Unfinished);
    assert_eq!(short.text(), "(λa. a) (λa. a)\n");
    assert_eq!(short.error, out_of_fuel(1));
    let none = lambda(&["reduce", "--fuel", "0", term]);
    assert_eq!((none.status, none.text()), (ExitStatus::Unfinished, "(λa. a a) (λa. a)\n"));
    // A term with nothing to do needs no fuel.
    assert_eq!(output(&["reduce", "--fuel", "0", "λx. x"]), "λa. a\n");
    assert_eq!(output(&["reduce", "--fuel", "unlimited", term]), "λa. a\n");
}

#[test]
fn running_out_of_read_back_leaves_a_run_unfinished_on_the_term_it_reached() {
    let needed = read_back_steps(TWO_TWO);
    let enough = needed.to_string();
    assert_eq!(output(&["reduce", "--read-back", &enough, TWO_TWO]), FOUR);
    let short = (needed - 1).to_string();
    let run = lambda(&["reduce", "--read-back", &short, TWO_TWO]);
    assert_eq!(run.status, ExitStatus::Unfinished);
    let [start, end] = OUT_OF_READ_BACK;
    assert!(run.error.starts_with(start) && run.error.ends_with(end), "{}", run.error);
    let beta_steps = &run.error[start.len()..run.error.len() - end.len()];
    assert!(beta_steps.parse::<u64>().is_ok(), "{beta_steps}");
    // Stopped earlier, the term written is one on the way to the normal form.
    let early = lambda(&["reduce", "--read-back", "3", TWO_TWO]);
    assert_eq!(early.status, ExitStatus::Unfinished);
    assert_eq!(early.text(), "λa b. a (a ((λc. a (a c)) b))\n");
    assert_eq!(early.error, format!("{start}4{end}"));
    assert_eq!(output(&["reduce", early.text().trim_end()]), FOUR);
    // Even a term with nothing to do is read back.
    let none = lambda(&["reduce", "--read-back", "0", "λx. x"]);
    assert_eq!((none.status, none.text()), (ExitStatus::Unfinished, "λa. a\n"));
    assert_eq!(output(&["reduce", "--read-back", "unlimited", TWO_TWO]), FOUR);
}

#[test]
fn a_limit_on_reading_back_without_the_machine_is_a_usage_error() {
    assert_eq!(
        usage_error(&["reduce", "-e", "stepper", "--read-back", "5", "λx. x"]),
        "error: --read-back 5 is for the machine, and the engine is the stepper, whose every \
         step builds its term; add `--engine machine`\n"
    );
    let specification = ["reduce", "-e", "specification", "--read-back", "5", "λx. x"];
    assert!(usage_error(&specification).contains("the engine is the specification"));
    let message = usage_error(&["reduce", "--read-back", "plenty", "λx. x"]);
    assert!(message.contains("invalid value 'plenty' for '--read-back <STEPS>'"), "{message}");
}

#[test]
fn fuel_is_a_whole_number_or_unlimited() {
    let message = usage_error(&["reduce", "--fuel", "plenty", "λx. x"]);
    assert!(message.contains("invalid value 'plenty' for '--fuel <STEPS>'"), "{message}");
    assert!(message.contains("`unlimited`"), "{message}");
}

#[test]
fn the_default_fuel_brings_a_diverging_term_back() {
    for engine in ["machine", "stepper", "specification"] {
        let run = lambda(&["reduce", "-e", engine, OMEGA]);
        assert_eq!(run.status, ExitStatus::Unfinished, "{engine}");
        assert_eq!(run.text(), "(λa. a a) (λa. a a)\n", "{engine}");
    }
}

#[test]
fn a_strategy_without_the_stepper_is_a_usage_error() {
    assert_eq!(
        usage_error(&["reduce", "--strategy", "call-by-value", "λx. x"]),
        "error: --strategy call-by-value is for the stepper, and the engine is the machine, \
         which has one order of its own; add `--engine stepper`\n"
    );
    let specification = ["reduce", "-e", "specification", "-s", "normal-order", "λx. x"];
    assert!(usage_error(&specification).contains("the engine is the specification"));
}

#[test]
fn an_unknown_engine_or_strategy_is_answered_with_those_there_are() {
    assert_eq!(
        usage_error(&["reduce", "--engine", "abacus", "λx. x"]),
        "error: invalid value 'abacus' for '--engine <ENGINE>'\n  \
         [possible values: machine, stepper, specification]\n\n\
         For more information, try '--help'.\n"
    );
    assert_eq!(
        usage_error(&["reduce", "-e", "stepper", "--strategy", "lazy", "λx. x"]),
        "error: invalid value 'lazy' for '--strategy <STRATEGY>'\n  \
         [possible values: normal-order, applicative-order, call-by-name, call-by-value]\n\n\
         For more information, try '--help'.\n"
    );
}

/// The output and the error stream of a run that succeeded.
fn output_and_metrics(arguments: &[&str]) -> (String, String) {
    let run = lambda(arguments);
    assert_eq!(run.status, ExitStatus::Success, "{}", run.error);
    (run.text().to_owned(), run.error)
}

#[test]
fn the_metrics_go_to_standard_error_and_the_output_is_the_term_alone() {
    let by_name =
        ["reduce", "-e", "stepper", "-s", "call-by-name", "--metrics", "(λx y. (λz. z) x) (λa. a)"];
    let (term, metrics) = output_and_metrics(&by_name);
    assert_eq!(term, "λa. (λb. b) (λb. b)\n");
    assert_eq!(
        metrics,
        "engine         stepper\n\
         strategy       call-by-name\n\
         fuel           10000\n\
         outcome        finished\n\
         beta steps     1\n\
         substitutions  1\n\
         nodes created  2\n"
    );
    let specification =
        ["reduce", "-e", "specification", "--metrics", "--fuel", "unlimited", TWO_TWO];
    let (term, metrics) = output_and_metrics(&specification);
    assert_eq!(term, FOUR);
    assert_eq!(
        metrics,
        "engine      specification\n\
         fuel        unlimited\n\
         outcome     finished\n\
         beta steps  6\n"
    );
    let (term, metrics) = output_and_metrics(&["reduce", "--metrics", "(λx. x x) (λy. y)"]);
    assert_eq!(term, "λa. a\n");
    assert_eq!(
        without_peak_heap(&metrics),
        "engine             machine\n\
         fuel               1000000\n\
         read back limit    50000000\n\
         outcome            finished\n\
         beta steps         2\n\
         instructions       7\n\
         thunks created     1\n\
         thunks forced      1\n\
         read back steps    4\n\
         collections        0\n\
         peak survivors     0\n\
         peak heap objects  …\n"
    );
}

#[test]
fn the_output_of_a_run_is_the_same_with_and_without_its_metrics() {
    // What a pipeline reads does not change when the metrics are asked for.
    for arguments in [
        &["reduce", TWO_TWO][..],
        &["reduce", "-e", "stepper", "--trace", TWO_TWO],
        &["reduce", "--to", "blc", TWO_TWO],
        &["reduce", "--to", "blc-bytes", TWO_TWO],
    ] {
        let plain = lambda(arguments);
        let with_metrics: Vec<&str> = arguments.iter().copied().chain(["--metrics"]).collect();
        let measured = lambda(&with_metrics);
        assert_eq!(measured.status, ExitStatus::Success, "{arguments:?}");
        assert_eq!(measured.output, plain.output, "{arguments:?}");
        assert!(measured.error.starts_with("engine "), "{arguments:?}: {}", measured.error);
        assert_eq!(plain.error, "", "{arguments:?}");
    }
}

#[test]
fn the_metrics_of_a_run_out_of_fuel_say_so_before_the_note() {
    let run = lambda(&["reduce", "-e", "stepper", "--fuel", "4", "--metrics", OMEGA]);
    assert_eq!(run.status, ExitStatus::Unfinished);
    assert_eq!(run.text(), "(λa. a a) (λa. a a)\n");
    assert_eq!(
        run.error,
        format!(
            "engine         stepper\n\
             strategy       normal-order\n\
             fuel           4\n\
             outcome        out-of-fuel\n\
             beta steps     4\n\
             substitutions  8\n\
             nodes created  0\n{}",
            out_of_fuel(4)
        )
    );
}

#[test]
fn with_a_file_for_the_term_the_metrics_still_go_to_standard_error() {
    let scratch = Scratch::new("reduce-to-a-file");
    let path = scratch.path("reduced.txt");
    let (written, metrics) = output_and_metrics(&[
        "reduce",
        "-e",
        "specification",
        "-o",
        &path,
        "--metrics",
        "(λx. x) (λy. y)",
    ]);
    assert_eq!(written, "", "the term is in the file");
    assert_eq!(
        metrics,
        "engine      specification\nfuel        10000\noutcome     finished\nbeta steps  1\n"
    );
    assert_eq!(scratch.read("reduced.txt"), "λa. a\n".as_bytes());
    let unwritable = scratch.path("missing/reduced.txt");
    let message = lambda(&["reduce", "-o", &unwritable, "λx. x"]).failed(ExitStatus::InputOutput);
    assert!(message.starts_with(&format!("error: cannot write {unwritable}: ")), "{message}");
}

#[test]
fn the_trace_of_the_stepper_shows_every_term_and_the_redex_contracted_in_it() {
    let trace = ["reduce", "--engine", "stepper", "--trace", "(λx. x x) ((λy. y) (λy. y))"];
    assert_eq!(
        output(&trace),
        "0: (λa. a a) ((λa. a) (λa. a))\n   \
            redex (λa. a a) ((λa. a) (λa. a))\n\
         1: (λa. a) (λa. a) ((λa. a) (λa. a))\n   \
            redex (λa. a) (λa. a)\n\
         2: (λa. a) ((λa. a) (λa. a))\n   \
            redex (λa. a) ((λa. a) (λa. a))\n\
         3: (λa. a) (λa. a)\n   \
            redex (λa. a) (λa. a)\n\
         4: λa. a\n"
    );
    let applicative = [
        "reduce",
        "-e",
        "stepper",
        "-s",
        "applicative-order",
        "--trace",
        "(λx. x x) ((λy. y) (λy. y))",
    ];
    assert_eq!(
        output(&applicative),
        "0: (λa. a a) ((λa. a) (λa. a))\n   \
            redex (λa. a) (λa. a)\n\
         1: (λa. a a) (λa. a)\n   \
            redex (λa. a a) (λa. a)\n\
         2: (λa. a) (λa. a)\n   \
            redex (λa. a) (λa. a)\n\
         3: λa. a\n"
    );
}

#[test]
fn a_trace_is_written_in_the_format_asked_for() {
    let indices = [
        "reduce",
        "-e",
        "stepper",
        "--trace",
        "--to",
        "de-bruijn-0",
        "λy. (λx. λz. (λw. w y) x) y",
    ];
    assert_eq!(
        output(&indices),
        "0: λ (λ λ (λ 0 3) 1) 0\n   \
            redex (λ λ (λ 0 3) 1) 0\n\
         1: λ λ (λ 0 2) 1\n   \
            redex (λ 0 2) 1\n\
         2: λ λ 1 1\n"
    );
}

#[test]
fn a_redex_is_written_as_a_term_of_its_own() {
    // The redex uses `y`, which the term it stands in calls by its name;
    // on its own it is a term with one free variable, named afresh.
    let open = ["reduce", "-e", "stepper", "--trace", "--free", "y", "(λx z. (λw. w) x) y"];
    assert_eq!(
        output(&open),
        "0: (λa b. (λc. c) a) y\n   \
            redex (λb c. (λd. d) b) a\n\
         1: λa. (λb. b) y\n   \
            redex (λc. c) a\n\
         2: λa. y\n"
    );
}

#[test]
fn a_term_already_in_normal_form_is_traced_once() {
    for engine in ["machine", "stepper", "specification"] {
        assert_eq!(output(&["reduce", "--trace", "-e", engine, "λx. x"]), "0: λa. a\n", "{engine}");
        let every = ["reduce", "--trace", "--every", "3", "-e", engine, "λx. x"];
        assert_eq!(output(&every), "0: λa. a\n", "{engine}");
    }
}

#[test]
fn a_trace_at_intervals_shows_the_start_every_interval_and_the_end() {
    assert_eq!(
        output(&["reduce", "--trace", "--every", "2", TWO_TWO]),
        "0: (λa b. a (a b)) (λa b. a (a b))\n\
         2: λa b. (λc d. c (c d)) a ((λc d. c (c d)) a b)\n\
         4: λa b. a (a ((λc. a (a c)) b))\n\
         5: λa b. a (a (a (a b)))\n"
    );
    assert_eq!(
        output(&["reduce", "--trace", "--every", "2", "-e", "specification", TWO_TWO]),
        "0: (λa b. a (a b)) (λa b. a (a b))\n\
         2: λa b. (λc d. c (c d)) a ((λc d. c (c d)) a b)\n\
         4: λa b. a (a ((λc d. c (c d)) a b))\n\
         6: λa b. a (a (a (a b)))\n"
    );
    // At intervals the stepper names no redex: several were contracted.
    let stepper = output(&["reduce", "--trace", "--every", "4", "-e", "stepper", TWO_TWO]);
    assert_eq!(
        stepper,
        "0: (λa b. a (a b)) (λa b. a (a b))\n\
         4: λa b. a (a ((λc d. c (c d)) a b))\n\
         6: λa b. a (a (a (a b)))\n"
    );
}

#[test]
fn the_machine_traces_the_term_its_state_stands_for() {
    let trace = output(&["reduce", "--trace", "(λx. x x) ((λy. y) (λy. y))"]);
    let lines: Vec<&str> = trace.lines().collect();
    assert_eq!(lines.first(), Some(&"0: (λa. a a) ((λa. a) (λa. a))"));
    assert_eq!(
        lines.last(),
        Some(&"3: λa. a"),
        "one step fewer than the stepper: the argument is shared"
    );
    assert!(lines.iter().all(|line| !line.contains("redex")), "the machine names no redex");
    for (number, line) in lines.iter().enumerate() {
        assert!(line.starts_with(&format!("{number}: ")), "{line}");
    }
}

#[test]
fn a_trace_out_of_fuel_ends_on_the_term_reached() {
    let run = lambda(&["reduce", "-e", "stepper", "--trace", "--every", "2", "--fuel", "5", OMEGA]);
    assert_eq!(run.status, ExitStatus::Unfinished);
    assert_eq!(
        run.text(),
        "0: (λa. a a) (λa. a a)\n2: (λa. a a) (λa. a a)\n4: (λa. a a) (λa. a a)\n\
         5: (λa. a a) (λa. a a)\n"
    );
    assert_eq!(run.error, out_of_fuel(5));
}

#[test]
fn an_interval_needs_a_trace_and_is_at_least_one() {
    let alone = usage_error(&["reduce", "--every", "3", "λx. x"]);
    assert!(alone.contains("required arguments were not provided:\n  --trace"), "{alone}");
    assert_eq!(
        usage_error(&["reduce", "--trace", "--every", "0", "λx. x"]),
        "error: invalid value '0' for '--every <STEPS>': \
         \"0\" is not a number of beta-steps of at least 1\n\n\
         For more information, try '--help'.\n"
    );
}

#[test]
fn a_result_over_the_text_limit_is_refused() {
    let message = refusal(&["reduce", "--text-limit", "20", TWO_TWO]);
    assert_eq!(
        message,
        "error: the text of the term is 22 bytes long, more than the limit of 20; \
         --text-limit sets the limit\n"
    );
    assert_eq!(output(&["reduce", "--text-limit", "22", TWO_TWO]), FOUR);
    assert!(refusal(&["reduce", "--to", "blc", "--bit-limit", "25", TWO_TWO]).contains("26 bits"));
    assert_eq!(output(&["reduce", "--to", "blc", "--bit-limit", "26", TWO_TWO]).len(), 27);
}

#[test]
fn a_term_reached_without_fuel_that_is_over_the_limit_is_not_written() {
    let growing = "(λx. x x x) (λx. x x x)";
    let run = lambda(&["reduce", "--fuel", "30", "--text-limit", "200", growing]);
    assert_eq!(run.status, ExitStatus::Unfinished);
    assert_eq!(run.text(), "");
    assert_eq!(
        run.error,
        format!(
            "note: the term the reduction had reached is not written: the text of the term is \
             415 bytes long, more than the limit of 200; --text-limit sets the limit\n{}",
            out_of_fuel(30)
        )
    );
}

#[test]
fn a_trace_stops_at_a_term_over_the_limit() {
    let growing = "(λx. x x x) (λx. x x x)";
    let run = lambda(&["reduce", "-e", "stepper", "--trace", "--text-limit", "40", growing]);
    assert_eq!(run.status, ExitStatus::Refused);
    assert_eq!(
        run.text(),
        "0: (λa. a a a) (λa. a a a)\n   \
            redex (λa. a a a) (λa. a a a)\n\
         1: (λa. a a a) (λa. a a a) (λa. a a a)\n   \
            redex (λa. a a a) (λa. a a a)\n"
    );
    assert_eq!(
        run.error,
        "error: the text of the term is 51 bytes long, more than the limit of 40; \
         --text-limit sets the limit\n"
    );
}

#[test]
fn the_specification_is_kept_to_small_terms() {
    // The identity applied to itself 667 times: 2,003 nodes.
    let large = format!("{}λx. x{}", "(".repeat(667), " (λx. x))".repeat(667));
    let message = refusal(&["reduce", "-e", "specification", &large]);
    assert_eq!(
        message,
        "error: the term has 2003 nodes, and the specification is run on at most 2000; \
         the other engines have no such bound\n"
    );
    assert_eq!(output(&["reduce", &large]), "λa. a\n");
    // One application fewer: 2,000 nodes, as many as it takes.
    let largest = format!("{}λx. x{}", "(".repeat(666), " (λx. x))".repeat(666));
    assert_eq!(output(&["reduce", "-e", "specification", &largest]), "λa. a\n");
}

#[test]
fn a_term_that_grows_to_exactly_the_bound_of_the_specification_is_reduced_on() {
    // (λx. x x x) A with A of 666 nodes is A A A after one step: 2,000
    // nodes. Two more steps leave λa. a … a with 332 occurrences.
    let body = ["a"; 332].join(" ");
    let growing = format!("(λx. x x x) (λy z a. {body})");
    let run = lambda(&["reduce", "-e", "specification", "--metrics", &growing]);
    assert_eq!(run.status, ExitStatus::Success, "{}", run.error);
    assert_eq!(run.text(), format!("λa. {body}\n"));
    assert!(run.error.contains("outcome     finished\nbeta steps  3\n"), "{}", run.error);
}

#[test]
fn a_free_variable_as_far_out_as_the_specification_allows_is_reduced_and_one_further_is_refused() {
    let within = [
        "reduce",
        "-e",
        "specification",
        "--from",
        "de-bruijn-0",
        "--free-depth",
        "1073741824",
        "--to",
        "de-bruijn-0",
        "1073741823",
    ];
    assert_eq!(output(&within), "1073741823\n");
    let beyond = [
        "reduce",
        "-e",
        "specification",
        "--from",
        "de-bruijn-0",
        "--free-depth",
        "1073741825",
        "1073741824",
    ];
    assert_eq!(
        refusal(&beyond),
        "error: the term has 1073741825 free variables, and the specification is run on at \
         most 1073741824; the other engines have no such bound\n"
    );
}

#[test]
fn a_free_variable_as_far_out_as_the_machine_numbers_is_reduced_and_one_further_is_refused() {
    // The outermost of 2^29 free variables: the machine numbers exactly
    // that many binders, and costs nothing for the ones the term does not
    // refer to.
    let arguments = ["reduce", "--from", "de-bruijn-0", "--free-depth", "536870912", "536870911"];
    assert_eq!(output(&arguments), "a\n");
    // One binder further, it is refused with the figures, not a panic.
    assert_eq!(
        refusal(&["reduce", "--from", "de-bruijn-0", "--free-depth", "536870913", "536870912"]),
        "error: the free variables of the term refer to 536870913 binders, more than the \
         536870912 the machine numbers\n"
    );
    // A term that refers to none of the binders beyond is not.
    let near = ["reduce", "--from", "de-bruijn-0", "--free-depth", "536870913", "0"];
    assert_eq!(output(&near), "a\n");
}

#[test]
fn an_index_that_cannot_be_moved_under_a_binder_is_refused_with_a_message() {
    // (λ λ 1) v → λ v, and v is already at the largest index there is.
    let message = refusal(&[
        "reduce",
        "-e",
        "stepper",
        "--from",
        "de-bruijn-0",
        "--free-depth",
        "2147483647",
        "(λ λ 1) 2147483646",
    ]);
    assert_eq!(
        message,
        "error: the redex cannot be contracted: free variable 2147483646 of the argument cannot \
         be moved under 1 binders: its index would pass the index limit of 2147483646\n"
    );
}

/// What a run of the specification on `(λx. x x x) (λx. x x x)` says on
/// the error stream when the term has outgrown it.
const OUTGROWN: &str = "note: the specification stopped after 283 beta-steps: the next term \
     has 2001 nodes, and it is run on at most 2000; the reduction is not finished, and the \
     term written is the one it had reached\n";

#[test]
fn a_term_that_outgrows_the_specification_is_written_as_far_as_it_was_reduced() {
    let growing = "(λx. x x x) (λx. x x x)";
    let run = lambda(&["reduce", "-e", "specification", "--to", "blc", growing]);
    assert_eq!(run.status, ExitStatus::Unfinished);
    assert_eq!(run.error, OUTGROWN);
    // The term written is the one the stepper reaches after as many steps
    // in the same order: the run is faithful as far as it went.
    let stepped = lambda(&["reduce", "-e", "stepper", "--fuel", "283", "--to", "blc", growing]);
    assert_eq!(stepped.status, ExitStatus::Unfinished);
    assert_eq!(run.text(), stepped.text());
    assert!(run.text().len() > 1_000, "the term has grown");
}

#[test]
fn the_metrics_and_the_document_of_an_outgrown_run_name_its_outcome() {
    let growing = "(λx. x x x) (λx. x x x)";
    let run = lambda(&["reduce", "-e", "specification", "--to", "blc", "--metrics", growing]);
    assert_eq!(run.status, ExitStatus::Unfinished);
    assert_eq!(
        run.error,
        format!(
            "engine      specification\nfuel        10000\noutcome     outgrown\n\
             beta steps  283\n{OUTGROWN}"
        )
    );
    let document = lambda(&["reduce", "-e", "specification", "--to", "blc", "--json", growing]);
    assert_eq!(document.status, ExitStatus::Unfinished);
    assert_eq!(document.error, OUTGROWN);
    let text = document.text();
    assert!(text.contains("\"outcome\": \"outgrown\","), "{text}");
    assert!(text.contains("\"term\": \"01"), "the term it had reached is in the document");
    assert!(text.ends_with("\"metrics\": {\n    \"beta_steps\": 283\n  }\n}\n"), "{text}");
}

#[test]
fn an_outgrown_term_over_the_limit_of_its_text_is_not_written() {
    // Within the default limit the term is written in named text too.
    let growing = "(λx. x x x) (λx. x x x)";
    let run = lambda(&["reduce", "-e", "specification", growing]);
    assert_eq!(run.status, ExitStatus::Unfinished);
    assert!(run.text().starts_with("(λa. a a a) (λa. a a a)"), "{}", run.text());
    assert_eq!(run.error, OUTGROWN);
    // Over the limit it is left out and the run is still reported, as for
    // a run out of fuel.
    let run = lambda(&["reduce", "-e", "specification", "--text-limit", "200", growing]);
    assert_eq!(run.status, ExitStatus::Unfinished);
    assert_eq!(run.text(), "");
    let unwritten = "note: the term the reduction had reached is not written: the text of the term";
    assert!(run.error.starts_with(unwritten), "{}", run.error);
    assert!(run.error.ends_with(&format!("--text-limit sets the limit\n{OUTGROWN}")));
}

#[test]
fn json_holds_the_result_and_the_metrics() {
    let document = output(&[
        "reduce",
        "--json",
        "-e",
        "stepper",
        "-s",
        "call-by-value",
        "--fuel",
        "unlimited",
        "(λx. x) (λx. x)",
    ]);
    assert_eq!(
        document,
        r#"{
  "engine": "stepper",
  "strategy": "call-by-value",
  "fuel": null,
  "outcome": "finished",
  "term": "λa. a",
  "metrics": {
    "beta_steps": 1,
    "substitutions": 1,
    "nodes_created": 0
  }
}
"#
    );
}

#[test]
fn json_holds_the_trace_when_it_is_asked_for() {
    let document = output(&[
        "reduce",
        "--json",
        "--trace",
        "-e",
        "stepper",
        "--lambda",
        "backslash",
        "(λx. x x) (λy. y)",
    ]);
    assert_eq!(
        document,
        r#"{
  "engine": "stepper",
  "strategy": "normal-order",
  "fuel": 10000,
  "trace": [
    {
      "beta_steps": 0,
      "term": "(\\a. a a) (\\a. a)",
      "redex": "(\\a. a a) (\\a. a)"
    },
    {
      "beta_steps": 1,
      "term": "(\\a. a) (\\a. a)",
      "redex": "(\\a. a) (\\a. a)"
    },
    {
      "beta_steps": 2,
      "term": "\\a. a"
    }
  ],
  "outcome": "finished",
  "term": "\\a. a",
  "metrics": {
    "beta_steps": 2,
    "substitutions": 3,
    "nodes_created": 1
  }
}
"#
    );
}

#[test]
fn json_of_a_run_out_of_fuel_says_so_and_keeps_the_status() {
    let run = lambda(&["reduce", "--json", "-e", "specification", "--fuel", "7", OMEGA]);
    assert_eq!(run.status, ExitStatus::Unfinished);
    assert_eq!(run.error, out_of_fuel(7));
    assert_eq!(
        run.text(),
        r#"{
  "engine": "specification",
  "fuel": 7,
  "outcome": "out-of-fuel",
  "term": "(λa. a a) (λa. a a)",
  "metrics": {
    "beta_steps": 7
  }
}
"#
    );
    let unwritten = lambda(&[
        "reduce",
        "--json",
        "-e",
        "specification",
        "--fuel",
        "9",
        "--text-limit",
        "30",
        "(λx. x x x) (λx. x x x)",
    ]);
    assert_eq!(unwritten.status, ExitStatus::Unfinished);
    assert!(unwritten.text().contains("\"term\": null,"), "{}", unwritten.text());
}

#[test]
fn json_of_a_run_out_of_read_back_says_so_and_keeps_the_status() {
    let run = lambda(&["reduce", "--json", "--read-back", "3", TWO_TWO]);
    assert_eq!(run.status, ExitStatus::Unfinished);
    assert!(run.error.starts_with(OUT_OF_READ_BACK[0]), "{}", run.error);
    let document = run.text();
    for member in [
        "\n  \"engine\": \"machine\",\n  \"fuel\": 1000000,\n  \"read_back_limit\": 3,\n",
        "\n  \"outcome\": \"out-of-read-back\",\n  \"term\": \"λa b. a (a ((λc. a (a c)) b))\",\n",
        // A transition that takes more steps than are left is not taken.
        "\n    \"read_back_steps\": 2,\n",
    ] {
        assert!(document.contains(member), "{member} in {document}");
    }
    let unlimited = output(&["reduce", "--json", "--read-back", "unlimited", TWO_TWO]);
    assert!(unlimited.contains("\n  \"read_back_limit\": null,\n"), "{unlimited}");
}

#[test]
fn json_of_a_refused_result_is_no_document_at_all() {
    let refused = lambda(&["reduce", "--json", "--text-limit", "20", TWO_TWO]);
    assert!(refused.failed(ExitStatus::Refused).contains("--text-limit"));
}

#[test]
fn bytes_do_not_mix_with_lines_of_text() {
    for option in ["--trace", "--json"] {
        assert_eq!(
            usage_error(&["reduce", "--to", "blc-bytes", option, "λx. x"]),
            "error: a term in blc-bytes is bytes and cannot be written among lines of text; \
             leave out --trace and --json, or choose another format\n",
            "{option}"
        );
    }
    // The metrics go to another stream, so bytes can come with them.
    let run = lambda(&["reduce", "--to", "blc-bytes", "--metrics", "(λx. x) (λy. y)"]);
    assert_eq!(run.status, ExitStatus::Success);
    assert_eq!(run.output, [0b0010_0000]);
    assert!(run.error.starts_with("engine "), "{}", run.error);
    let to_a_file = usage_error(&["reduce", "--json", "--output", "reduced.json", "λx. x"]);
    assert!(to_a_file.contains("'--json' cannot be used with '--output <PATH>'"), "{to_a_file}");
}

#[test]
fn a_malformed_term_is_refused_before_anything_runs() {
    assert_eq!(
        refusal(&["reduce", "--trace", "--metrics", "λx. x y"]),
        "error: <argument>:1:7: unbound variable `y`\nλx. x y\n      ^\n"
    );
    assert_eq!(
        refusal(&["reduce", "--json", "--from", "blc", "001"]),
        "error: <argument>:1:4: the term is incomplete at bit 3\n001\n   ^\n"
    );
}
