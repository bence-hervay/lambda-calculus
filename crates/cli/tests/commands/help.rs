//! The help of the command and of every subcommand.

use clap::CommandFactory;
use lambda_cli::ExitStatus;
use lambda_cli::command_line::CommandLine;

use crate::support::{Scratch, lambda, output};

/// A subcommand as the words that select it, and whether it is a group
/// that only holds further subcommands.
struct Subcommand {
    words: Vec<String>,
    is_group: bool,
}

/// Every subcommand the command line defines, groups before their
/// members: read from the definition, so that a new one is tested the day
/// it is added.
fn subcommands() -> Vec<Subcommand> {
    let mut found = Vec::new();
    let mut pending = vec![(Vec::new(), CommandLine::command())];
    while let Some((words, command)) = pending.pop() {
        let members: Vec<_> = command
            .get_subcommands()
            .filter(|member| member.get_name() != "help")
            .cloned()
            .collect();
        if !words.is_empty() {
            found.push(Subcommand { words: words.clone(), is_group: !members.is_empty() });
        }
        for member in members.into_iter().rev() {
            let mut words = words.clone();
            words.push(member.get_name().to_owned());
            pending.push((words, member));
        }
    }
    found
}

fn help_of(subcommand: &Subcommand) -> String {
    let arguments: Vec<&str> =
        subcommand.words.iter().map(String::as_str).chain(["--help"]).collect();
    output(&arguments)
}

#[test]
fn the_subcommands_are_the_ones_the_documentation_names() {
    let names: Vec<String> =
        subcommands().iter().map(|subcommand| subcommand.words.join(" ")).collect();
    assert_eq!(
        names,
        [
            "convert",
            "reduce",
            "diagram",
            "frames",
            "measure",
            "library",
            "library list",
            "library show",
            "library draw",
            "library costs",
            "library laws",
            "corpus",
            "corpus list",
            "corpus run",
            "program",
            "program run",
            "program print",
            "program term",
            "tokens",
            "tokens check",
            "tokens encode",
            "tokens decode",
            "tokens term",
            "run"
        ]
    );
}

#[test]
fn the_help_names_every_subcommand_and_every_exit_status() {
    let help = output(&["--help"]);
    assert!(help.starts_with(
        "Parse, convert, reduce, measure and draw terms of the pure untyped lambda\ncalculus.\n"
    ));
    assert!(help.contains("Usage: lambda <COMMAND>"), "{help}");
    let subcommands = [
        "convert", "reduce", "diagram", "frames", "measure", "library", "corpus", "program",
        "tokens", "run",
    ];
    for subcommand in subcommands {
        assert!(help.contains(&format!("\n  {subcommand} ")), "{subcommand}");
    }
    let statuses = help.split_once("Exit status:\n").expect("the statuses are in the help").1;
    assert_eq!(
        statuses,
        "  0  success\n  \
           1  the input was refused: a malformed term, an unknown name, or a result over a limit\n  \
           2  the command line was wrong\n  \
           3  a reduction stopped before it finished\n  \
           4  a file or stream could not be read or written\n  \
           5  a self-test failed: a corpus case, a library measurement, or two runs that disagree\n"
    );
    for status in ExitStatus::ALL {
        let line = format!("  {}  {}\n", status.code(), status.meaning());
        assert!(statuses.contains(&line), "{status:?}");
    }
}

#[test]
fn the_short_flag_prints_the_same_help_as_the_long_one() {
    assert_eq!(output(&["-h"]), output(&["--help"]));
    assert_eq!(output(&["reduce", "-h"]), output(&["reduce", "--help"]));
    assert_eq!(output(&["help", "reduce"]), output(&["reduce", "--help"]));
    assert_eq!(output(&["library", "help", "show"]), output(&["library", "show", "--help"]));
}

#[test]
fn the_version_is_that_of_the_crate() {
    assert_eq!(output(&["--version"]), format!("lambda {}\n", env!("CARGO_PKG_VERSION")));
    assert_eq!(output(&["-V"]), output(&["--version"]));
}

#[test]
fn without_arguments_the_usage_goes_to_the_error_stream() {
    let message = lambda(&[]).failed(ExitStatus::Usage);
    assert!(message.contains("Usage: lambda <COMMAND>"), "{message}");
    assert!(message.contains("Exit status:"), "{message}");
    let unknown = lambda(&["simplify"]).failed(ExitStatus::Usage);
    assert!(unknown.contains("unrecognized subcommand 'simplify'"), "{unknown}");
}

#[test]
fn every_subcommand_explains_itself_and_fits_a_terminal() {
    for subcommand in subcommands() {
        let name = subcommand.words.join(" ");
        let help = help_of(&subcommand);
        assert!(help.contains(&format!("Usage: lambda {name}")), "{name}");
        let description = help.split_once("\n\nUsage:").expect("a description comes first").0;
        assert!(description.ends_with('.'), "{name}: {description}");
        for line in help.lines() {
            assert!(line.chars().count() <= 100, "{name}: {line}");
        }
    }
}

#[test]
fn every_option_with_a_choice_lists_its_values() {
    let reduce = output(&["reduce", "--help"]);
    for values in [
        "[possible values: named, de-bruijn-0, de-bruijn-1, blc, blc-bytes]",
        "[possible values: machine, stepper, specification]",
        "[possible values: normal-order, applicative-order, call-by-name, call-by-value]",
        "[possible values: greek, backslash]",
        "[default: 1000000 for the machine, 10000 for the stepper, 10000 for the specification]",
        "[default: normal-order]",
        "[default: greek]",
        "[default: 67108864]",
        "[default: 536870912]",
    ] {
        assert!(reduce.contains(values), "{values}");
    }
    let diagram = output(&["diagram", "--help"]);
    for values in [
        "[possible values: pbm, plain-pbm, pgm, plain-pgm, bmp, png, svg, blocks, ascii]",
        "[possible values: standard, alternative]",
        "[possible values: light-on-dark, dark-on-light]",
        "[possible values: fast, small]",
        "[default: light-on-dark]",
        "[default: small]",
        "[default: 268435456]",
        "[default: 4194304]",
    ] {
        assert!(diagram.contains(values), "{values}");
    }
}

/// How much of its output an example shows: `| head -N` keeps lines and
/// `| head -c N` characters.
#[derive(Clone, Copy)]
enum Head {
    Lines(usize),
    Characters(usize),
}

/// The example at the end of a help text: the words of its command and
/// the output it promises.
fn example(help: &str) -> (Vec<String>, Option<Head>, String) {
    let example = help.split_once("\nExample:\n").expect("every leaf command has an example").1;
    let mut lines = example.lines().map(|line| line.strip_prefix("  ").unwrap_or(line));
    let command = lines.next().unwrap().strip_prefix("$ lambda ").expect("a command of lambda");
    let (command, head) = match command.split_once(" | head -") {
        Some((command, count)) => {
            let head = match count.strip_prefix("c ") {
                Some(count) => Head::Characters(count.parse().expect("a number of characters")),
                None => Head::Lines(count.parse().expect("a number of lines")),
            };
            (command, Some(head))
        }
        None => (command, None),
    };
    // The words of the command: a quoted word may hold spaces.
    let mut words = Vec::new();
    let mut rest = command.trim();
    while !rest.is_empty() {
        let (word, after) = match rest.strip_prefix('\'') {
            Some(quoted) => quoted.split_once('\'').expect("a closing quote"),
            None => rest.split_once(' ').unwrap_or((rest, "")),
        };
        words.push(word.to_owned());
        rest = after.trim_start();
    }
    let expected: String = lines.map(|line| format!("{line}\n")).collect();
    (words, head, expected)
}

#[test]
fn the_example_of_every_subcommand_is_what_the_command_really_prints() {
    let scratch = Scratch::new("help-examples");
    for subcommand in subcommands() {
        if subcommand.is_group {
            continue; // Its members have the examples.
        }
        let name = subcommand.words.join(" ");
        let (mut words, head, expected) = example(&help_of(&subcommand));
        assert_eq!(words[..subcommand.words.len()], subcommand.words, "the example is of {name}");
        // An example that writes files writes them where tests may.
        let directory = words.iter().position(|word| word == "--directory").map(|flag| flag + 1);
        let named = directory.map(|position| {
            let named = words[position].clone();
            words[position] = scratch.path(&named);
            named
        });
        // A program is one of the library's, and so is a vocabulary and
        // what it encodes and decodes.
        for word in &mut words {
            if word.ends_with(".imp") {
                *word = format!(
                    "{}/../library/src/components/control/imperative/programs/{word}",
                    env!("CARGO_MANIFEST_DIR")
                );
            } else if [".vocabulary", ".text", ".tokens"].iter().any(|end| word.ends_with(end)) {
                *word = format!(
                    "{}/../library/src/components/text/token/examples/{word}",
                    env!("CARGO_MANIFEST_DIR")
                );
            }
        }
        let arguments: Vec<&str> = words.iter().map(String::as_str).collect();
        let mut printed = output(&arguments);
        if let (Some(position), Some(named)) = (directory, named) {
            printed = printed.replace(&words[position], &named);
        }
        let printed: String = match head {
            None => printed.lines().map(|line| format!("{line}\n")).collect(),
            Some(Head::Lines(count)) => {
                printed.lines().take(count).map(|line| format!("{line}\n")).collect()
            }
            // What `head -c` leaves has no line break at its end; the help
            // ends the line.
            Some(Head::Characters(count)) => {
                format!("{}\n", printed.chars().take(count).collect::<String>())
            }
        };
        assert_eq!(printed, expected, "{name}");
    }
}
