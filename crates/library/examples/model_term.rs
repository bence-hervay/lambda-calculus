//! Writes a model with hand-written weights as one closed lambda term, in
//! binary lambda calculus as the characters `0` and `1`, which
//! `lambda --from blc` reads.
//!
//! The model alone, a term from a sequence of four tokens to four tokens:
//!
//! ```sh
//! cargo run -q -p lambda-library --example model_term -- reversal > reversal.blc
//! ```
//!
//! The model applied to four tokens, each below 4, which reduces to the
//! tokens the model chooses:
//!
//! ```sh
//! cargo run -q -p lambda-library --example model_term -- reversal 3 1 2 0 > applied.blc
//! lambda reduce --from blc --file applied.blc --metrics
//! ```
//!
//! The model generating, under the causal mask, as many tokens as
//! `--steps` says from a prompt of any length, each token below 4, with
//! the window padded with `--pad` (0 unless given, and never read). It
//! reduces to the last window of four tokens:
//!
//! ```sh
//! cargo run -q -p lambda-library --example model_term -- generate period --steps 5 1 2 3 > generated.blc
//! lambda reduce --from blc --file generated.blc --metrics
//! ```
//!
//! The demonstrations are `reversal`, `indirection` and `period`
//! (`lambda_library::components::model::transformer`). The heads select by
//! the hard rule; `--rule normalised` before everything else chooses the
//! other. The term is linked: every definition it uses is bound once, so
//! it is a pure lambda term with no names in it. Its sizes go to standard
//! error, and so does what it reduces to, as the native model computes it:
//! the nodes it occupies in the store, and the nodes and bits of the tree
//! that is written, which sharing can make far larger. The bits are
//! counted on the graph and checked against a limit before anything is
//! written.

use std::io::Write;
use std::process::ExitCode;

use lambda_library::components::model::transformer::{DEMONSTRATION_SCALE, Demonstration};
use lambda_library::{
    Binary, Components, Library, Natural, SelectionRule, StandardLibrary, TermSize, Typed, Vector,
};
use lambda_syntax::blc::{self, BitLimit};
use lambda_term::TermId;

/// The tokens of the demonstrations: 0 to 3.
const VOCABULARY: u64 = 4;

/// What the command line asked for.
#[derive(Debug, PartialEq, Eq)]
struct Request {
    rule: SelectionRule,
    demonstration: Demonstration,
    form: Form,
}

/// Which term is written.
#[derive(Debug, PartialEq, Eq)]
enum Form {
    /// The model alone.
    Model,
    /// The model applied to four tokens.
    Applied([Natural; 4]),
    /// The model generating from a prompt.
    Generated(Generation),
}

/// How the model generates.
#[derive(Debug, PartialEq, Eq)]
struct Generation {
    steps: Steps,
    pad: Natural,
    prompt: Vec<Natural>,
}

/// A number of steps of generation. The term holds it as a Church
/// numeral, one node a step, so it is bounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Steps(u64);

impl Steps {
    /// The most steps the example writes a term for.
    const MAXIMUM: u64 = 1_000;

    /// Reads a number of steps.
    fn parse(text: &str) -> Result<Self, String> {
        match text.parse::<u64>() {
            Ok(steps) if steps <= Self::MAXIMUM => Ok(Self(steps)),
            Ok(steps) => Err(format!("at most {} steps, not {steps}", Self::MAXIMUM)),
            Err(_) => Err(format!("`--steps` is a number of steps, not `{text}`")),
        }
    }
}

/// Reads a token of the demonstrations' vocabulary.
fn token(text: &str) -> Result<Natural, String> {
    match text.parse::<u64>() {
        Ok(number) if number < VOCABULARY => Ok(Natural::from(number)),
        _ => Err(format!("a token is a number from 0 to {}, not `{text}`", VOCABULARY - 1)),
    }
}

/// What `--help` prints: the two forms of the command line and what they
/// write.
fn usage() -> String {
    format!(
        "usage: model_term [--rule RULE] DEMONSTRATION [T0 T1 T2 T3]\n       \
         model_term [--rule RULE] generate DEMONSTRATION --steps N [--pad P] [TOKEN ...]\n\n\
         Writes the model, alone or applied to four tokens, or generating N tokens from \
         the prompt,\nas one closed term in binary lambda calculus on standard output.\n\n\
         DEMONSTRATION is {}; RULE is {} (hard unless given);\n\
         a token is a number from 0 to {}; N is at most {}; the pad is 0 unless given.",
        Demonstration::NAMES.join(", "),
        SelectionRule::NAMES.join(" or "),
        VOCABULARY - 1,
        Steps::MAXIMUM,
    )
}

/// Whether the command line asks for the usage, wherever it does.
fn asks_for_help(arguments: &[String]) -> bool {
    arguments.iter().any(|argument| matches!(argument.as_str(), "--help" | "-h"))
}

/// Reads the command line:
/// `[--rule RULE] DEMONSTRATION [T0 T1 T2 T3]` or
/// `[--rule RULE] generate DEMONSTRATION --steps N [--pad P] [TOKEN …]`.
fn request(mut arguments: impl Iterator<Item = String>) -> Result<Request, String> {
    let mut first = arguments.next();
    let mut rule = SelectionRule::Hard;
    if first.as_deref() == Some("--rule") {
        let name = arguments.next().ok_or("`--rule` needs a rule: hard or normalised")?;
        rule = name.parse().map_err(|error| format!("{error}"))?;
        first = arguments.next();
    }
    let generating = first.as_deref() == Some("generate");
    if generating {
        first = arguments.next();
    }
    let name = first
        .ok_or_else(|| format!("name a demonstration: {}", Demonstration::NAMES.join(" or ")))?;
    let demonstration = name.parse().map_err(|error| format!("{error}"))?;
    let form = if generating {
        Form::Generated(generation(arguments)?)
    } else {
        let tokens: Vec<Natural> = arguments.map(|text| token(&text)).collect::<Result<_, _>>()?;
        match <[Natural; 4]>::try_from(tokens) {
            Ok(tokens) => Form::Applied(tokens),
            Err(tokens) if tokens.is_empty() => Form::Model,
            Err(tokens) => return Err(format!("give four tokens or none, not {}", tokens.len())),
        }
    };
    Ok(Request { rule, demonstration, form })
}

/// Reads what follows `generate DEMONSTRATION`: the options, then the
/// prompt.
fn generation(arguments: impl Iterator<Item = String>) -> Result<Generation, String> {
    let mut arguments = arguments.peekable();
    let mut steps = None;
    let mut pad = None;
    while let Some(option) = arguments.next_if(|argument| argument.starts_with("--")) {
        let value = arguments.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        match option.as_str() {
            "--steps" if steps.is_none() => steps = Some(Steps::parse(&value)?),
            "--pad" if pad.is_none() => {
                let number = value
                    .parse::<u64>()
                    .map_err(|_| format!("`--pad` is a number, not `{value}`"))?;
                pad = Some(Natural::from(number));
            }
            "--steps" | "--pad" => return Err(format!("`{option}` is given twice")),
            _ => return Err(format!("`{option}` is not an option: `--steps` or `--pad`")),
        }
    }
    let steps = steps.ok_or("say how many tokens to generate with `--steps`")?;
    let prompt = arguments.map(|text| token(&text)).collect::<Result<_, _>>()?;
    Ok(Generation { steps, pad: pad.unwrap_or_else(|| Natural::from(0_u64)), prompt })
}

/// The term the request asks for, unlinked, in the library's store.
fn term(request: &Request, library: &mut Library, components: &Components) -> TermId {
    let Request { rule, demonstration, form } = request;
    let weights = demonstration.weights();
    let store = library.store_mut();
    let scale = DEMONSTRATION_SCALE as u64;
    match form {
        Form::Model | Form::Applied(_) => {
            let model = components
                .model
                .transformer
                .forward::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(*rule)
                .apply_to(scale, store)
                .apply_to(weights, store);
            match form {
                Form::Applied(tokens) => {
                    let input = Typed::<Vector<Binary, 4>>::encode(tokens, store);
                    store.app(model.term().term(), input.term())
                }
                Form::Model | Form::Generated(_) => model.term().term(),
            }
        }
        Form::Generated(Generation { steps, pad, prompt }) => components
            .model
            .generation
            .generate_with_rule::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(*rule)
            .apply_to(scale, store)
            .apply_to(weights, store)
            .apply_to(pad.clone(), store)
            .apply_to(steps.0, store)
            .apply_to(prompt.clone(), store)
            .term()
            .term(),
    }
}

/// What the term reduces to, as the native model computes it, in words.
fn reduces_to(request: &Request) -> Option<String> {
    let Request { rule, demonstration, form } = request;
    let weights = demonstration.weights();
    let shown = |tokens: &[Natural]| {
        let shown: Vec<String> = tokens.iter().map(ToString::to_string).collect();
        if shown.is_empty() { "nothing".to_owned() } else { shown.join(" ") }
    };
    match form {
        Form::Model => None,
        Form::Applied(tokens) => {
            let chosen = weights.forward::<DEMONSTRATION_SCALE>(*rule, tokens);
            Some(format!("it reduces to the tokens {}, from {}", shown(&chosen), shown(tokens)))
        }
        Form::Generated(Generation { steps, pad, prompt }) => {
            let window = weights.generate::<DEMONSTRATION_SCALE>(*rule, pad, steps.0, prompt);
            Some(format!(
                "it reduces to the window {}, {} steps from {} with the pad {pad}",
                shown(&window),
                steps.0,
                shown(prompt)
            ))
        }
    }
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if asks_for_help(&arguments) {
        println!("{}", usage());
        return ExitCode::SUCCESS;
    }
    let request = match request(arguments.into_iter()) {
        Ok(request) => request,
        Err(message) => {
            eprintln!("model_term: {message}");
            return ExitCode::from(2);
        }
    };
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let term = term(&request, &mut library, &components);
    let linked = library.link(term);
    let size = TermSize::of(library.store(), linked.term);
    let generating = if matches!(request.form, Form::Generated(_)) { ", generating" } else { "" };
    eprintln!(
        "{}, {} rule{generating}: {} nodes in the store; the tree has {} nodes, {} bits; {} \
         definitions bound",
        request.demonstration,
        request.rule,
        size.graph_nodes,
        size.tree_nodes,
        size.blc_bits,
        linked.bindings
    );
    if let Some(reduced) = reduces_to(&request) {
        eprintln!("{reduced}");
    }
    let limit = BitLimit::DEFAULT;
    if size.blc_bits > limit.get() {
        eprintln!(
            "model_term: the term has {} bits, more than {} allowed",
            size.blc_bits,
            limit.get()
        );
        return ExitCode::FAILURE;
    }
    let mut output = std::io::stdout().lock();
    let written = blc::write_text(library.store(), linked.term, &mut output)
        .and_then(|()| writeln!(output))
        .and_then(|()| output.flush());
    match written {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("model_term: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use lambda_library::{List, StandardLibrary, Typed};
    use lambda_reduce::Fuel;

    use super::*;

    /// The request for a command line written as one string.
    fn read(line: &str) -> Result<Request, String> {
        request(line.split_whitespace().map(str::to_owned))
    }

    fn tokens(numbers: &[u64]) -> Vec<Natural> {
        numbers.iter().copied().map(Natural::from).collect()
    }

    #[test]
    fn the_model_alone_applied_and_generating_are_read() {
        assert_eq!(
            read("reversal"),
            Ok(Request {
                rule: SelectionRule::Hard,
                demonstration: Demonstration::Reversal,
                form: Form::Model,
            })
        );
        assert_eq!(
            read("--rule normalised indirection 3 1 2 0").map(|request| request.form),
            Ok(Form::Applied([3, 1, 2, 0].map(Natural::from)))
        );
        let generated =
            Generation { steps: Steps(5), pad: Natural::from(0_u64), prompt: tokens(&[1, 2, 3]) };
        assert_eq!(
            read("generate period --steps 5 1 2 3").map(|request| request.form),
            Ok(Form::Generated(generated))
        );
        let padded = Generation { steps: Steps(0), pad: Natural::from(9_u64), prompt: Vec::new() };
        let request = read("--rule normalised generate reversal --pad 9 --steps 0");
        assert_eq!(request.as_ref().map(|request| request.rule), Ok(SelectionRule::Normalised));
        assert_eq!(request.map(|request| request.form), Ok(Form::Generated(padded)));
    }

    #[test]
    fn help_is_asked_for_anywhere_on_the_line_and_names_every_choice() {
        let line =
            |text: &str| -> Vec<String> { text.split_whitespace().map(str::to_owned).collect() };
        assert!(asks_for_help(&line("--help")));
        assert!(asks_for_help(&line("-h")));
        assert!(asks_for_help(&line("generate period --help")));
        assert!(!asks_for_help(&line("generate period --steps 2 1 2")));
        let usage = usage();
        for name in Demonstration::NAMES.iter().chain(SelectionRule::NAMES.iter()) {
            assert!(usage.contains(name), "{name}");
        }
    }

    #[test]
    fn malformed_command_lines_are_refused_with_what_was_wrong() {
        for (line, message) in [
            ("", "name a demonstration: reversal or indirection or period"),
            ("--rule", "`--rule` needs a rule: hard or normalised"),
            ("transpose", "unknown demonstration \"transpose\""),
            ("--rule soft reversal", "unknown rule of selection \"soft\""),
            ("reversal 1 2 3", "give four tokens or none, not 3"),
            ("reversal 1 2 3 4", "a token is a number from 0 to 3, not `4`"),
            ("generate", "name a demonstration: reversal or indirection or period"),
            ("generate period 1 2", "say how many tokens to generate with `--steps`"),
            ("generate period --steps", "`--steps` needs a value"),
            ("generate period --steps many", "`--steps` is a number of steps, not `many`"),
            ("generate period --steps 1001", "at most 1000 steps, not 1001"),
            ("generate period --steps 2 --steps 3", "`--steps` is given twice"),
            ("generate period --steps 2 --pad -1", "`--pad` is a number, not `-1`"),
            ("generate period --stops 2", "`--stops` is not an option: `--steps` or `--pad`"),
            ("generate period --steps 2 1 7", "a token is a number from 0 to 3, not `7`"),
        ] {
            let refused = read(line);
            assert!(
                refused.as_ref().is_err_and(|refusal| refusal.contains(message)),
                "{line}: {refused:?}"
            );
        }
    }

    #[test]
    fn a_generating_term_reduces_to_what_the_native_loop_gives() {
        for line in [
            "generate period --steps 5 1 2 3",
            "--rule normalised generate period --steps 6 3 0 1",
            "generate period --steps 1 --pad 3 0 2 1",
            "generate period --steps 0 0 1 2 3 0 1",
            "generate reversal --steps 2",
        ] {
            let request = read(line).expect("a well-formed request");
            let StandardLibrary { mut library, components } = StandardLibrary::new();
            let term = term(&request, &mut library, &components);
            let linked = library.link(term);
            let Form::Generated(Generation { steps, pad, prompt }) = &request.form else {
                unreachable!("every line generates")
            };
            let weights = request.demonstration.weights();
            let native =
                weights.generate::<DEMONSTRATION_SCALE>(request.rule, pad, steps.0, prompt);
            let reduced = library
                .evaluate(Typed::<List<Binary>>::assume(linked.term), Fuel::steps(2_000_000));
            assert_eq!(reduced, Ok(native), "{line}");
        }
        let said = reduces_to(&read("generate period --steps 5 1 2 3").expect("well formed"));
        assert_eq!(
            said.as_deref(),
            Some("it reduces to the window 2 3 1 2, 5 steps from 1 2 3 with the pad 0")
        );
    }
}
