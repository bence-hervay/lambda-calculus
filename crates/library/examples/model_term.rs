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
//! The demonstrations are `reversal` and `indirection`
//! (`lambda_library::components::model::transformer`). The heads select by
//! the hard rule; `--rule normalised` before the demonstration chooses the
//! other. The term is linked: every definition it uses is bound once, so
//! it is a pure lambda term with no names in it. Its sizes go to standard
//! error: the nodes it occupies in the store, and the nodes and bits of the
//! tree that is written, which sharing can make far larger. The bits are
//! counted on the graph and checked against a limit before anything is
//! written.

use std::io::Write;
use std::process::ExitCode;

use lambda_library::components::model::transformer::{DEMONSTRATION_SCALE, Demonstration};
use lambda_library::{Binary, Natural, SelectionRule, StandardLibrary, TermSize, Typed, Vector};
use lambda_syntax::blc::{self, BitLimit};

/// What the command line asked for.
struct Request {
    rule: SelectionRule,
    demonstration: Demonstration,
    tokens: Option<[Natural; 4]>,
}

/// Reads the command line: `[--rule RULE] DEMONSTRATION [T0 T1 T2 T3]`.
fn request(mut arguments: impl Iterator<Item = String>) -> Result<Request, String> {
    let mut first = arguments.next();
    let mut rule = SelectionRule::Hard;
    if first.as_deref() == Some("--rule") {
        let name = arguments.next().ok_or("`--rule` needs a rule: hard or normalised")?;
        rule = name.parse().map_err(|error| format!("{error}"))?;
        first = arguments.next();
    }
    let name = first
        .ok_or_else(|| format!("name a demonstration: {}", Demonstration::NAMES.join(" or ")))?;
    let demonstration = name.parse().map_err(|error| format!("{error}"))?;
    let tokens: Vec<Natural> = arguments
        .map(|token| match token.parse::<u64>() {
            Ok(number) if number < 4 => Ok(Natural::from(number)),
            _ => Err(format!("a token is a number from 0 to 3, not `{token}`")),
        })
        .collect::<Result<_, _>>()?;
    let tokens = match <[Natural; 4]>::try_from(tokens) {
        Ok(tokens) => Some(tokens),
        Err(tokens) if tokens.is_empty() => None,
        Err(tokens) => return Err(format!("give four tokens or none, not {}", tokens.len())),
    };
    Ok(Request { rule, demonstration, tokens })
}

fn main() -> ExitCode {
    let Request { rule, demonstration, tokens } = match request(std::env::args().skip(1)) {
        Ok(request) => request,
        Err(message) => {
            eprintln!("model_term: {message}");
            return ExitCode::from(2);
        }
    };
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let weights = demonstration.weights();
    let store = library.store_mut();
    let model = components
        .model
        .transformer
        .forward::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(rule)
        .apply_to(DEMONSTRATION_SCALE as u64, store)
        .apply_to(weights.clone(), store);
    let term = match &tokens {
        None => model.term().term(),
        Some(tokens) => {
            let input = Typed::<Vector<Binary, 4>>::encode(tokens, store);
            store.app(model.term().term(), input.term())
        }
    };
    let linked = library.link(term);
    let size = TermSize::of(library.store(), linked.term);
    eprintln!(
        "{demonstration}, {rule} rule: {} nodes in the store; the tree has {} nodes, \
         {} bits; {} definitions bound",
        size.graph_nodes, size.tree_nodes, size.blc_bits, linked.bindings
    );
    if let Some(tokens) = &tokens {
        let chosen = weights.forward::<DEMONSTRATION_SCALE>(rule, tokens);
        let shown = |tokens: &[Natural; 4]| tokens.each_ref().map(ToString::to_string).join(" ");
        eprintln!("it reduces to the tokens {}, from {}", shown(&chosen), shown(tokens));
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
