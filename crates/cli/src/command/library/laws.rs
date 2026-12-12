//! `lambda library laws`: the laws the costs of the components are held to.

use clap::Args;
use lambda_library::Library;
use lambda_library::cost::law::{Growth, Shape};

use crate::error::Error;
use crate::help::wrap;
use crate::report::{JsonWriter, Table, Value};
use crate::status::ExitStatus;
use crate::stream::Streams;

/// What `lambda library laws --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "List the laws that the costs of the standard library are held to.\n\n\
         A law of growth says how the beta-steps of the machine grow with the size k \
         of the input: as a polynomial in k of a given degree whose leading coefficient \
         lies in a band, or between what two patterns of input cost. An input of size k \
         is a number of k bits: ones(k) is 2^k − 1, power(k) is 2^(k−1), \
         alternating(k) is 0b1010…, and random(k, seed s) has bits drawn at random. The \
         tests of the library check every law on every size from the least to the \
         greatest.",
    )
}

/// The command line of `lambda library laws`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda library laws --json | head -9\n\
                  \x20\x20[\n\
                  \x20\x20\x20\x20{\n\
                  \x20\x20\x20\x20\x20\x20\"name\": \"binary_add x x\",\n\
                  \x20\x20\x20\x20\x20\x20\"kind\": \"growth\",\n\
                  \x20\x20\x20\x20\x20\x20\"inputs\": \"ones(k), power(k), alternating(k), \
                  random(k, seed 1)\",\n\
                  \x20\x20\x20\x20\x20\x20\"least_size\": 2,\n\
                  \x20\x20\x20\x20\x20\x20\"greatest_size\": 24,\n\
                  \x20\x20\x20\x20\x20\x20\"statement\": \"polynomial of degree 1, leading \
                  coefficient 12 to 20\"\n\
                  \x20\x20\x20\x20},")]
pub struct Arguments {
    /// Report as JSON
    #[arg(long)]
    pub json: bool,
}

/// Carries out `lambda library laws`.
///
/// # Errors
///
/// Fails if the list cannot be written.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    let (_, components) = Library::standard();
    let mut table =
        Table::new(["name", "kind", "inputs", "least_size", "greatest_size", "statement"]);
    for law in components.laws() {
        let Growth { name, workload: _, patterns, sizes, shape } = law;
        let inputs: Vec<String> = patterns.iter().map(ToString::to_string).collect();
        table.push([
            Value::text(name),
            // The standard library states its laws as laws of growth; its
            // closed forms are measured from them, and it lists no sharing
            // pairs.
            Value::text("growth"),
            Value::text(inputs.join(", ")),
            Value::Count(*sizes.start()),
            Value::Count(*sizes.end()),
            Value::text(statement(&shape)),
        ]);
    }
    if arguments.json {
        table.write_json(&mut JsonWriter::new(&mut *streams.output))?;
    } else {
        table.write_text(streams.output)?;
    }
    Ok(ExitStatus::Success)
}

/// What a law says of the beta-steps, in words.
fn statement(shape: &Shape) -> String {
    match shape {
        Shape::Polynomial { degree, leading } => {
            let (least, greatest) = (leading.start(), leading.end());
            match least == greatest {
                true => format!("polynomial of degree {degree}, leading coefficient {least}"),
                false => format!(
                    "polynomial of degree {degree}, leading coefficient {least} to {greatest}"
                ),
            }
        }
        Shape::Between { lowest, highest } => format!("between {lowest} and {highest}"),
    }
}

#[cfg(test)]
mod tests {
    use lambda_library::cost::law::{Pattern, Seed};

    use super::*;

    #[test]
    fn a_statement_gives_the_degree_and_the_band_or_the_patterns_around() {
        let linear = Shape::Polynomial { degree: 1, leading: 12..=20 };
        assert_eq!(statement(&linear), "polynomial of degree 1, leading coefficient 12 to 20");
        let exact = Shape::Polynomial { degree: 2, leading: 3..=3 };
        assert_eq!(statement(&exact), "polynomial of degree 2, leading coefficient 3");
        let between = Shape::Between { lowest: Pattern::Power, highest: Pattern::Random(Seed(7)) };
        assert_eq!(statement(&between), "between power(k) and random(k, seed 7)");
    }
}
