//! `lambda library laws`: the laws the costs of the components are held to.

use clap::Args;
use lambda_library::StandardLibrary;
use lambda_library::cost::law::Growth;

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
    let StandardLibrary { components, .. } = StandardLibrary::new();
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
            Value::text(shape.to_string()),
        ]);
    }
    if arguments.json {
        table.write_json(&mut JsonWriter::new(&mut *streams.output))?;
    } else {
        table.write_text(streams.output)?;
    }
    Ok(ExitStatus::Success)
}
