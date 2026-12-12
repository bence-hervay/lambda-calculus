//! `lambda library list`: every component with its type and its size.

use clap::Args;
use lambda_library::StandardLibrary;
use lambda_library::{Catalogue, CatalogueEntry};

use crate::error::Error;
use crate::help::wrap;
use crate::report::{JsonWriter, Table, Value};
use crate::status::ExitStatus;
use crate::stream::Streams;

/// What `lambda library list --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "List every component of the standard library with its type and its size.\n\n\
         The sizes are those `lambda measure` reports for the term of the component: \
         its nodes as a tree, its nodes as it is stored, and the bits of its binary \
         encoding.",
    )
}

/// The command line of `lambda library list`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda library list --json | head -9\n\
                  \x20\x20[\n\
                  \x20\x20\x20\x20{\n\
                  \x20\x20\x20\x20\x20\x20\"group\": \"boolean\",\n\
                  \x20\x20\x20\x20\x20\x20\"name\": \"true\",\n\
                  \x20\x20\x20\x20\x20\x20\"type\": \"Boolean\",\n\
                  \x20\x20\x20\x20\x20\x20\"tree_nodes\": 3,\n\
                  \x20\x20\x20\x20\x20\x20\"graph_nodes\": 3,\n\
                  \x20\x20\x20\x20\x20\x20\"blc_bits\": 7\n\
                  \x20\x20\x20\x20},")]
pub struct Arguments {
    /// Report as JSON
    #[arg(long)]
    pub json: bool,
}

/// Carries out `lambda library list`.
///
/// # Errors
///
/// Fails if the list cannot be written.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let catalogue = Catalogue::new(&mut library, &components.listing());
    let mut table = Table::new(["group", "name", "type", "tree_nodes", "graph_nodes", "blc_bits"]);
    for entry in catalogue.entries() {
        let CatalogueEntry { group, name, signature, spliced, .. } = entry;
        table.push([
            Value::text(*group),
            Value::text(name.as_str()),
            Value::text(signature.to_string()),
            Value::saturating(spliced.tree_nodes),
            Value::size(spliced.graph_nodes),
            Value::saturating(spliced.blc_bits),
        ]);
    }
    if arguments.json {
        table.write_json(&mut JsonWriter::new(&mut *streams.output))?;
    } else {
        table.write_text(streams.output)?;
    }
    Ok(ExitStatus::Success)
}
