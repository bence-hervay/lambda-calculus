//! `lambda library show`: one component as a term.

use std::io::Write;

use clap::Args;
use lambda_library::Library;
use lambda_term::TermId;

use super::component;
use crate::error::Error;
use crate::help::wrap;
use crate::status::ExitStatus;
use crate::stream::{Destination, Streams};
use crate::term::{FreeVariables, Notation, OutputArguments};

/// What `lambda library show --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Write one component of the standard library as a term, in any format.\n\n\
         A component that uses others has their terms spliced in wherever it mentions \
         them: it is what its name stands for in named text with --library. With \
         --linked, a definition is written once instead, bound by a lambda around the \
         term, (λd. term) definition, wherever that makes the term shorter: in nodes when \
         it is written as text, and in bits in binary lambda calculus, whose linked \
         encoding is never longer than the spliced one. The linked term has the same \
         normal form.",
    )
}

/// The command line of `lambda library show`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda library show church_add\n\
                  \x20\x20λa b c d. a c (b c d)")]
pub struct Arguments {
    /// The name of the component, as `lambda library list` shows it
    #[arg(value_name = "NAME")]
    pub name: String,

    /// Bind the definitions it uses by lambdas around it, where that is shorter
    #[arg(long)]
    pub linked: bool,

    /// How and where the term is written.
    #[command(flatten)]
    pub output: OutputArguments,
}

/// Carries out `lambda library show`.
///
/// # Errors
///
/// Fails if there is no such component, if its term is longer than a
/// limit allows, or if it cannot be written.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    // The components are closed terms.
    let notation = arguments.output.notation(&FreeVariables::default())?;
    let (mut library, term) = component(&arguments.name)?;
    write(&mut library, term, arguments, &notation, streams.output)?;
    Ok(ExitStatus::Success)
}

/// Writes `term` of `library` in `notation`, as `arguments` ask: what the
/// command does once it has found the component.
fn write(
    library: &mut Library,
    term: TermId,
    arguments: &Arguments,
    notation: &Notation,
    output: &mut dyn Write,
) -> Result<(), Error> {
    let term = match arguments.linked {
        true => library.link_with(term, notation.link_options()).term,
        false => term,
    };
    let store = library.store();
    // A term over its limit is refused before the file is touched.
    notation.check(store, term)?;
    let mut destination = Destination::open(arguments.output.output.as_deref(), output)?;
    notation.write_line(store, term, &mut destination)?;
    destination.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use lambda_corpus::library::{LARGEST_TERM, LINKED_COMPONENTS};
    use lambda_library::{Catalogue, StandardLibrary};

    use super::*;

    /// `lambda library show` alone, to read its arguments as the command
    /// line does.
    #[derive(Parser)]
    struct Show {
        #[command(flatten)]
        arguments: Arguments,
    }

    /// `corpus/library/linked-components.tsv`, which the reduction campaign
    /// runs programs from, is every component of a linked term up to
    /// [`LARGEST_TERM`] bytes, as `lambda library list` names and types it
    /// and `lambda library show --linked` writes it. The library is built
    /// once and copied for each component, as the command builds it afresh
    /// for one.
    #[test]
    fn the_corpus_holds_every_component_linked_as_the_command_writes_it() {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let catalogue = Catalogue::new(&mut library, &components.listing());
        let mut written = String::new();
        for entry in catalogue.entries() {
            let Show { arguments } = Show::parse_from(["show", "--linked", entry.name.as_str()]);
            let notation = arguments.output.notation(&FreeVariables::default()).unwrap();
            let mut line = Vec::new();
            write(&mut library.clone(), entry.term, &arguments, &notation, &mut line).unwrap();
            let line = String::from_utf8(line).expect("terms are written in UTF-8");
            if line.trim_end().len() <= LARGEST_TERM {
                written.push_str(&format!("{}\t{}\t{line}", entry.name, entry.signature));
            }
        }
        let stale =
            LINKED_COMPONENTS.lines().zip(written.lines()).position(|(kept, now)| kept != now);
        assert!(
            LINKED_COMPONENTS == written,
            "corpus/library/linked-components.tsv is not what the command writes ({}); write it \
             again as crates/reduce/tests/campaign/programs.rs says",
            stale.map_or_else(
                || format!(
                    "{} lines kept, {} written",
                    LINKED_COMPONENTS.lines().count(),
                    written.lines().count()
                ),
                |line| format!("line {} differs", line + 1)
            )
        );
    }
}
