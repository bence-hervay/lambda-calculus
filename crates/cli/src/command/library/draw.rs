//! `lambda library draw`: one component as a diagram.

use std::path::PathBuf;

use clap::Args;

use super::component;
use crate::command::diagram;
use crate::error::Error;
use crate::help::wrap;
use crate::picture::{Layouter, PictureArguments};
use crate::status::ExitStatus;
use crate::stream::Streams;

/// What `lambda library draw --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Draw one component of the standard library as a Tromp diagram.\n\n\
         The picture goes to standard output as half blocks, or to a file (--output) \
         in the format its name ends with, exactly as for `lambda diagram`.",
    )
}

/// The command line of `lambda library draw`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda library draw pair\n\
                  \x20\x20▀▀▀▀▀█▀▀▀▀▀\n\
                  \x20\x20▀▀▀▀▀█▀▀▀█▀\n\
                  \x20\x20▀█▀▀▀█▀▀▀█▀\n\
                  \x20\x20\x20█▀▀▀▀   █\n\
                  \x20\x20\x20█▀▀▀▀▀▀▀▀\n\
                  \x20\x20\x20▀")]
pub struct Arguments {
    /// The name of the component, as `lambda library list` shows it
    #[arg(value_name = "NAME")]
    pub name: String,

    /// How the picture is drawn.
    #[command(flatten)]
    pub picture: PictureArguments,

    /// Write the picture to this file instead of standard output
    #[arg(short, long, value_name = "PATH", help_heading = "Output")]
    pub output: Option<PathBuf>,
}

/// Carries out `lambda library draw`.
///
/// # Errors
///
/// Fails if there is no such component, if its diagram is larger than a
/// limit or a file format allows, or if the picture cannot be written.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    let output = arguments.output.as_deref();
    // What is wrong with the options is said before the library is built.
    let rendering = arguments.picture.rendering_for(output)?;
    let (library, term) = component(&arguments.name)?;
    let mut layouter = Layouter::new(arguments.picture.style);
    diagram::draw(&mut layouter, library.store(), term, rendering, output, streams)?;
    Ok(ExitStatus::Success)
}
