//! `lambda diagram`: draw a term as a Tromp diagram.

use std::path::{Path, PathBuf};

use clap::Args;
use lambda_term::{TermId, TermStore};

use crate::error::Error;
use crate::help::wrap;
use crate::picture::{Extent, FrameArguments, Layouter, PictureArguments, Rendering, with_frame};
use crate::report::{JsonWriter, Record, Value};
use crate::status::ExitStatus;
use crate::stream::{Destination, Streams};
use crate::term::InputArguments;

/// What `lambda diagram --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Draw a term as a Tromp diagram.\n\n\
         An abstraction is a horizontal line, a variable a vertical line that hangs \
         from the line of its binder, and an application a link between two variables. \
         The picture goes to standard output as half blocks, which a terminal shows, or \
         to a file (--output) in the format its name ends with: .png, .bmp, .pbm, .pgm, \
         .svg or .txt. --format names any format for either. An option that the format \
         has no use for is refused: a scale for a picture made of characters, a limit on \
         pixels for a picture made of lines.\n\n\
         --frame fits the picture into a frame of a chosen size, in greys, as PNG or PGM: \
         every pixel is as light as the share of it that lines cover, so a diagram far \
         larger than a screen is seen whole. --bands cuts a picture far wider than high \
         into bands stacked like lines of text, all at one scale, so that it fills the \
         frame.\n\n\
         A term is stored as a graph, and its diagram can be far larger than the term \
         that was typed. --extent says how large it is without drawing it, at a cost \
         that does not depend on the answer; with --frame or --ratio, also the scale it \
         would be drawn at, and its bands.",
    )
}

/// The command line of `lambda diagram`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda diagram 'λf x. f (f x)'\n\
                  \x20\x20▀█▀▀▀█▀▀▀▀▀\n\
                  \x20\x20▀█▀▀▀█▀▀▀█▀\n\
                  \x20\x20\x20█   █▀▀▀▀\n\
                  \x20\x20\x20█▀▀▀▀\n\
                  \x20\x20\x20▀")]
pub struct Arguments {
    /// Where the term comes from.
    #[command(flatten)]
    pub input: InputArguments,

    /// How the picture is drawn.
    #[command(flatten)]
    pub picture: PictureArguments,

    /// The frame the picture is drawn into, if any.
    #[command(flatten)]
    pub frame: FrameArguments,

    /// Write the picture to this file instead of standard output
    #[arg(short, long, value_name = "PATH", help_heading = "Output")]
    pub output: Option<PathBuf>,

    /// Draw nothing: report how large the diagram is, and the frame and scale it would get
    #[arg(
        long,
        conflicts_with_all = [
            "output",
            "format",
            "polarity",
            "scale",
            "compression",
            "pixel_limit",
            "segment_limit",
            "rounding",
        ],
        help_heading = "Output"
    )]
    pub extent: bool,

    /// With --extent, report as JSON
    #[arg(long, requires = "extent", help_heading = "Output")]
    pub json: bool,
}

/// Carries out `lambda diagram`.
///
/// # Errors
///
/// Fails if the term cannot be read, if its diagram is larger than a
/// limit or a file format allows, or if the picture cannot be written.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    arguments.frame.check_anchor(None)?;
    let mut layouter = Layouter::new(arguments.picture.style);
    if arguments.extent {
        let loaded = arguments.input.load(streams.input)?;
        let (store, term) = (&loaded.workspace.store, loaded.term);
        let mut record = extent_record(layouter.extent(store, term));
        if let Some(framing) = arguments.frame.framing() {
            let frame = layouter.frame_for(store, term, framing)?;
            let size = frame.dimensions;
            record = record
                .with("frame_width", Value::Count(u64::from(size.width.get())))
                .with("frame_height", Value::Count(u64::from(size.height.get())));
            record = with_frame(record, frame);
        }
        if arguments.json {
            record.write_json(&mut JsonWriter::new(&mut *streams.output))?;
        } else {
            record.write_text(streams.output, "")?;
        }
        return Ok(ExitStatus::Success);
    }
    let output = arguments.output.as_deref();
    // What is wrong with the options is said before anything is read.
    let rendering = arguments.frame.apply(arguments.picture.rendering_for(output)?)?;
    let loaded = arguments.input.load(streams.input)?;
    draw(&mut layouter, &loaded.workspace.store, loaded.term, rendering, output, streams)?;
    Ok(ExitStatus::Success)
}

/// Makes the picture of `term` as `rendering` says and writes it to the
/// file at `output`, or to the output stream if there is none.
///
/// # Errors
///
/// Fails, before the file is touched, if the diagram is larger than a
/// limit or the file format allows, and fails if the picture cannot be
/// written.
pub fn draw(
    layouter: &mut Layouter,
    store: &TermStore,
    term: TermId,
    rendering: Rendering,
    output: Option<&Path>,
    streams: &mut Streams<'_>,
) -> Result<(), Error> {
    // A picture there is, and then a file for it.
    let picture = layouter.picture(store, term, rendering)?;
    let mut destination = Destination::open(output, streams.output)?;
    picture.write(&mut destination)?;
    destination.finish()
}

/// How large a diagram is, as a report: its width and height in pixels
/// and the number of its segments. A number too large to count is given
/// as a lower bound.
#[must_use]
pub fn extent_record(extent: Extent) -> Record {
    let Extent { width, height, segments } = extent;
    Record::new()
        .with("width", Value::saturating(width))
        .with("height", Value::saturating(height))
        .with("segments", Value::saturating(segments))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_extent_is_reported_with_lower_bounds_where_it_saturates() {
        let record = extent_record(Extent { width: 13, height: u64::MAX, segments: 7 });
        assert_eq!(
            record.fields(),
            [
                ("width".to_owned(), Value::Count(13)),
                ("height".to_owned(), Value::AtLeast(u64::MAX)),
                ("segments".to_owned(), Value::Count(7)),
            ]
        );
    }
}
