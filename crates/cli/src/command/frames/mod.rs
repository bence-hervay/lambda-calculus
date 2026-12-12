//! `lambda frames`: draw the terms of a reduction, one picture per step.

use std::io::Write;
use std::path::{Path, PathBuf};

use clap::Args;
use lambda_term::{TermId, TermStore};

use crate::engine::{EngineArguments, Interval, Observation, Outcome, Task, Watch, outcome_name};
use crate::error::Error;
use crate::help::wrap;
use crate::limit::Limit;
use crate::picture::{Canvas, Dimensions, Painter, PictureArguments, PictureFormat};
use crate::report::{JsonWriter, Record, Value};
use crate::status::ExitStatus;
use crate::stream::{Destination, Streams};
use crate::term::InputArguments;

/// The format of the frames when none is asked for.
const DEFAULT_FORMAT: PictureFormat = PictureFormat::PNG;

/// The fuel of the reduction when none is asked for: the most frames a
/// run writes without being told to write more.
const DEFAULT_FUEL: u64 = 1_000;

/// What `lambda frames --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Draw the terms of a reduction, one picture per step.\n\n\
         The term is reduced, and the term it starts as, the term after every beta-step \
         (or every so many, with --every) and the term it ends as are drawn into a \
         directory as frame-000000.png, frame-000001.png and so on: PNG files unless \
         --format says otherwise. With the stepper two frames in a row differ by one \
         redex; the machine shares work, and one of its beta-steps can contract several \
         copies of a redex at once.\n\n\
         A frame is as large as its diagram. --same-size draws every frame in the top \
         left corner of a canvas large enough for the largest, which is what a program \
         that joins the frames into an animation expects.\n\n\
         The fuel bounds the number of files. A run that uses it up has drawn every \
         frame it reached and exits with status 3.",
    )
}

/// The command line of `lambda frames`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda frames --engine stepper --directory frames '(λx. x x) (λy. y)'\n\
                  \x20\x20directory   frames\n\
                  \x20\x20format      png\n\
                  \x20\x20frames      3\n\
                  \x20\x20beta steps  2\n\
                  \x20\x20outcome     finished\n\
                  \x20\x20width       11\n\
                  \x20\x20height      7")]
pub struct Arguments {
    /// Where the term comes from.
    #[command(flatten)]
    pub input: InputArguments,

    /// Which engine reduces it.
    #[command(flatten)]
    pub engine: EngineArguments,

    /// The most beta-steps the reduction may take, or `unlimited`
    #[arg(
        long,
        value_name = "STEPS",
        default_value_t = Limit::AtMost(DEFAULT_FUEL),
        help_heading = "Reduction"
    )]
    pub fuel: Limit,

    /// Draw a frame only after every so many beta-steps
    #[arg(
        long,
        value_name = "STEPS",
        default_value_t = Interval::EVERY_STEP,
        help_heading = "Reduction"
    )]
    pub every: Interval,

    /// How the frames are drawn.
    #[command(flatten)]
    pub picture: PictureArguments,

    /// Draw every frame on a canvas as large as the largest frame
    #[arg(long, help_heading = "Picture")]
    pub same_size: bool,

    /// The directory the frames are written into; it is created if it is not there
    #[arg(short, long, value_name = "DIRECTORY", help_heading = "Output")]
    pub directory: PathBuf,

    /// Report what was written as JSON
    #[arg(long, help_heading = "Output")]
    pub json: bool,
}

/// Carries out `lambda frames`.
///
/// # Errors
///
/// Fails if the term cannot be read, if a frame is larger than a limit or
/// the file format allows, or if a file cannot be written. Running out of
/// fuel is no error: it is the status [`ExitStatus::Unfinished`].
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    // What is wrong with the options is said before anything is read.
    let task = Task::new(arguments.engine.selection()?, Some(arguments.fuel));
    let format = arguments.picture.format.unwrap_or(DEFAULT_FORMAT);
    let rendering = arguments.picture.rendering(format)?;
    let mut painter = Painter::new(arguments.picture.style, rendering);
    if arguments.same_size && !format.has_pixels() {
        return Err(Error::usage(format!(
            "--same-size draws on a canvas of pixels, and a picture in {format} \
             is as large as its diagram"
        )));
    }
    let mut loaded = arguments.input.load(streams.input)?;
    let store = &mut loaded.workspace.store;

    // The reduction first: the largest frame is known only at its end.
    let mut frames: Vec<TermId> = Vec::new();
    let mut collect = |_: &TermStore, observation: &Observation| {
        frames.push(observation.term);
        Ok(())
    };
    let watch = Watch { every: arguments.every, observer: &mut collect };
    let run = task.reduce(store, loaded.term, Some(watch))?;

    let directory = arguments.directory.as_path();
    std::fs::create_dir_all(directory)
        .map_err(|error| Error::Write { target: directory.display().to_string(), error })?;
    let mut canvas = match arguments.same_size {
        true => Some(painter.canvas(store, frames.iter().copied())?),
        false => None,
    };
    let (mut width, mut height) = (0, 0);
    for (number, &term) in frames.iter().enumerate() {
        let path = directory.join(format!("frame-{number:06}.{}", format.extension()));
        let dimensions = draw(&mut painter, store, term, canvas.as_mut(), &path, streams)
            .map_err(|error| Error::Frame { frame: number, error: Box::new(error) })?;
        width = width.max(dimensions.width.get());
        height = height.max(dimensions.height.get());
    }

    let report = Record::new()
        .with("directory", Value::text(directory.display().to_string()))
        .with("format", Value::text(format.name()))
        .with("frames", Value::size(frames.len()))
        .with("beta_steps", Value::Count(run.metrics.beta_steps()))
        .with("outcome", Value::text(outcome_name(run.outcome)))
        .with("width", Value::Count(u64::from(width)))
        .with("height", Value::Count(u64::from(height)));
    if arguments.json {
        report.write_json(&mut JsonWriter::new(&mut *streams.output))?;
    } else {
        report.write_text(streams.output, "")?;
    }
    Ok(match run.outcome {
        Outcome::Finished => ExitStatus::Success,
        Outcome::OutOfFuel => {
            streams.note(format_args!(
                "out of fuel after {} beta-steps: the reduction is not finished, and the last \
                 frame is the term it had reached; --fuel sets the limit",
                run.metrics.beta_steps()
            ))?;
            ExitStatus::Unfinished
        }
    })
}

/// Draws one frame into the file at `path`, on `canvas` if there is one,
/// and returns the size of the picture in pixels.
fn draw(
    painter: &mut Painter,
    store: &TermStore,
    term: TermId,
    canvas: Option<&mut Canvas>,
    path: &Path,
    streams: &mut Streams<'_>,
) -> Result<Dimensions, Error> {
    // A frame over a limit is refused before its file is touched.
    match canvas {
        Some(canvas) => {
            painter.draw_on(store, term, canvas)?;
            write_file(path, streams, |file| canvas.write(file))?;
            Ok(canvas.dimensions())
        }
        None => {
            let picture = painter.draw(store, term)?;
            write_file(path, streams, |file| picture.write(file))?;
            Ok(picture.dimensions())
        }
    }
}

/// Creates the file at `path` and lets `write` fill it.
fn write_file(
    path: &Path,
    streams: &mut Streams<'_>,
    write: impl FnOnce(&mut dyn Write) -> Result<(), Error>,
) -> Result<(), Error> {
    let mut file = Destination::open(Some(path), streams.output)?;
    write(&mut file)?;
    file.finish()
}
