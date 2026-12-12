//! `lambda frames`: draw the terms of a reduction, one picture per step.

use std::path::{Path, PathBuf};

use clap::Args;
use lambda_term::{TermId, TermStore};

use crate::engine::{Engine, EngineArguments, Interval, Observation, Task, Watch};
use crate::error::Error;
use crate::help::wrap;
use crate::limit::Limit;
use crate::picture::{Dimensions, Layouter, Picture, PictureArguments, PictureFormat, Rendering};
use crate::report::{JsonWriter, Record, Value};
use crate::status::ExitStatus;
use crate::stream::{Destination, Streams};
use crate::term::InputArguments;

/// The format of the frames when none is asked for: a picture that is one
/// of many and goes to a file.
const DEFAULT_FORMAT: PictureFormat = PictureFormat::Png;

/// The engine that reduces when none is asked for. With the stepper, in
/// the normal order that is its default, two frames in a row differ by
/// one redex: the reduction can be followed in the pictures step by step.
const DEFAULT_ENGINE: Engine = Engine::Stepper;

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
         --format says otherwise.\n\n\
         The stepper reduces, in normal order, unless --engine or --strategy say \
         otherwise: two frames in a row then differ by one redex. The machine is faster \
         and shares work, and one of its beta-steps can contract several copies of a \
         redex at once.\n\n\
         A frame is as large as its diagram. --same-size draws every frame in the top \
         left corner of a canvas large enough for the largest, which is what a program \
         that joins the frames into an animation expects.\n\n\
         The fuel bounds the number of files. A run that uses it up has drawn every \
         frame it reached and exits with status 3. If a frame cannot be drawn or \
         written, the frames before it stay where they are.",
    )
}

/// The command line of `lambda frames`.
#[derive(Args, Debug)]
#[command(mut_arg("engine", |engine| engine.default_value(DEFAULT_ENGINE.name())))]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda frames --directory frames '(λx. x x) (λy. y)'\n\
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

    /// Which engine reduces it: the stepper unless one is named.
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

    /// Draw every frame on a canvas as large as the largest frame, in any format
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
    let mut layouter = Layouter::new(arguments.picture.style);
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

    // A canvas that is refused is refused before anything is created.
    let mut canvas = match arguments.same_size {
        true => Some(layouter.canvas(store, frames.iter().copied(), rendering)?),
        false => None,
    };
    let directory = arguments.directory.as_path();
    std::fs::create_dir_all(directory)
        .map_err(|error| Error::Write { target: directory.display().to_string(), error })?;
    let mut largest = Dimensions::default();
    for (number, &term) in frames.iter().enumerate() {
        let path = directory.join(frame_name(number, format));
        let drawn = draw(&mut layouter, store, term, rendering, canvas.as_mut(), &path, streams)
            .map_err(|error| Error::Frame {
                frame: number,
                directory: directory.to_path_buf(),
                error: Box::new(error),
            })?;
        largest = largest.enclosing(drawn);
    }

    let report = Record::new()
        .with("directory", Value::text(directory.display().to_string()))
        .with("format", Value::text(format.name()))
        .with("frames", Value::size(frames.len()))
        .with("beta_steps", Value::Count(run.metrics.beta_steps()))
        .with("outcome", Value::text(run.ending.name()))
        .with("width", Value::Count(u64::from(largest.width.get())))
        .with("height", Value::Count(u64::from(largest.height.get())));
    if arguments.json {
        report.write_json(&mut JsonWriter::new(&mut *streams.output))?;
    } else {
        report.write_text(streams.output, "")?;
    }
    Ok(match run.note("the last frame is the term it had reached") {
        None => ExitStatus::Success,
        Some(note) => {
            streams.note(format_args!("{note}"))?;
            ExitStatus::Unfinished
        }
    })
}

/// The name of the file of the frame with the given number, counted from
/// zero: `frame-000007.png`. The names of a run sort in its order.
fn frame_name(number: usize, format: PictureFormat) -> String {
    format!("frame-{number:06}.{}", format.extension())
}

/// Draws one frame into the file at `path`, on `canvas` if there is one
/// and else as large as its diagram, and returns the size of the picture
/// in pixels.
fn draw(
    layouter: &mut Layouter,
    store: &TermStore,
    term: TermId,
    rendering: Rendering,
    canvas: Option<&mut Picture>,
    path: &Path,
    streams: &mut Streams<'_>,
) -> Result<Dimensions, Error> {
    // A frame over a limit is refused before its file is touched.
    let drawn;
    let picture = match canvas {
        Some(canvas) => {
            layouter.redraw(store, term, canvas)?;
            &*canvas
        }
        None => {
            drawn = layouter.picture(store, term, rendering)?;
            &drawn
        }
    };
    let mut file = Destination::open(Some(path), streams.output)?;
    picture.write(&mut file)?;
    file.finish()?;
    Ok(picture.dimensions())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_names_of_the_frames_sort_in_the_order_of_the_run() {
        assert_eq!(frame_name(0, PictureFormat::Png), "frame-000000.png");
        assert_eq!(frame_name(7, PictureFormat::PlainPbm), "frame-000007.pbm");
        assert_eq!(frame_name(999_999, PictureFormat::Svg), "frame-999999.svg");
        // Past a million frames a name is longer, and still unique.
        assert_eq!(frame_name(1_000_000, PictureFormat::Blocks), "frame-1000000.txt");
    }
}
