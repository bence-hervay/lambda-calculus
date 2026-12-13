//! `lambda frames`: draw the terms of a reduction, one picture per step.

use std::path::{Path, PathBuf};

use clap::Args;
use lambda_diagram::Anchor;
use lambda_term::{NodeLimit, TermId, TermStore};

use crate::engine::{
    Engine, EngineArguments, Form, Interval, LookCount, Observation, SHARED_FORM_NODE_LIMIT,
    Schedule, Steps, Task, Watch,
};
use crate::error::Error;
use crate::help::{with_default, wrap};
use crate::limit::Limit;
use crate::picture::{
    Dimensions, FrameArguments, Layouter, Picture, PictureArguments, PictureFormat, Rendering,
    with_frame,
};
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

/// Where every picture of a run is held unless `--anchor` says otherwise:
/// at the bottom left, where the root of its term is.
const DEFAULT_ANCHOR: Anchor = Anchor::BottomLeft;

/// What `lambda frames --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Draw the terms of a reduction, one picture per step.\n\n\
         The term is reduced, and the term it starts as, the term after every beta-step \
         (or every so many, with --every) and the term it ends as are drawn into a \
         directory as frame-000000.png, frame-000001.png and so on: PNG files unless \
         --format says otherwise.\n\n\
         --frames draws so many frames spread evenly over the run instead, the first \
         and the last among them; the run is made twice, once to count its beta-steps, \
         unless --total states them. --at draws the frames after the beta-steps listed.\n\n\
         The stepper reduces, in normal order, unless --engine or --strategy say \
         otherwise: two frames in a row then differ by one redex. The machine is faster \
         and shares work, and one of its beta-steps can contract several copies of a \
         redex at once. With --shared-form a frame shows the machine's state with its \
         sharing, a term that reduces to the term it stands for and can be far smaller.\n\n\
         A frame is as large as its diagram. --same-size draws every frame on a canvas \
         large enough for the largest, which is what a program that joins the frames \
         into an animation expects, in its bottom left corner: the root of a term is at \
         the bottom left of its diagram, so that the part of the term nearest the root \
         keeps its place from frame to frame. --anchor holds another corner, or the \
         centre.\n\n\
         --frame draws each picture into a frame of a chosen size, in greys; --bands cuts \
         it into bands stacked like lines of text, which suits the pictures of a long run: \
         they are far wider than high. With --same-size the scale is that of the largest \
         picture, and the bands its bands, fixed for the whole run so that the frames \
         neither zoom nor jump; without, each picture fills the frame at a scale of its \
         own. Either way the run ends before the first frame is written.\n\n\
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
        conflicts_with_all = ["frames", "at"],
        help_heading = "Reduction"
    )]
    pub every: Interval,

    /// Draw this many frames, the first and the last among them, spread evenly over the run
    #[arg(
        long,
        value_name = "COUNT",
        value_parser = parse_frames,
        conflicts_with = "at",
        help_heading = "Reduction"
    )]
    pub frames: Option<LookCount>,

    /// The beta-steps the run takes, if known, so that --frames need not count them first
    #[arg(long, value_name = "STEPS", requires = "frames", help_heading = "Reduction")]
    pub total: Option<u64>,

    /// Draw the frames after these numbers of beta-steps, such as 10,20,500
    #[arg(long, value_name = "STEPS", value_delimiter = ',', help_heading = "Reduction")]
    pub at: Vec<u64>,

    /// Draw the machine's state with its sharing rather than read back in full
    #[arg(long, help_heading = "Reduction")]
    pub shared_form: bool,

    /// The most nodes the shared form of one frame may take to build, or `unlimited`.
    #[arg(
        long,
        value_name = "NODES",
        requires = "shared_form",
        help = with_default(
            "The most nodes the shared form of one frame may take to build, or `unlimited`",
            Limit::of(SHARED_FORM_NODE_LIMIT.get())
        ),
        help_heading = "Reduction"
    )]
    pub node_limit: Option<Limit>,

    /// How the frames are drawn.
    #[command(flatten)]
    pub picture: PictureArguments,

    /// The frame each picture is drawn into, if any.
    #[command(flatten)]
    pub frame: FrameArguments,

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

/// Reads a number of frames spread over a run: at least two, the first
/// and the last.
fn parse_frames(text: &str) -> Result<LookCount, String> {
    let digits = !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    digits.then(|| text.parse().ok().and_then(LookCount::new)).flatten().ok_or_else(|| {
        format!("{text:?} is not a number of frames: expected at least 2, the first and the last")
    })
}

impl Arguments {
    /// When the reduction is looked at.
    fn schedule(&self) -> Schedule {
        match (self.at.is_empty(), self.frames) {
            (false, _) => Schedule::At(Steps::new(self.at.iter().copied())),
            (true, Some(looks)) => Schedule::Evenly { looks, total: self.total },
            (true, None) => Schedule::Every(self.every),
        }
    }

    /// What a frame shows of the state the reduction has reached.
    fn form(&self) -> Form {
        match self.shared_form {
            true => Form::SharedForm(
                self.node_limit
                    .map_or(SHARED_FORM_NODE_LIMIT, |nodes| NodeLimit::nodes(nodes.get())),
            ),
            false => Form::Term,
        }
    }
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
    arguments.frame.check_anchor(Some(arguments.same_size))?;
    // The root of a term is at the bottom left of its diagram: held there,
    // what changes near the root stays put from one frame to the next.
    let held = arguments.frame.anchored_by_default(DEFAULT_ANCHOR);
    let form = arguments.form();
    form.check(task.selection)?;
    let format = arguments.picture.format.unwrap_or(DEFAULT_FORMAT);
    let rendering = held.apply(arguments.picture.rendering(format)?)?;
    let mut layouter = Layouter::new(arguments.picture.style);
    let mut loaded = arguments.input.load(streams.input)?;
    let store = &mut loaded.workspace.store;

    // The reduction first: the largest frame is known only at its end.
    let mut frames: Vec<TermId> = Vec::new();
    let mut collect = |_: &TermStore, observation: &Observation| {
        frames.push(observation.term);
        Ok(())
    };
    let watch = Watch { schedule: arguments.schedule(), form, observer: &mut collect };
    let run = task.reduce(store, loaded.term, Some(watch))?;

    // A canvas that is refused is refused before anything is created.
    let mut canvas = match arguments.same_size {
        true => {
            let anchor = held.anchor.unwrap_or(DEFAULT_ANCHOR);
            Some(layouter.canvas_with(store, frames.iter().copied(), rendering, anchor)?)
        }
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

    let mut report = Record::new()
        .with("directory", Value::text(directory.display().to_string()))
        .with("format", Value::text(format.name()))
        .with("frames", Value::size(frames.len()))
        .with("beta_steps", Value::Count(run.metrics.beta_steps()))
        .with("outcome", Value::text(run.ending.name()))
        .with("width", Value::Count(u64::from(largest.width.get())))
        .with("height", Value::Count(u64::from(largest.height.get())));
    // A scale fixed for the whole run is one fact about it, and so are
    // the bands.
    if let Some(frame) = canvas.as_ref().and_then(Picture::frame) {
        report = with_frame(report, frame);
    }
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
    fn a_number_of_frames_has_the_first_and_the_last() {
        assert_eq!(parse_frames("2").map(LookCount::get), Ok(2));
        assert_eq!(parse_frames("1000").map(LookCount::get), Ok(1000));
        for given in ["0", "1", "", "-3", "2.5", "18446744073709551616"] {
            assert_eq!(
                parse_frames(given).unwrap_err(),
                format!(
                    "{given:?} is not a number of frames: expected at least 2, the first and the \
                     last"
                )
            );
        }
    }

    #[test]
    fn the_names_of_the_frames_sort_in_the_order_of_the_run() {
        assert_eq!(frame_name(0, PictureFormat::Png), "frame-000000.png");
        assert_eq!(frame_name(7, PictureFormat::PlainPbm), "frame-000007.pbm");
        assert_eq!(frame_name(999_999, PictureFormat::Svg), "frame-999999.svg");
        // Past a million frames a name is longer, and still unique.
        assert_eq!(frame_name(1_000_000, PictureFormat::Blocks), "frame-1000000.txt");
    }
}
