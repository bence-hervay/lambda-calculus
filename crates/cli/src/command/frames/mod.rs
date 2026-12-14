//! `lambda frames`: draw the terms of a reduction, one picture per step.

use std::io::Write;
use std::path::{Path, PathBuf};

use clap::Args;
use lambda_diagram::{Anchor, CanvasSize, Style};
use lambda_reduce::CopiedValues;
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
         own.\n\n\
         A frame is written as soon as the run reaches it, and nothing of it is kept, so \
         a long run needs the memory of one frame, not of all. --same-size makes the run \
         twice: once to measure the largest picture, keeping only its size, and once to \
         draw.\n\n\
         The fuel bounds the number of files. A run that uses it up has drawn every \
         frame it reached and exits with status 3. If a frame cannot be drawn or \
         written, or the run does not take the --total stated, the frames before stay \
         where they are.",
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

    /// The largest closed value, in nodes, written wherever it is used, or `unlimited`.
    #[arg(
        long,
        value_name = "NODES",
        requires = "shared_form",
        help = with_default(
            "The largest closed value, in nodes, written wherever it is used, or `unlimited`",
            Limit::of(CopiedValues::DEFAULT.nodes())
        ),
        help_heading = "Reduction"
    )]
    pub copy_limit: Option<Limit>,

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
                self.copy_limit
                    .map_or(CopiedValues::DEFAULT, |nodes| CopiedValues::up_to(nodes.get())),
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
    let mut loaded = arguments.input.load(streams.input)?;
    let directory = arguments.directory.as_path();
    let mut drawer = Drawer::new(arguments.picture.style, rendering, format, directory);

    // With every frame the size of the largest, the largest is measured
    // first, in a run that keeps nothing of a frame but its size, and the
    // frames are drawn in a second, identical run from the same start.
    let mut schedule = arguments.schedule();
    if arguments.same_size {
        let mut store = loaded.workspace.store.clone();
        let mut size = CanvasSize::default();
        let mut measure = |store: &TermStore, observation: &Observation| {
            size = size.enclosing(drawer.measure(store, observation.term)?);
            Ok(())
        };
        let watch = Watch { schedule: schedule.clone(), form, observer: &mut measure };
        let measured = task.reduce(&mut store, loaded.term, Some(watch))?;
        drop(store);
        if let Schedule::Evenly { total: total @ None, .. } = &mut schedule {
            // Counted once is enough.
            *total = Some(measured.metrics.beta_steps());
        }
        // A canvas that is refused is refused before anything is created.
        let anchor = held.anchor.unwrap_or(DEFAULT_ANCHOR);
        drawer.forget();
        drawer.canvas = Some(Picture::canvas(size, rendering, anchor)?);
    }
    std::fs::create_dir_all(directory)
        .map_err(|error| Error::Write { target: directory.display().to_string(), error })?;

    // Each frame is drawn and written as the run reaches it, and nothing
    // of it is kept but its size.
    let store = &mut loaded.workspace.store;
    let mut draw = |store: &TermStore, observation: &Observation| {
        drawer.draw(store, observation.term, streams.output)
    };
    let watch = Watch { schedule, form, observer: &mut draw };
    let run = task.reduce(store, loaded.term, Some(watch))?;

    let mut report = Record::new()
        .with("directory", Value::text(directory.display().to_string()))
        .with("format", Value::text(format.name()))
        .with("frames", Value::size(drawer.frames))
        .with("beta_steps", Value::Count(run.metrics.beta_steps()))
        .with("outcome", Value::text(run.ending.name()))
        .with("width", Value::Count(u64::from(drawer.largest.width.get())))
        .with("height", Value::Count(u64::from(drawer.largest.height.get())));
    // A scale fixed for the whole run is one fact about it, and so are
    // the bands.
    if let Some(frame) = drawer.canvas.as_ref().and_then(Picture::frame) {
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

/// Draws the frames of a run one by one, as they are observed, into the
/// files of a directory, and keeps of them only their number and the size
/// of the largest.
struct Drawer<'run> {
    layouter: Layouter,
    rendering: Rendering,
    format: PictureFormat,
    directory: &'run Path,
    /// The canvas every frame is drawn on, if they are all one size.
    canvas: Option<Picture>,
    /// The frames drawn so far.
    frames: usize,
    /// The size of the largest picture drawn.
    largest: Dimensions,
    /// How many subterms the layouter remembered after the first frame it
    /// drew since it last forgot them.
    baseline: Option<usize>,
}

impl<'run> Drawer<'run> {
    fn new(
        style: Style,
        rendering: Rendering,
        format: PictureFormat,
        directory: &'run Path,
    ) -> Self {
        Self {
            layouter: Layouter::new(style),
            rendering,
            format,
            directory,
            canvas: None,
            frames: 0,
            largest: Dimensions::default(),
            baseline: None,
        }
    }

    /// How large a canvas must be for the picture of `term`.
    fn measure(&mut self, store: &TermStore, term: TermId) -> Result<CanvasSize, Error> {
        let size = self.layouter.canvas_size(store, term, self.rendering)?;
        self.keep_bounded();
        Ok(size)
    }

    /// Draws `term` as the next frame and writes it to its file.
    fn draw(
        &mut self,
        store: &TermStore,
        term: TermId,
        output: &mut dyn Write,
    ) -> Result<(), Error> {
        let number = self.frames;
        let path = self.directory.join(frame_name(number, self.format));
        let drawn = draw(
            &mut self.layouter,
            store,
            term,
            self.rendering,
            self.canvas.as_mut(),
            &path,
            output,
        )
        .map_err(|error| Error::Frame {
            frame: number,
            directory: self.directory.to_path_buf(),
            error: Box::new(error),
        })?;
        self.largest = self.largest.enclosing(drawn);
        self.frames += 1;
        self.keep_bounded();
        Ok(())
    }

    /// The subterms the layouter remembers, for its layouts and its frames.
    fn remembered(&self) -> usize {
        let frames = usize::try_from(self.layouter.frame_memory().subterms).unwrap_or(usize::MAX);
        self.layouter.remembered_subterms().saturating_add(frames)
    }

    /// Makes the layouter forget what it remembers once that has grown to
    /// twice what it remembered after the first frame since it last
    /// forgot. Frames in a row share most of their subterms when they are
    /// one beta-step apart, and the layouter measures only what is new in
    /// each; the shared forms of a machine share far less, and remembered
    /// for the whole run they would grow with the number of frames. So it
    /// holds a few frames' worth, the largest frame's at most, and measures
    /// a subterm again at most once each time what it holds doubles.
    fn keep_bounded(&mut self) {
        let remembered = self.remembered();
        match self.baseline {
            None => self.baseline = Some(remembered),
            Some(baseline) if remembered > 2 * baseline => self.forget(),
            Some(_) => {}
        }
    }

    /// Makes the layouter forget every subterm, and starts counting again.
    fn forget(&mut self) {
        self.layouter.clear();
        self.baseline = None;
    }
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
    output: &mut dyn Write,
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
    let mut file = Destination::open(Some(path), output)?;
    picture.write(&mut file)?;
    file.finish()?;
    Ok(picture.dimensions())
}

#[cfg(test)]
mod tests {
    use lambda_diagram::{Framing, Height, Width};
    use lambda_term::Index;

    use super::*;

    /// `λ…λ. v v … v`, `bindings` binders over `width` occurrences of the
    /// outermost: frames with no subterm in common, as the shared forms of
    /// a machine are near enough.
    fn frame_term(store: &mut TermStore, bindings: u32, width: u32) -> TermId {
        let variable = store.var(Index::new(bindings - 1));
        let mut body = variable;
        for _ in 1..width {
            body = store.app(body, variable);
        }
        store.abs_many(bindings, body)
    }

    #[test]
    fn a_drawer_remembers_a_few_frames_not_the_whole_run() {
        let directory = Path::new("unused");
        let frame = lambda_diagram::Dimensions::new(Width::new(64), Height::new(36));
        let framed = Rendering::of(PictureFormat::Pgm).with_framing(Framing::fit(frame)).unwrap();
        for rendering in [Rendering::of(PictureFormat::Pbm), framed] {
            let mut drawer = Drawer::new(Style::Standard, rendering, PictureFormat::Pgm, directory);
            let mut store = TermStore::new();
            let (mut most, mut largest, mut all) = (0, 0, 0);
            for frame in 1..=300 {
                let term = frame_term(&mut store, frame, 40);
                let nodes = 40 + frame as usize;
                drawer.measure(&store, term).unwrap();
                (largest, all) = (largest.max(nodes), all + nodes);
                most = most.max(drawer.remembered());
            }
            // Each kind of picture remembers its subterms once.
            assert!(most <= 4 * largest, "{most} remembered, the largest frame {largest}");
            assert!(all > 50 * largest, "the run is far larger than what is remembered");
        }
    }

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
