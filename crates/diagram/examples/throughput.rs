//! Measures how fast diagrams are laid out, drawn and written.
//!
//! ```sh
//! cargo run --release -p lambda-diagram --example throughput
//! cargo run --release -p lambda-diagram --example throughput -- layout drawing
//! ```
//!
//! The report has four sections, `layout`, `drawing`, `files` and
//! `frames`; naming some of them on the command line prints only those.
//! `files` takes a few minutes, most of them spent compressing. `frames`
//! draws every term into a frame of 1920 × 1080 at a reduced scale, among
//! them the shared form of a long reduction, a term of a million nodes.
//!
//! Every time is taken on one core and reported twice: the best of
//! [`RUNS`] runs, which is what the code can do, and the median, which
//! says how much the machine was disturbed while it did. The load of the
//! machine is printed at the start and at the end; a figure taken under
//! load is a bound, not a result.
//!
//! The terms are chosen to stress different things:
//!
//! * a Church numeral is one long chain of applications, so its diagram is a
//!   staircase as deep as it is wide;
//! * a tower of abstractions is nothing but long horizontal lines crossed by
//!   one long stem, and three pixels wide: the picture that is all rows;
//! * a doubled term is a complete binary tree stored as a chain of shared
//!   nodes: the smallest graph for the largest diagram;
//! * a scrambled term has no sharing to speak of and no regular shape, so
//!   every node is a separate entry in the table of what was measured;
//! * the shared form of a reduction paused while the machine reads back a
//!   large normal form is what a frame of a timelapse is drawn from.
//!
//! All of them live in one store of several million nodes, so the small
//! ones also show what a small term costs on top of a large store.

use std::hint::black_box;
use std::io::Write;
use std::ops::ControlFlow;
use std::time::{Duration, Instant};

use lambda_diagram::export::{bmp, pbm, png};
use lambda_diagram::{
    Bitmap, Dimensions, DrawOptions, ExportOptions, Framing, Greymap, Height, LayoutOptions,
    Layouter, PixelLimit, Rounding, Scale, Segment, SegmentLimit, Style, Width, draw_with,
    layout_with,
};
use lambda_reduce::{Fuel, Machine, MachineOptions, Outcome, ReadBackLimit};
use lambda_term::analysis::measure;
use lambda_term::testing::{church_numeral, doubled, tower};
use lambda_term::{Index, NodeLimit, TermId, TermStore};

/// How often each measurement is repeated.
const RUNS: usize = 7;

/// The most segments a diagram may have here: sixteen times the default.
const SEGMENTS: SegmentLimit = SegmentLimit::segments(1 << 26);

/// The most pixels a bitmap may have here: eight times the default, so
/// that a picture of a quarter of it can be enlarged twofold.
const PIXELS: PixelLimit = PixelLimit::pixels(1 << 31);

/// A closed term of about `nodes` nodes whose shape is decided by a fixed
/// pseudo-random sequence: abstractions, applications and variables mixed,
/// with hardly any two subterms of some size alike.
fn scrambled(store: &mut TermStore, nodes: u32) -> TermId {
    // A linear congruential generator; the constants are Knuth's.
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = move |bound: u32| {
        state =
            state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        u32::try_from((state >> 33) % u64::from(bound)).expect("below a 32-bit bound")
    };
    // The term is written in postfix: a variable is pushed, an abstraction
    // wraps the top of the stack, an application joins the top two.
    let mut stack: Vec<TermId> = Vec::new();
    for _ in 0..nodes {
        match (next(8), stack.len()) {
            (0..=2, 2..) => {
                let argument = stack.pop().expect("two terms on the stack");
                let function = stack.pop().expect("two terms on the stack");
                stack.push(store.app(function, argument));
            }
            (3..=4, 1..) => {
                let body = stack.pop().expect("a term on the stack");
                stack.push(store.abs(body));
            }
            _ => stack.push(store.var(Index::new(next(6)))),
        }
    }
    let mut terms = stack.into_iter();
    let head = terms.next().expect("at least one node");
    let joined = store.app_many(head, terms);
    store.abs_many(store.free_depth(joined).get(), joined)
}

/// The size of the frames of the `frames` section: a screen.
const FRAME: Dimensions = Dimensions::new(Width::new(1920), Height::new(1080));

/// The shared form of `20 2`, Church twenty applied to Church two, paused
/// at the first multiple of 2^14 beta-steps at which it has at least
/// `nodes` nodes as a tree: the machine is then reading back the normal
/// form, `2^20`, and the term is a numeral half built around thunks.
fn shared_form_of_a_long_reduction(store: &mut TermStore, nodes: u64) -> (TermId, u64) {
    let two = church_numeral(store, 2);
    let twenty = church_numeral(store, 20);
    let power = store.app(twenty, two);
    let mut machine = Machine::new(store, power, MachineOptions::default()).expect("a machine");
    loop {
        let outcome = machine
            .run(store, Fuel::steps(1 << 14), ReadBackLimit::UNLIMITED)
            .expect("the machine runs");
        assert!(matches!(outcome, Outcome::OutOfFuel(())), "finished before {nodes} nodes");
        let form = machine.shared_form(store, NodeLimit::UNLIMITED).expect("a shared form");
        if measure(store, form.term()).tree_nodes >= nodes {
            return (form.term(), machine.metrics().beta_steps);
        }
    }
}

/// How long something took: the best and the median of [`RUNS`] runs.
#[derive(Clone, Copy)]
struct Timing {
    best: Duration,
    median: Duration,
}

impl Timing {
    /// `count` things per second, at best.
    fn per_second(self, count: u64) -> f64 {
        count as f64 / self.best.as_secs_f64()
    }

    /// Both times in milliseconds: `best / median`.
    fn milliseconds(self) -> String {
        format!("{:.2} / {:.2}", self.best.as_secs_f64() * 1e3, self.median.as_secs_f64() * 1e3)
    }
}

/// Times `work` [`RUNS`] times and returns its last result. The result of
/// a run is dropped before the next begins, outside the measurement.
fn timed<T>(mut work: impl FnMut() -> T) -> (Timing, T) {
    let mut times = Vec::with_capacity(RUNS);
    let mut result = None;
    for _ in 0..RUNS {
        drop(result.take());
        let started = Instant::now();
        let value = black_box(work());
        times.push(started.elapsed());
        result = Some(value);
    }
    times.sort_unstable();
    let timing = Timing { best: times[0], median: times[RUNS / 2] };
    (timing, result.expect("at least one run"))
}

fn millions(value: f64) -> String {
    format!("{:.1} M", value / 1e6)
}

/// The load averages of the machine, as the kernel reports them.
fn load() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .map_or_else(|_| "unknown".to_owned(), |text| text.trim().to_owned())
}

/// A writer that keeps nothing and counts the bytes it is given.
#[derive(Default)]
struct Counter(u64);

impl Write for Counter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 += bytes.len() as u64;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Times one way of writing a file and reports its size.
fn written(mut write: impl FnMut(&mut Counter)) -> (Timing, u64) {
    let (timing, counter) = timed(|| {
        let mut counter = Counter::default();
        write(&mut counter);
        counter
    });
    (timing, counter.0)
}

fn layout_section(store: &TermStore, workloads: &[(&str, TermId)]) {
    println!("layout: milliseconds, best / median of {RUNS}, and segments per second at best\n");
    println!(
        "{:34} {:>9} {:>9} {:>17} {:>17} {:>9} {:>17} {:>9} {:>17} {:>17}",
        "term",
        "graph",
        "segments",
        "measure",
        "layout",
        "seg/s",
        "alternative",
        "seg/s",
        "layout again",
        "place, no list",
    );
    for &(name, term) in workloads {
        let graph_nodes = measure(store, term).distinct_nodes;
        // Measuring alone: a new worker reads the graph of the term.
        let (measuring, extent) = timed(|| Layouter::new(Style::Standard).extent(store, term));
        // The whole of it, as the one-shot function does it.
        let one_shot = |style| {
            timed(|| {
                layout_with(store, term, LayoutOptions { style, limit: SEGMENTS })
                    .expect("within the limit")
            })
            .0
        };
        let standard = one_shot(Style::Standard);
        let alternative = one_shot(Style::Alternative);
        // A worker that knows the term already only places its segments,
        // into a list or into a consumer that keeps none of them.
        let mut layouter = Layouter::new(Style::Standard);
        layouter.extent(store, term);
        let (again, _) =
            timed(|| layouter.layout(store, term, SEGMENTS).expect("within the limit"));
        let (placing, _) = timed(|| {
            let mut pixels = 0_u64;
            let mut count = |segment: Segment| {
                pixels += segment.line().pixel_count();
                ControlFlow::<()>::Continue(())
            };
            let flow = layouter.place(store, term, &mut count).expect("a picture");
            assert!(flow.is_continue());
            pixels
        });
        println!(
            "{name:34} {graph_nodes:>9} {:>9} {:>17} {:>17} {:>9} {:>17} {:>9} {:>17} {:>17}",
            extent.segments,
            measuring.milliseconds(),
            standard.milliseconds(),
            millions(standard.per_second(extent.segments)),
            alternative.milliseconds(),
            millions(alternative.per_second(extent.segments)),
            again.milliseconds(),
            placing.milliseconds(),
        );
    }
}

/// The bitmaps of the workloads that are small enough to draw, after
/// timing the ways to them if a `report` is wanted.
fn drawing_section<'name>(
    store: &TermStore,
    workloads: &[(&'name str, TermId)],
    report: bool,
) -> Vec<(&'name str, Bitmap)> {
    if !report {
        // Only the bitmaps are wanted, for the files.
        return workloads
            .iter()
            .filter_map(|&(name, term)| {
                let options = DrawOptions { style: Style::Standard, limit: PIXELS };
                let extent = Layouter::new(Style::Standard).extent(store, term);
                let small = extent.pixel_count() <= PIXELS.get() / 4;
                small.then(|| (name, draw_with(store, term, options).expect("within the limit")))
            })
            .collect();
    }
    println!(
        "\ndrawing (standard style): milliseconds, best / median of {RUNS}, and pixels of \
         the bitmap per second at best\n"
    );
    println!(
        "{:34} {:>18} {:>7} {:>7} {:>17} {:>10} {:>17} {:>10} {:>17}",
        "term",
        "bitmap",
        "Mpx",
        "lit Mpx",
        "from the list",
        "px/s",
        "term to bitmap",
        "px/s",
        "unpack",
    );
    let mut bitmaps = Vec::new();
    for &(name, term) in workloads {
        let extent = Layouter::new(Style::Standard).extent(store, term);
        if extent.pixel_count() > PIXELS.get() / 4 {
            println!(
                "{name:34} {:>18} (too large to draw)",
                format!("{} × {}", extent.width, extent.height)
            );
            continue;
        }
        let pixels = extent.pixel_count();
        let options = LayoutOptions { style: Style::Standard, limit: SEGMENTS };
        let diagram = layout_with(store, term, options).expect("within the limit");
        // The bitmap of a list that exists already.
        let (from_list, bitmap) = timed(|| diagram.bitmap(PIXELS).expect("within the limit"));
        drop(diagram);
        // From the term, with nothing known about it and no list.
        let (direct, _) = timed(|| {
            draw_with(store, term, DrawOptions { style: Style::Standard, limit: PIXELS })
                .expect("within the limit")
        });
        let (unpacking, _) = timed(|| bitmap.to_unpacked().expect("enough memory"));
        println!(
            "{name:34} {:>18} {:>7.1} {:>7.1} {:>17} {:>10} {:>17} {:>10} {:>17}",
            bitmap.dimensions().to_string(),
            pixels as f64 / 1e6,
            bitmap.lit_pixel_count() as f64 / 1e6,
            from_list.milliseconds(),
            millions(from_list.per_second(pixels)),
            direct.milliseconds(),
            millions(direct.per_second(pixels)),
            unpacking.milliseconds(),
        );
        bitmaps.push((name, bitmap));
    }
    bitmaps
}

fn export_section(bitmaps: &[(&str, Bitmap)]) {
    println!(
        "\nfiles: bytes, milliseconds best / median of {RUNS}, and pixels of the written \
         picture per second at best\n"
    );
    let two = Scale::new(2).expect("two is not zero");
    for (name, bitmap) in bitmaps {
        let pixels = bitmap.dimensions().pixel_count();
        println!("{name}, {} pixels", bitmap.dimensions());
        let row = |what: &str, (timing, bytes): (Timing, u64), pixels: u64| {
            println!(
                "    {what:34} {bytes:>12} {:>19} {:>12}",
                timing.milliseconds(),
                millions(timing.per_second(pixels)),
            );
        };
        for (scale, at) in [(Scale::ONE, "×1"), (two, "×2")] {
            let options = ExportOptions { scale, ..ExportOptions::default() };
            let written_pixels =
                pixels * u64::from(scale.horizontal()) * u64::from(scale.vertical());
            row(
                &format!("raw PBM {at}"),
                written(|file| pbm::write_raw_with(bitmap, options, file).expect("a sink")),
                written_pixels,
            );
            row(
                &format!("BMP {at}"),
                written(|file| bmp::write_with(bitmap, options, file).expect("a sink")),
                written_pixels,
            );
            for compression in png::Compression::ALL {
                row(
                    &format!("PNG {compression} {at}"),
                    written(|file| {
                        png::write_with(bitmap, options, compression, file).expect("a sink");
                    }),
                    written_pixels,
                );
            }
        }
        // The other way to a file twice the size: enlarge, then write.
        let (enlarging, enlarged) = timed(|| bitmap.upscaled(two, PIXELS).expect("within limit"));
        row("enlarge ×2 in memory", (enlarging, enlarged.as_bytes().len() as u64), 4 * pixels);
        row(
            "raw PBM ×1 of the enlarged",
            written(|file| pbm::write_raw(&enlarged, file).expect("a sink")),
            4 * pixels,
        );
        row(
            "PNG small ×1 of the enlarged",
            written(|file| png::write(&enlarged, file).expect("a sink")),
            4 * pixels,
        );
        println!();
    }
}

fn frames_section(store: &TermStore, workloads: &[(&str, TermId)]) {
    println!(
        "\nframes of {FRAME} (standard style, fitted): milliseconds best / median of {RUNS}, \
         segments and pixels of the frame per second at best\n"
    );
    println!(
        "{:34} {:>9} {:>9} {:>20} {:>9} {:>17} {:>9} {:>9} {:>17} {:>9} {:>9}",
        "term",
        "tree",
        "segments",
        "picture",
        "steps",
        "one shot",
        "seg/s",
        "px/s",
        "redraw",
        "seg/s",
        "px/s",
    );
    let pixels = FRAME.pixel_count();
    for &(name, term) in workloads {
        let tree_nodes = measure(store, term).tree_nodes;
        let mut layouter = Layouter::new(Style::Standard);
        let extent = layouter.extent(store, term);
        let Ok(frame) = layouter.frame_for(store, term, Framing::fit(FRAME)) else {
            println!("{name:34} {tree_nodes:>9} {:>9} (no picture)", extent.segments);
            continue;
        };
        // From the term, with nothing known about it.
        let (one_shot, _) = timed(|| {
            let mut fresh = Layouter::new(Style::Standard);
            let frame = fresh.frame_for(store, term, Framing::fit(FRAME)).expect("a picture");
            fresh.draw_frame(store, term, frame, Rounding::Visible, PIXELS).expect("a frame")
        });
        // A worker that knows the term, into a greymap that exists: what a
        // frame of an animation costs.
        let mut greymap = Greymap::new(FRAME, PIXELS).expect("a frame");
        let before = layouter.metrics().frame_steps;
        layouter.redraw_frame(store, term, frame, Rounding::Visible, &mut greymap).expect("drawn");
        let steps = layouter.metrics().frame_steps - before;
        let (redraw, ()) = timed(|| {
            layouter
                .redraw_frame(store, term, frame, Rounding::Visible, &mut greymap)
                .expect("drawn");
        });
        println!(
            "{name:34} {tree_nodes:>9} {:>9} {:>20} {steps:>9} {:>17} {:>9} {:>9} {:>17} {:>9} \
             {:>9}",
            extent.segments,
            format!("{} × {}", extent.width, extent.height),
            one_shot.milliseconds(),
            millions(one_shot.per_second(extent.segments)),
            millions(one_shot.per_second(pixels)),
            redraw.milliseconds(),
            millions(redraw.per_second(extent.segments)),
            millions(redraw.per_second(pixels)),
        );
    }
}

fn main() {
    println!("load at the start: {}\n", load());
    let mut store = TermStore::new();
    let workloads = [
        ("Church numeral 1 000 000", church_numeral(&mut store, 1_000_000)),
        ("Church numeral 4 000", church_numeral(&mut store, 4_000)),
        ("tower of 1 000 000 abstractions", tower(&mut store, 1_000_000)),
        ("doubled 20 times (2^20 variables)", doubled(&mut store, 20)),
        ("scrambled, about 2 000 000 nodes", scrambled(&mut store, 2_000_000)),
        ("scrambled, about 20 000 nodes", scrambled(&mut store, 20_000)),
    ];
    let sections: Vec<String> = std::env::args().skip(1).collect();
    for section in &sections {
        assert!(
            ["layout", "drawing", "files", "frames"].contains(&section.as_str()),
            "there is no section called {section:?}: the sections are layout, drawing, files \
             and frames"
        );
    }
    let wanted = |section: &str| sections.is_empty() || sections.iter().any(|name| name == section);
    let shared = wanted("frames").then(|| shared_form_of_a_long_reduction(&mut store, 1_000_000));
    println!("the store holds {} nodes\n", store.len());
    if wanted("layout") {
        layout_section(&store, &workloads);
    }
    if wanted("drawing") || wanted("files") {
        let bitmaps = drawing_section(&store, &workloads, wanted("drawing"));
        if wanted("files") {
            export_section(&bitmaps);
        }
    }
    if let Some((term, beta_steps)) = shared {
        let name = format!("20 2 shared after {beta_steps}");
        let mut framed: Vec<(&str, TermId)> = workloads.to_vec();
        framed.insert(0, (&name, term));
        frames_section(&store, &framed);
    }
    println!("load at the end: {}", load());
}
