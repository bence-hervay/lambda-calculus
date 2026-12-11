//! Measures how fast diagrams are laid out, drawn and written.
//!
//! ```sh
//! cargo run --release -p lambda-diagram --example throughput
//! cargo run --release -p lambda-diagram --example throughput -- layout drawing
//! ```
//!
//! The report has three sections, `layout`, `drawing` and `files`; naming
//! some of them on the command line prints only those. The last takes a
//! few minutes, most of them spent compressing.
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
//!   every node is a separate entry in the table of what was measured.
//!
//! All of them live in one store of several million nodes, so the small
//! ones also show what a small term costs on top of a large store.

use std::hint::black_box;
use std::io::Write;
use std::ops::ControlFlow;
use std::time::{Duration, Instant};

use lambda_diagram::export::{bmp, pbm, png};
use lambda_diagram::{
    Bitmap, DrawOptions, ExportOptions, LayoutOptions, Layouter, PixelLimit, Scale, Segment,
    SegmentLimit, Style, draw_with, layout_with,
};
use lambda_term::analysis::measure;
use lambda_term::{Index, TermId, TermStore};

/// How often each measurement is repeated.
const RUNS: usize = 7;

/// The most segments a diagram may have here: sixteen times the default.
const SEGMENTS: SegmentLimit = SegmentLimit::segments(1 << 26);

/// The most pixels a bitmap may have here: eight times the default, so
/// that a picture of a quarter of it can be enlarged twofold.
const PIXELS: PixelLimit = PixelLimit::pixels(1 << 31);

/// `λf x. f (f (… (f x)))` with `count` applications.
fn church_numeral(store: &mut TermStore, count: u32) -> TermId {
    let function = store.var(Index::new(1));
    let mut body = store.var(Index::ZERO);
    for _ in 0..count {
        body = store.app(function, body);
    }
    store.abs_many(2, body)
}

/// `count` abstractions around the variable bound by the outermost.
fn tower(store: &mut TermStore, count: u32) -> TermId {
    let variable = store.var(Index::new(count - 1));
    store.abs_many(count, variable)
}

/// `λx. t` where `t` is `x` doubled `doublings` times by `t ↦ t t`.
fn doubled(store: &mut TermStore, doublings: u32) -> TermId {
    let mut term = store.var(Index::ZERO);
    for _ in 0..doublings {
        term = store.app(term, term);
    }
    store.abs(term)
}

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
            let side = u64::from(scale.get());
            let written_pixels = pixels * side * side;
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
    println!("the store holds {} nodes\n", store.len());

    let sections: Vec<String> = std::env::args().skip(1).collect();
    for section in &sections {
        assert!(
            ["layout", "drawing", "files"].contains(&section.as_str()),
            "there is no section called {section:?}: the sections are layout, drawing and files"
        );
    }
    let wanted = |section: &str| sections.is_empty() || sections.iter().any(|name| name == section);
    if wanted("layout") {
        layout_section(&store, &workloads);
    }
    if wanted("drawing") || wanted("files") {
        let bitmaps = drawing_section(&store, &workloads, wanted("drawing"));
        if wanted("files") {
            export_section(&bitmaps);
        }
    }
    println!("load at the end: {}", load());
}
