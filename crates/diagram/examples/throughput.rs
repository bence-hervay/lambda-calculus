//! Measures how fast diagrams are laid out and drawn.
//!
//! ```sh
//! cargo run --release -p lambda-diagram --example throughput
//! ```
//!
//! Every figure is the best of several runs on one core. Layout is reported
//! in segments per second, drawing and enlarging in pixels of the resulting
//! bitmap per second. The terms are chosen to stress different things:
//!
//! * a Church numeral is one long chain of applications, so its diagram is a
//!   staircase as deep as it is wide;
//! * a tower of abstractions is nothing but long horizontal lines crossed by
//!   one long stem;
//! * a doubled term is a complete binary tree stored as a chain of shared
//!   nodes: the smallest graph for the largest diagram;
//! * a scrambled term has no sharing to speak of and no regular shape, so
//!   every node is a separate entry in the table of metrics.

use std::hint::black_box;
use std::time::{Duration, Instant};

use lambda_diagram::export::{Polarity, pbm, png};
use lambda_diagram::{Limits, Options, Scale, Style, layout};
use lambda_term::analysis::measure;
use lambda_term::{Index, TermId, TermStore};

/// How often each measurement is repeated; the fastest run counts.
const RUNS: u32 = 5;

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

/// The shortest time `work` takes in [`RUNS`] runs, and its last result.
fn best_of<T>(mut work: impl FnMut() -> T) -> (Duration, T) {
    let mut best = Duration::MAX;
    let mut result = None;
    for _ in 0..RUNS {
        let started = Instant::now();
        let value = black_box(work());
        best = best.min(started.elapsed());
        result = Some(value);
    }
    (best, result.expect("at least one run"))
}

fn per_second(count: u64, time: Duration) -> f64 {
    count as f64 / time.as_secs_f64()
}

fn millions(value: f64) -> String {
    format!("{:8.1} M", value / 1e6)
}

fn main() {
    let limits = Limits { maximum_segments: 1 << 26, maximum_pixels: 1 << 31 };
    let mut store = TermStore::new();
    let workloads = [
        ("Church numeral 1 000 000", church_numeral(&mut store, 1_000_000)),
        ("Church numeral 4 000", church_numeral(&mut store, 4_000)),
        ("tower of 1 000 000 abstractions", tower(&mut store, 1_000_000)),
        ("doubled 20 times (2^20 variables)", doubled(&mut store, 20)),
        ("scrambled, about 2 000 000 nodes", scrambled(&mut store, 2_000_000)),
        ("scrambled, about 20 000 nodes", scrambled(&mut store, 20_000)),
    ];

    println!("layout: segments per second\n");
    println!(
        "{:36} {:>12} {:>10} {:>10} {:>12} {:>12}",
        "term", "graph nodes", "segments", "time", "standard", "alternative"
    );
    for (name, term) in workloads {
        let measurements = measure(&store, term);
        let mut columns = Vec::new();
        let mut segment_count = 0;
        let mut standard_time = Duration::ZERO;
        for style in Style::ALL {
            let options = Options { style, limits };
            let (time, diagram) =
                best_of(|| layout(&store, term, &options).expect("within limits"));
            let segments = diagram.segments().len() as u64;
            if style == Style::Standard {
                segment_count = segments;
                standard_time = time;
            }
            columns.push(millions(per_second(segments, time)));
        }
        println!(
            "{name:36} {:>12} {segment_count:>10} {:>8.1}ms {:>12} {:>12}",
            measurements.distinct_nodes,
            standard_time.as_secs_f64() * 1e3,
            columns[0],
            columns[1],
        );
    }

    println!("\ndrawing and exporting: pixels of the bitmap per second (standard style)\n");
    println!(
        "{:36} {:>16} {:>10} {:>10} {:>10} {:>12} {:>12} {:>12} {:>12}",
        "term", "bitmap", "megapixels", "lit", "time", "draw", "enlarge ×2", "raw PBM", "PNG"
    );
    for (name, term) in workloads {
        let options = Options { style: Style::Standard, limits };
        let diagram = layout(&store, term, &options).expect("within limits");
        let dimensions = diagram.dimensions();
        if dimensions.pixel_count() > limits.maximum_pixels / 4 {
            println!("{name:36} {:>16} (too large to draw)", dimensions.to_string());
            continue;
        }
        let pixels = dimensions.pixel_count();
        let (draw_time, bitmap) = best_of(|| diagram.bitmap(&limits).expect("within limits"));
        let two = Scale::new(2).expect("two is not zero");
        let (enlarge_time, enlarged) =
            best_of(|| bitmap.upscaled(two, &limits).expect("within limits"));
        let enlarged_pixels = enlarged.dimensions().pixel_count();
        drop(enlarged);
        let (pbm_time, ()) = best_of(|| {
            pbm::write_raw(&bitmap, Polarity::LightOnDark, std::io::sink()).expect("a sink");
        });
        let (png_time, ()) = best_of(|| {
            png::write(&bitmap, Polarity::LightOnDark, std::io::sink()).expect("a sink");
        });
        println!(
            "{name:36} {:>16} {:>10.1} {:>8.1} M {:>8.1}ms {:>12} {:>12} {:>12} {:>12}",
            dimensions.to_string(),
            pixels as f64 / 1e6,
            bitmap.lit_pixel_count() as f64 / 1e6,
            draw_time.as_secs_f64() * 1e3,
            millions(per_second(pixels, draw_time)),
            millions(per_second(enlarged_pixels, enlarge_time)),
            millions(per_second(pixels, pbm_time)),
            millions(per_second(pixels, png_time)),
        );
    }
}
