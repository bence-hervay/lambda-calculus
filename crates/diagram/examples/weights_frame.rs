//! One frame of a term shaped like a model's weights: a list of rows, each
//! a list of twelve-bit binary numerals, every row different.
//!
//! ```sh
//! cargo run --release -p lambda-diagram --example weights_frame -- [ROWS] [COLUMNS]
//! cargo run --release -p lambda-diagram --example weights_frame -- --full
//! ```
//!
//! The lists are Scott lists (`nil = λn c. n`, `cons h t = λn c. c h t`) and
//! the numerals binary, lowest bit outermost (`zero = λe z o. e`, a one bit
//! `λe z o. o rest`, a zero bit `λe z o. z rest`). Every numeral has twelve
//! bits, its highest set, and is drawn from a fixed pseudo-random sequence,
//! so the rows share their numerals and nothing else. The defaults, 8,192
//! rows of 576, fit a laptop: 6.4 × 10⁷ variable occurrences, in about
//! 1.5 GB of memory. `--full` takes 131,072 rows of 576, about 10⁹
//! variable occurrences: a picture some four billion pixels across, drawn
//! into 1920 × 1080. That takes some 15 GB of memory, two thirds of it
//! what the worker keeps of 227 million distinct subterms.
//!
//! It prints how long building the term took, how large its picture is, how
//! long the first frame took (counting references and the walk; every
//! subterm is measured before, with the picture) and a second frame of the
//! same term (the walk alone), for the picture stretched over the frame,
//! cut into bands and fitted into it, and the memory the worker keeps for
//! frames. Pin it to one core, for example with `taskset -c 0`:
//! `taskset -c 0 nice -n 19 target/release/examples/weights_frame`.

use std::time::Instant;

use lambda_diagram::{
    Bands, Dimensions, Framing, Height, Layouter, PixelLimit, Rounding, Style, Width,
};
use lambda_term::{Index, TermId, TermStore};

/// The binary numeral of `value`.
fn numeral(store: &mut TermStore, value: u32) -> TermId {
    let (e, z, o) = (store.var(Index::new(2)), store.var(Index::new(1)), store.var(Index::new(0)));
    let mut bits = Vec::new();
    let mut rest = value;
    while rest > 0 {
        bits.push(rest & 1 == 1);
        rest >>= 1;
    }
    let mut term = store.abs_many(3, e);
    for &bit in bits.iter().rev() {
        let body = store.app(if bit { o } else { z }, term);
        term = store.abs_many(3, body);
    }
    term
}

/// `cons head tail`, both closed.
fn cons(store: &mut TermStore, head: TermId, tail: TermId) -> TermId {
    let c = store.var(Index::ZERO);
    let applied = store.app(c, head);
    let body = store.app(applied, tail);
    store.abs_many(2, body)
}

/// Peak resident memory of the process, from the kernel, in bytes.
fn peak_memory() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    let kilobytes: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kilobytes * 1024)
}

fn gigabytes(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / 1e9)
}

/// The rows of the term by default, which fit a laptop.
const ROWS: u32 = 8_192;

/// The rows of the term with `--full`: about 10⁹ variable occurrences.
const FULL_ROWS: u32 = 131_072;

/// The numerals in a row, by default and with `--full`.
const COLUMNS: u32 = 576;

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let (rows, columns) = match arguments.as_slice() {
        [full] if full == "--full" => (FULL_ROWS, COLUMNS),
        [] => (ROWS, COLUMNS),
        [rows] => (rows.parse().expect("a number of rows"), COLUMNS),
        [rows, columns] => {
            (rows.parse().expect("a number of rows"), columns.parse().expect("a number of columns"))
        }
        _ => panic!("usage: weights_frame [ROWS [COLUMNS] | --full]"),
    };

    let started = Instant::now();
    let mut store = TermStore::new();
    let numerals: Vec<TermId> = (2048..4096).map(|value| numeral(&mut store, value)).collect();
    let nil = {
        let n = store.var(Index::new(1));
        store.abs_many(2, n)
    };
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        // xorshift64*
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    let mut matrix = nil;
    let mut row_terms = Vec::with_capacity(columns as usize);
    for _ in 0..rows {
        row_terms.clear();
        row_terms.extend((0..columns).map(|_| numerals[(next() >> 53) as usize]));
        let row = row_terms.iter().rev().fold(nil, |tail, &head| cons(&mut store, head, tail));
        matrix = cons(&mut store, row, matrix);
    }
    let leaves = u64::from(rows) * (u64::from(columns) * 14 + 2) + 1;
    println!(
        "built {rows} rows of {columns} numerals in {:.1} s: {} nodes in the store, {leaves} variable occurrences",
        started.elapsed().as_secs_f64(),
        store.len()
    );

    let size = Dimensions::new(Width::new(1920), Height::new(1080));
    let mut layouter = Layouter::new(Style::Standard);
    let started = Instant::now();
    let picture = layouter.picture_size(&store, matrix);
    println!(
        "measured in {:.1} s: the picture is {picture} pixels",
        started.elapsed().as_secs_f64()
    );
    let bands = Framing::bands(size, None, Height::new(2));
    for (name, framing) in
        [("stretched", Framing::stretch(size)), ("in bands", bands), ("fitted", Framing::fit(size))]
    {
        let frame = layouter.frame_for(&store, matrix, framing).expect("a frame");
        let cut = match frame.bands == Bands::ONE {
            true => String::new(),
            false => format!(
                ", {} bands of {} columns, {} rows apart",
                frame.bands.count, frame.bands.width, frame.bands.pitch
            ),
        };
        println!(
            "{name}: {} across and {} down{cut}, the picture from row {} and column {}",
            frame.horizontal, frame.vertical, frame.origin.row, frame.origin.column
        );
        for attempt in ["first", "second"] {
            let before = layouter.metrics().frame_steps;
            let started = Instant::now();
            let greymap = layouter
                .draw_frame(&store, matrix, frame, Rounding::Visible, PixelLimit::DEFAULT)
                .expect("a frame");
            let seconds = started.elapsed().as_secs_f64();
            println!(
                "  {attempt} frame: {seconds:.2} s, {} steps, {} pixels lit",
                layouter.metrics().frame_steps - before,
                greymap.lit_pixel_count()
            );
        }
    }
    let memory = layouter.frame_memory();
    println!(
        "kept for frames: {} subterms, {} entries of free lists, {} rows of profiles, {}",
        memory.subterms,
        memory.free_entries,
        memory.profile_rows,
        gigabytes(memory.bytes)
    );
    if let Some(peak) = peak_memory() {
        println!("peak resident memory of the process: {}", gigabytes(peak));
    }
}
