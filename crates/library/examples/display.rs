//! Writes a picture into an empty display, a pixel at a time, as one term:
//! `display_run display writes`, the writes a program of one `full` pixel
//! a place.
//!
//! The picture is a lambda (`--picture lambda`, twelve pixels a side at
//! the least) or the two diagonals (`--picture cross`), in the middle of a
//! square display of `--side` pixels of size `--size`, written row by row.
//! The program is written to standard output, linked into one closed term,
//! in binary lambda calculus as the characters `0` and `1`, which the
//! `lambda` command reads with `--from blc`; its sizes go to standard
//! error. Its frames, reduced in applicative order, are a timelapse of the
//! writes in which the display is whole between any two, and taken apart
//! along the way to its pixel during one:
//!
//! ```sh
//! cargo run -q -p lambda-library --example display -- --picture lambda > lambda.blc
//! lambda frames --from blc --file lambda.blc --engine stepper \
//!     --strategy applicative-order --fuel unlimited --directory frames
//! ```
//!
//! With `--check` it reduces the program on the machine instead, reads the
//! display back, compares it with the picture, and reports the beta-steps
//! in all and per write.
use std::io::Write as _;
use std::process::ExitCode;

use lambda_library::components::display::grid::{
    Canvas, Display, Path, Position, Shape, Write, Writes,
};
use lambda_library::components::display::pixel::{PixelSize, Shade};
use lambda_library::{Encoding, StandardLibrary, TermSize};
use lambda_reduce::Fuel;
use lambda_syntax::blc::{self, BitLimit};

/// A lambda, twelve pixels a side.
const LAMBDA: [&str; 12] = [
    "............",
    "..OOO.......",
    "....OO......",
    "....OO......",
    ".....OO.....",
    "....OOO.....",
    "....OOO.....",
    "...OOOOO....",
    "...OO.OO....",
    "...OO.OO....",
    "..OO...OO...",
    "............",
];

/// What the command line asked for.
struct Request {
    size: u32,
    side: u32,
    picture: String,
    check: bool,
}

fn parse(mut arguments: impl Iterator<Item = String>) -> Result<Request, String> {
    let mut request = Request { size: 2, side: 12, picture: "lambda".into(), check: false };
    while let Some(argument) = arguments.next() {
        let mut value =
            |name: &str| arguments.next().ok_or_else(|| format!("{name} needs a value"));
        match argument.as_str() {
            "--size" => {
                request.size = value("--size")?.parse().map_err(|_| "--size takes a number")?;
            }
            "--side" => {
                request.side = value("--side")?.parse().map_err(|_| "--side takes a number")?;
            }
            "--picture" => request.picture = value("--picture")?,
            "--check" => request.check = true,
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok(request)
}

/// The pixels of the picture, row by row, in the middle of the display.
fn picture(name: &str, side: u32) -> Result<Vec<Position>, String> {
    match name {
        "lambda" => {
            let length = LAMBDA.len() as u32;
            if side < length {
                return Err(format!("a lambda needs a side of {length} at the least"));
            }
            let offset = (side - length) / 2;
            Ok((0..length)
                .flat_map(|row| (0..length).map(move |column| (column, row)))
                .filter(|&(column, row)| LAMBDA[row as usize].as_bytes()[column as usize] == b'O')
                .map(|(column, row)| Position { column: column + offset, row: row + offset })
                .collect())
        }
        "cross" => Ok((0..side)
            .flat_map(|row| {
                let mut columns = vec![row, side - 1 - row];
                columns.sort_unstable();
                columns.dedup();
                columns.into_iter().map(move |column| Position { column, row })
            })
            .collect()),
        other => Err(format!("no picture {other:?}: lambda or cross")),
    }
}

fn run(request: &Request) -> Result<(), String> {
    let size = PixelSize::new(request.size).map_err(|error| error.to_string())?;
    let shape = Shape { columns: request.side, rows: request.side };
    let positions = picture(&request.picture, request.side)?;
    let empty = Canvas::filled(shape, Shade::empty(size)).map_err(|error| error.to_string())?;
    let full = Shade::full(size);
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let run = components.display.grid.run();
    let mut writes = Vec::with_capacity(positions.len());
    let mut expected = empty.clone();
    for &position in &positions {
        let column = Path::to(position.column, shape.columns).map_err(|error| error.to_string())?;
        let row = Path::to(position.row, shape.rows).map_err(|error| error.to_string())?;
        writes.push(Write { column, row, shade: full });
        expected.set(position, full).map_err(|error| error.to_string())?;
    }
    let store = library.store_mut();
    let display = Display::encode(&empty, store);
    let writes_term = Writes::encode(&writes, store);
    let program = run.term().apply(display, store).apply(writes_term, store);
    if request.check {
        let normalized = library
            .normalize(program.term(), Fuel::UNLIMITED)
            .map_err(|error| error.to_string())?;
        let found =
            Display::decode(library.store(), normalized.term).map_err(|error| error.to_string())?;
        let steps = normalized.metrics.beta_steps;
        println!(
            "{} writes, {} beta-steps, {} a write",
            positions.len(),
            steps,
            steps / positions.len().max(1) as u64
        );
        return if found == expected {
            Ok(())
        } else {
            Err("the display is not the picture".into())
        };
    }
    let linked = library.link(program.term());
    let measured = TermSize::of(library.store(), linked.term);
    eprintln!(
        "{} writes; the term has {} nodes in the store, {} as a tree, {} bits",
        positions.len(),
        measured.graph_nodes,
        measured.tree_nodes,
        measured.blc_bits
    );
    if measured.blc_bits > BitLimit::DEFAULT.get() {
        return Err(format!(
            "the term has {} bits, more than {}",
            measured.blc_bits,
            BitLimit::DEFAULT.get()
        ));
    }
    let mut output = std::io::stdout().lock();
    blc::write_text(library.store(), linked.term, &mut output)
        .and_then(|()| writeln!(output))
        .and_then(|()| output.flush())
        .map_err(|error| error.to_string())
}

fn main() -> ExitCode {
    match parse(std::env::args().skip(1)).and_then(|request| run(&request)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
