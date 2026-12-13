//! Runs the Game of Life on a board read as text, natively and as the
//! reduction of a lambda term, and compares the two.
//!
//! The board is lines of `.` for a dead cell and `O` (or `#`) for a live
//! one, as many lines as cells in a line; a line that starts with `!` is a
//! comment. It is read from the file given, or from standard input:
//!
//! ```sh
//! printf '.O...\n..O..\nOOO..\n.....\n.....\n' > glider.txt
//! cargo run -q -p lambda-library --example life -- --generations 4 glider.txt
//! ```
//!
//! The example prints every generation of the plain simulator, then the
//! board that `life_run k board` reduces to on the machine, whether the two
//! agree, and what the reduction cost: beta-steps in all and per cell and
//! generation, and the most objects that survived a collection, in all and
//! per cell, on a machine that collects whenever its heap has doubled.
//! `--small` runs `life_run_small`, the smallest term, instead of the
//! fastest.
//!
//! With `--term` it writes the term instead, linked into one closed term
//! with no names in it, in binary lambda calculus as the characters `0`
//! and `1`, which the `lambda` command reads with `--from blc`: one
//! generation of the board, `life_step board`, or with `--generations` the
//! run. Its sizes go to standard error.
//!
//! ```sh
//! printf '...\nOOO\n...\n' > blinker.txt
//! cargo run -q -p lambda-library --example life -- --small --term blinker.txt > step.blc
//! lambda reduce --from blc --file step.blc --engine machine --metrics
//! lambda frames --from blc --file step.blc --engine machine --directory frames
//! ```

use std::io::{Read, Write};
use std::process::ExitCode;

use lambda_library::components::automaton::life::{Board, Grid};
use lambda_library::{Church, Encoding, Life, StandardLibrary, TermSize, Typed};
use lambda_reduce::{CollectionPolicy, Fuel, MachineOptions};
use lambda_syntax::blc::{self, BitLimit};
use lambda_term::TermId;

/// What the command line asked for.
#[derive(Debug, PartialEq, Eq)]
struct Request {
    /// The smallest term instead of the fastest.
    small: bool,
    /// The number of generations, if one was given.
    generations: Option<u64>,
    /// Write the term instead of running it.
    term: bool,
    /// The file of the board; standard input if there is none.
    file: Option<String>,
}

/// The most generations the example runs or writes a term for.
const MAXIMUM_GENERATIONS: u64 = 10_000;

/// The fuel of a run: enough for many generations of a board of a few
/// dozen cells a side.
const FUEL: Fuel = Fuel::steps(2_000_000_000);

/// Reads the command line.
fn request(arguments: impl Iterator<Item = String>) -> Result<Request, String> {
    let mut request = Request { small: false, generations: None, term: false, file: None };
    let mut arguments = arguments.peekable();
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--small" => request.small = true,
            "--term" => request.term = true,
            "--generations" => {
                let text = arguments.next().ok_or("--generations needs a number")?;
                let generations: u64 =
                    text.parse().map_err(|_| format!("`{text}` is not a number of generations"))?;
                if generations > MAXIMUM_GENERATIONS {
                    return Err(format!(
                        "{generations} generations asked for, at most {MAXIMUM_GENERATIONS} allowed"
                    ));
                }
                request.generations = Some(generations);
            }
            option if option.starts_with("--") => {
                return Err(format!(
                    "unknown option `{option}`; the options are --small, --term and --generations"
                ));
            }
            _ if request.file.is_some() => return Err("more than one file given".into()),
            file => request.file = Some(file.to_owned()),
        }
    }
    Ok(request)
}

/// The text of the board, from the file or standard input.
fn board_text(file: Option<&str>) -> Result<String, String> {
    match file {
        Some(path) => std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}")),
        None => {
            let mut text = String::new();
            std::io::stdin()
                .read_to_string(&mut text)
                .map_err(|error| format!("standard input: {error}"))?;
            Ok(text)
        }
    }
}

/// `life_step board`, or `life_run generations board`: the term asked for,
/// unlinked, in the library's store.
fn term(
    library: &mut lambda_library::Library,
    life: &Life,
    small: bool,
    generations: Option<u64>,
    board: &Board,
) -> Typed<Grid> {
    let store = library.store_mut();
    let grid = Grid::encode(board, store);
    match generations {
        None => {
            let step = if small { life.step_small() } else { life.step() };
            step.term().apply(grid, store)
        }
        Some(generations) => {
            let run = if small { life.run_small() } else { life.run() };
            let generations = Church::encode(&generations, store);
            run.term().apply(generations, store).apply(grid, store)
        }
    }
}

/// Writes `term`, linked, to standard output in binary lambda calculus,
/// and its sizes to standard error.
fn write_term(library: &mut lambda_library::Library, term: TermId) -> Result<(), String> {
    let linked = library.link(term);
    let size = TermSize::of(library.store(), linked.term);
    eprintln!(
        "{} nodes in the store; the tree has {} nodes, {} bits; {} definitions bound",
        size.graph_nodes, size.tree_nodes, size.blc_bits, linked.bindings
    );
    let limit = BitLimit::DEFAULT;
    if size.blc_bits > limit.get() {
        return Err(format!(
            "the term has {} bits, more than {} allowed",
            size.blc_bits,
            limit.get()
        ));
    }
    let mut output = std::io::stdout().lock();
    blc::write_text(library.store(), linked.term, &mut output)
        .and_then(|()| writeln!(output))
        .and_then(|()| output.flush())
        .map_err(|error| error.to_string())
}

/// Runs the term and the plain simulator, prints both and what the term
/// cost, and tells whether they agree.
fn run(
    library: &mut lambda_library::Library,
    applied: Typed<Grid>,
    board: &Board,
    generations: u64,
) -> Result<bool, String> {
    let mut expected = board.clone();
    println!("generation 0, natively:\n{expected}");
    for generation in 1..=generations {
        expected = expected.next();
        println!("generation {generation}, natively:\n{expected}");
    }
    let collecting =
        MachineOptions { collection: CollectionPolicy::STRESS, ..MachineOptions::DEFAULT };
    let normalized = library
        .normalize_with(applied.term(), FUEL, collecting)
        .map_err(|error| error.to_string())?;
    let reduced = Grid::decode(library.store(), normalized.term)
        .map_err(|error| error.render(library.store()))?;
    println!("generation {generations}, reduced as a term:\n{reduced}");
    let cells = board.side() * board.side();
    let metrics = normalized.metrics;
    let per_cell = |count: f64, divisor: usize| {
        if divisor == 0 { String::from("-") } else { format!("{:.2}", count / divisor as f64) }
    };
    let cell_generations =
        cells.saturating_mul(usize::try_from(generations.max(1)).unwrap_or(usize::MAX));
    println!(
        "{} beta-steps ({} per cell and generation), at most {} objects surviving a collection \
         ({} per cell)",
        metrics.beta_steps,
        per_cell(metrics.beta_steps as f64, cell_generations),
        metrics.peak_survivors,
        per_cell(metrics.peak_survivors as f64, cells),
    );
    let agree = reduced == expected;
    println!("{}", if agree { "the term agrees with the plain simulator" } else { "THEY DIFFER" });
    Ok(agree)
}

fn main() -> ExitCode {
    let request = match request(std::env::args().skip(1)) {
        Ok(request) => request,
        Err(message) => {
            eprintln!("life: {message}");
            return ExitCode::from(2);
        }
    };
    let board = match board_text(request.file.as_deref())
        .and_then(|text| text.parse::<Board>().map_err(|error| format!("the board: {error}")))
    {
        Ok(board) => board,
        Err(message) => {
            eprintln!("life: {message}");
            return ExitCode::from(2);
        }
    };
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let life = components.automaton.life;
    let applied = term(&mut library, &life, request.small, request.generations, &board);
    let outcome = if request.term {
        write_term(&mut library, applied.term()).map(|()| true)
    } else {
        run(&mut library, applied, &board, request.generations.unwrap_or(1))
    };
    match outcome {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(message) => {
            eprintln!("life: {message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(line: &str) -> Result<Request, String> {
        request(line.split_whitespace().map(str::to_owned))
    }

    #[test]
    fn the_options_are_read() {
        assert_eq!(
            read("--small --generations 4 glider.txt"),
            Ok(Request {
                small: true,
                generations: Some(4),
                term: false,
                file: Some("glider.txt".into())
            })
        );
        assert_eq!(
            read(""),
            Ok(Request { small: false, generations: None, term: false, file: None })
        );
        assert_eq!(read("--term").map(|request| request.term), Ok(true));
    }

    #[test]
    fn malformed_command_lines_are_refused_with_what_was_wrong() {
        assert_eq!(read("--generations"), Err("--generations needs a number".into()));
        assert_eq!(read("--generations x"), Err("`x` is not a number of generations".into()));
        assert_eq!(
            read("--generations 10001"),
            Err("10001 generations asked for, at most 10000 allowed".into())
        );
        assert_eq!(read("a b"), Err("more than one file given".into()));
        assert!(read("--fast").unwrap_err().starts_with("unknown option `--fast`"));
    }

    #[test]
    fn a_run_agrees_with_the_plain_simulator() {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let life = components.automaton.life;
        let glider: Board = ".O...\n..O..\nOOO..\n.....\n.....".parse().unwrap();
        for small in [false, true] {
            let applied = term(&mut library, &life, small, Some(4), &glider);
            assert_eq!(run(&mut library, applied, &glider, 4), Ok(true));
        }
    }
}
