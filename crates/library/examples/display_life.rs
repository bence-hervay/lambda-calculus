//! The Game of Life on a display, as one term: `display_life_run k screen
//! board`, the generations by the automaton family's `life_step`, the
//! pixels written by terms after each.
//!
//! The board is a pattern (`--pattern glider`, `blinker`, `toad` or
//! `beacon`) on a dead square board of `--side` cells, shown with the
//! binary pixels of size `--size` (4 by default), live cells on and dead
//! ones off, for `--generations` generations. The program is written to standard output, linked into one
//! closed term, in binary lambda calculus as the characters `0` and `1`;
//! its sizes go to standard error.
//!
//! With `--check` it reduces the program on the machine instead, reads the
//! display back, compares it with the board the rule gives, and reports
//! the beta-steps and the time, in all and per generation. With `--frames
//! DIRECTORY` it reduces the program for every number of generations up to
//! the last, checks each display, the normal form, the same way, draws it
//! and cuts the picture into the screen, a cell a pixel
//! ([`screen`](lambda_library::components::display::grid::screen)), into
//! `frame-000.png` and so on:
//!
//! ```sh
//! cargo run -q --release -p lambda-library --example display_life -- \
//!     --pattern glider --side 10 --generations 28 --frames frames
//! ```
use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::process::ExitCode;
use std::time::Instant;

use lambda_diagram::{BitmapEncoding, DrawOptions, PictureFormat, PixelLimit, draw_with};
use lambda_library::components::automaton::life::{Board, Grid};
use lambda_library::components::display::grid::{Display, Shape, screen};
use lambda_library::components::display::life::{Layout, Screen};
use lambda_library::components::display::pixel::{Binary, PixelSize};
use lambda_library::typed::Church;
use lambda_library::{Encoding, StandardLibrary, TermSize};
use lambda_reduce::Fuel;
use lambda_syntax::blc::{self, BitLimit};
use lambda_term::{TermId, TermStore};

/// What the command line asked for.
struct Request {
    size: u32,
    side: u32,
    pattern: String,
    generations: u64,
    check: bool,
    frames: Option<String>,
}

fn parse(mut arguments: impl Iterator<Item = String>) -> Result<Request, String> {
    let mut request = Request {
        size: 4,
        side: 10,
        pattern: "glider".into(),
        generations: 4,
        check: false,
        frames: None,
    };
    while let Some(argument) = arguments.next() {
        let mut value =
            |name: &str| arguments.next().ok_or_else(|| format!("{name} needs a value"));
        let number = |text: String, name: &str| {
            text.parse::<u64>().map_err(|_| format!("{name} takes a number"))
        };
        match argument.as_str() {
            "--size" => request.size = number(value("--size")?, "--size")? as u32,
            "--side" => request.side = number(value("--side")?, "--side")? as u32,
            "--pattern" => request.pattern = value("--pattern")?,
            "--generations" => {
                request.generations = number(value("--generations")?, "--generations")?;
            }
            "--check" => request.check = true,
            "--frames" => request.frames = Some(value("--frames")?),
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok(request)
}

/// The pattern's live cells, from its top left corner.
fn pattern(name: &str) -> Result<(&'static [&'static str], (usize, usize)), String> {
    match name {
        "glider" => Ok((&[".O.", "..O", "OOO"], (0, 0))),
        "blinker" => Ok((&["OOO"], (1, 0))),
        "toad" => Ok((&[".OOO", "OOO."], (1, 1))),
        "beacon" => Ok((&["OO..", "OO..", "..OO", "..OO"], (1, 1))),
        other => Err(format!("no pattern {other:?}: glider, blinker, toad or beacon")),
    }
}

/// The pattern on a dead board of `side`: a glider in the top left corner,
/// to cross the board, the others in the middle.
fn board(name: &str, side: usize) -> Result<Board, String> {
    let (rows, (down, across)) = pattern(name)?;
    let (height, width) = (rows.len(), rows[0].len());
    if side < height + down + 1 || side < width + across + 1 {
        return Err(format!("a {name} needs a side of {} at the least", height.max(width) + 2));
    }
    let (top, left) =
        if name == "glider" { (down, across) } else { ((side - height) / 2, (side - width) / 2) };
    let mut board = Board::dead(side);
    for (row, text) in rows.iter().enumerate() {
        for (column, cell) in text.bytes().enumerate() {
            board = board.with(top + row, left + column, cell == b'O');
        }
    }
    Ok(board)
}

/// `display_life_run generations screen board`.
fn program(
    store: &mut TermStore,
    run: &lambda_library::reference::Specified<
        lambda_library::typed::Function3<Church, Screen, Grid, Display>,
    >,
    generations: u64,
    layout: Layout,
    board: &Board,
) -> TermId {
    let generations = Church::encode(&generations, store);
    let screen = Screen::encode(&layout, store);
    let grid = Grid::encode(board, store);
    run.term().apply(generations, store).apply(screen, store).apply(grid, store).term()
}

fn main_with(request: &Request) -> Result<(), String> {
    let size = PixelSize::new(request.size).map_err(|error| error.to_string())?;
    let layout = Layout::binary(request.side, Binary::new(size)).map_err(|e| e.to_string())?;
    let start = board(&request.pattern, request.side as usize)?;
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let run = components.display.life.run();
    if let Some(directory) = &request.frames {
        std::fs::create_dir_all(directory).map_err(|error| error.to_string())?;
        let shape = Shape { columns: request.side, rows: request.side };
        for generations in 0..=request.generations {
            let term = program(library.store_mut(), &run, generations, layout, &start);
            let normal = library.normalize(term, Fuel::UNLIMITED).map_err(|e| e.to_string())?;
            let found = Display::decode(library.store(), normal.term).map_err(|e| e.to_string())?;
            if Some(&found) != layout.shown(&start.after(generations)).as_ref() {
                return Err(format!("generation {generations} is not the board the rule gives"));
            }
            let options = DrawOptions { limit: PixelLimit::UNLIMITED, ..DrawOptions::default() };
            let picture =
                draw_with(library.store(), normal.term, options).map_err(|e| e.to_string())?;
            let screen =
                screen(&picture, size, shape, PixelLimit::UNLIMITED).map_err(|e| e.to_string())?;
            let path = format!("{directory}/frame-{generations:03}.png");
            let file = File::create(&path).map_err(|error| error.to_string())?;
            BitmapEncoding::of(PictureFormat::Png)
                .expect("a PNG holds a bitmap")
                .write(&screen, BufWriter::new(file))
                .map_err(|error| error.to_string())?;
            eprintln!("{path}: {} beta-steps", normal.metrics.beta_steps);
        }
        return Ok(());
    }
    let term = program(library.store_mut(), &run, request.generations, layout, &start);
    if request.check {
        let mut measure = |generations: u64| -> Result<(u64, f64), String> {
            let term = program(library.store_mut(), &run, generations, layout, &start);
            let began = Instant::now();
            let normal = library.normalize(term, Fuel::UNLIMITED).map_err(|e| e.to_string())?;
            let seconds = began.elapsed().as_secs_f64();
            let found = Display::decode(library.store(), normal.term).map_err(|e| e.to_string())?;
            if Some(&found) != layout.shown(&start.after(generations)).as_ref() {
                return Err(format!("generation {generations} is not the board the rule gives"));
            }
            Ok((normal.metrics.beta_steps, seconds))
        };
        let (shown, _) = measure(0)?;
        let (steps, seconds) = measure(request.generations)?;
        let generations = request.generations.max(1);
        println!(
            "side {}, {} generations: {steps} beta-steps in {seconds:.2} s; showing the board {shown}, \
             then {} a generation",
            request.side,
            request.generations,
            (steps - shown) / generations
        );
        return Ok(());
    }
    let linked = library.link(term);
    let measured = TermSize::of(library.store(), linked.term);
    eprintln!(
        "the term has {} nodes in the store, {} as a tree, {} bits",
        measured.graph_nodes, measured.tree_nodes, measured.blc_bits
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
    match parse(std::env::args().skip(1)).and_then(|request| main_with(&request)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
