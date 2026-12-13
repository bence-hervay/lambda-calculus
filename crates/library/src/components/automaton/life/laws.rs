//! How the costs of a generation grow with the side of the board, and the
//! memory of a run with the side and the number of generations.
//!
//! A board of side `n` for a law is filled, row after row, with the `n²`
//! bits of the law's pattern: all ones is the board full of live cells,
//! a power of two is one live cell, and random is a board about half
//! alive.
//!
//! The fastest term reads two columns a round, so a row of odd length ends
//! in the middle of a round and costs a little more than its share. Its
//! laws take boards of the even side `2k`, on which the cost is one exact
//! polynomial in `k`; its leading coefficient is four times the cost of a
//! cell.

use std::ops::RangeInclusive;

use lambda_reduce::{CollectionPolicy, MachineOptions};
use lambda_term::TermId;

use super::{Board, Grid, Life};
use crate::cost::law::{Growth, Input, Pattern, Seed, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::reference::Specified;
use crate::typed::{Church, Function, Function2, Typed};

/// Patterns of every density: full, one live cell, alternating cells and
/// two random boards.
const EVERY_DENSITY: [Pattern; 5] = [
    Pattern::Ones,
    Pattern::Power,
    Pattern::Alternating,
    Pattern::Random(Seed(1)),
    Pattern::Random(Seed(2)),
];

/// The machine of the laws of memory: it collects whenever the heap has
/// doubled, from the start, so that it sees what a run keeps at sizes as
/// small as these.
const COLLECTING: MachineOptions =
    MachineOptions { collection: CollectionPolicy::STRESS, ..MachineOptions::DEFAULT };

/// The side of the board in the laws of memory in the generations.
const MEMORY_SIDE: usize = 12;

/// The generations of a run in a law of memory, for each unit of the size.
const GENERATIONS_PER_SIZE: u64 = 4;

/// The board of side `side` filled with the bits of `pattern`.
fn board(pattern: Pattern, side: usize) -> Board {
    let cells = pattern.bits((side * side) as u64);
    let rows =
        if side == 0 { Vec::new() } else { cells.chunks(side).map(<[bool]>::to_vec).collect() };
    Board::new(rows).expect("the rows of a filled board are square")
}

/// The board of the law's input, of side `side`.
fn grid(library: &mut Library, pattern: Pattern, side: usize) -> Typed<Grid> {
    Grid::encode(&board(pattern, side), library.store_mut())
}

/// The side of the board of size `k` for the fastest term.
fn even_side(input: Input) -> usize {
    2 * usize::try_from(input.size).expect("a side of a law fits in a usize")
}

/// The side of the board of size `k`.
fn side(input: Input) -> usize {
    usize::try_from(input.size).expect("a side of a law fits in a usize")
}

/// A law in beta-steps of one generation by `step`, on boards of the side
/// that `side_of` gives each size.
fn generation(
    name: &'static str,
    step: Specified<Function<Grid, Grid>>,
    side_of: fn(Input) -> usize,
    patterns: Vec<Pattern>,
    sizes: RangeInclusive<u64>,
    shape: Shape,
) -> Growth {
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input| {
            let board = grid(library, input.pattern, side_of(input));
            step.term().apply(board, library.store_mut()).term()
        }),
        patterns,
        sizes,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape,
    }
}

/// `run generations board`, the term of a workload.
fn run_term(
    library: &mut Library,
    run: &Specified<Function2<Church, Grid, Grid>>,
    generations: u64,
    board: Typed<Grid>,
) -> TermId {
    let store = library.store_mut();
    let generations = Church::encode(&generations, store);
    run.term().apply(generations, store).apply(board, store).term()
}

/// The laws of the group.
pub(super) fn laws(life: &Life) -> Vec<Growth> {
    let run = life.run();
    vec![
        // The same on every board of a side: there is no arithmetic, only
        // the branch the code is in.
        generation(
            "life_step x (side 2k)",
            life.step(),
            even_side,
            EVERY_DENSITY.to_vec(),
            1..=8,
            Shape::Polynomial { degree: 2, leading: 80..=120 },
        ),
        // Two and four generations on the loop, which turn the board back:
        // the difference is the cost of two generations in a long run,
        // which does not convert the board in and out every time.
        loop_of("life_run 2 x (side 2k)", run.clone(), 2, 130..=200),
        loop_of("life_run 4 x (side 2k)", run.clone(), 4, 230..=340),
        // A live cell costs more than a dead one: the board of one live
        // cell costs least and the full board most. A board of one cell
        // has no neighbours and is left out of the polynomials.
        generation(
            "life_step_small x (one live cell)",
            life.step_small(),
            side,
            vec![Pattern::Power],
            2..=9,
            Shape::Polynomial { degree: 2, leading: 70..=105 },
        ),
        generation(
            "life_step_small x (all alive)",
            life.step_small(),
            side,
            vec![Pattern::Ones],
            2..=9,
            Shape::Polynomial { degree: 2, leading: 90..=140 },
        ),
        generation(
            "life_step_small x",
            life.step_small(),
            side,
            EVERY_DENSITY.to_vec(),
            1..=8,
            Shape::Between { lowest: Pattern::Power, highest: Pattern::Ones },
        ),
        // A run keeps about one board, the one being made and what is left
        // of the one before it: nothing grows with the generations …
        memory_in_generations("life_run (4k) x (side 12)", run.clone(), 340..=590),
        memory_in_generations("life_run_small (4k) x (side 12)", life.run_small(), 600..=940),
        // … and what it keeps grows with the cells of the board. What it
        // keeps whatever the board is counts against the band on small
        // boards, so the laws start where the cells dominate.
        memory_in_side("life_run 4 x (side k)", run, 12..=24, 2..=3),
        memory_in_side("life_run_small 4 x (side k)", life.run_small(), 8..=16, 4..=7),
    ]
}

/// A law in beta-steps of `generations` generations by `run` on boards of
/// the side `2k`, every board alike.
fn loop_of(
    name: &'static str,
    run: Specified<Function2<Church, Grid, Grid>>,
    generations: u64,
    leading: RangeInclusive<u64>,
) -> Growth {
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input| {
            let board = grid(library, input.pattern, even_side(input));
            run_term(library, &run, generations, board)
        }),
        patterns: EVERY_DENSITY.to_vec(),
        sizes: 1..=8,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape: Shape::Polynomial { degree: 2, leading },
    }
}

/// A law in peak survivors of a run of `4k` generations on a board of side
/// [`MEMORY_SIDE`], whose count stays in `band`.
fn memory_in_generations(
    name: &'static str,
    run: Specified<Function2<Church, Grid, Grid>>,
    band: RangeInclusive<u64>,
) -> Growth {
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input| {
            let board = grid(library, input.pattern, MEMORY_SIDE);
            run_term(library, &run, GENERATIONS_PER_SIZE * input.size, board)
        }),
        patterns: vec![Pattern::Random(Seed(1))],
        sizes: 1..=12,
        unit: Unit::PeakSurvivors,
        machine: COLLECTING,
        shape: Shape::Bounded { degree: 0, leading: band },
    }
}

/// A law in peak survivors of a run of four generations on a board of side
/// `k`, between `band` times `k²`.
fn memory_in_side(
    name: &'static str,
    run: Specified<Function2<Church, Grid, Grid>>,
    sizes: RangeInclusive<u64>,
    band: RangeInclusive<u64>,
) -> Growth {
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input| {
            let board = grid(library, input.pattern, side(input));
            run_term(library, &run, GENERATIONS_PER_SIZE, board)
        }),
        patterns: vec![Pattern::Random(Seed(1))],
        sizes,
        unit: Unit::PeakSurvivors,
        machine: COLLECTING,
        shape: Shape::Bounded { degree: 2, leading: band },
    }
}
