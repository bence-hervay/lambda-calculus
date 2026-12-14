//! How the cost of showing the Game of Life grows: a generation costs the
//! step, a walk of the board and a write a cell that changed.
//!
//! The walk compares every cell of the board before with the same cell of
//! the board after, a few beta-steps a cell whatever the cells are, and a
//! write costs a logarithm of the side, which the laws of the
//! [grid](super::super::grid) state. Where nothing changes there is no
//! write, and what is left is exact: showing a dead board of side `n` costs
//! a polynomial of degree two in `n`, a generation of a dead board of side
//! `2k`, `life_step` and the walk, one of degree two in `k`, and every
//! generation of it costs the same, so `k` of them cost a polynomial of
//! degree one in `k`. The exact counts are in the
//! [table of closed forms](crate::cost::law).

use lambda_reduce::MachineOptions;

use super::{DisplayLife, Layout, Screen};
use crate::components::automaton::life::{Board, Grid};
use crate::components::display::pixel::{Binary, PixelSize};
use crate::cost::law::{Growth, Pattern, Shape as LawShape, Unit, Workload};
use crate::encoding::Encoding;
use crate::typed::Church;

/// A glider in the top left corner of a dead board of `side`, at least 3.
#[cfg(test)]
pub(super) fn glider(side: usize) -> Board {
    [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
        .into_iter()
        .fold(Board::dead(side), |board, (row, column)| board.with(row, column, true))
}

/// The layout of `side` in binary pixels of the smallest size.
fn layout(side: usize) -> Layout {
    let binary = Binary::new(PixelSize::new(PixelSize::MIN).expect("the smallest size"));
    Layout::binary(u32::try_from(side).expect("a small side"), binary).expect("a side of a cell")
}

/// The laws of the group.
pub(super) fn laws(group: &DisplayLife) -> Vec<Growth> {
    let (show, run, run_side) = (group.show(), group.run(), group.run());
    vec![
        Growth {
            name: "display_life_show (a dead board, side n)".into(),
            workload: Workload::new(move |library, input| {
                let side = usize::try_from(input.size).expect("a law's size is small");
                let store = library.store_mut();
                let screen = Screen::encode(&layout(side), store);
                let board = Grid::encode(&Board::dead(side), store);
                show.term().apply(screen, store).apply(board, store).term()
            }),
            patterns: vec![Pattern::Ones],
            sizes: 1..=12,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: LawShape::Polynomial { degree: 2, leading: 12..=24 },
        },
        Growth {
            name: "display_life_run 1 (a dead board, side 2k)".into(),
            workload: Workload::new(move |library, input| {
                let side = 2 * usize::try_from(input.size).expect("a law's size is small");
                let store = library.store_mut();
                let one = Church::encode(&1, store);
                let screen = Screen::encode(&layout(side), store);
                let board = Grid::encode(&Board::dead(side), store);
                run_side.term().apply(one, store).apply(screen, store).apply(board, store).term()
            }),
            patterns: vec![Pattern::Ones],
            sizes: 1..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: LawShape::Polynomial { degree: 2, leading: 160..=300 },
        },
        Growth {
            name: "display_life_run k (a dead board, side 8)".into(),
            workload: Workload::new(move |library, input| {
                let store = library.store_mut();
                let generations = Church::encode(&input.size, store);
                let screen = Screen::encode(&layout(8), store);
                let board = Grid::encode(&Board::dead(8), store);
                run.term().apply(generations, store).apply(screen, store).apply(board, store).term()
            }),
            patterns: vec![Pattern::Ones],
            sizes: 1..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: LawShape::Polynomial { degree: 1, leading: 2500..=5000 },
        },
    ]
}
