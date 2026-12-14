//! The screens and boards the components are checked on: boards of one to
//! five cells a side, each on a screen of its own side, in the binary
//! pixels and in two shades of the ladder.

use crate::components::automaton::life::{Board, Grid};
use crate::components::display::pixel::{Binary, PixelSize};
use crate::library::Library;
use crate::reference::{Specified, Supply};
use crate::typed::Church;

use super::{Layout, Screen};

/// Every board with a layout of its side: a lone cell, a block, a blinker,
/// a pattern that changes everywhere, and a glider.
fn pairs() -> Vec<(Layout, Board)> {
    let Ok(size) = PixelSize::new(PixelSize::MIN) else { return Vec::new() };
    let binary = Binary::new(size);
    let ladder = size.ladder();
    let middle = ladder[ladder.len() / 2];
    let boards = [
        ("O", (binary.on(), binary.off())),
        ("O.\nOO", (binary.on(), binary.off())),
        (".O.\n.O.\n.O.", (middle, binary.off())),
        ("O...\nOO.O\n..OO\nO.O.", (binary.on(), binary.off())),
        (".O...\n..O..\nOOO..\n.....\n.....", (binary.on(), middle)),
    ];
    boards
        .into_iter()
        .filter_map(|(text, (alive, dead))| {
            let board: Board = text.parse().ok()?;
            let side = u32::try_from(board.side()).ok()?;
            Some((Layout::new(side, alive, dead).ok()?, board))
        })
        .collect()
}

/// Every board on a screen of its side.
pub(super) fn shows(library: &mut Library) -> Supply<(Specified<Screen>, Specified<Grid>)> {
    let store = library.store_mut();
    Ok(pairs()
        .into_iter()
        .map(|(layout, board)| (Specified::value(layout, store), Specified::value(board, store)))
        .collect())
}

/// Every board on a screen of its side, for no generation, one and four.
pub(super) fn runs(
    library: &mut Library,
) -> Supply<(Specified<Church>, Specified<Screen>, Specified<Grid>)> {
    let store = library.store_mut();
    let mut supply = Vec::new();
    for (layout, board) in pairs() {
        for generations in [0, 1, 4] {
            supply.push((
                Specified::value(generations, store),
                Specified::value(layout, store),
                Specified::value(board.clone(), store),
            ));
        }
    }
    Ok(supply)
}
