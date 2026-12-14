//! The Game of Life shown on a display: a pixel a cell, written by terms.
//!
//! A [`Screen`] says how a board is laid out: the lenses of the display's
//! columns and rows, the pixels of a live and a dead cell, [binary
//! pixels](crate::components::display::pixel::Binary) as a rule, and the
//! display with every cell dead. `display_life_show screen board` walks the board
//! with the lenses and writes the pixel of every live cell with
//! `display_write`, a write a term made in the walk. `display_life_run k
//! screen board` runs `k` generations by the automaton family's
//! `life_step`, and after each walks the board before and the board after
//! together and writes only the cells that changed, so that a generation
//! costs the step, a walk of the board and a write a change.
//!
//! ```
//! use lambda_library::StandardLibrary;
//! use lambda_library::components::automaton::life::{Board, Grid};
//! use lambda_library::components::display::grid::Display;
//! use lambda_library::components::display::life::{Layout, Screen};
//! use lambda_library::components::display::pixel::{Binary, PixelSize};
//! use lambda_library::encoding::Encoding;
//! use lambda_library::reference::Specified;
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let layout = Layout::binary(5, Binary::new(PixelSize::new(2)?))?;
//! let glider: Board = ".O...\n..O..\nOOO..\n.....\n.....".parse()?;
//! let store = library.store_mut();
//! let screen = Specified::<Screen>::value(layout, store);
//! let board = Specified::<Grid>::value(glider.clone(), store);
//! let run = components.display.life.run().apply_to(4, store).apply(&screen, store).apply(&board, store);
//! let display = library.normalize(run.term().term(), Fuel::DEFAULT)?;
//! // Four generations later the glider is one cell down and one to the right.
//! let expected = layout.shown(&glider.after(4)).unwrap();
//! assert_eq!(Display::decode(library.store(), display.term), Ok(expected));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod checks;
mod laws;
mod screen;
#[cfg(test)]
mod tests;

pub use self::screen::{Layout, LayoutError, Screen};
use crate::component_group;
use crate::components::Naming;
use crate::components::automaton::life::{Board, Grid};
use crate::components::display::grid::{Canvas, Display};
use crate::reference::native::curried;
use crate::typed::{Church, Function2, Function3};

/// The display after `generations` of `board`, written a generation at a
/// time: the meaning of `display_life_run`, which is the board then shown.
#[must_use]
pub fn run(generations: u64, layout: Layout, board: &Board) -> Option<Canvas> {
    layout.shown(&board.after(generations))
}

component_group! {
    /// The Game of Life on a display: a board shown, and generations run
    /// and shown as they go.
    pub struct DisplayLife {
        family: "display",
        group: "life",
        names: Naming::Prefixed(&["display_life"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `display_life_show screen board`: the screen's blank display with
    /// the board's live cells written.
    show = "display_life_show": Function2<Screen, Grid, Display>
        => curried(|layout: Layout, board: Board| layout.shown(&board)),
        checked with checks::shows;

    /// `display_life_run k screen board`: `k` generations of the board,
    /// the display written after each with the cells that changed.
    run = "display_life_run": Function3<Church, Screen, Grid, Display>
        => curried(|generations: u64, layout: Layout, board: Board| run(generations, layout, &board)),
        checked with checks::runs;
}
