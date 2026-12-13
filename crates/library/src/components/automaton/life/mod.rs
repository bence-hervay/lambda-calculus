//! Conway's Game of Life on a square board, one term for every side.
//!
//! A board is a [`Grid`]: the list of its rows, each a string of bits with
//! a one for a live cell, and its native value a [`Board`], square by
//! construction. Every cell outside the board is dead. A cell is alive in
//! the next generation if it has three live neighbours, or two and is
//! alive itself; [`Board::next`] is that rule, written plainly, and every
//! component is checked against it.
//!
//! | component         | type                    | what it is                         |
//! |-------------------|-------------------------|------------------------------------|
//! | `life_step`       | `Grid → Grid`           | one generation, the fastest        |
//! | `life_run`        | `Church → Grid → Grid`  | `k` generations, the fastest       |
//! | `life_step_small` | `Grid → Grid`           | one generation, the smallest       |
//! | `life_run_small`  | `Church → Grid → Grid`  | `k` generations, the smallest      |
//!
//! ```
//! use lambda_library::StandardLibrary;
//! use lambda_library::components::automaton::life::{Board, Grid};
//! use lambda_library::reference::Specified;
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let glider: Board = ".O...\n..O..\nOOO..\n.....\n.....".parse()?;
//! let store = library.store_mut();
//! let later = components
//!     .automaton
//!     .life
//!     .run()
//!     .apply_to(4, store)
//!     .apply(&Specified::<Grid>::value(glider.clone(), store), store);
//! // Four generations move a glider one cell down and one to the right.
//! assert_eq!(later.reference()?.to_string(), ".....\n..O..\n...O.\n.OOO.\n.....\n");
//! assert_eq!(library.evaluate(later.term(), Fuel::DEFAULT).ok(), Some(glider.after(4)));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Two terms
//!
//! Time and size pull apart, so the group has the fastest term found and the
//! smallest, each with its own laws. Time is counted in beta-steps per cell
//! and generation on the machine, memory in the objects that survive a
//! collection, size in bits of binary lambda calculus; the laws of the
//! group state the first two, and `lambda library list` reports the third.
//!
//! The fastest, `life_step` and `life_run`, does no arithmetic. It makes
//! the board into rows of dominoes, two cells a node, for as long as the
//! generations run. A row of the next generation is made by walking the
//! three rows above, at and below it together, a domino of each a round,
//! and every domino is read by applying its node to five handlers, which is
//! reading two cells and choosing on them at once. The sums of the columns
//! are which branch the code is in: four column functions, one for each
//! vertical sum of the column before, hand each other on as arguments, so
//! that going round costs no fixed point. The domino that waits for the
//! next column comes as four candidates, the row so far with that domino in
//! front for each sum the next column can have, so that deciding it costs
//! nothing either. A generation costs the same on every board of a size,
//! dense or sparse. Its rows come out in reverse, each finished before the
//! next is begun, and the board half a turn round, which two generations
//! undo; after an odd number of them the board is turned back as it is
//! made into rows of bits again.
//! The column functions are written by a program ([`generate`]).
//!
//! The smallest, `life_step_small` and `life_run_small`, counts a block by
//! letting each live cell drop an answer from the list `[dead, dead, dead,
//! alive, itself]`: the first answer left is the cell. It makes its board
//! lazily, and its loop evaluates every generation before the next.
//!
//! # Memory
//!
//! A generation of either term is evaluated in full before the next one
//! starts, so that a long run keeps about one board, and nothing of the
//! generations before. What a closure keeps of its environment is every
//! binding up to the deepest one it uses, so the fastest term makes each
//! domino where the row it is put in front of is among the innermost
//! bindings: its candidates are passed last and bound after the three
//! dominoes are read. The laws of the group state the memory in the
//! generations, at a side, and in the side, at a number of generations.
//!
//! # The torus
//!
//! The board is the plain finite one. On a torus the first cell of a row
//! needs the last, which a walk along the row reaches only at its end:
//! either every row is walked twice or the first two columns are carried to
//! the end of every row and the cell they decide is put in front of a row
//! made in reverse, where it does not belong. Neither is cheap enough to
//! make the torus a second variant of the fastest term.

mod board;
pub mod generate;
mod grid;
mod laws;
#[cfg(test)]
mod tests;

pub use self::board::{Board, NotSquare, ParseBoardError, ParseBoardErrorKind};
pub use self::grid::Grid;
use crate::component_group;
use crate::components::Naming;
use crate::reference::native::{binary, unary};
use crate::typed::{Church, Function, Function2};

component_group! {
    /// The Game of Life: one generation and many, the fastest terms and the
    /// smallest.
    pub struct Life {
        family: "automaton",
        group: "life",
        names: Naming::Prefixed(&["life"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The next generation of a board, by the fastest term.
    step = "life_step": Function<Grid, Grid> => unary(|board: Board| board.next());

    /// `life_run k board`: the board `k` generations later, by the fastest
    /// term, on a strict loop.
    run = "life_run": Function2<Church, Grid, Grid>
        => binary(|generations: u64, board: Board| board.after(generations));

    /// The next generation of a board, by the smallest term.
    step_small = "life_step_small": Function<Grid, Grid> => unary(|board: Board| board.next());

    /// `life_run_small k board`: the board `k` generations later, by the
    /// smallest term.
    run_small = "life_run_small": Function2<Church, Grid, Grid>
        => binary(|generations: u64, board: Board| board.after(generations));
}
