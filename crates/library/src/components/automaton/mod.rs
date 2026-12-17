//! Automata: rules that make the next state of many cells at once from
//! each cell's neighbourhood.
//!
//! [`life`] has Conway's Game of Life on a square board, as one term for
//! every size of board: a generation, and any number of them on a loop
//! whose memory stays that of a board.
//!
//! # Costs
//!
//! How a generation's cost grows with the board is stated as laws, with
//! their exact counts in the [table of closed forms](crate::cost::law).

pub mod life;

crate::component_family! {
    /// The groups of the automaton family.
    pub struct AutomatonFamily in "automaton" {
        /// Conway's Game of Life.
        life: life::Life,
    }
}
