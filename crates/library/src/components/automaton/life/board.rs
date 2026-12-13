//! A board of the Game of Life as a native value, and the plain simulator
//! that the terms are checked against.

use std::fmt;
use std::str::FromStr;

/// A square board of cells, each alive or dead: the native meaning of a
/// [`Grid`](super::Grid).
///
/// Every row has as many cells as there are rows, which the constructors
/// see to, and every cell outside the board is dead. [`next`](Self::next)
/// is the rule of the game, written as plainly as it is stated: a live
/// cell with two or three live neighbours lives on, a dead cell with
/// exactly three comes alive, and every other cell is dead in the next
/// generation.
///
/// ```
/// use lambda_library::components::automaton::life::Board;
///
/// let blinker: Board = "...\nOOO\n...".parse()?;
/// assert_eq!(blinker.next().to_string(), ".O.\n.O.\n.O.\n");
/// assert_eq!(blinker.after(2), blinker);
/// # Ok::<(), lambda_library::components::automaton::life::ParseBoardError>(())
/// ```
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Board {
    /// The number of rows, which is the number of cells in a row.
    side: usize,
    /// The cells, row after row, each row from left to right.
    cells: Vec<bool>,
}

/// Rows that do not make a square board: the first row whose length is not
/// the number of rows.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct NotSquare {
    /// The number of rows.
    pub rows: usize,
    /// The row, counted from zero.
    pub row: usize,
    /// The number of cells in it.
    pub length: usize,
}

impl fmt::Display for NotSquare {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { rows, row, length } = self;
        write!(formatter, "row {row} has {length} cell(s), but a board of {rows} row(s) is square")
    }
}

impl std::error::Error for NotSquare {}

impl Board {
    /// The board with these rows, each a row of cells from left to right,
    /// `true` for a live cell.
    ///
    /// # Errors
    ///
    /// Fails if a row has a number of cells other than the number of rows.
    pub fn new(rows: Vec<Vec<bool>>) -> Result<Self, NotSquare> {
        let side = rows.len();
        if let Some((row, cells)) = rows.iter().enumerate().find(|(_, cells)| cells.len() != side) {
            return Err(NotSquare { rows: side, row, length: cells.len() });
        }
        Ok(Self { side, cells: rows.into_iter().flatten().collect() })
    }

    /// The board of `side` rows of `side` dead cells.
    #[must_use]
    pub fn dead(side: usize) -> Self {
        Self { side, cells: vec![false; side.saturating_mul(side)] }
    }

    /// The number of rows, which is also the number of cells in a row.
    #[must_use]
    pub const fn side(&self) -> usize {
        self.side
    }

    /// Whether the cell in `row` and `column`, both counted from zero, is
    /// alive.
    ///
    /// # Panics
    ///
    /// Panics if the cell is outside the board.
    #[must_use]
    pub fn is_alive(&self, row: usize, column: usize) -> bool {
        assert!(
            row < self.side && column < self.side,
            "the cell ({row}, {column}) is outside the board"
        );
        self.cells[row * self.side + column]
    }

    /// The same board with the cell in `row` and `column` alive or dead.
    ///
    /// # Panics
    ///
    /// Panics if the cell is outside the board.
    #[must_use]
    pub fn with(mut self, row: usize, column: usize, alive: bool) -> Self {
        assert!(
            row < self.side && column < self.side,
            "the cell ({row}, {column}) is outside the board"
        );
        self.cells[row * self.side + column] = alive;
        self
    }

    /// The rows, from the top, each from left to right.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[bool]> {
        // `chunks` wants a length above zero; a board of side zero has no
        // cells, so any length gives its no rows.
        self.cells.chunks(self.side.max(1))
    }

    /// The rows as vectors, from the top.
    #[must_use]
    pub fn to_rows(&self) -> Vec<Vec<bool>> {
        self.rows().map(<[bool]>::to_vec).collect()
    }

    /// The number of live cells.
    #[must_use]
    pub fn population(&self) -> usize {
        self.cells.iter().filter(|&&alive| alive).count()
    }

    /// The number of live cells among the eight around the cell in `row`
    /// and `column`; those outside the board are dead.
    fn neighbours(&self, row: usize, column: usize) -> usize {
        let around = |position: usize| {
            position.saturating_sub(1)..=position.saturating_add(1).min(self.side - 1)
        };
        let mut count = 0;
        for other_row in around(row) {
            for other_column in around(column) {
                let itself = other_row == row && other_column == column;
                count += usize::from(!itself && self.is_alive(other_row, other_column));
            }
        }
        count
    }

    /// The board one generation later.
    #[must_use]
    pub fn next(&self) -> Self {
        let mut cells = Vec::with_capacity(self.cells.len());
        for row in 0..self.side {
            for column in 0..self.side {
                let neighbours = self.neighbours(row, column);
                cells.push(neighbours == 3 || (neighbours == 2 && self.is_alive(row, column)));
            }
        }
        Self { side: self.side, cells }
    }

    /// The board `generations` generations later.
    ///
    /// A finite board comes back to a board it was before, and repeats from
    /// there. The repetition is found as it happens, by comparing with a
    /// board kept at every power of two of generations (Brent's method), and
    /// the generations that are left are skipped by its period, so that a
    /// count far beyond what a term could take still has an answer, in time
    /// that grows with the period and memory for two boards.
    #[must_use]
    pub fn after(&self, generations: u64) -> Self {
        let mut current = self.clone();
        let mut kept = self.clone();
        let (mut generation, mut kept_at, mut stride) = (0_u64, 0_u64, 1_u64);
        while generation < generations {
            current = current.next();
            generation += 1;
            if current == kept {
                let period = generation - kept_at;
                for _ in 0..(generations - generation) % period {
                    current = current.next();
                }
                return current;
            }
            if generation - kept_at == stride {
                kept = current.clone();
                kept_at = generation;
                stride = stride.saturating_mul(2);
            }
        }
        current
    }
}

/// Writes the board as the text [`FromStr`] reads: a line for every row,
/// `O` for a live cell and `.` for a dead one.
impl fmt::Display for Board {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for row in self.rows() {
            for &alive in row {
                formatter.write_str(if alive { "O" } else { "." })?;
            }
            formatter.write_str("\n")?;
        }
        Ok(())
    }
}

/// Text that is not a board, and where.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ParseBoardError {
    /// The line, counted from one.
    pub line: usize,
    /// The character in the line, counted from one.
    pub column: usize,
    /// What is wrong there.
    pub kind: ParseBoardErrorKind,
}

/// What can be wrong with the text of a board.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ParseBoardErrorKind {
    /// A character that is not a cell: neither `.` nor `O` nor `#`.
    NotACell(char),
    /// A row of another length than the number of rows. The error points
    /// at the line's first character.
    NotSquare(NotSquare),
}

impl fmt::Display for ParseBoardError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "line {}, character {}: ", self.line, self.column)?;
        match self.kind {
            ParseBoardErrorKind::NotACell(character) => write!(
                formatter,
                "{character:?} is not a cell; a dead cell is `.` and a live one `O` or `#`"
            ),
            ParseBoardErrorKind::NotSquare(not_square) => not_square.fmt(formatter),
        }
    }
}

impl std::error::Error for ParseBoardError {}

/// Reads a board from lines of cells, one line a row: `.` for a dead cell,
/// `O` or `#` for a live one. A line that starts with `!` is a comment, as
/// in the plain text format of patterns, and the last line may end with a
/// line break or not. The rows must make a square; the empty text is the
/// board of side zero.
///
/// ```
/// use lambda_library::components::automaton::life::{Board, ParseBoardErrorKind};
///
/// let block: Board = "! a still life\nOO\n##\n".parse()?;
/// assert_eq!(block.population(), 4);
/// let error = "OO.\nOO.\n".parse::<Board>().unwrap_err();
/// assert_eq!((error.line, error.column), (1, 1));
/// assert!(matches!(error.kind, ParseBoardErrorKind::NotSquare(_)));
/// # Ok::<(), lambda_library::components::automaton::life::ParseBoardError>(())
/// ```
impl FromStr for Board {
    type Err = ParseBoardError;

    fn from_str(text: &str) -> Result<Self, ParseBoardError> {
        let mut rows = Vec::new();
        let mut lines = Vec::new();
        for (index, line) in text.lines().enumerate() {
            if line.starts_with('!') {
                continue;
            }
            let mut row = Vec::with_capacity(line.len());
            for (position, character) in line.chars().enumerate() {
                row.push(match character {
                    '.' => false,
                    'O' | '#' => true,
                    _ => {
                        let kind = ParseBoardErrorKind::NotACell(character);
                        return Err(ParseBoardError {
                            line: index + 1,
                            column: position + 1,
                            kind,
                        });
                    }
                });
            }
            rows.push(row);
            lines.push(index + 1);
        }
        Self::new(rows).map_err(|not_square| ParseBoardError {
            line: lines[not_square.row],
            column: 1,
            kind: ParseBoardErrorKind::NotSquare(not_square),
        })
    }
}
