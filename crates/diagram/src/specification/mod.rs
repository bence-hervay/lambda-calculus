//! Diagrams exactly as Tromp's own program defines them.
//!
//! This module is the definition the layout is tested against. It restates
//! the `diagram` function of the Haskell program behind
//! <https://tromp.github.io/cl/diagrams.html> in the same terms that
//! program uses, and is written for obviousness, not speed: plain recursion
//! over a [`TermTree`], and a grid with one character-sized cell for every
//! two pixels. Use it on small terms only.
//!
//! The picture is built in a grid of [`Cell`]s. A cell is blank, an
//! underscore or a bar, and a row of cells is one level of the diagram.
//! Drawing a term at row `y` and column `x` writes cells and reports the
//! last row and the last column the term occupies, and the columns of its
//! two stems:
//!
//! * A variable with index `n` writes bars in column `x + 1`, in the rows
//!   from `y − n` to `y`. It occupies three columns.
//! * An abstraction draws its body one row down, then writes underscores in
//!   row `y` across the columns the body occupies.
//! * An application draws its function, then its argument two columns past
//!   the function's last. With `m` the lower of the two last rows, it writes
//!   bars under the function's stem down to row `m + 1`, bars under the
//!   argument's stem down to row `m`, and underscores between the two stems
//!   in row `m`.
//!
//! In the alternative style a variable's bars end in row `y − 1`, the link
//! is in the row *below* the lower of the two last rows, both stems get bars
//! down to that row, and the stems an application links and reports are the
//! inner ones: the right stem of its function and the left stem of its
//! argument.
//!
//! Cells are written in the order of that description, subterms before the
//! terms that contain them, and **the first write to a cell wins**.
//!
//! The grid becomes pixels by the rule of the program's PBM output: every
//! row of cells is two rows of pixels, except the first, which is only its
//! lower one. A bar lights both pixels of its cell, an underscore the lower
//! one.
//!
//! The program draws closed terms only. For a term that needs `k`
//! abstractions to be closed, drawing starts in row `k` instead of row 0,
//! which is the picture of the closure without the lines of those
//! abstractions.

use lambda_term::TermTree;

use crate::diagram::Style;

/// One cell of the character grid.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cell {
    /// Nothing: a space.
    Blank,
    /// Part of a horizontal line: `_`.
    Underscore,
    /// Part of a vertical line: `|`.
    Bar,
}

impl Cell {
    /// The character the cell is printed as.
    #[must_use]
    pub const fn character(self) -> char {
        match self {
            Self::Blank => ' ',
            Self::Underscore => '_',
            Self::Bar => '|',
        }
    }
}

/// The picture of a term as rows of cells.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CharacterGrid {
    rows: Vec<Vec<Cell>>,
}

/// What drawing a term reports to the term around it.
struct Drawn {
    /// The last row the term occupies.
    last_row: usize,
    /// The last column the term occupies.
    last_column: usize,
    /// The column of the term's left stem.
    left_stem: usize,
    /// The column of the term's right stem.
    right_stem: usize,
}

/// A cell to be written, in writing order.
struct Write {
    row: usize,
    column: usize,
    cell: Cell,
}

/// Draws the diagram of `tree`.
#[must_use]
pub fn draw(tree: &TermTree, style: Style) -> CharacterGrid {
    let mut writes = Vec::new();
    let top_row = tree.free_depth().get() as usize;
    let drawn = draw_term(tree, style, top_row, 0, &mut writes);
    let mut rows = vec![vec![Cell::Blank; drawn.last_column + 1]; drawn.last_row + 1];
    for Write { row, column, cell } in writes {
        if rows[row][column] == Cell::Blank {
            rows[row][column] = cell;
        }
    }
    CharacterGrid { rows }
}

fn draw_term(
    tree: &TermTree,
    style: Style,
    row: usize,
    column: usize,
    writes: &mut Vec<Write>,
) -> Drawn {
    // How far a stem reaches past the row of the innermost line above it.
    let reach = match style {
        Style::Standard => 1,
        Style::Alternative => 0,
    };
    match tree {
        TermTree::Var(index) => {
            let stem = column + 1;
            for above in 1 - reach..=index.get() as usize {
                writes.push(Write { row: row - above, column: stem, cell: Cell::Bar });
            }
            Drawn {
                last_row: row + reach - 1,
                last_column: column + 2,
                left_stem: stem,
                right_stem: stem,
            }
        }
        TermTree::Abs(body) => {
            let drawn = draw_term(body, style, row + 1, column, writes);
            for line_column in column..=drawn.last_column {
                writes.push(Write { row, column: line_column, cell: Cell::Underscore });
            }
            drawn
        }
        TermTree::App(function, argument) => {
            let function = draw_term(function, style, row, column, writes);
            let function_stem = match style {
                Style::Standard => function.left_stem,
                Style::Alternative => function.right_stem,
            };
            let argument = draw_term(argument, style, row, function.last_column + 2, writes);
            let link_row = 1 - reach + function.last_row.max(argument.last_row);
            for stem_row in function.last_row + 1..=link_row + reach {
                writes.push(Write { row: stem_row, column: function_stem, cell: Cell::Bar });
            }
            for stem_row in argument.last_row + 1..=link_row {
                writes.push(Write { row: stem_row, column: argument.left_stem, cell: Cell::Bar });
            }
            for link_column in function_stem + 1..argument.left_stem {
                writes.push(Write { row: link_row, column: link_column, cell: Cell::Underscore });
            }
            Drawn {
                last_row: link_row + reach,
                last_column: argument.last_column,
                left_stem: function_stem,
                right_stem: argument.left_stem,
            }
        }
    }
}

impl CharacterGrid {
    /// The rows of cells, from the top. All rows are equally long.
    #[must_use]
    pub fn rows(&self) -> &[Vec<Cell>] {
        &self.rows
    }

    /// The grid as text: one line per row, every line ending in a newline.
    /// This is the ASCII art Tromp's program prints.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut text = String::new();
        for row in &self.rows {
            text.extend(row.iter().map(|cell| cell.character()));
            text.push('\n');
        }
        text
    }

    /// The grid as rows of pixels, from the top; `true` is a lit pixel.
    ///
    /// Every row of cells gives an upper and a lower row of pixels, except
    /// the first, which gives only the lower. An underscore lights the lower
    /// pixel of its cell, a bar both.
    #[must_use]
    pub fn to_pixels(&self) -> Vec<Vec<bool>> {
        let mut pixels = Vec::new();
        for (position, row) in self.rows.iter().enumerate() {
            if position > 0 {
                pixels.push(row.iter().map(|&cell| cell == Cell::Bar).collect());
            }
            pixels.push(row.iter().map(|&cell| cell != Cell::Blank).collect());
        }
        pixels
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::testing::{abs, app, var};

    use super::*;

    fn text(tree: &TermTree, style: Style) -> Vec<String> {
        draw(tree, style).to_text().lines().map(str::to_owned).collect()
    }

    fn pixels(tree: &TermTree, style: Style) -> Vec<String> {
        let rows = draw(tree, style).to_pixels();
        rows.iter()
            .map(|row| row.iter().map(|&lit| if lit { '#' } else { '.' }).collect())
            .collect()
    }

    #[test]
    fn the_identity_is_a_line_with_a_stem() {
        let identity = abs(var(0));
        assert_eq!(text(&identity, Style::Standard), ["___", " | "]);
        assert_eq!(pixels(&identity, Style::Standard), ["###", ".#.", ".#."]);
        // The alternative stem stops at the line it starts from.
        assert_eq!(text(&identity, Style::Alternative), ["___"]);
        assert_eq!(pixels(&identity, Style::Alternative), ["###"]);
    }

    #[test]
    fn a_bar_wins_over_the_underscore_it_crosses() {
        let k = abs(abs(var(1)));
        assert_eq!(text(&k, Style::Standard), ["___", "_|_", " | "]);
        assert_eq!(pixels(&k, Style::Standard), ["###", ".#.", "###", ".#.", ".#."]);
        assert_eq!(text(&k, Style::Alternative), ["___", "_|_"]);
        assert_eq!(pixels(&k, Style::Alternative), ["###", ".#.", "###"]);
    }

    #[test]
    fn church_two_matches_the_picture_on_tromps_page() {
        let two = abs(abs(app(var(1), app(var(1), var(0)))));
        assert_eq!(
            text(&two, Style::Standard),
            ["___________", "_|___|_____", " |   |___| ", " |___|     ", " |         ",]
        );
        assert_eq!(
            pixels(&two, Style::Standard),
            [
                "###########",
                ".#...#.....",
                "###########",
                ".#...#...#.",
                ".#...#####.",
                ".#...#.....",
                ".#####.....",
                ".#.........",
                ".#.........",
            ]
        );
        assert_eq!(
            text(&two, Style::Alternative),
            ["___________", "_|___|_____", " |   |___| ", " |___|     ",]
        );
    }

    #[test]
    fn an_open_term_is_its_closure_without_the_outer_lines() {
        // 1 0, closed by two abstractions: λ. λ. 1 0.
        let open = app(var(1), var(0));
        let closure = abs(abs(open.clone()));
        assert_eq!(text(&closure, Style::Standard), ["_______", "_|_____", " |___| ", " |     "]);
        assert_eq!(text(&open, Style::Standard), ["       ", " |     ", " |___| ", " |     "]);
        assert_eq!(text(&closure, Style::Alternative), ["_______", "_|_____", " |___| "]);
        assert_eq!(text(&open, Style::Alternative), ["       ", " |     ", " |___| "]);
    }

    #[test]
    fn all_rows_have_the_width_of_the_term() {
        let term = abs(app(app(var(0), abs(var(1))), abs(abs(app(var(2), var(0))))));
        for style in Style::ALL {
            let grid = draw(&term, style);
            assert!(grid.rows().iter().all(|row| row.len() == 4 * 4 - 1));
            // The rows are what the text shows.
            let lines: Vec<String> = grid
                .rows()
                .iter()
                .map(|row| row.iter().map(|cell| cell.character()).collect())
                .collect();
            assert_eq!(lines, text(&term, style));
        }
    }
}
