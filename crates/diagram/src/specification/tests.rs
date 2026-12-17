//! The pictures of small terms, cell by cell and pixel by pixel.

use lambda_term::testing::{abs, app, var};

use super::*;

fn text(tree: &TermTree, style: Style) -> Vec<String> {
    draw(tree, style).to_text().lines().map(str::to_owned).collect()
}

fn pixels(tree: &TermTree, style: Style) -> Vec<String> {
    let rows = draw(tree, style).to_pixels();
    rows.iter().map(|row| row.iter().map(|&lit| if lit { '#' } else { '.' }).collect()).collect()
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
