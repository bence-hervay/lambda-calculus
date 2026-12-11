//! Pictures derived by hand from the rules at the top of `lambda_diagram`.
//!
//! Each picture is drawn below as rows of `#` (a lit pixel) and `.`, and is
//! compared with the layout, with the specification, and with the size the
//! rules predict. The pictures of the terms that Tromp's page shows (the
//! identity, K, false, two, S, Y and Ω) were also compared, pixel for pixel
//! and in both styles, with the images published there.

mod support;

use lambda_diagram::specification;
use lambda_diagram::{DrawOptions, LayoutOptions, PixelLimit, Style, draw_with, layout_with};
use lambda_syntax::named::{self, ParseOptions};
use lambda_term::TermStore;
use support::rows;

/// Checks that `source`, which may use `free_variables`, is drawn as
/// `picture` in `style`.
fn assert_picture(source: &str, free_variables: &[&str], style: Style, picture: &str) {
    let expected = rows(picture);
    let mut store = TermStore::new();
    let options = ParseOptions { free_variables, ..ParseOptions::default() };
    let term = named::parse_with(source, &mut store, &options).expect("the term parses");

    let diagram =
        layout_with(&store, term, LayoutOptions { style, ..LayoutOptions::default() }).unwrap();
    let bitmap = diagram.bitmap(PixelLimit::DEFAULT).unwrap();
    let drawn = bitmap.to_string();
    assert_eq!(rows(&drawn), expected, "{source} in the {style:?} style, as laid out");
    let direct = draw_with(&store, term, DrawOptions { style, ..DrawOptions::default() }).unwrap();
    assert_eq!(direct, bitmap, "{source} in the {style:?} style, drawn directly");

    let specified: Vec<String> = specification::draw(&store.extract_tree(term), style)
        .to_pixels()
        .iter()
        .map(|row| row.iter().map(|&lit| if lit { '#' } else { '.' }).collect())
        .collect();
    assert_eq!(specified, expected, "{source} in the {style:?} style, as specified");

    let dimensions = diagram.dimensions();
    assert_eq!(dimensions.width.get() as usize, expected[0].len());
    assert_eq!(dimensions.height.get() as usize, expected.len());
}

fn assert_closed(source: &str, style: Style, picture: &str) {
    assert_picture(source, &[], style, picture);
}

#[test]
fn the_identity_is_a_line_with_a_stem() {
    assert_closed(
        "λx. x",
        Style::Standard,
        "
        ###
        .#.
        .#.
        ",
    );
    // The variable would stop at the line of the innermost abstraction,
    // which is where it starts.
    assert_closed("λx. x", Style::Alternative, "###");
}

#[test]
fn k_hangs_its_variable_from_the_outer_line() {
    assert_closed(
        "λx y. x",
        Style::Standard,
        "
        ###
        .#.
        ###
        .#.
        .#.
        ",
    );
    assert_closed(
        "λx y. x",
        Style::Alternative,
        "
        ###
        .#.
        ###
        ",
    );
}

#[test]
fn false_hangs_its_variable_from_the_inner_line() {
    // Nothing hangs from the outer line: row 1 is blank.
    assert_closed(
        "λx y. y",
        Style::Standard,
        "
        ###
        ...
        ###
        .#.
        .#.
        ",
    );
    assert_closed(
        "λx y. y",
        Style::Alternative,
        "
        ###
        ...
        ###
        ",
    );
}

#[test]
fn church_two_links_its_applications_from_the_inside_out() {
    assert_closed(
        "λf x. f (f x)",
        Style::Standard,
        "
        ###########
        .#...#.....
        ###########
        .#...#...#.
        .#...#####.
        .#...#.....
        .#####.....
        .#.........
        .#.........
        ",
    );
    assert_closed(
        "λf x. f (f x)",
        Style::Alternative,
        "
        ###########
        .#...#.....
        ###########
        .#...#...#.
        .#...#####.
        .#...#.....
        .#####.....
        ",
    );
}

#[test]
fn s_joins_two_applications_with_a_third_link() {
    assert_closed(
        "λx y z. x z (y z)",
        Style::Standard,
        "
        ###############
        .#.............
        ###############
        .#.......#.....
        ###############
        .#...#...#...#.
        .#####...#####.
        .#.......#.....
        .#########.....
        .#.............
        .#.............
        ",
    );
    // The outer link joins the nearest stems of `x z` and `y z`: the `z` of
    // the first and the `y` of the second.
    assert_closed(
        "λx y z. x z (y z)",
        Style::Alternative,
        "
        ###############
        .#.............
        ###############
        .#.......#.....
        ###############
        .#...#...#...#.
        .#####...#####.
        .....#...#.....
        .....#####.....
        ",
    );
}

#[test]
fn little_omega_links_two_stems_of_one_line() {
    assert_closed(
        "λx. x x",
        Style::Standard,
        "
        #######
        .#...#.
        .#####.
        .#.....
        .#.....
        ",
    );
    assert_closed(
        "λx. x x",
        Style::Alternative,
        "
        #######
        .#...#.
        .#####.
        ",
    );
}

#[test]
fn big_omega_puts_two_abstractions_side_by_side() {
    // Two abstractions side by side on level 0, one blank column apart.
    assert_closed(
        "(λx. x x) (λx. x x)",
        Style::Standard,
        "
        #######.#######
        .#...#...#...#.
        .#####...#####.
        .#.......#.....
        .#########.....
        .#.............
        .#.............
        ",
    );
    // Tromp: "Curiously, the alternative Omega diagram somewhat resembles
    // an (upside-down) Omega."
    assert_closed(
        "(λx. x x) (λx. x x)",
        Style::Alternative,
        "
        #######.#######
        .#...#...#...#.
        .#####...#####.
        .....#...#.....
        .....#####.....
        ",
    );
}

#[test]
fn y_nests_two_abstractions_under_one_line() {
    assert_closed(
        "λf. (λx. x x) (λx. f (x x))",
        Style::Standard,
        "
        ###################
        .........#.........
        #######.###########
        .#...#...#...#...#.
        .#####...#...#####.
        .#.......#...#.....
        .#.......#####.....
        .#.......#.........
        .#########.........
        .#.................
        .#.................
        ",
    );
    assert_closed(
        "λf. (λx. x x) (λx. f (x x))",
        Style::Alternative,
        "
        ###################
        .........#.........
        #######.###########
        .#...#...#...#...#.
        .#####...#...#####.
        .....#...#...#.....
        .....#...#####.....
        .....#...#.........
        .....#####.........
        ",
    );
}

#[test]
fn an_abstraction_as_an_argument_is_linked_by_its_stem() {
    // The argument is the taller part, so the link is on its lowest level
    // and only the function's stem is lengthened.
    assert_closed(
        "λx. x (λy. y)",
        Style::Standard,
        "
        #######
        .#.....
        .#..###
        .#...#.
        .#####.
        .#.....
        .#.....
        ",
    );
    assert_closed(
        "λx. x (λy. y)",
        Style::Alternative,
        "
        #######
        .#.....
        .#..###
        .#...#.
        .#####.
        ",
    );
}

#[test]
fn a_short_argument_is_lengthened_down_to_the_link() {
    // Here the function `x x x` reaches further down than the argument, so
    // the stem under the argument's line is lengthened to the link.
    assert_closed(
        "λx. x x x (λy. y)",
        Style::Standard,
        "
        ###############
        .#...#...#.....
        .#####...#..###
        .#.......#...#.
        .#########...#.
        .#...........#.
        .#############.
        .#.............
        .#.............
        ",
    );
    assert_closed(
        "λx. x x x (λy. y)",
        Style::Alternative,
        "
        ###############
        .#...#...#.....
        .#####...#..###
        .....#...#...#.
        .....#####...#.
        .........#...#.
        .........#####.
        ",
    );
}

#[test]
fn a_free_variable_sticks_out_above_the_picture() {
    // `y` is free: its stem starts in row 1, below the line an abstraction
    // of `y` would have in row 0, and passes through the line of `x`.
    assert_picture(
        "λx. y x",
        &["y"],
        Style::Standard,
        "
        .......
        .#.....
        #######
        .#...#.
        .#####.
        .#.....
        .#.....
        ",
    );
    assert_picture(
        "λx. y x",
        &["y"],
        Style::Alternative,
        "
        .......
        .#.....
        #######
        .#...#.
        .#####.
        ",
    );
}

#[test]
fn free_variables_stick_out_as_far_as_their_binders_are_away() {
    // The picture of `λx y. x y` without its two lines, which would be in
    // rows 0 and 2: the stem of `x` is two rows longer than that of `y`.
    assert_picture(
        "x y",
        &["x", "y"],
        Style::Standard,
        "
        .......
        .#.....
        .#.....
        .#...#.
        .#####.
        .#.....
        .#.....
        ",
    );
    assert_picture(
        "x y",
        &["x", "y"],
        Style::Alternative,
        "
        .......
        .#.....
        .#.....
        .#...#.
        .#####.
        ",
    );
}
