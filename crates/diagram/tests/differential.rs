//! Every way to a picture against the specification.
//!
//! `lambda_diagram::specification` draws by the rules published on Tromp's
//! page, written for obviousness: it works out every line of the picture by
//! recursion over a tree, then paints a grid of characters from the lines.
//! The crate emits typed segments from an explicit stack and takes the
//! union of their pixels. On every term, closed or
//! open, and in both styles, the two must give the same picture, by every
//! way the crate has to one:
//!
//! * the list of segments, drawn into a bitmap;
//! * the direct way from the term to a bitmap, which keeps no list;
//! * a reused worker, which remembers the terms it has met;
//! * the files, which enlarge the picture while they write it.

mod support;

use lambda_diagram::export::{bmp, pbm, png, text};
use lambda_diagram::{
    Bitmap, DrawOptions, ExportOptions, LayoutOptions, Layouter, PixelLimit, Polarity, Scale,
    SegmentLimit, Style, draw_with, layout_with, specification,
};
use lambda_term::testing::{closed_trees, trees};
use lambda_term::{TermStore, TermTree};
use proptest::prelude::*;
use support::{
    enlarged, pixels, shown, white_pixels_of_bmp, white_pixels_of_pbm, white_pixels_of_png,
};

/// Checks that `bitmap` shows `specified`, the pixels of the specification.
fn assert_shows(
    bitmap: &Bitmap,
    specified: &[Vec<bool>],
    way: &str,
    tree: &TermTree,
    style: Style,
) -> Result<(), TestCaseError> {
    prop_assert_eq!(
        shown(&pixels(bitmap)),
        shown(specified),
        "the pixels of {:?} in the {} style, {}",
        tree,
        style,
        way
    );
    Ok(())
}

fn assert_layout_matches_specification(tree: &TermTree) -> Result<(), TestCaseError> {
    let mut store = TermStore::new();
    let term = store.insert_tree(tree);
    for style in Style::ALL {
        let specified = specification::draw(tree, style);
        let specified_pixels = specified.to_pixels();

        let diagram =
            layout_with(&store, term, LayoutOptions { style, ..LayoutOptions::default() }).unwrap();
        let bitmap = diagram.bitmap(PixelLimit::DEFAULT).unwrap();
        assert_shows(&bitmap, &specified_pixels, "from the segments", tree, style)?;

        let direct = draw_with(&store, term, DrawOptions { style, ..DrawOptions::default() });
        assert_shows(&direct.unwrap(), &specified_pixels, "drawn directly", tree, style)?;

        // The specification writes every row of cells at the full width of
        // the picture, as Tromp's program does. The exported form is for
        // people and ends a line with its last character that is not a
        // space; what it leaves out is exactly those spaces.
        let mut ascii = Vec::new();
        text::write_ascii(&bitmap, &mut ascii).unwrap();
        let specified_text: String =
            specified.to_text().lines().map(|line| format!("{}\n", line.trim_end())).collect();
        prop_assert_eq!(
            String::from_utf8(ascii).unwrap(),
            specified_text,
            "the ASCII art of {:?} in the {} style",
            tree,
            style
        );
    }
    Ok(())
}

/// Checks the files of `tree`, written at `factor` times its size, against
/// the specification with every pixel repeated as often.
fn assert_files_match_specification(
    tree: &TermTree,
    factor: u32,
    polarity: Polarity,
) -> Result<(), TestCaseError> {
    let mut store = TermStore::new();
    let term = store.insert_tree(tree);
    let options = ExportOptions { polarity, scale: Scale::new(factor).expect("not zero") };
    for style in Style::ALL {
        let lit = enlarged(&specification::draw(tree, style).to_pixels(), factor as usize);
        // What the file must show: white where the specification has a
        // line, if lines are white, and the reverse if they are black.
        let white: Vec<Vec<bool>> = match polarity {
            Polarity::LightOnDark => lit,
            Polarity::DarkOnLight => {
                lit.iter().map(|row| row.iter().map(|&pixel| !pixel).collect()).collect()
            }
        };
        let bitmap = draw_with(&store, term, DrawOptions { style, ..DrawOptions::default() });
        let bitmap = bitmap.unwrap();

        let mut file = Vec::new();
        pbm::write_raw_with(&bitmap, options, &mut file).unwrap();
        prop_assert_eq!(shown(&white_pixels_of_pbm(&file)), shown(&white), "PBM, {}", style);

        let mut file = Vec::new();
        bmp::write_with(&bitmap, options, &mut file).unwrap();
        prop_assert_eq!(shown(&white_pixels_of_bmp(&file)), shown(&white), "BMP, {}", style);

        for compression in png::Compression::ALL {
            let mut file = Vec::new();
            png::write_with(&bitmap, options, compression, &mut file).unwrap();
            prop_assert_eq!(shown(&white_pixels_of_png(&file)), shown(&white), "PNG, {}", style);
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    #[test]
    fn closed_terms_are_drawn_as_specified(tree in closed_trees(120)) {
        assert_layout_matches_specification(&tree)?;
    }

    #[test]
    fn open_terms_are_drawn_as_specified(tree in trees(120, 4)) {
        assert_layout_matches_specification(&tree)?;
    }

    #[test]
    fn small_terms_are_drawn_as_specified(tree in trees(12, 2)) {
        assert_layout_matches_specification(&tree)?;
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn files_show_the_specified_picture_at_every_scale(
        tree in trees(60, 3),
        factor in 1_u32..=5,
        dark_on_light in any::<bool>(),
    ) {
        let polarity = if dark_on_light { Polarity::DarkOnLight } else { Polarity::LightOnDark };
        assert_files_match_specification(&tree, factor, polarity)?;
    }

    /// One worker for a whole sequence of terms in one store: what it
    /// remembers of the earlier ones must not change the later ones.
    #[test]
    fn a_reused_worker_draws_every_term_as_specified(
        sequence in proptest::collection::vec(trees(40, 3), 1..8),
        alternative in any::<bool>(),
    ) {
        let style = support::style_of(alternative);
        let mut store = TermStore::new();
        let mut layouter = Layouter::new(style);
        for tree in &sequence {
            let term = store.insert_tree(tree);
            let specified = specification::draw(tree, style).to_pixels();
            let direct = layouter.draw(&store, term, PixelLimit::DEFAULT).unwrap();
            assert_shows(&direct, &specified, "drawn by a reused worker", tree, style)?;
            let diagram = layouter.layout(&store, term, SegmentLimit::DEFAULT).unwrap();
            let bitmap = diagram.bitmap(PixelLimit::DEFAULT).unwrap();
            assert_shows(&bitmap, &specified, "laid out by a reused worker", tree, style)?;
        }
    }
}

/// Every term of at most eight nodes that two abstractions close. There are
/// 6835 of them, few enough to enumerate, and between them they put every
/// rule next to every other.
#[test]
fn all_tiny_terms_are_drawn_as_specified() {
    fn terms(nodes: u32, binders: u32) -> Vec<TermTree> {
        let mut all = Vec::new();
        if nodes == 1 {
            all.extend((0..binders).map(TermTree::var));
        }
        if nodes >= 2 {
            all.extend(terms(nodes - 1, binders + 1).into_iter().map(TermTree::abs));
        }
        for function_nodes in 1..nodes.saturating_sub(1) {
            let argument_nodes = nodes - 1 - function_nodes;
            for function in terms(function_nodes, binders) {
                for argument in terms(argument_nodes, binders) {
                    all.push(TermTree::app(function.clone(), argument));
                }
            }
        }
        all
    }

    let mut count = 0;
    for nodes in 1..=8 {
        for tree in terms(nodes, 2) {
            assert_layout_matches_specification(&tree).unwrap();
            count += 1;
        }
    }
    assert_eq!(count, 6835);
}

/// The files of the smallest terms, at a scale and in both polarities.
#[test]
fn the_files_of_all_very_small_terms_show_the_specified_picture() {
    let variable = TermTree::var;
    let terms = [
        variable(0),
        variable(2),
        TermTree::abs(variable(0)),
        TermTree::abs(TermTree::abs(variable(1))),
        TermTree::app(variable(0), variable(1)),
        TermTree::abs(TermTree::app(variable(0), TermTree::abs(variable(1)))),
        TermTree::abs(TermTree::app(TermTree::app(variable(0), variable(0)), variable(0))),
    ];
    for tree in &terms {
        for polarity in Polarity::ALL {
            for factor in [1, 2, 3, 8, 9] {
                assert_files_match_specification(tree, factor, polarity).unwrap();
            }
        }
    }
}
