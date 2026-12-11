//! The layout against the specification.
//!
//! `lambda_diagram::specification` restates Tromp's program: a recursive
//! walk that writes characters into a grid, where the first character
//! written to a cell wins. The layout emits typed segments from an explicit
//! stack and takes the union of their pixels. On every term, closed or
//! open, and in both styles, the two must give the same picture.

use lambda_diagram::export::text;
use lambda_diagram::specification;
use lambda_diagram::{Bitmap, Column, Limits, Options, Row, Style, layout};
use lambda_term::testing::{closed_trees, trees};
use lambda_term::{TermStore, TermTree};
use proptest::prelude::*;

/// The pixels of a bitmap as the specification reports its own.
fn pixels(bitmap: &Bitmap) -> Vec<Vec<bool>> {
    let dimensions = bitmap.dimensions();
    (0..dimensions.height.get())
        .map(|row| {
            (0..dimensions.width.get())
                .map(|column| bitmap.get(Column::new(column), Row::new(row)).expect("inside"))
                .collect()
        })
        .collect()
}

/// A picture as text, for failure messages.
fn shown(pixels: &[Vec<bool>]) -> String {
    let mut text = String::new();
    for row in pixels {
        text.extend(row.iter().map(|&lit| if lit { '#' } else { '.' }));
        text.push('\n');
    }
    text
}

fn assert_layout_matches_specification(tree: &TermTree) -> Result<(), TestCaseError> {
    let mut store = TermStore::new();
    let term = store.insert_tree(tree);
    for style in Style::ALL {
        let specified = specification::draw(tree, style);
        let diagram = layout(&store, term, &Options { style, ..Options::default() }).unwrap();
        let bitmap = diagram.bitmap(&Limits::default()).unwrap();
        prop_assert_eq!(
            shown(&pixels(&bitmap)),
            shown(&specified.to_pixels()),
            "the pixels of {:?} in the {:?} style",
            tree,
            style
        );

        let mut ascii = Vec::new();
        text::write_ascii(&bitmap, &mut ascii).unwrap();
        prop_assert_eq!(
            String::from_utf8(ascii).unwrap(),
            specified.to_text(),
            "the ASCII art of {:?} in the {:?} style",
            tree,
            style
        );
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
