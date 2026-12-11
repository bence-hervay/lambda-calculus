//! Facts that hold for the diagram of every term.

mod support;

use lambda_diagram::{
    Bitmap, Column, Diagram, LayoutOptions, Line, Orientation, Pixel, PixelLimit, Position, Role,
    Row, Scale, Style, layout_with,
};
use lambda_term::analysis::measure;
use lambda_term::testing::trees;
use lambda_term::{Index, Node, TermStore, TermTree};
use proptest::prelude::*;
use support::style_of;

fn styled(style: Style) -> LayoutOptions {
    LayoutOptions { style, ..LayoutOptions::default() }
}

/// How often each shape of node occurs in a tree.
#[derive(Default)]
struct Census {
    variables: usize,
    /// Variables bound by the innermost abstraction around them, or by the
    /// nearest invisible one if there is none.
    innermost_variables: usize,
    abstractions: usize,
    applications: usize,
    /// Applications whose argument is strictly less tall than their function.
    applications_with_a_short_argument: usize,
}

/// Counts the nodes of `tree` and returns its height: the number of levels
/// below its own that its picture reaches.
fn census(tree: &TermTree, counts: &mut Census) -> u32 {
    match tree {
        TermTree::Var(index) => {
            counts.variables += 1;
            counts.innermost_variables += usize::from(*index == Index::ZERO);
            0
        }
        TermTree::Abs(body) => {
            counts.abstractions += 1;
            census(body, counts) + 1
        }
        TermTree::App(function, argument) => {
            counts.applications += 1;
            let function_height = census(function, counts);
            let argument_height = census(argument, counts);
            counts.applications_with_a_short_argument +=
                usize::from(argument_height < function_height);
            function_height.max(argument_height) + 1
        }
    }
}

fn count(diagram: &Diagram, role: Role) -> usize {
    diagram.segments().iter().filter(|segment| segment.role() == role).count()
}

/// The pixels a line covers, one by one.
fn covered(line: Line) -> Vec<(Column, Row)> {
    match line {
        Line::Horizontal { row, left, right } => {
            (left.get()..=right.get()).map(|column| (Column::new(column), row)).collect()
        }
        Line::Vertical { column, top, bottom } => {
            (top.get()..=bottom.get()).map(|row| (column, Row::new(row))).collect()
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(768))]

    #[test]
    fn the_size_follows_from_the_variables_and_the_nesting(
        tree in trees(100, 3),
        alternative in any::<bool>(),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let diagram = layout_with(&store, term, styled(style)).unwrap();
        let mut counts = Census::default();
        let height = census(&tree, &mut counts);
        let free_depth = store.free_depth(term).get();
        let dimensions = diagram.dimensions();

        prop_assert_eq!(dimensions.width.get() as usize, 4 * counts.variables - 1);
        prop_assert_eq!(counts.variables as u64, measure(&store, term).variable_occurrences);
        prop_assert_eq!(height, measure(&store, term).height);
        let levels = free_depth + height;
        match style {
            Style::Standard => prop_assert_eq!(dimensions.height.get(), 2 * levels + 1),
            Style::Alternative => prop_assert_eq!(dimensions.height.get(), 2 * levels - 1),
        }
        if store.is_closed(term) && style == Style::Standard {
            prop_assert_eq!(dimensions.height.get(), 2 * height + 1);
        }
    }

    #[test]
    fn every_node_gets_its_segments(tree in trees(100, 3), alternative in any::<bool>()) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let diagram = layout_with(&store, term, styled(style)).unwrap();
        let mut counts = Census::default();
        census(&tree, &mut counts);

        prop_assert_eq!(count(&diagram, Role::AbstractionLine), counts.abstractions);
        prop_assert_eq!(count(&diagram, Role::ApplicationLink), counts.applications);
        prop_assert_eq!(count(&diagram, Role::FunctionStemExtension), counts.applications);
        match style {
            Style::Standard => {
                prop_assert_eq!(count(&diagram, Role::VariableStem), counts.variables);
                prop_assert_eq!(
                    count(&diagram, Role::ArgumentStemExtension),
                    counts.applications_with_a_short_argument
                );
            }
            Style::Alternative => {
                prop_assert_eq!(
                    count(&diagram, Role::VariableStem),
                    counts.variables - counts.innermost_variables
                );
                prop_assert_eq!(count(&diagram, Role::ArgumentStemExtension), counts.applications);
            }
        }
    }

    #[test]
    fn every_segment_is_a_proper_line_inside_the_picture_drawn_for_a_node_of_its_kind(
        tree in trees(100, 3),
        alternative in any::<bool>(),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let diagram = layout_with(&store, term, styled(style)).unwrap();
        for segment in diagram.segments() {
            let line = segment.line();
            prop_assert!(line.is_within(diagram.dimensions()), "{:?}", segment);
            prop_assert!(line.pixel_count() >= 2, "{:?} is shorter than two pixels", segment);
            prop_assert_eq!(line.orientation(), segment.role().orientation());
            let node = store.node(segment.node());
            let fits = match segment.role() {
                Role::AbstractionLine => matches!(node, Node::Abs(_)),
                Role::VariableStem => matches!(node, Node::Var(_)),
                Role::ApplicationLink
                | Role::FunctionStemExtension
                | Role::ArgumentStemExtension => matches!(node, Node::App(..)),
            };
            prop_assert!(fits, "{:?} was drawn for {:?}", segment, node);
            match line {
                Line::Horizontal { row, .. } => prop_assert_eq!(row.get() % 2, 0),
                Line::Vertical { top, bottom, .. } => {
                    prop_assert_eq!((top.get() % 2, bottom.get() % 2), (1, 0));
                }
            }
        }
    }

    #[test]
    fn the_bitmap_is_the_union_of_the_segments_and_parallel_segments_never_overlap(
        tree in trees(100, 3),
        alternative in any::<bool>(),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let diagram = layout_with(&store, term, styled(style)).unwrap();
        let limit = PixelLimit::DEFAULT;
        let bitmap = diagram.bitmap(limit).unwrap();
        prop_assert_eq!(bitmap.dimensions(), diagram.dimensions());

        let mut union = Bitmap::new(diagram.dimensions(), limit).unwrap();
        let mut horizontal = Bitmap::new(diagram.dimensions(), limit).unwrap();
        let mut vertical = Bitmap::new(diagram.dimensions(), limit).unwrap();
        for segment in diagram.segments() {
            let layer = match segment.role().orientation() {
                Orientation::Horizontal => &mut horizontal,
                Orientation::Vertical => &mut vertical,
            };
            for (column, row) in covered(segment.line()) {
                prop_assert_eq!(layer.get(column, row), Some(Pixel::Unlit), "{:?} overlaps", segment);
                layer.set(column, row, Pixel::Lit);
                union.set(column, row, Pixel::Lit);
            }
        }
        prop_assert_eq!(&bitmap, &union);
        for (column, row) in diagram.segments().iter().flat_map(|segment| covered(segment.line())) {
            prop_assert_eq!(bitmap.get(column, row), Some(Pixel::Lit));
        }
        // Every segment covers two pixels or more that no other segment of
        // its direction covers, so there are never more segments than
        // pixels: the fact that lets a term be drawn without a limit on
        // its segments.
        let segments = diagram.segments().len() as u64;
        prop_assert!(2 * segments <= horizontal.lit_pixel_count() + vertical.lit_pixel_count());
        prop_assert!(segments <= diagram.dimensions().pixel_count());
    }

    #[test]
    fn sampling_an_enlarged_bitmap_gives_back_the_original(
        tree in trees(60, 2),
        alternative in any::<bool>(),
        factor in 1_u32..=9,
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let diagram = layout_with(&store, term, styled(style)).unwrap();
        let limit = PixelLimit::DEFAULT;
        let original = diagram.bitmap(limit).unwrap();
        let scale = Scale::new(factor).unwrap();
        let enlarged = original.upscaled(scale, limit).unwrap();

        let dimensions = original.dimensions();
        prop_assert_eq!(enlarged.dimensions().width.get(), dimensions.width.get() * factor);
        prop_assert_eq!(enlarged.dimensions().height.get(), dimensions.height.get() * factor);
        prop_assert_eq!(enlarged.lit_pixel_count(), original.lit_pixel_count() * u64::from(factor * factor));

        let mut sampled = Bitmap::new(dimensions, limit).unwrap();
        for row in 0..dimensions.height.get() {
            for column in 0..dimensions.width.get() {
                let sample = enlarged.get(Column::new(column * factor), Row::new(row * factor));
                sampled.set(Column::new(column), Row::new(row), sample.unwrap());
                // And the far corner of the same square agrees.
                let corner = enlarged.get(
                    Column::new(column * factor + factor - 1),
                    Row::new(row * factor + factor - 1),
                );
                prop_assert_eq!(corner, sample);
            }
        }
        prop_assert_eq!(sampled, original);
    }

    #[test]
    fn a_shared_subterm_is_drawn_the_same_wherever_it_stands(
        tree in trees(40, 2),
        alternative in any::<bool>(),
    ) {
        // `t t`: the second copy is the first, moved right by its pitch.
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let part = store.insert_tree(&tree);
        let pair = store.app(part, part);
        let alone = layout_with(&store, part, styled(style)).unwrap();
        let together = layout_with(&store, pair, styled(style)).unwrap();
        let own = together.segments().iter().filter(|segment| segment.node() == pair).count();
        let parts = &together.segments()[own..];
        prop_assert_eq!(parts.len(), 2 * alone.segments().len());
        let (first, second) = parts.split_at(alone.segments().len());
        let pitch = alone.dimensions().width.get() + 1;
        let to_the_right = Position::new(Column::new(pitch), Row::new(0));
        prop_assert_eq!(first, alone.segments());
        for (copy, original) in second.iter().zip(alone.segments()) {
            prop_assert_eq!(copy.line(), original.line().translated(to_the_right));
            prop_assert_eq!((copy.role(), copy.node()), (original.role(), original.node()));
        }
    }
}
