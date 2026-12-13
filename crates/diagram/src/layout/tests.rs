//! Hand-checked layouts, the limits, and what the worker's work costs.

use std::ops::ControlFlow;

use lambda_term::analysis::measure as measure_term;
use lambda_term::operations::Instantiator;
use lambda_term::testing::{doubled, trees};
use lambda_term::{Depth, Index, Node, TermId, TermStore};
use proptest::prelude::*;

use super::*;
use crate::bitmap::{Bitmap, BitmapError, PixelLimit};
use crate::diagram::{Role, Segment, Style};
use crate::geometry::{Column, Position, Row};
use crate::testing::dimensions;

fn horizontal(role: Role, node: TermId, row: u32, left: u32, right: u32) -> Segment {
    let line = crate::testing::horizontal(row, left, right);
    Segment::new(line, role, node).expect("a role of horizontal lines")
}

fn vertical(role: Role, node: TermId, column: u32, top: u32, bottom: u32) -> Segment {
    let line = crate::testing::vertical(column, top, bottom);
    Segment::new(line, role, node).expect("a role of vertical lines")
}

fn styled(style: Style) -> LayoutOptions {
    LayoutOptions { style, ..LayoutOptions::default() }
}

fn style_of(alternative: bool) -> Style {
    if alternative { Style::Alternative } else { Style::Standard }
}

fn size(diagram: &Diagram) -> (u32, u32) {
    (diagram.dimensions().width.get(), diagram.dimensions().height.get())
}

/// `λ. λ. 1 0 0`: the handles of every node, and the term.
struct Example {
    store: TermStore,
    outer: TermId,
    inner: TermId,
    one: TermId,
    zero: TermId,
    one_zero: TermId,
    whole_body: TermId,
}

fn example() -> Example {
    let mut store = TermStore::new();
    let one = store.var(Index::new(1));
    let zero = store.var(Index::ZERO);
    let one_zero = store.app(one, zero);
    let whole_body = store.app(one_zero, zero);
    let inner = store.abs(whole_body);
    let outer = store.abs(inner);
    Example { store, outer, inner, one, zero, one_zero, whole_body }
}

proptest! {
    #[test]
    fn the_dimensions_of_a_term_are_those_of_its_diagram_and_cost_no_placing(
        tree in trees(40, 2),
        alternative in any::<bool>(),
    ) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let style = style_of(alternative);
        let mut layouter = Layouter::new(style);
        let dimensions = layouter.dimensions(&store, term).unwrap();
        let measured = layouter.metrics();
        prop_assert_eq!((measured.nodes_placed, measured.segments_emitted), (0, 0));
        prop_assert_eq!(Ok(dimensions), layouter.extent(&store, term).dimensions());
        // Asking again costs nothing.
        prop_assert_eq!(layouter.dimensions(&store, term), Ok(dimensions));
        prop_assert_eq!(layouter.metrics(), measured);
        let diagram = layouter.layout(&store, term, SegmentLimit::DEFAULT).unwrap();
        prop_assert_eq!(diagram.dimensions(), dimensions);
    }
}

#[test]
fn a_term_without_a_picture_has_no_dimensions() {
    let mut store = TermStore::new();
    let term = doubled(&mut store, 40);
    for style in Style::ALL {
        let mut layouter = Layouter::new(style);
        let extent = layouter.extent(&store, term);
        assert_eq!(
            layouter.dimensions(&store, term),
            Err(LayoutError::TooLarge { term, extent, style })
        );
    }
}

#[test]
fn the_standard_segments_of_a_small_term_are_as_derived_by_hand() {
    let Example { store, outer, inner, one, zero, one_zero, whole_body } = example();
    let diagram = layout_with(&store, outer, styled(Style::Standard)).unwrap();
    assert_eq!(diagram, layout(&store, outer).unwrap());
    assert_eq!(diagram.style(), Style::Standard);
    assert_eq!(diagram.free_depth(), Depth::ZERO);
    assert_eq!(size(&diagram), (11, 9));
    // ###########  0
    // .#.........  1
    // ###########  2
    // .#...#...#.  3
    // .#####...#.  4
    // .#.......#.  5
    // .#########.  6
    // .#.........  7
    // .#.........  8
    let expected = [
        horizontal(Role::AbstractionLine, outer, 0, 0, 10),
        horizontal(Role::AbstractionLine, inner, 2, 0, 10),
        vertical(Role::FunctionStemExtension, whole_body, 1, 7, 8),
        vertical(Role::ArgumentStemExtension, whole_body, 9, 5, 6),
        horizontal(Role::ApplicationLink, whole_body, 6, 1, 9),
        vertical(Role::FunctionStemExtension, one_zero, 1, 5, 6),
        horizontal(Role::ApplicationLink, one_zero, 4, 1, 5),
        vertical(Role::VariableStem, one, 1, 1, 4),
        vertical(Role::VariableStem, zero, 5, 3, 4),
        vertical(Role::VariableStem, zero, 9, 3, 4),
    ];
    assert_eq!(diagram.segments(), expected);
    assert_eq!(diagram.clone().into_segments(), expected);
}

#[test]
fn the_alternative_segments_of_a_small_term_are_as_derived_by_hand() {
    let Example { store, outer, inner, one, one_zero, whole_body, .. } = example();
    let diagram = layout_with(&store, outer, styled(Style::Alternative)).unwrap();
    assert_eq!(diagram.style(), Style::Alternative);
    assert_eq!(size(&diagram), (11, 7));
    // ###########  0
    // .#.........  1
    // ###########  2
    // .#...#...#.  3
    // .#####...#.  4
    // .....#...#.  5
    // .....#####.  6
    let expected = [
        horizontal(Role::AbstractionLine, outer, 0, 0, 10),
        horizontal(Role::AbstractionLine, inner, 2, 0, 10),
        vertical(Role::FunctionStemExtension, whole_body, 5, 5, 6),
        vertical(Role::ArgumentStemExtension, whole_body, 9, 3, 6),
        horizontal(Role::ApplicationLink, whole_body, 6, 5, 9),
        vertical(Role::FunctionStemExtension, one_zero, 1, 3, 4),
        vertical(Role::ArgumentStemExtension, one_zero, 5, 3, 4),
        horizontal(Role::ApplicationLink, one_zero, 4, 1, 5),
        vertical(Role::VariableStem, one, 1, 1, 2),
    ];
    assert_eq!(diagram.segments(), expected);
}

#[test]
fn free_variables_start_below_the_lines_that_are_not_drawn() {
    // 1 0, which two abstractions would close.
    let mut store = TermStore::new();
    let one = store.var(Index::new(1));
    let zero = store.var(Index::ZERO);
    let open = store.app(one, zero);
    let diagram = layout(&store, open).unwrap();
    assert_eq!(diagram.free_depth(), Depth::new(2));
    assert_eq!(size(&diagram), (7, 7));
    // .......  0  where the outer line would be
    // .#.....  1
    // .#.....  2  where the inner line would be
    // .#...#.  3
    // .#####.  4
    // .#.....  5
    // .#.....  6
    let expected = [
        vertical(Role::FunctionStemExtension, open, 1, 5, 6),
        horizontal(Role::ApplicationLink, open, 4, 1, 5),
        vertical(Role::VariableStem, one, 1, 1, 4),
        vertical(Role::VariableStem, zero, 5, 3, 4),
    ];
    assert_eq!(diagram.segments(), expected);
}

#[test]
fn a_lone_free_variable_has_nothing_to_show_in_the_alternative_style() {
    let mut store = TermStore::new();
    let variable = store.var(Index::ZERO);
    let standard = layout(&store, variable).unwrap();
    assert_eq!(size(&standard), (3, 3));
    assert_eq!(standard.segments(), [vertical(Role::VariableStem, variable, 1, 1, 2)]);
    let alternative = layout_with(&store, variable, styled(Style::Alternative)).unwrap();
    assert_eq!(size(&alternative), (3, 1));
    assert_eq!(alternative.segments(), []);
}

#[test]
fn a_diagram_over_the_segment_limit_is_refused_with_the_size_asked_for() {
    let Example { store, outer, .. } = example();
    for (style, segments, height) in [(Style::Standard, 10, 9), (Style::Alternative, 9, 7)] {
        let enough = LayoutOptions { style, limit: SegmentLimit::segments(segments) };
        assert!(layout_with(&store, outer, enough).is_ok());
        let limit = SegmentLimit::segments(segments - 1);
        let error = layout_with(&store, outer, LayoutOptions { style, limit }).unwrap_err();
        let extent = Extent { width: 11, height, segments };
        assert_eq!(error, LayoutError::TooManySegments { term: outer, extent, limit });
    }
    let nine = LayoutOptions { style: Style::Standard, limit: SegmentLimit::segments(9) };
    assert_eq!(
        layout_with(&store, outer, nine).unwrap_err().to_string(),
        "the diagram consists of 10 segments, more than the limit of 9"
    );
}

#[test]
fn a_tree_exponentially_larger_than_its_graph_is_refused_without_being_walked() {
    let mut store = TermStore::new();
    // 2^40 variables: a trillion stems. Walking them would take hours.
    let term = doubled(&mut store, 40);
    assert_eq!(store.len(), 42);
    for style in Style::ALL {
        let mut layouter = Layouter::new(style);
        let error = layouter.layout(&store, term, SegmentLimit::DEFAULT).unwrap_err();
        // One line; a stem per variable in the standard style; and for each
        // of the 2^40 − 1 applications a link and one or two extensions.
        let segments = match style {
            Style::Standard => 1 + (1 << 40) + 2 * ((1 << 40) - 1),
            Style::Alternative => 1 + 3 * ((1 << 40) - 1),
        };
        let height = match style {
            Style::Standard => 2 * 41 + 1,
            Style::Alternative => 2 * 41 - 1,
        };
        let extent = Extent { width: (1 << 42) - 1, height, segments };
        assert_eq!(
            error,
            LayoutError::TooManySegments { term, extent, limit: SegmentLimit::DEFAULT }
        );
        // Forty-two subterms were measured and not one node was placed.
        let expected = LayoutMetrics { subterms_measured: 42, ..LayoutMetrics::default() };
        assert_eq!(layouter.metrics(), expected);
    }
}

#[test]
fn a_count_beyond_sixty_four_bits_is_reported_saturated() {
    let mut store = TermStore::new();
    // The 22-node graph of the brief, a thousand times over: 2^1000
    // variables in 1002 nodes.
    for doublings in [200, 1000] {
        let term = doubled(&mut store, doublings);
        let mut layouter = Layouter::new(Style::Standard);
        let error = layouter.layout(&store, term, SegmentLimit::DEFAULT).unwrap_err();
        let height = 2 * (u64::from(doublings) + 1) + 1;
        let extent = Extent { width: u64::MAX, height, segments: u64::MAX };
        assert_eq!(
            error,
            LayoutError::TooManySegments { term, extent, limit: SegmentLimit::DEFAULT }
        );
        assert_eq!(layouter.metrics().nodes_placed, 0);
        assert_eq!(
            error.to_string(),
            "the diagram consists of at least 18446744073709551615 segments, \
             more than the limit of 4194304"
        );
        // No limit on segments lets such a diagram through either.
        let unlimited = layouter.layout(&store, term, SegmentLimit::UNLIMITED).unwrap_err();
        assert_eq!(unlimited, LayoutError::TooLarge { term, extent, style: Style::Standard });
    }
}

#[test]
fn a_diagram_wider_than_the_coordinate_range_is_refused_with_its_size() {
    let mut store = TermStore::new();
    // 2^30 variables are 2^32 − 1 pixels wide, the widest picture there is;
    // 2^31 variables are too many. Neither is ever walked: the first is
    // stopped by the segment limit.
    let widest = doubled(&mut store, 30);
    let error = layout(&store, widest).unwrap_err();
    assert!(matches!(error, LayoutError::TooManySegments { .. }));
    assert_eq!(error.extent().width, u64::from(u32::MAX));

    let too_wide = doubled(&mut store, 31);
    for style in Style::ALL {
        let unlimited = LayoutOptions { style, limit: SegmentLimit::UNLIMITED };
        let error = layout_with(&store, too_wide, unlimited).unwrap_err();
        let (height, segments) = match style {
            Style::Standard => (2 * 32 + 1, 1 + (1 << 31) + 2 * ((1 << 31) - 1)),
            Style::Alternative => (2 * 32 - 1, 1 + 3 * ((1 << 31) - 1)),
        };
        let extent = Extent { width: (1 << 33) - 1, height, segments };
        assert_eq!(error, LayoutError::TooLarge { term: too_wide, extent, style });
    }
    let unlimited = LayoutOptions { style: Style::Standard, limit: SegmentLimit::UNLIMITED };
    assert_eq!(
        layout_with(&store, too_wide, unlimited).unwrap_err().to_string(),
        "the diagram is 8589934591 pixels wide and 65 pixels high; the largest diagram of \
         the standard style is 4294967295 pixels wide and 4294967295 pixels high"
    );
}

#[test]
fn the_most_distant_free_variable_gives_the_tallest_picture_there_is() {
    // Index::MAX needs 2^31 − 1 abstractions above the picture: the stem
    // starts in row 1 and ends in the last row a coordinate can name.
    let mut store = TermStore::new();
    let variable = store.var(Index::MAX);
    let standard = layout(&store, variable).unwrap();
    assert_eq!(standard.free_depth(), Depth::MAX);
    assert_eq!(size(&standard), (3, u32::MAX));
    assert_eq!(standard.segments(), [vertical(Role::VariableStem, variable, 1, 1, u32::MAX - 1)]);
    let alternative = layout_with(&store, variable, styled(Style::Alternative)).unwrap();
    assert_eq!(size(&alternative), (3, u32::MAX - 2));
    assert_eq!(
        alternative.segments(),
        [vertical(Role::VariableStem, variable, 1, 1, u32::MAX - 3)]
    );
    // Such a picture is no bitmap, and says so, by either way to a bitmap.
    let refused = BitmapError::TooManyPixels {
        dimensions: dimensions(3, u32::MAX),
        limit: PixelLimit::DEFAULT,
    };
    assert_eq!(standard.bitmap(PixelLimit::DEFAULT).unwrap_err(), refused);
    assert!(matches!(draw(&store, variable), Err(Error::Bitmap(error)) if error == refused));
    assert_eq!(
        refused.to_string(),
        "a bitmap of 3 × 4294967295 pixels, 12884901885 in all, was asked for, \
         more than the limit of 268435456"
    );
}

#[test]
fn a_diagram_deeper_than_binders_nest_is_refused_with_its_size() {
    // One application below the most distant free variable is one band
    // more than there are. In the alternative style its rows would still
    // have numbers; it is the nesting that has run out.
    let mut store = TermStore::new();
    let variable = store.var(Index::MAX);
    let too_deep = store.app(variable, variable);
    for (style, height, segments) in
        [(Style::Standard, 1 << 32 | 1, 4), (Style::Alternative, (1 << 32) - 1, 5)]
    {
        let extent = Extent { width: 7, height, segments };
        let refused = LayoutError::TooLarge { term: too_deep, extent, style };
        assert_eq!(layout_with(&store, too_deep, styled(style)).unwrap_err(), refused);
        let mut layouter = Layouter::new(style);
        let drawn = layouter.draw(&store, too_deep, PixelLimit::UNLIMITED);
        assert!(matches!(drawn, Err(Error::Layout(error)) if error == refused));
        let placed = layouter.place(&store, too_deep, &mut Vec::new());
        assert_eq!(placed.unwrap_err(), refused);
        assert_eq!(layouter.metrics().nodes_placed, 0);
    }
    let alternative = layout_with(&store, too_deep, styled(Style::Alternative)).unwrap_err();
    assert_eq!(
        alternative.to_string(),
        "the diagram is 7 pixels wide and 4294967295 pixels high; the largest diagram of \
         the alternative style is 4294967295 pixels wide and 4294967293 pixels high"
    );
}

#[test]
fn a_shared_subterm_is_drawn_wherever_it_occurs() {
    // (λ. 0) (λ. 0): one node, two pictures.
    let mut store = TermStore::new();
    let variable = store.var(Index::ZERO);
    let identity = store.abs(variable);
    let twice = store.app(identity, identity);
    let diagram = layout(&store, twice).unwrap();
    let lines: Vec<&Segment> =
        diagram.segments().iter().filter(|segment| segment.node() == identity).collect();
    assert_eq!(
        lines,
        [
            &horizontal(Role::AbstractionLine, identity, 0, 0, 2),
            &horizontal(Role::AbstractionLine, identity, 0, 4, 6),
        ]
    );
}

// The worker.

#[test]
fn the_extent_is_known_without_laying_anything_out() {
    let Example { store, outer, one_zero, .. } = example();
    let mut layouter = Layouter::new(Style::Standard);
    assert_eq!(layouter.style(), Style::Standard);
    assert_eq!(layouter.extent(&store, outer), Extent { width: 11, height: 9, segments: 10 });
    // A subterm with free variables: two invisible binders.
    assert_eq!(layouter.extent(&store, one_zero), Extent { width: 7, height: 7, segments: 4 });
    let metrics = layouter.metrics();
    assert_eq!(metrics.subterms_measured, 6);
    assert_eq!((metrics.nodes_placed, metrics.segments_emitted), (0, 0));
    assert_eq!(layouter.remembered_subterms(), 6);

    let mut alternative = Layouter::new(Style::Alternative);
    assert_eq!(alternative.extent(&store, outer), Extent { width: 11, height: 7, segments: 9 });
}

#[test]
fn a_second_layout_of_a_term_measures_nothing() {
    let Example { store, outer, .. } = example();
    let mut layouter = Layouter::new(Style::Standard);
    let first = layouter.layout(&store, outer, SegmentLimit::DEFAULT).unwrap();
    let after_first = layouter.metrics();
    // Six distinct nodes; seven in the tree, because `0` occurs twice.
    assert_eq!(
        after_first,
        LayoutMetrics {
            subterms_measured: 6,
            nodes_placed: 7,
            segments_emitted: 10,
            bitmap_bytes_written: 0,
            frame_steps: 0,
        }
    );
    let second = layouter.layout(&store, outer, SegmentLimit::DEFAULT).unwrap();
    assert_eq!(second, first);
    let after_second = layouter.metrics();
    assert_eq!(after_second.subterms_measured, 6, "everything was known");
    assert_eq!(after_second.nodes_placed, 14);
    assert_eq!(after_second.segments_emitted, 20);
}

#[test]
fn the_next_term_of_a_reduction_costs_what_the_step_created() {
    // (λx. x x x) t for a t of some size: the step copies no node of t,
    // it only builds the three-fold application.
    let mut store = TermStore::new();
    let x = store.var(Index::ZERO);
    let xx = store.app(x, x);
    let xxx = store.app(xx, x);
    let function = store.abs(xxx);
    let mut argument = store.var(Index::new(3));
    for index in 0..50 {
        let variable = store.var(Index::new(index % 5));
        argument = store.app(argument, variable);
        argument = store.abs(argument);
    }
    let redex = store.app(function, argument);

    let mut layouter = Layouter::new(Style::Standard);
    let before = layouter.layout(&store, redex, SegmentLimit::DEFAULT).unwrap();
    let measured_before = layouter.metrics().subterms_measured;
    assert_eq!(measured_before, measure_term(&store, redex).distinct_nodes as u64);

    let nodes_before = store.len();
    let contractum = Instantiator::new().instantiate(&mut store, xxx, argument).unwrap().term;
    let nodes_created = (store.len() - nodes_before) as u64;
    assert!(nodes_created <= 2, "the step built {nodes_created} nodes");

    let after = layouter.layout(&store, contractum, SegmentLimit::DEFAULT).unwrap();
    let measured_by_the_frame = layouter.metrics().subterms_measured - measured_before;
    assert!(measured_by_the_frame <= nodes_created);
    assert!(measured_by_the_frame > 0, "the contractum is a new term");
    assert_ne!(before, after);
    // A worker that starts from nothing measures the whole term again.
    let mut fresh = Layouter::new(Style::Standard);
    assert_eq!(fresh.layout(&store, contractum, SegmentLimit::DEFAULT).unwrap(), after);
    assert!(fresh.metrics().subterms_measured > 100);
}

#[test]
fn a_cleared_worker_has_forgotten_everything_and_lays_out_the_same() {
    let Example { store, outer, one_zero, .. } = example();
    let mut layouter = Layouter::new(Style::Standard);
    let before = layouter.layout(&store, outer, SegmentLimit::DEFAULT).unwrap();
    let metrics = layouter.metrics();
    assert_eq!((metrics.subterms_measured, layouter.remembered_subterms()), (6, 6));

    layouter.clear();
    assert_eq!(layouter.remembered_subterms(), 0);
    assert_eq!(layouter.metrics(), metrics, "clearing is not work, and undoes none");
    assert_eq!(layouter.style(), Style::Standard);

    // A part of the term is measured from nothing: its three subterms.
    assert_eq!(layouter.extent(&store, one_zero), Extent { width: 7, height: 7, segments: 4 });
    assert_eq!(layouter.metrics().subterms_measured, 9);
    assert_eq!(layouter.remembered_subterms(), 3);
    // And the whole is the same diagram as before, for the three that
    // were still missing.
    assert_eq!(layouter.layout(&store, outer, SegmentLimit::DEFAULT).unwrap(), before);
    assert_eq!(layouter.metrics().subterms_measured, 12);
    assert_eq!(layouter.remembered_subterms(), 6);

    // A worker that remembers nothing can be cleared too.
    let mut fresh = Layouter::new(Style::Alternative);
    fresh.clear();
    assert_eq!(fresh.remembered_subterms(), 0);
    assert_eq!(fresh.extent(&store, outer), Extent { width: 11, height: 7, segments: 9 });
}

#[test]
fn a_worker_handed_another_store_starts_again() {
    // The same handles mean different terms in the two stores.
    let mut first = TermStore::new();
    let variable = first.var(Index::ZERO);
    let identity = first.abs(variable);
    let mut second = TermStore::new();
    let other_variable = second.var(Index::new(1));
    let constant = second.abs(other_variable);
    assert_eq!(identity, constant, "the test needs handles that collide");

    let mut layouter = Layouter::new(Style::Standard);
    let in_first = layouter.layout(&first, identity, SegmentLimit::DEFAULT).unwrap();
    let in_second = layouter.layout(&second, constant, SegmentLimit::DEFAULT).unwrap();
    assert_eq!(in_first, layout(&first, identity).unwrap());
    assert_eq!(in_second, layout(&second, constant).unwrap());
    assert_ne!(in_first.dimensions(), in_second.dimensions());
    assert_eq!(layouter.metrics().subterms_measured, 4);
    assert_eq!(layouter.remembered_subterms(), 2);
}

#[test]
fn a_worker_handed_a_clone_that_went_its_own_way_starts_again() {
    let mut original = TermStore::new();
    let variable = original.var(Index::ZERO);
    let mut layouter = Layouter::new(Style::Standard);
    layouter.layout(&original, variable, SegmentLimit::DEFAULT).unwrap();

    // The next handle is given to different terms in the two stores.
    let mut clone = original.clone();
    let in_original = original.abs(variable);
    let in_clone = clone.app(variable, variable);
    assert_eq!(in_original, in_clone, "the test needs handles that collide");

    let abstraction = layouter.layout(&original, in_original, SegmentLimit::DEFAULT).unwrap();
    let application = layouter.layout(&clone, in_clone, SegmentLimit::DEFAULT).unwrap();
    assert_eq!(abstraction, layout(&original, in_original).unwrap());
    assert_eq!(application, layout(&clone, in_clone).unwrap());
    assert_eq!(size(&abstraction), (3, 3));
    assert_eq!(size(&application), (7, 5));
}

#[test]
fn a_consumer_receives_every_segment_or_stops_placement() {
    let Example { store, outer, .. } = example();
    let whole = layout(&store, outer).unwrap();
    let mut layouter = Layouter::new(Style::Standard);

    let mut collected = Vec::new();
    let flow = layouter.place(&store, outer, &mut collected).unwrap();
    assert!(flow.is_continue());
    assert_eq!(collected, whole.segments());

    // Stopping at the first link: the two lines and three more.
    let mut seen = Vec::new();
    let mut until_the_link = |segment: Segment| {
        seen.push(segment);
        match segment.role() {
            Role::ApplicationLink => ControlFlow::Break(segment.node()),
            _ => ControlFlow::Continue(()),
        }
    };
    let before = layouter.metrics();
    let flow = layouter.place(&store, outer, &mut until_the_link).unwrap();
    assert_eq!(flow, ControlFlow::Break(whole.segments()[4].node()));
    assert_eq!(seen, whole.segments()[..5]);
    let after = layouter.metrics();
    assert_eq!(after.segments_emitted - before.segments_emitted, 5);
    assert_eq!(after.nodes_placed - before.nodes_placed, 3);

    // The worker is as good as new after a stop.
    let mut again = Vec::new();
    assert!(layouter.place(&store, outer, &mut again).unwrap().is_continue());
    assert_eq!(again, whole.segments());
}

#[test]
fn drawing_directly_gives_the_bitmap_of_the_diagram() {
    let Example { store, outer, .. } = example();
    for style in Style::ALL {
        let diagram = layout_with(&store, outer, styled(style)).unwrap();
        let expected = diagram.bitmap(PixelLimit::DEFAULT).unwrap();
        let options = DrawOptions { style, ..DrawOptions::default() };
        assert_eq!(draw_with(&store, outer, options).unwrap(), expected);
        let mut layouter = Layouter::new(style);
        assert_eq!(layouter.draw(&store, outer, PixelLimit::DEFAULT).unwrap(), expected);
        let metrics = layouter.metrics();
        assert_eq!(metrics.segments_emitted, diagram.segments().len() as u64);
        assert_eq!(metrics.nodes_placed, 7);
        assert!(metrics.bitmap_bytes_written > 0);
    }
    assert_eq!(draw(&store, outer).unwrap().to_string().lines().next(), Some("###########"));
}

#[test]
fn drawing_directly_is_held_to_the_pixel_limit_and_to_nothing_else() {
    let Example { store, outer, .. } = example();
    let mut layouter = Layouter::new(Style::Standard);
    assert!(layouter.draw(&store, outer, PixelLimit::pixels(99)).is_ok());
    let placed = layouter.metrics().nodes_placed;
    let limit = PixelLimit::pixels(98);
    let error = layouter.draw(&store, outer, limit).unwrap_err();
    let refused = BitmapError::TooManyPixels { dimensions: dimensions(11, 9), limit };
    assert!(matches!(error, Error::Bitmap(inner) if inner == refused));
    assert_eq!(layouter.metrics().nodes_placed, placed, "a refused term places nothing");

    // 2^20 variables are 3 · 2^20 − 1 segments: more than a limit of a
    // million would let into a list, and no trouble for a bitmap.
    let mut store = TermStore::new();
    let term = doubled(&mut store, 20);
    let small_limit =
        LayoutOptions { limit: SegmentLimit::segments(1 << 20), ..styled(Style::Standard) };
    assert!(layout_with(&store, term, small_limit).is_err());
    let bitmap = draw(&store, term).unwrap();
    assert_eq!(bitmap.dimensions(), dimensions((1 << 22) - 1, 43));
}

#[test]
fn a_canvas_takes_a_diagram_where_it_is_put() {
    let Example { store, outer, one_zero, .. } = example();
    let mut layouter = Layouter::new(Style::Standard);
    let whole = layouter.draw(&store, outer, PixelLimit::DEFAULT).unwrap();
    let part = layouter.draw(&store, one_zero, PixelLimit::DEFAULT).unwrap();

    let mut canvas = Bitmap::new(dimensions(20, 12), PixelLimit::DEFAULT).unwrap();
    let origin = Position::new(Column::new(2), Row::new(1));
    layouter.draw_onto(&store, outer, &mut canvas, origin).unwrap();
    let beside = Position::new(Column::new(13), Row::new(5));
    layouter.draw_onto(&store, one_zero, &mut canvas, beside).unwrap();
    // A pixel of a picture whose corner is at the given place of the canvas.
    let moved = |picture: &Bitmap, left: u32, top: u32, column: u32, row: u32| {
        let column = Column::new(column.checked_sub(left)?);
        picture.get(column, Row::new(row.checked_sub(top)?))
    };
    for row in 0..12 {
        for column in 0..20 {
            let in_whole = moved(&whole, 2, 1, column, row);
            let in_part = moved(&part, 13, 5, column, row);
            let expected = [in_whole, in_part].iter().flatten().any(|pixel| pixel.is_lit());
            let got = canvas.get(Column::new(column), Row::new(row)).unwrap();
            assert_eq!(got.is_lit(), expected, "column {column} of row {row}");
        }
    }

    // What does not fit is refused before a pixel changes.
    let untouched = canvas.clone();
    let too_far = Position::new(Column::new(10), Row::new(1));
    let error = layouter.draw_onto(&store, outer, &mut canvas, too_far).unwrap_err();
    let refused = BitmapError::DoesNotFit {
        picture: dimensions(11, 9),
        origin: too_far,
        canvas: dimensions(20, 12),
    };
    assert!(matches!(error, Error::Bitmap(inner) if inner == refused));
    assert_eq!(canvas, untouched);
}

proptest! {
    /// The first pass predicts exactly what the second emits, which is what
    /// lets the limit be checked before any segment exists.
    #[test]
    fn the_extent_predicts_the_diagram(tree in trees(80, 3), alternative in any::<bool>()) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let mut layouter = Layouter::new(style);
        let extent = layouter.extent(&store, term);
        let diagram = layouter.layout(&store, term, SegmentLimit::DEFAULT).unwrap();
        prop_assert_eq!(diagram.segments().len() as u64, extent.segments);
        prop_assert_eq!(u64::from(diagram.dimensions().width.get()), extent.width);
        prop_assert_eq!(u64::from(diagram.dimensions().height.get()), extent.height);
        prop_assert_eq!(diagram.dimensions().pixel_count(), extent.pixel_count());

        let exact = SegmentLimit::segments(extent.segments);
        prop_assert!(layouter.layout(&store, term, exact).is_ok());
        if let Some(one_less) = extent.segments.checked_sub(1) {
            let limit = SegmentLimit::segments(one_less);
            let error = layouter.layout(&store, term, limit).unwrap_err();
            prop_assert_eq!(error, LayoutError::TooManySegments { term, extent, limit });
        }
    }

    /// What the worker counts is what the term is made of.
    #[test]
    fn the_metrics_count_the_nodes_of_the_graph_and_of_the_tree(
        tree in trees(80, 3),
        alternative in any::<bool>(),
    ) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let sizes = measure_term(&store, term);
        let mut layouter = Layouter::new(style_of(alternative));
        let diagram = layouter.layout(&store, term, SegmentLimit::DEFAULT).unwrap();
        let metrics = layouter.metrics();
        prop_assert_eq!(metrics.subterms_measured, sizes.distinct_nodes as u64);
        prop_assert_eq!(metrics.nodes_placed, sizes.tree_nodes);
        prop_assert_eq!(metrics.segments_emitted, diagram.segments().len() as u64);
        prop_assert!(metrics.nodes_placed <= metrics.segments_emitted + 1);
        prop_assert_eq!(layouter.remembered_subterms(), sizes.distinct_nodes);
    }

    /// Clearing a worker between two terms changes no picture: the second
    /// is the one a new worker draws, and only its subterms are remembered.
    #[test]
    fn clearing_between_terms_changes_no_picture(
        first in trees(60, 3),
        second in trees(60, 3),
        alternative in any::<bool>(),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let first = store.insert_tree(&first);
        let second = store.insert_tree(&second);
        let mut layouter = Layouter::new(style);
        layouter.draw(&store, first, PixelLimit::DEFAULT).unwrap();
        let measured_before = layouter.metrics().subterms_measured;

        layouter.clear();
        let picture = layouter.draw(&store, second, PixelLimit::DEFAULT).unwrap();
        let expected = Layouter::new(style).draw(&store, second, PixelLimit::DEFAULT).unwrap();
        prop_assert_eq!(picture, expected);
        let distinct = measure_term(&store, second).distinct_nodes;
        prop_assert_eq!(layouter.remembered_subterms(), distinct);
        prop_assert_eq!(layouter.metrics().subterms_measured, measured_before + distinct as u64);
    }

    /// A diagram never has more segments than its picture has pixels, which
    /// is why drawing directly needs no limit on segments.
    #[test]
    fn a_diagram_has_no_more_segments_than_pixels(
        tree in trees(120, 3),
        alternative in any::<bool>(),
    ) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let extent = Layouter::new(style_of(alternative)).extent(&store, term);
        prop_assert!(extent.segments <= extent.pixel_count(), "{}", extent);
    }

    /// The direct path and the path through the list of segments draw the
    /// same pixels, and the worker's drawing stays within its bound.
    #[test]
    fn drawing_directly_agrees_with_drawing_the_diagram(
        tree in trees(100, 3),
        alternative in any::<bool>(),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let diagram = layout_with(&store, term, styled(style)).unwrap();
        let expected = diagram.bitmap(PixelLimit::DEFAULT).unwrap();
        let mut layouter = Layouter::new(style);
        let direct = layouter.draw(&store, term, PixelLimit::DEFAULT).unwrap();
        prop_assert_eq!(&direct, &expected);

        let metrics = layouter.metrics();
        let bound = 2 * metrics.segments_emitted + 9 * direct.lit_pixel_count().div_ceil(8);
        prop_assert!(metrics.bitmap_bytes_written <= bound);

        // Drawn into a canvas at an origin, it is the same picture moved.
        let size = expected.dimensions();
        let canvas_size = dimensions(size.width.get() + 9, size.height.get() + 4);
        let mut canvas = Bitmap::new(canvas_size, PixelLimit::DEFAULT).unwrap();
        let origin = Position::new(Column::new(7), Row::new(3));
        layouter.draw_onto(&store, term, &mut canvas, origin).unwrap();
        prop_assert_eq!(canvas.lit_pixel_count(), expected.lit_pixel_count());
        for row in 0..size.height.get() {
            for column in 0..size.width.get() {
                prop_assert_eq!(
                    canvas.get(Column::new(column + 7), Row::new(row + 3)),
                    expected.get(Column::new(column), Row::new(row))
                );
            }
        }
    }

    /// Whatever the term, the tree is the same picture as its closure with
    /// the outer lines taken away.
    #[test]
    fn an_open_term_is_its_closure_without_the_outer_lines(
        tree in trees(80, 3),
        alternative in any::<bool>(),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let open = store.insert_tree(&tree);
        let free_depth = store.free_depth(open);
        let closure = store.abs_many(free_depth.get(), open);
        let open_diagram = layout_with(&store, open, styled(style)).unwrap();
        let closed_diagram = layout_with(&store, closure, styled(style)).unwrap();

        prop_assert_eq!(open_diagram.free_depth(), free_depth);
        prop_assert_eq!(closed_diagram.free_depth(), Depth::ZERO);
        prop_assert_eq!(open_diagram.dimensions(), closed_diagram.dimensions());
        let (outer_lines, rest) = closed_diagram.segments().split_at(free_depth.get() as usize);
        prop_assert_eq!(rest, open_diagram.segments());
        let right = open_diagram.dimensions().width.last_column().expect("a variable");
        for (band, line) in (0..).zip(outer_lines) {
            prop_assert_eq!(line.role(), Role::AbstractionLine);
            prop_assert_eq!(line.line(), crate::testing::horizontal(2 * band, 0, right.get()));
        }
    }

    /// The order a consumer may rely on: the segments of one occurrence of
    /// a subterm are consecutive, a node's own before those of its
    /// subterms, the function's before the argument's.
    #[test]
    fn the_segments_of_a_subterm_occurrence_are_consecutive(
        tree in trees(60, 3),
        alternative in any::<bool>(),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let mut layouter = Layouter::new(style);
        let segments = layouter.layout(&store, term, SegmentLimit::DEFAULT).unwrap().into_segments();
        // Read the term as placement does, with a stack of what is still
        // to come, and take each node's own segments off the front.
        let mut position = 0;
        let mut pending = vec![term];
        while let Some(subterm) = pending.pop() {
            let subterms: Vec<TermId> = match store.node(subterm) {
                Node::Var(_) => Vec::new(),
                Node::Abs(body) => vec![body],
                Node::App(function, argument) => vec![function, argument],
            };
            let mut own = layouter.extent(&store, subterm).segments;
            for &part in &subterms {
                own -= layouter.extent(&store, part).segments;
            }
            for _ in 0..own {
                prop_assert_eq!(segments[position].node(), subterm, "segment {}", position);
                position += 1;
            }
            // Everything of the function is listed before anything of the
            // argument, so the argument waits below it.
            pending.extend(subterms.into_iter().rev());
        }
        prop_assert_eq!(position, segments.len());
    }
}

proptest! {
    /// Every lit pixel of a diagram is accounted for by exactly one
    /// segment, and nothing else is: what the reduced renderer counts is
    /// the bitmap.
    #[test]
    fn the_exclusive_pixels_of_the_segments_are_the_lit_pixels_each_once(
        tree in trees(120, 4),
        alternative in any::<bool>(),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let diagram = Layouter::new(style).layout(&store, term, SegmentLimit::DEFAULT).unwrap();
        let bitmap = diagram.bitmap(PixelLimit::DEFAULT).unwrap();
        let size = diagram.dimensions();
        let (width, height) = (size.width.get(), size.height.get());
        let mut counts = vec![0_u32; (width * height) as usize];
        let mut total = 0;
        for &segment in diagram.segments() {
            let owned = exclusive::exclusive(segment, style, diagram.free_depth());
            total += owned.pixel_count();
            for row in 0..height {
                for column in 0..width {
                    if owned.contains(Column::new(column), Row::new(row)) {
                        counts[(row * width + column) as usize] += 1;
                    }
                }
            }
        }
        for row in 0..height {
            for column in 0..width {
                let lit = bitmap.get(Column::new(column), Row::new(row)).unwrap().is_lit();
                let count = counts[(row * width + column) as usize];
                prop_assert_eq!(count, u32::from(lit), "column {} row {}", column, row);
            }
        }
        prop_assert_eq!(total, bitmap.lit_pixel_count());
    }
}
