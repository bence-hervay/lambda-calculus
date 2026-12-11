//! Hand-checked layouts, the limits, and the agreement of the two passes.

use lambda_term::testing::trees;
use lambda_term::{Depth, Index, TermId, TermStore};
use proptest::prelude::*;

use super::*;
use crate::geometry::{Column, Line, Role, Row, Segment};

fn horizontal(role: Role, node: TermId, row: u32, left: u32, right: u32) -> Segment {
    let line =
        Line::Horizontal { row: Row::new(row), left: Column::new(left), right: Column::new(right) };
    Segment { line, role, node }
}

fn vertical(role: Role, node: TermId, column: u32, top: u32, bottom: u32) -> Segment {
    let line = Line::Vertical {
        column: Column::new(column),
        top: Row::new(top),
        bottom: Row::new(bottom),
    };
    Segment { line, role, node }
}

fn styled(style: Style) -> Options {
    Options { style, ..Options::default() }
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

#[test]
fn the_standard_segments_of_a_small_term_are_as_derived_by_hand() {
    let Example { store, outer, inner, one, zero, one_zero, whole_body } = example();
    let diagram = layout(&store, outer, &styled(Style::Standard)).unwrap();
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
    let diagram = layout(&store, outer, &styled(Style::Alternative)).unwrap();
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
    let diagram = layout(&store, open, &styled(Style::Standard)).unwrap();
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
    let standard = layout(&store, variable, &styled(Style::Standard)).unwrap();
    assert_eq!(size(&standard), (3, 3));
    assert_eq!(standard.segments(), [vertical(Role::VariableStem, variable, 1, 1, 2)]);
    let alternative = layout(&store, variable, &styled(Style::Alternative)).unwrap();
    assert_eq!(size(&alternative), (3, 1));
    assert_eq!(alternative.segments(), []);
}

/// A term whose tree has 2^`doublings` variables and whose graph has
/// `doublings + 2` nodes: `λ. t` with `t = 0` doubled by `t ↦ t t`.
fn doubled(store: &mut TermStore, doublings: u32) -> TermId {
    let mut term = store.var(Index::ZERO);
    for _ in 0..doublings {
        term = store.app(term, term);
    }
    store.abs(term)
}

#[test]
fn a_diagram_over_the_segment_limit_is_refused_with_the_count_asked_for() {
    let Example { store, outer, .. } = example();
    for (style, segments) in [(Style::Standard, 10), (Style::Alternative, 9)] {
        let limits = Limits { maximum_segments: segments, ..Limits::default() };
        assert!(layout(&store, outer, &Options { style, limits }).is_ok());
        let limits = Limits { maximum_segments: segments - 1, ..Limits::default() };
        let error = layout(&store, outer, &Options { style, limits }).unwrap_err();
        let expected = LayoutError::TooManySegments { term: outer, segments, limit: segments - 1 };
        assert_eq!(error, expected);
    }
    let limits = Limits { maximum_segments: 9, ..Limits::default() };
    let error = layout(&store, outer, &Options { style: Style::Standard, limits }).unwrap_err();
    assert_eq!(
        error.to_string(),
        format!("the diagram of term {outer:?} consists of 10 segments, more than the limit of 9")
    );
}

#[test]
fn a_tree_exponentially_larger_than_its_graph_is_refused_without_being_walked() {
    let mut store = TermStore::new();
    // 2^40 variables: a trillion stems. Walking them would take hours.
    let term = doubled(&mut store, 40);
    assert_eq!(store.len(), 42);
    for style in Style::ALL {
        let started = std::time::Instant::now();
        let error = layout(&store, term, &styled(style)).unwrap_err();
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        // One line; a stem per variable in the standard style; and for each
        // of the 2^40 − 1 applications a link and one or two extensions.
        let segments = match style {
            Style::Standard => 1 + (1 << 40) + 2 * ((1 << 40) - 1),
            Style::Alternative => 1 + 3 * ((1 << 40) - 1),
        };
        assert_eq!(
            error,
            LayoutError::TooManySegments {
                term,
                segments,
                limit: Limits::DEFAULT_MAXIMUM_SEGMENTS
            }
        );
    }
}

#[test]
fn a_count_beyond_sixty_four_bits_is_reported_saturated() {
    let mut store = TermStore::new();
    let term = doubled(&mut store, 200);
    let error = layout(&store, term, &Options::default()).unwrap_err();
    assert_eq!(
        error,
        LayoutError::TooManySegments {
            term,
            segments: u64::MAX,
            limit: Limits::DEFAULT_MAXIMUM_SEGMENTS
        }
    );
}

#[test]
fn a_diagram_wider_than_the_coordinate_range_is_refused_with_its_size() {
    let mut store = TermStore::new();
    // 2^30 variables are 2^32 − 1 pixels wide, the widest picture there is;
    // 2^31 variables are too many. Neither is ever walked: the first is
    // stopped by the segment limit.
    let unlimited = Limits { maximum_segments: u64::MAX, ..Limits::default() };
    let widest = doubled(&mut store, 30);
    let error = layout(&store, widest, &Options::default()).unwrap_err();
    assert!(matches!(error, LayoutError::TooManySegments { .. }));

    let too_wide = doubled(&mut store, 31);
    for style in Style::ALL {
        let error = layout(&store, too_wide, &Options { style, limits: unlimited }).unwrap_err();
        let height = match style {
            Style::Standard => 2 * 32 + 1,
            Style::Alternative => 2 * 32 - 1,
        };
        let expected = LayoutError::TooLarge { term: too_wide, width: (1 << 33) - 1, height };
        assert_eq!(error, expected);
    }
    let error = layout(&store, too_wide, &Options { style: Style::Standard, limits: unlimited });
    assert_eq!(
        error.unwrap_err().to_string(),
        format!(
            "the diagram of term {too_wide:?} is 8589934591 pixels wide and 65 pixels high, \
             more than coordinates can express"
        )
    );
}

#[test]
fn the_most_distant_free_variable_gives_the_tallest_picture_there_is() {
    // Index::MAX needs 2^31 − 1 abstractions above the picture: the stem
    // starts in row 1 and ends in the last row a coordinate can name.
    let mut store = TermStore::new();
    let variable = store.var(Index::MAX);
    let standard = layout(&store, variable, &styled(Style::Standard)).unwrap();
    assert_eq!(standard.free_depth(), Depth::MAX);
    assert_eq!(size(&standard), (3, u32::MAX));
    assert_eq!(standard.segments(), [vertical(Role::VariableStem, variable, 1, 1, u32::MAX - 1)]);
    let alternative = layout(&store, variable, &styled(Style::Alternative)).unwrap();
    assert_eq!(size(&alternative), (3, u32::MAX - 2));
    assert_eq!(
        alternative.segments(),
        [vertical(Role::VariableStem, variable, 1, 1, u32::MAX - 3)]
    );
    // Such a picture is no bitmap, and says so.
    let error = standard.bitmap(&Limits::default()).unwrap_err();
    assert_eq!(
        error.to_string(),
        "a bitmap of 3 × 4294967295 pixels, 12884901885 in all, was asked for, \
         more than the limit of 268435456"
    );
}

#[test]
fn a_diagram_deeper_than_the_deepest_level_is_refused_with_its_size() {
    // One application below the most distant free variable is one level
    // more than there are.
    let mut store = TermStore::new();
    let variable = store.var(Index::MAX);
    let too_deep = store.app(variable, variable);
    for (style, height) in [(Style::Standard, 1 << 32 | 1), (Style::Alternative, (1 << 32) - 1)] {
        let error = layout(&store, too_deep, &styled(style)).unwrap_err();
        assert_eq!(error, LayoutError::TooLarge { term: too_deep, width: 7, height });
    }
}

#[test]
fn a_shared_subterm_is_drawn_wherever_it_occurs() {
    // (λ. 0) (λ. 0): one node, two pictures.
    let mut store = TermStore::new();
    let variable = store.var(Index::ZERO);
    let identity = store.abs(variable);
    let twice = store.app(identity, identity);
    let diagram = layout(&store, twice, &Options::default()).unwrap();
    let lines: Vec<&Segment> =
        diagram.segments().iter().filter(|segment| segment.node == identity).collect();
    assert_eq!(
        lines,
        [
            &horizontal(Role::AbstractionLine, identity, 0, 0, 2),
            &horizontal(Role::AbstractionLine, identity, 0, 4, 6),
        ]
    );
}

proptest! {
    /// The first pass predicts exactly what the second emits, which is what
    /// lets the limit be checked before any segment exists.
    #[test]
    fn the_metrics_predict_the_segments(tree in trees(80, 3), alternative in any::<bool>()) {
        let style = if alternative { Style::Alternative } else { Style::Standard };
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let metrics = measure(&store, term, style, &mut MetricsMemo::default());
        let diagram = layout(&store, term, &styled(style)).unwrap();
        prop_assert_eq!(diagram.segments().len() as u64, metrics.segments);
        prop_assert_eq!(u64::from(diagram.dimensions().width.get()), metrics.width());

        let exact = Limits { maximum_segments: metrics.segments, ..Limits::default() };
        let at_the_limit = layout(&store, term, &Options { style, limits: exact });
        prop_assert!(at_the_limit.is_ok());
        if let Some(one_less) = metrics.segments.checked_sub(1) {
            let short = Limits { maximum_segments: one_less, ..Limits::default() };
            let error = layout(&store, term, &Options { style, limits: short }).unwrap_err();
            let expected =
                LayoutError::TooManySegments { term, segments: metrics.segments, limit: one_less };
            prop_assert_eq!(error, expected);
        }
    }

    /// Whatever the term, the tree is the same picture as its closure with
    /// the outer lines taken away.
    #[test]
    fn an_open_term_is_its_closure_without_the_outer_lines(
        tree in trees(80, 3),
        alternative in any::<bool>(),
    ) {
        let style = if alternative { Style::Alternative } else { Style::Standard };
        let mut store = TermStore::new();
        let open = store.insert_tree(&tree);
        let free_depth = store.free_depth(open);
        let closure = store.abs_many(free_depth.get(), open);
        let open_diagram = layout(&store, open, &styled(style)).unwrap();
        let closed_diagram = layout(&store, closure, &styled(style)).unwrap();

        prop_assert_eq!(open_diagram.free_depth(), free_depth);
        prop_assert_eq!(closed_diagram.free_depth(), Depth::ZERO);
        prop_assert_eq!(open_diagram.dimensions(), closed_diagram.dimensions());
        let (outer_lines, rest) = closed_diagram.segments().split_at(free_depth.get() as usize);
        prop_assert_eq!(rest, open_diagram.segments());
        for (level, line) in (0..).zip(outer_lines) {
            prop_assert_eq!(line.role, Role::AbstractionLine);
            let right = Column::new(open_diagram.dimensions().width.get() - 1);
            let across = Line::Horizontal { row: Row::new(2 * level), left: Column::new(0), right };
            prop_assert_eq!(line.line, across);
        }
    }
}
