//! Walks a term from the root down and emits its segments.
//!
//! Where a subterm is drawn depends on everything above and to the left of
//! it, so this pass visits every node of the term *as a tree*: its cost is
//! the size of the diagram. The caller has already checked that size against
//! the limits. The walk keeps its own stack, so the depth of the term costs
//! heap, not host stack.

use lambda_term::{Depth, Node, TermId, TermStore};

use super::metrics::{Metrics, MetricsMemo, VARIABLE_STEM};
use super::style::Style;
use crate::geometry::{Column, Line, Role, Row, Segment};

/// A subterm waiting to be drawn, and where.
struct Placement {
    term: TermId,
    /// The left edge of the subterm's picture.
    left: Column,
    /// The right edge of the subterm's picture.
    right: Column,
    /// The number of abstractions around the subterm, counting the invisible
    /// ones that bind the free variables of the whole term.
    level: Depth,
}

/// The levels a vertical line passes through, both ends included. There are
/// none if `first` lies below `last`.
struct Levels {
    first: Depth,
    last: Depth,
}

/// Emits the segments of `root`, whose picture has its left edge in column 0
/// and whose free variables are bound `top_level` levels up.
///
/// The caller guarantees that `memo` holds every subterm of `root`, that
/// `root_metrics` are the metrics of `root` in `style`, that the whole
/// picture fits the coordinate range, and that its segments fit in memory.
pub(super) fn place(
    store: &TermStore,
    root: TermId,
    top_level: Depth,
    style: Style,
    memo: &MetricsMemo,
    root_metrics: Metrics,
) -> Vec<Segment> {
    let segment_count =
        usize::try_from(root_metrics.segments).expect("the segment count was checked");
    let mut segments = Vec::with_capacity(segment_count);
    let left = Column::new(0);
    let right = right_of(left, root_metrics.width() - 1);
    let mut pending = vec![Placement { term: root, left, right, level: top_level }];
    while let Some(Placement { term, left, right, level }) = pending.pop() {
        match store.node(term) {
            Node::Var(index) => {
                let binder = index.level_at(level).expect("the top level binds every variable");
                let levels = Levels {
                    // A binder's line is on the level that is its own de
                    // Bruijn level, and the stem starts just below it.
                    first: Depth::new(binder.get()).inside_binder(),
                    last: match style {
                        Style::Standard => level,
                        Style::Alternative => level.outside_binder(),
                    },
                };
                let column = right_of(left, VARIABLE_STEM);
                segments.extend(stem(Role::VariableStem, term, column, &levels));
            }
            Node::Abs(body) => {
                let line = Line::Horizontal { row: lower_row(level), left, right };
                segments.push(Segment { line, role: Role::AbstractionLine, node: term });
                // An abstraction is exactly as wide as its body.
                pending.push(Placement { term: body, left, right, level: level.inside_binder() });
            }
            Node::App(function, argument) => {
                let function_metrics = memo[&function];
                let argument_metrics = memo[&argument];
                let function_right = right_of(left, function_metrics.width() - 1);
                let argument_left = right_of(left, function_metrics.pitch());
                let function_stem = right_of(left, function_metrics.function_stem);
                let argument_stem = right_of(argument_left, argument_metrics.argument_stem);

                // The lowest level each part reaches, and the lower of the
                // two, which is where the link goes.
                let function_end = below(level, function_metrics.height);
                let argument_end = below(level, argument_metrics.height);
                let link_level = function_end.max(argument_end);
                // In the standard style the stem of a term ends on the
                // lowest level the term reaches, and the function's stem is
                // carried one level past the link. In the alternative style
                // a stem ends one level higher and stops at the link.
                let (function_levels, argument_levels) = match style {
                    Style::Standard => (
                        Levels {
                            first: function_end.inside_binder(),
                            last: link_level.inside_binder(),
                        },
                        Levels { first: argument_end.inside_binder(), last: link_level },
                    ),
                    Style::Alternative => (
                        Levels { first: function_end, last: link_level },
                        Levels { first: argument_end, last: link_level },
                    ),
                };
                let function_extension =
                    stem(Role::FunctionStemExtension, term, function_stem, &function_levels);
                let argument_extension =
                    stem(Role::ArgumentStemExtension, term, argument_stem, &argument_levels);
                segments.extend(function_extension);
                segments.extend(argument_extension);
                let link = Line::Horizontal {
                    row: lower_row(link_level),
                    left: function_stem,
                    right: argument_stem,
                };
                segments.push(Segment { line: link, role: Role::ApplicationLink, node: term });

                // The function is drawn first, so it goes on the stack last.
                pending.push(Placement { term: argument, left: argument_left, right, level });
                pending.push(Placement { term: function, left, right: function_right, level });
            }
        }
    }
    debug_assert_eq!(segments.len(), segment_count, "the metrics predict the segment count");
    segments
}

/// The vertical segment in `column` through both rows of every one of
/// `levels`, or nothing if there are no levels.
fn stem(role: Role, node: TermId, column: Column, levels: &Levels) -> Option<Segment> {
    (levels.first <= levels.last).then(|| {
        let line =
            Line::Vertical { column, top: upper_row(levels.first), bottom: lower_row(levels.last) };
        Segment { line, role, node }
    })
}

/// The upper of the two pixel rows that `level` owns. Level zero has no
/// upper row.
fn upper_row(level: Depth) -> Row {
    Row::new(2 * level.get() - 1)
}

/// The lower of the two pixel rows that `level` owns: the row of an
/// abstraction line or of a link on that level.
fn lower_row(level: Depth) -> Row {
    Row::new(2 * level.get())
}

/// The level `levels` levels below `level`.
fn below(level: Depth, levels: u32) -> Depth {
    Depth::new(level.get() + levels)
}

/// The column `offset` pixels to the right of `column`.
fn right_of(column: Column, offset: u64) -> Column {
    let offset = u32::try_from(offset).expect("the width of the picture was checked");
    Column::new(column.get() + offset)
}

#[cfg(test)]
mod tests {
    use lambda_term::Index;

    use super::*;

    fn level(value: u32) -> Depth {
        Depth::new(value)
    }

    #[test]
    fn a_pending_subterm_is_four_words() {
        assert_eq!(size_of::<Placement>(), 16);
    }

    #[test]
    fn a_level_owns_the_odd_row_above_its_even_row() {
        assert_eq!((upper_row(level(1)), lower_row(level(1))), (Row::new(1), Row::new(2)));
        assert_eq!((upper_row(level(7)), lower_row(level(7))), (Row::new(13), Row::new(14)));
        assert_eq!(lower_row(Depth::ZERO), Row::new(0));
        assert_eq!(below(level(3), 4), level(7));
    }

    #[test]
    fn a_stem_needs_at_least_one_level() {
        let node = TermStore::new().var(Index::ZERO);
        let column = Column::new(5);
        let two_levels = Levels { first: level(2), last: level(3) };
        let expected = Line::Vertical { column, top: Row::new(3), bottom: Row::new(6) };
        let drawn = stem(Role::VariableStem, node, column, &two_levels).map(|stem| stem.line);
        assert_eq!(drawn, Some(expected));
        let no_levels = Levels { first: level(3), last: level(2) };
        assert_eq!(stem(Role::VariableStem, node, column, &no_levels), None);
    }
}
