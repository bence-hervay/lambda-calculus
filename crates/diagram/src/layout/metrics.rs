//! What can be known about the picture of a term without knowing where the
//! term is drawn.
//!
//! The width of a subterm's picture, how far down it reaches, how many
//! segments it consists of and where its stems are relative to its left edge
//! depend on the subterm alone, not on its position. They are therefore
//! computed once per *distinct* subterm, bottom-up, which is linear in the
//! size of the term as a graph. Counts that grow with the size of the tree
//! saturate instead of overflowing, because sharing makes 2⁶⁴ easy to reach.

use lambda_term::traversal::{FoldMemo, Folded, fold};
use lambda_term::{Index, TermId, TermStore};

use super::style::Style;

/// The horizontal distance in pixels between the left edges of neighbouring
/// variables.
pub(super) const VARIABLE_PITCH: u64 = 4;

/// Where the stem of a variable is, in pixels from the left edge of the
/// three columns the variable occupies.
pub(super) const VARIABLE_STEM: u64 = 1;

/// The position-independent facts about the picture of one term.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Metrics {
    /// The number of variable occurrences in the term as a tree. Saturating.
    pub variables: u64,
    /// How many levels below its own the picture of the term reaches.
    pub height: u32,
    /// The number of segments in the picture of the term. Saturating.
    pub segments: u64,
    /// The column, relative to the left edge of the term, of the stem that a
    /// link starts from when the term is the function of an application.
    /// Saturating.
    pub function_stem: u64,
    /// The column, relative to the left edge of the term, of the stem that a
    /// link ends at when the term is the argument of an application.
    /// Saturating.
    pub argument_stem: u64,
}

impl Metrics {
    /// The distance in pixels from the left edge of the term to the left
    /// edge of whatever is drawn to its right. Saturating.
    pub(super) const fn pitch(self) -> u64 {
        self.variables.saturating_mul(VARIABLE_PITCH)
    }

    /// The width of the picture of the term in pixels: one less than its
    /// pitch, because the gap to the right neighbour is not part of it.
    /// Saturating.
    pub(super) const fn width(self) -> u64 {
        self.pitch() - 1
    }
}

/// The metrics of every distinct subterm, keyed by term.
pub(super) type MetricsMemo = FoldMemo<Metrics>;

/// Computes the metrics of `term` and of all its subterms into `memo`.
pub(super) fn measure(
    store: &TermStore,
    term: TermId,
    style: Style,
    memo: &mut MetricsMemo,
) -> Metrics {
    fold(store, term, memo, |_, folded| match folded {
        Folded::Var(index) => Metrics {
            variables: 1,
            height: 0,
            segments: match style {
                Style::Standard => 1,
                // A variable bound by the innermost abstraction ends on that
                // abstraction's line, before it has begun.
                Style::Alternative => u64::from(index != Index::ZERO),
            },
            function_stem: VARIABLE_STEM,
            argument_stem: VARIABLE_STEM,
        },
        Folded::Abs(body) => Metrics {
            height: body.height.saturating_add(1),
            segments: body.segments.saturating_add(1),
            ..body
        },
        Folded::App(function, argument) => {
            let (own_segments, function_stem, argument_stem) = match style {
                Style::Standard => {
                    // The argument's stem needs lengthening only when the
                    // function reaches further down than the argument.
                    let lengthened = u64::from(argument.height < function.height);
                    (2 + lengthened, function.function_stem, function.argument_stem)
                }
                Style::Alternative => (
                    3,
                    function.pitch().saturating_add(argument.argument_stem),
                    function.function_stem,
                ),
            };
            Metrics {
                variables: function.variables.saturating_add(argument.variables),
                height: function.height.max(argument.height).saturating_add(1),
                segments: function
                    .segments
                    .saturating_add(argument.segments)
                    .saturating_add(own_segments),
                function_stem,
                argument_stem,
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use lambda_term::TermTree;

    fn metrics_of(tree: &TermTree, style: Style) -> Metrics {
        let mut store = TermStore::new();
        let term = store.insert_tree(tree);
        measure(&store, term, style, &mut MetricsMemo::default())
    }

    fn var(index: u32) -> TermTree {
        TermTree::var(index)
    }

    fn abs(body: TermTree) -> TermTree {
        TermTree::abs(body)
    }

    fn app(function: TermTree, argument: TermTree) -> TermTree {
        TermTree::app(function, argument)
    }

    #[test]
    fn a_variable_is_three_columns_around_one_stem() {
        for style in Style::ALL {
            let metrics = metrics_of(&var(3), style);
            assert_eq!(metrics.variables, 1);
            assert_eq!(metrics.width(), 3);
            assert_eq!(metrics.pitch(), 4);
            assert_eq!(metrics.height, 0);
            assert_eq!((metrics.function_stem, metrics.argument_stem), (1, 1));
            assert_eq!(metrics.segments, 1);
        }
    }

    #[test]
    fn a_variable_of_the_innermost_binder_has_no_stem_in_the_alternative_style() {
        assert_eq!(metrics_of(&var(0), Style::Standard).segments, 1);
        assert_eq!(metrics_of(&var(0), Style::Alternative).segments, 0);
    }

    #[test]
    fn church_two_is_measured_by_hand() {
        // λ. λ. 1 (1 0)
        let two = abs(abs(app(var(1), app(var(1), var(0)))));
        let standard = metrics_of(&two, Style::Standard);
        assert_eq!(standard.variables, 3);
        assert_eq!(standard.width(), 11);
        assert_eq!(standard.height, 4);
        // Two lines, three stems, two links and two function extensions; no
        // argument is shorter than its function.
        assert_eq!(standard.segments, 9);
        assert_eq!((standard.function_stem, standard.argument_stem), (1, 1));

        let alternative = metrics_of(&two, Style::Alternative);
        assert_eq!(alternative.height, 4);
        // Two lines, two stems (the innermost variable has none), and a link
        // with two extensions for each application.
        assert_eq!(alternative.segments, 10);
        // Entered through the first variable, left through the second.
        assert_eq!((alternative.function_stem, alternative.argument_stem), (5, 1));
    }

    #[test]
    fn the_argument_stem_is_lengthened_only_below_a_taller_function() {
        let taller_function = app(app(var(0), var(0)), var(0));
        let taller_argument = app(var(0), app(var(0), var(0)));
        assert_eq!(metrics_of(&taller_function, Style::Standard).segments, 3 + 2 + 3);
        assert_eq!(metrics_of(&taller_argument, Style::Standard).segments, 3 + 2 + 2);
    }

    #[test]
    fn the_alternative_stems_are_the_inner_ends_of_function_and_argument() {
        // (0 1) (2 3): the function ends in its second variable, the
        // argument starts with its first.
        let term = app(app(var(0), var(1)), app(var(2), var(3)));
        let metrics = metrics_of(&term, Style::Alternative);
        assert_eq!(metrics.argument_stem, 5);
        assert_eq!(metrics.function_stem, 9);
    }

    #[test]
    fn counts_saturate_when_sharing_makes_the_tree_astronomical() {
        let mut store = TermStore::new();
        let mut term = store.var(Index::ZERO);
        for _ in 0..100 {
            term = store.app(term, term);
        }
        for style in Style::ALL {
            let mut memo = MetricsMemo::default();
            let metrics = measure(&store, term, style, &mut memo);
            assert_eq!(memo.len(), 101);
            assert_eq!(metrics.variables, u64::MAX);
            assert_eq!(metrics.segments, u64::MAX);
            assert_eq!(metrics.pitch(), u64::MAX);
            assert_eq!(metrics.width(), u64::MAX - 1);
            assert_eq!(metrics.height, 100);
        }
    }
}
