//! What can be known about the picture of a term without knowing where the
//! term is drawn.
//!
//! The width of a subterm's picture, how far down it reaches, how many
//! segments it consists of and where its stems are relative to its left edge
//! depend on the subterm alone, not on its position. They are therefore
//! computed once per *distinct* subterm, bottom-up: one step for every node
//! of the term as a graph, however large its tree.
//!
//! Which facts each part of the crate needs:
//!
//! | fact                             | needed for                              |
//! |----------------------------------|-----------------------------------------|
//! | `variables`                      | the width of the diagram; where an argument starts |
//! | `height`                         | the height of the diagram; where a link goes |
//! | `segments`                       | the size of the diagram, before it is built |
//! | `function_stem`, `argument_stem` | the ends of a link in the alternative style; in the standard style both are always column 1 |
//!
//! # Two widths of count
//!
//! A picture is at most `u32::MAX` columns wide, so a term that can be
//! drawn has fewer than 2³⁰ variables, and a list of 2³² segments would
//! take 80 gigabytes. The record kept for every subterm, a [`Footprint`],
//! therefore counts in 32 bits: five numbers, twenty bytes. Sharing makes
//! far larger counts easy to reach, though, and a refusal has to say how
//! large the diagram would have been. So a count that reaches `u32::MAX`
//! *saturates*, which marks the subterm as too large, and the true counts
//! of such a subterm, as far as 64 bits go, are kept beside the footprints
//! as its [`Size`]. Only the subterms of a diagram that could never be
//! built have one; for all others the footprint is exact.

use std::ops::Index as IndexOperator;

use lambda_term::traversal::{Folded, tabulate};
use lambda_term::{Index, Node, TermId, TermStore, TermTable};

use crate::diagram::Style;

/// The horizontal distance in pixels between the left edges of neighbouring
/// variables.
pub(super) const VARIABLE_PITCH: u32 = 4;

/// Where the stem of a variable is, in pixels from the left edge of the
/// three columns the variable occupies.
pub(super) const VARIABLE_STEM: u32 = 1;

/// The position-independent facts about the picture of one term.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Footprint {
    /// The number of variable occurrences in the term as a tree.
    /// Saturating: `u32::MAX` stands for that many or more.
    pub variables: u32,
    /// The number of segments in the picture of the term. Saturating
    /// likewise.
    pub segments: u32,
    /// How many bands below its own the picture of the term reaches.
    pub height: u32,
    /// The column, relative to the left edge of the term, of the stem that a
    /// link starts from when the term is the function of an application.
    /// Saturating, which only a picture too wide to be drawn reaches.
    pub function_stem: u32,
    /// The column, relative to the left edge of the term, of the stem that a
    /// link ends at when the term is the argument of an application.
    /// Saturating likewise.
    pub argument_stem: u32,
}

/// How large the picture of a term is, in counts wide enough for any
/// diagram that sharing produces in practice.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Size {
    /// The number of variable occurrences in the term as a tree.
    /// Saturating: `u64::MAX` stands for that many or more.
    pub variables: u64,
    /// The number of segments in the picture of the term. Saturating
    /// likewise.
    pub segments: u64,
    /// How many bands below its own the picture of the term reaches.
    pub height: u32,
}

impl Footprint {
    /// The size of the picture, if the counts of the footprint are exact:
    /// if neither has reached the end of its 32 bits.
    pub(super) const fn size(self) -> Option<Size> {
        if self.variables == u32::MAX || self.segments == u32::MAX {
            return None;
        }
        Some(Size {
            variables: self.variables as u64,
            segments: self.segments as u64,
            height: self.height,
        })
    }

    /// The distance in pixels from the left edge of the term to the left
    /// edge of whatever is drawn to its right.
    pub(super) const fn pitch(self) -> u64 {
        self.variables as u64 * VARIABLE_PITCH as u64
    }

    /// The [pitch](Self::pitch) as a number of columns, for a term that is
    /// part of a picture known to fit the coordinate range and has
    /// something to its right.
    pub(super) fn pitch_in_picture(self) -> u32 {
        u32::try_from(self.pitch()).expect("the width of the picture was checked")
    }
}

impl Size {
    /// The distance in pixels from the left edge of the term to the left
    /// edge of whatever is drawn to its right. Saturating.
    pub(super) const fn pitch(self) -> u64 {
        self.variables.saturating_mul(VARIABLE_PITCH as u64)
    }
}

/// The number of segments an application draws itself, besides those of
/// its two parts.
fn application_segments(style: Style, function: Footprint, argument: Footprint) -> u32 {
    match style {
        // The link and the function's stem below it; the argument's stem
        // needs lengthening only when the function reaches further down
        // than the argument.
        Style::Standard => 2 + u32::from(argument.height < function.height),
        // The link, and both stems lengthened down to it.
        Style::Alternative => 3,
    }
}

/// What a worker has learnt about the subterms it has met: the footprint of
/// each, by term, and the size of those too large for a footprint to count.
#[derive(Clone, Debug)]
pub(super) struct Footprints {
    footprints: TermTable<Footprint>,
    /// The sizes of the terms whose footprints have a saturated count.
    sizes: TermTable<Size>,
}

impl Footprints {
    /// Nothing learnt yet.
    pub(super) const fn new() -> Self {
        Self { footprints: TermTable::new(), sizes: TermTable::new() }
    }

    /// The number of subterms with a footprint.
    pub(super) fn len(&self) -> usize {
        self.footprints.len()
    }

    /// Forgets every footprint and keeps the memory they took.
    pub(super) fn clear(&mut self) {
        self.footprints.clear();
        self.sizes.clear();
    }

    /// The number of subterms too large for their footprint to count.
    #[cfg(test)]
    pub(super) fn oversized(&self) -> usize {
        self.sizes.len()
    }

    /// Computes the footprint of `term` and of every subterm of it that is
    /// not known yet, counts those in `measured`, and returns the size of
    /// the picture of `term`.
    pub(super) fn measure(
        &mut self,
        store: &TermStore,
        term: TermId,
        style: Style,
        measured: &mut u64,
    ) -> Size {
        let Self { footprints, sizes } = self;
        // The footprints are attached by the walk; the two tables are about
        // the same store or about none.
        sizes.attach(store);
        let footprint = tabulate(store, term, footprints, |term, folded| {
            *measured += 1;
            let footprint = match folded {
                Folded::Var(index) => Footprint {
                    variables: 1,
                    height: 0,
                    segments: match style {
                        Style::Standard => 1,
                        // A variable bound by the innermost abstraction
                        // ends on that abstraction's line, before it has
                        // begun.
                        Style::Alternative => u32::from(index != Index::ZERO),
                    },
                    function_stem: VARIABLE_STEM,
                    argument_stem: VARIABLE_STEM,
                },
                Folded::Abs(body) => Footprint {
                    height: body.height.saturating_add(1),
                    segments: body.segments.saturating_add(1),
                    ..body
                },
                Folded::App(function, argument) => {
                    let (function_stem, argument_stem) = match style {
                        Style::Standard => (function.function_stem, function.argument_stem),
                        Style::Alternative => {
                            let argument_left = u32::try_from(function.pitch()).unwrap_or(u32::MAX);
                            (
                                argument_left.saturating_add(argument.argument_stem),
                                function.function_stem,
                            )
                        }
                    };
                    Footprint {
                        variables: function.variables.saturating_add(argument.variables),
                        height: function.height.max(argument.height).saturating_add(1),
                        segments: function
                            .segments
                            .saturating_add(argument.segments)
                            .saturating_add(application_segments(style, function, argument)),
                        function_stem,
                        argument_stem,
                    }
                }
            };
            if footprint.size().is_none() {
                // Too large for 32 bits: count again in 64, from the sizes
                // of the parts, which are known by now.
                let size_of = |part: TermId, footprint: Footprint| {
                    footprint.size().unwrap_or_else(|| sizes[part])
                };
                let size = match (store.node(term), folded) {
                    (Node::Abs(body), Folded::Abs(body_footprint)) => {
                        let body = size_of(body, body_footprint);
                        Size { segments: body.segments.saturating_add(1), ..body }
                    }
                    (
                        Node::App(function, argument),
                        Folded::App(narrow_function, narrow_argument),
                    ) => {
                        let own = application_segments(style, narrow_function, narrow_argument);
                        let function = size_of(function, narrow_function);
                        let argument = size_of(argument, narrow_argument);
                        Size {
                            variables: function.variables.saturating_add(argument.variables),
                            segments: function
                                .segments
                                .saturating_add(argument.segments)
                                .saturating_add(u64::from(own)),
                            height: footprint.height,
                        }
                    }
                    _ => unreachable!("a variable is one variable and at most one segment"),
                };
                sizes.insert(term, Size { height: footprint.height, ..size });
            }
            footprint
        });
        footprint.size().unwrap_or_else(|| sizes[term])
    }
}

/// The footprint of a term that has been [measured](Footprints::measure).
impl IndexOperator<TermId> for Footprints {
    type Output = Footprint;

    fn index(&self, term: TermId) -> &Footprint {
        &self.footprints[term]
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::TermTree;

    use super::*;

    fn footprint_of(tree: &TermTree, style: Style) -> Footprint {
        let mut store = TermStore::new();
        let term = store.insert_tree(tree);
        let mut footprints = Footprints::new();
        let size = footprints.measure(&store, term, style, &mut 0);
        let footprint = footprints[term];
        assert_eq!(footprint.size(), Some(size), "a small term is counted exactly");
        footprint
    }

    /// `x` doubled `doublings` times by `t ↦ t t`: 2^`doublings` variables.
    fn doubled(store: &mut TermStore, doublings: u32) -> TermId {
        let mut term = store.var(Index::ZERO);
        for _ in 0..doublings {
            term = store.app(term, term);
        }
        term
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
    fn a_footprint_is_five_numbers_of_four_bytes() {
        assert_eq!(size_of::<Footprint>(), 20);
        assert_eq!(align_of::<Footprint>(), 4);
    }

    #[test]
    fn a_variable_is_three_columns_around_one_stem() {
        for style in Style::ALL {
            let footprint = footprint_of(&var(3), style);
            assert_eq!(footprint.variables, 1);
            assert_eq!(footprint.pitch(), 4);
            assert_eq!(footprint.pitch_in_picture(), 4);
            assert_eq!(footprint.height, 0);
            assert_eq!((footprint.function_stem, footprint.argument_stem), (1, 1));
            assert_eq!(footprint.segments, 1);
        }
    }

    #[test]
    fn a_variable_of_the_innermost_binder_has_no_stem_in_the_alternative_style() {
        assert_eq!(footprint_of(&var(0), Style::Standard).segments, 1);
        assert_eq!(footprint_of(&var(0), Style::Alternative).segments, 0);
    }

    #[test]
    fn church_two_is_measured_by_hand() {
        // λ. λ. 1 (1 0)
        let two = abs(abs(app(var(1), app(var(1), var(0)))));
        let standard = footprint_of(&two, Style::Standard);
        assert_eq!(standard.variables, 3);
        assert_eq!(standard.pitch(), 12);
        assert_eq!(standard.height, 4);
        // Two lines, three stems, two links and two function extensions; no
        // argument is shorter than its function.
        assert_eq!(standard.segments, 9);
        assert_eq!((standard.function_stem, standard.argument_stem), (1, 1));

        let alternative = footprint_of(&two, Style::Alternative);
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
        assert_eq!(footprint_of(&taller_function, Style::Standard).segments, 3 + 2 + 3);
        assert_eq!(footprint_of(&taller_argument, Style::Standard).segments, 3 + 2 + 2);
    }

    #[test]
    fn the_alternative_stems_are_the_inner_ends_of_function_and_argument() {
        // (0 1) (2 3): the function ends in its second variable, the
        // argument starts with its first.
        let term = app(app(var(0), var(1)), app(var(2), var(3)));
        let footprint = footprint_of(&term, Style::Alternative);
        assert_eq!(footprint.argument_stem, 5);
        assert_eq!(footprint.function_stem, 9);
    }

    #[test]
    fn every_distinct_subterm_is_measured_once_and_only_while_it_is_new() {
        // (λ. 0 0) (λ. 0 0): four distinct nodes, seven in the tree.
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let pair = store.app(variable, variable);
        let half = store.abs(pair);
        let omega = store.app(half, half);
        let mut footprints = Footprints::new();
        let mut measured = 0;
        footprints.measure(&store, omega, Style::Standard, &mut measured);
        assert_eq!((measured, footprints.len()), (4, 4));
        // Known already: nothing is measured again.
        footprints.measure(&store, omega, Style::Standard, &mut measured);
        footprints.measure(&store, half, Style::Standard, &mut measured);
        assert_eq!((measured, footprints.len()), (4, 4));
        // One new node on top of known ones is one measurement.
        let larger = store.abs(omega);
        footprints.measure(&store, larger, Style::Standard, &mut measured);
        assert_eq!((measured, footprints.len()), (5, 5));
        assert_eq!(footprints.oversized(), 0);
    }

    #[test]
    fn a_count_too_large_for_a_footprint_is_kept_exactly_beside_it() {
        // Standard: 2^k stems, and a link and a function extension for each
        // of the 2^k − 1 applications. Alternative: no stems of their own,
        // and a link with two extensions for each application.
        let segments = |style, doublings: u32| match style {
            Style::Standard => 3 * (1_u64 << doublings) - 2,
            Style::Alternative => 3 * (1_u64 << doublings) - 3,
        };
        for style in Style::ALL {
            let mut store = TermStore::new();
            let mut footprints = Footprints::new();
            let mut measured = 0;
            // The last term a footprint counts: 2^30 variables.
            let countable = doubled(&mut store, 30);
            let size = footprints.measure(&store, countable, style, &mut measured);
            assert_eq!(size.variables, 1 << 30);
            assert_eq!(size.segments, segments(style, 30));
            assert_eq!(footprints[countable].size(), Some(size));
            assert_eq!((measured, footprints.len(), footprints.oversized()), (31, 31, 0));

            // One doubling more and the segments pass 2^32; one more again
            // and so do the variables. Each is one more subterm to measure,
            // and one more size kept.
            for (doublings, oversized) in [(31, 1), (32, 2), (40, 10)] {
                let term = doubled(&mut store, doublings);
                let size = footprints.measure(&store, term, style, &mut measured);
                assert_eq!(size.variables, 1 << doublings);
                assert_eq!(size.segments, segments(style, doublings));
                assert_eq!(size.height, doublings);
                assert_eq!(footprints[term].size(), None);
                assert_eq!(footprints[term].height, doublings);
                let subterms = doublings as usize + 1;
                assert_eq!((measured, footprints.len()), (subterms as u64, subterms));
                assert_eq!(footprints.oversized(), oversized);
            }
            // Asking again costs nothing and gives the same answer.
            let again = doubled(&mut store, 40);
            let size = footprints.measure(&store, again, style, &mut measured);
            assert_eq!((size.variables, measured), (1 << 40, 41));
        }
    }

    #[test]
    fn an_abstraction_over_a_term_too_large_to_count_is_one_segment_more() {
        let mut store = TermStore::new();
        let body = doubled(&mut store, 33);
        let term = store.abs(body);
        let mut footprints = Footprints::new();
        let size = footprints.measure(&store, term, Style::Standard, &mut 0);
        assert_eq!(size, Size { variables: 1 << 33, segments: 3 * (1 << 33) - 2 + 1, height: 34 });
        assert_eq!(footprints[term].variables, u32::MAX);
        assert_eq!(footprints[term].segments, u32::MAX);
    }

    #[test]
    fn the_segments_can_be_too_many_to_count_under_few_enough_variables() {
        // `λx. x` doubled 30 times: 2^30 variables, which a picture has
        // room for, each with a line and a stem, and a link and an
        // extension for each of the 2^30 − 1 applications. That is the
        // last number of segments a footprint counts.
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let mut term = store.abs(variable);
        for _ in 0..30 {
            term = store.app(term, term);
        }
        let mut footprints = Footprints::new();
        let size = footprints.measure(&store, term, Style::Standard, &mut 0);
        assert_eq!(
            size,
            Size { variables: 1 << 30, segments: u64::from(u32::MAX) - 1, height: 31 }
        );
        assert_eq!(footprints[term].size(), Some(size));
        assert_eq!(footprints.oversized(), 0);

        // One line more, and the footprint can no longer tell how many.
        let under_a_line = store.abs(term);
        let size = footprints.measure(&store, under_a_line, Style::Standard, &mut 0);
        assert_eq!(size, Size { variables: 1 << 30, segments: u64::from(u32::MAX), height: 32 });
        let footprint = footprints[under_a_line];
        assert_eq!(footprint.size(), None);
        assert_eq!(footprints.oversized(), 1);
        // The width is exact all the same, which is what placement needs.
        assert_eq!(footprint.variables, 1 << 30);
        assert_eq!(footprint.pitch(), 1 << 32);
    }

    #[test]
    fn counts_saturate_when_sharing_makes_the_tree_astronomical() {
        let mut store = TermStore::new();
        let term = doubled(&mut store, 100);
        for style in Style::ALL {
            let mut footprints = Footprints::new();
            let mut measured = 0;
            let size = footprints.measure(&store, term, style, &mut measured);
            assert_eq!((measured, footprints.len()), (101, 101));
            assert_eq!(size.variables, u64::MAX);
            assert_eq!(size.segments, u64::MAX);
            assert_eq!(size.pitch(), u64::MAX);
            assert_eq!(size.height, 100);
            let footprint = footprints[term];
            assert_eq!((footprint.variables, footprint.segments), (u32::MAX, u32::MAX));
            assert_eq!(footprint.height, 100);
            if style == Style::Alternative {
                assert_eq!(footprint.function_stem, u32::MAX);
            }
        }
    }

    #[test]
    fn clearing_forgets_the_footprints_and_the_sizes_too_large_for_them() {
        let mut store = TermStore::new();
        let large = doubled(&mut store, 40);
        let mut footprints = Footprints::new();
        let mut measured = 0;
        let size = footprints.measure(&store, large, Style::Standard, &mut measured);
        assert_eq!((measured, footprints.len(), footprints.oversized()), (41, 41, 10));

        footprints.clear();
        assert_eq!((footprints.len(), footprints.oversized()), (0, 0));
        // The same store, measured from nothing again, with the same
        // result.
        assert_eq!(footprints.measure(&store, large, Style::Standard, &mut measured), size);
        assert_eq!((measured, footprints.len(), footprints.oversized()), (82, 41, 10));
    }

    #[test]
    fn a_remembered_subterm_costs_twenty_four_bytes() {
        // A Church numeral of a hundred thousand: its subterms have
        // neighbouring handles, as the subterms of a term built in one go
        // do.
        let mut store = TermStore::new();
        let function = store.var(Index::new(1));
        let mut body = store.var(Index::ZERO);
        for _ in 0..100_000 {
            body = store.app(function, body);
        }
        let numeral = store.abs_many(2, body);
        let mut footprints = Footprints::new();
        footprints.measure(&store, numeral, Style::Standard, &mut 0);
        let remembered = footprints.len();
        assert_eq!((remembered, footprints.oversized()), (100_004, 0));

        // Twenty bytes of footprint and a cell of four in the index, with
        // the blocks of the index that are not full on top: under a
        // twentieth of a byte each.
        let cells = footprints.footprints.index_cells();
        let bytes = remembered * size_of::<Footprint>() + cells * size_of::<u32>();
        assert!(bytes >= 24 * remembered);
        assert!(bytes * 100 <= 2405 * remembered, "{bytes} bytes for {remembered} subterms");
        assert_eq!(footprints.sizes.index_cells(), 0, "nothing for sizes that are not needed");

        // A term too large for a footprint to count has a size as well:
        // twenty-four bytes and its own cell.
        assert_eq!(size_of::<Size>() + size_of::<u32>(), 28);
    }

    #[test]
    fn what_was_learnt_about_one_store_is_forgotten_for_another() {
        let mut first = TermStore::new();
        let large = doubled(&mut first, 40);
        let mut footprints = Footprints::new();
        footprints.measure(&first, large, Style::Standard, &mut 0);
        assert_eq!((footprints.len(), footprints.oversized()), (41, 10));

        let mut second = TermStore::new();
        let small = doubled(&mut second, 2);
        let size = footprints.measure(&second, small, Style::Standard, &mut 0);
        assert_eq!(size.variables, 4);
        assert_eq!((footprints.len(), footprints.oversized()), (3, 0));
    }
}
