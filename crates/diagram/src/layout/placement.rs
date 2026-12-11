//! Walks a term from the root down and hands its segments to a consumer.
//!
//! Where a subterm is drawn depends on everything above and to the left of
//! it, so this pass visits every node of the term *as a tree*: its cost is
//! the size of the diagram. The walk keeps its own stack, so the depth of
//! the term costs heap, not host stack.
//!
//! # Cost
//!
//! Every visit does a fixed amount of work: it reads one node, looks up the
//! footprints of at most two subterms, emits at most three segments and
//! pushes at most two subterms. A tree with `v` variables has `v − 1`
//! applications, and every application emits at least two segments and
//! every abstraction one, so a diagram of `s` segments is placed in at most
//! `s + 1` visits: the work per emitted segment is bounded by a constant.
//! The stack never holds more subterms than the term is deep, plus one.

use std::ops::ControlFlow;

use lambda_term::{Depth, Node, TermId, TermStore};

use super::band::Band;
use super::footprint::{Footprints, VARIABLE_STEM};
use crate::diagram::{Role, Segment, SegmentConsumer, Style};
use crate::geometry::{Column, Width};

/// A subterm waiting to be drawn, and where.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pending {
    term: TermId,
    /// The left edge of the subterm's picture.
    left: Column,
    /// The right edge of the subterm's picture.
    right: Column,
    /// The number of binders around the subterm, counting the invisible
    /// ones that bind the free variables of the whole term.
    depth: Depth,
}

/// How much a walk did.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) struct Placed {
    /// The nodes visited, counting a shared node once for every occurrence.
    pub nodes: u64,
    /// The segments handed to the consumer.
    pub segments: u64,
}

/// Hands the segments of `root` to `consumer`, in the order described for
/// [`SegmentConsumer`], until there are no more or the consumer stops.
///
/// The picture has its left edge in column 0 and is `width` wide, and the
/// free variables of `root` are bound by `free_depth` invisible binders.
/// `pending` is scratch space: what it holds on entry is discarded, and it is
/// empty again afterwards unless the consumer stops. What was done is added
/// to `placed`.
///
/// The caller guarantees that `footprints` holds every subterm of `root` in
/// `style`, and that the whole picture fits the coordinate range.
#[allow(clippy::too_many_arguments, reason = "the one caller names every argument")]
pub(super) fn place<C: SegmentConsumer>(
    store: &TermStore,
    style: Style,
    footprints: &Footprints,
    root: TermId,
    free_depth: Depth,
    width: Width,
    pending: &mut Vec<Pending>,
    placed: &mut Placed,
    consumer: &mut C,
) -> ControlFlow<C::Stop> {
    let mut emit = |segment: Segment, placed: &mut Placed| {
        placed.segments += 1;
        consumer.consume(segment)
    };
    let right = width.last_column().expect("a term has a variable, three pixels wide");
    pending.clear();
    pending.push(Pending { term: root, left: Column::new(0), right, depth: free_depth });
    while let Some(Pending { term, left, right, depth }) = pending.pop() {
        placed.nodes += 1;
        let band = Band::of_subterm(depth);
        match store.node(term) {
            Node::Var(index) => {
                let binder =
                    index.level_at(depth).expect("the invisible binders bind every variable");
                // The stem starts just below the line of its binder.
                let first = Band::of_binder(binder).next();
                let last = match style {
                    Style::Standard => band,
                    // It stops on the line of the innermost binder.
                    Style::Alternative => Band::of_subterm(depth.outside_binder()),
                };
                let column = left.right_by(VARIABLE_STEM);
                if let Some(stem) = stem(Role::VariableStem, term, column, first, last) {
                    emit(stem, placed)?;
                }
            }
            Node::Abs(body) => {
                let line =
                    Segment::horizontal(Role::AbstractionLine, term, band.lower_row(), left, right);
                emit(line, placed)?;
                // An abstraction is exactly as wide as its body.
                pending.push(Pending { term: body, left, right, depth: depth.inside_binder() });
            }
            Node::App(function, argument) => {
                let function_footprint = footprints[function];
                let argument_footprint = footprints[argument];
                let argument_left = left.right_by(function_footprint.pitch_in_picture());
                // One blank column separates the two.
                let function_right = Column::new(argument_left.get() - 2);
                let function_stem = left.right_by(function_footprint.function_stem);
                let argument_stem = argument_left.right_by(argument_footprint.argument_stem);

                // The lowest band each part reaches, and the lower of the
                // two, which is where the link goes.
                let function_end = band.below(function_footprint.height);
                let argument_end = band.below(argument_footprint.height);
                let link_band = function_end.max(argument_end);
                // In the standard style the stem of a term ends in the
                // lowest band the term reaches, and the function's stem is
                // carried one band past the link. In the alternative style
                // a stem ends one band higher and stops at the link.
                let (function_bands, argument_bands) = match style {
                    Style::Standard => {
                        ((function_end.next(), link_band.next()), (argument_end.next(), link_band))
                    }
                    Style::Alternative => ((function_end, link_band), (argument_end, link_band)),
                };
                let extensions = [
                    (Role::FunctionStemExtension, function_stem, function_bands),
                    (Role::ArgumentStemExtension, argument_stem, argument_bands),
                ];
                for (role, column, (first, last)) in extensions {
                    if let Some(extension) = stem(role, term, column, first, last) {
                        emit(extension, placed)?;
                    }
                }
                let link = Segment::horizontal(
                    Role::ApplicationLink,
                    term,
                    link_band.lower_row(),
                    function_stem,
                    argument_stem,
                );
                emit(link, placed)?;

                // The function is drawn first, so it goes on the stack last.
                pending.push(Pending { term: argument, left: argument_left, right, depth });
                pending.push(Pending { term: function, left, right: function_right, depth });
            }
        }
    }
    ControlFlow::Continue(())
}

/// The vertical segment in `column` through both rows of every band from
/// `first` to `last`, or nothing if `first` lies below `last`.
fn stem(role: Role, node: TermId, column: Column, first: Band, last: Band) -> Option<Segment> {
    (first <= last)
        .then(|| Segment::vertical(role, node, column, first.upper_row(), last.lower_row()))
}

#[cfg(test)]
mod tests {
    use lambda_term::Index;

    use super::*;
    use crate::geometry::{Line, Row};

    fn band(depth: u32) -> Band {
        Band::of_subterm(Depth::new(depth))
    }

    #[test]
    fn a_pending_subterm_is_four_words() {
        assert_eq!(size_of::<Pending>(), 16);
    }

    #[test]
    fn a_stem_needs_at_least_one_band() {
        let node = TermStore::new().var(Index::ZERO);
        let column = Column::new(5);
        let expected = Line::Vertical { column, top: Row::new(3), bottom: Row::new(6) };
        let drawn = stem(Role::VariableStem, node, column, band(2), band(3));
        assert_eq!(drawn.map(|stem| stem.line()), Some(expected));
        assert_eq!(stem(Role::VariableStem, node, column, band(3), band(2)), None);
    }
}
