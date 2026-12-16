//! Drawing into a frame by walking the term as a graph.
//!
//! The renderer from segments takes every segment of the picture, so its
//! time is the size of the term as a tree. A frame has only so many
//! pixels, though, and most of a large picture is subterms each of which
//! falls in one output pixel, or one column of them: such a subterm adds
//! its lit pixels, which can be counted on the graph, and needs no
//! drawing. The walk goes down from the root only as far as that, and so
//! costs the graph and the frame, not the tree.
//!
//! # What is known before the walk
//!
//! For every distinct subterm, once, bottom-up ([`summary`]): its width
//! and height in 64 bits, the lit pixels of its box, and its free
//! occurrences by de Bruijn index ([`free`]). Those of the insides of a
//! constant, a subterm closed and in normal form, are not kept from frame
//! to frame, only the constant's own: they are measured in a scratch
//! space, and again when the walk goes into the constant. For the term being drawn, once: which
//! subterms are referred to more than once in its graph ([`sharing`]).
//!
//! # The walk
//!
//! See [`descent`]. A subterm in one output pixel costs a step and
//! one step for each index of its free variables, and one more for each
//! mark inside it ([`split`]). A shared subterm in one
//! column but over several rows costs a step a row it reaches, once it has
//! a [profile]; a subterm referred to once is drawn part by part
//! instead, which costs no more than its parent did, since the walk meets
//! it as often. Every other subterm costs a few steps for its own lines,
//! links and stems, whatever their lengths.
//!
//! # Cost
//!
//! The subterms the walk visits are those that reach over a boundary
//! between two output columns, those referred to once that reach over a
//! boundary between two output rows, and the parts of those: at most the
//! nesting depth for every boundary between columns, and the subterms of
//! the graph referred to once. The summaries are one step for every node
//! of the graph that is new; the profiles one for every row and part
//! drawn of the subterms that need them; and one step for every node of
//! the graph of each constant the walk goes into, measured again.
//! The tree never enters into it: a
//! term whose tree doubles while its graph grows by one node costs a few
//! steps more for each boundary between columns.

mod descent;
mod free;
mod locate;
mod marks;
mod profile;
mod sharing;
mod split;
mod summary;
#[cfg(test)]
mod tests;

use lambda_term::{TermId, TermStore};

use self::descent::{Pending, Walk};
use self::free::FreeLists;
use self::locate::Locator;
pub(crate) use self::marks::MOST as MOST_MARKS;
use self::marks::Marks;
use self::profile::Profiles;
use self::sharing::Sharing;
use self::split::Splits;
use self::summary::Summaries;
use super::accumulate::Accumulator;
use crate::diagram::Style;
use crate::frame::Placement;
use crate::geometry::PictureSize;

/// What the walk keeps from one frame to the next, and its scratch space.
#[derive(Clone, Debug)]
pub(crate) struct Walker {
    summaries: Summaries,
    /// The free lists of the subterms drawn whole, for one frame.
    lists: FreeLists,
    sharing: Sharing,
    profiles: Profiles,
    pending: Vec<Pending>,
    locator: Locator,
    marks: Marks,
    splits: Splits,
    /// Whether a part with marks inside it is drawn whole; only the tests
    /// go into it instead, down to the marks, as the walk once did.
    whole_inside_marks: bool,
}

/// How much a [`Layouter`](crate::Layouter) keeps to draw into frames: the
/// summaries of the subterms it has met and the profiles of those that
/// needed one.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct FrameMemory {
    /// The distinct subterms summarised: those kept, and those of the
    /// insides of constants, closed and in normal form, in the scratch
    /// space.
    pub subterms: u64,
    /// The distinct subterms whose summaries are kept from frame to frame:
    /// those outside constants, and the constants next to them.
    pub kept: u64,
    /// The most entries of lists of free occurrences held at once: those
    /// of the subterms drawn whole in a frame, and those a measure worked
    /// out and had not dropped yet. Neither is kept for long, since kept
    /// they would take the square of the binders in a term with many
    /// bindings.
    pub free_entries: u64,
    /// The rows of all profiles, eight bytes each.
    pub profile_rows: u64,
    /// The bytes all of it takes: summaries, free lists, profiles, the
    /// count of references in the last term drawn, and scratch space.
    pub bytes: u64,
}

impl Walker {
    /// Nothing known yet, for pictures in `style`.
    pub(crate) const fn new(style: Style) -> Self {
        Self {
            summaries: Summaries::new(style),
            lists: FreeLists::new(),
            sharing: Sharing::new(),
            profiles: Profiles::new(),
            pending: Vec::new(),
            locator: Locator::new(),
            marks: Marks::new(),
            splits: Splits::new(),
            whole_inside_marks: true,
        }
    }

    /// The walker, going into every part with marks inside it down to
    /// them rather than drawing it whole: the walk the tests compare the
    /// splits with.
    #[cfg(test)]
    pub(crate) const fn going_into_marks(&mut self) {
        self.whole_inside_marks = false;
    }

    /// Forgets everything and keeps the memory.
    pub(crate) fn clear(&mut self) {
        self.summaries.clear();
        self.lists.clear();
        self.sharing.clear();
        self.profiles.clear();
    }

    /// What the walker keeps.
    pub(crate) fn memory(&self) -> FrameMemory {
        let bytes = self.summaries.bytes()
            + self.lists.bytes()
            + self.sharing.bytes()
            + self.profiles.bytes()
            + self.pending.capacity() * size_of::<Pending>()
            + self.locator.bytes()
            + self.marks.bytes()
            + self.splits.bytes();
        FrameMemory {
            subterms: self.summaries.len() as u64,
            kept: self.summaries.kept() as u64,
            free_entries: self.summaries.peak_free_entries().max(self.lists.peak()),
            profile_rows: self.profiles.rows() as u64,
            bytes: bytes as u64,
        }
    }

    /// The size of the picture of `term`, measured on its graph: its
    /// subterms not summarised yet are, and counted in `measured`.
    pub(crate) fn picture_size(
        &mut self,
        store: &TermStore,
        term: TermId,
        measured: &mut u64,
    ) -> PictureSize {
        let summary = self.summaries.measure(store, term, measured);
        let bands = u64::from(store.free_depth(term).get()) + u64::from(summary.height);
        // Every term has a variable and every variable a binder, drawn or
        // not: there is a band, and the alternative height is positive.
        let height = match self.summaries.style() {
            Style::Standard => 2 * bands + 1,
            Style::Alternative => 2 * bands - 1,
        };
        PictureSize { width: summary.width(), height }
    }

    /// The placements of the occurrences of each of `parts` in the
    /// picture of `term`, at most `most` of each, the leftmost first; the
    /// subterms of `term` not summarised yet are, and counted in
    /// `measured`.
    pub(crate) fn locate(
        &mut self,
        store: &TermStore,
        term: TermId,
        (parts, most): (&[TermId], usize),
        measured: &mut u64,
    ) -> Vec<Vec<Placement>> {
        self.summaries.measure(store, term, measured);
        let placements = self.locator.locate(store, &self.summaries, term, (parts, most));
        *measured += self.summaries.take_remeasured();
        placements
    }

    /// Adds the lit cells of every output pixel of the picture of `term`,
    /// which has been measured, to `accumulator`, those inside occurrences
    /// of the `marks` to their tables; returns the steps taken, adds the
    /// subterms looked at for references or marks to `visited`, and those
    /// inside closed subterms measured again to `measured`.
    pub(crate) fn draw(
        &mut self,
        store: &TermStore,
        (term, marks): (TermId, &[&[TermId]]),
        accumulator: &mut Accumulator<'_>,
        (visited, measured): (&mut u64, &mut u64),
    ) -> u64 {
        self.sharing.count(store, term, visited);
        self.marks.prepare(store, term, marks);
        *visited += self.marks.subterms();
        self.splits.clear();
        self.profiles.clear_marked();
        let mut walk = Walk {
            store,
            summaries: &self.summaries,
            lists: &mut self.lists,
            sharing: &self.sharing,
            profiles: &mut self.profiles,
            accumulator,
            marks: &self.marks,
            splits: &mut self.splits,
            whole_inside_marks: self.whole_inside_marks,
            free_depth: u64::from(store.free_depth(term).get()),
            steps: 0,
        };
        walk.run(term, &mut self.pending);
        let steps = walk.steps;
        *measured += self.summaries.take_remeasured();
        // Nor are they the next frame's: they go, and only the memory stays.
        self.lists.clear();
        steps
    }
}
