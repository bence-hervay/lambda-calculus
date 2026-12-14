//! The second pass: where every binder and every binding of the shared
//! form goes.
//!
//! A shared element is bound at the depth of the deepest level it refers
//! to: just inside the binder of that level, among the bindings there in an
//! order in which each comes after those it uses, or at the root if it
//! refers to no binder the reading back entered. A binding of a
//! computation in progress carries the frames of that computation, and
//! with them binders and bindings of their own: the frames between two
//! such bindings form a path, laid out where its binding is.
//!
//! A session's term at the root is the tuple of its roots: the path there
//! has no frames, and the frames of a run paused are in the paths of its
//! computations in progress, the lowest of them its root. If that root was
//! released, the paths start at the lowest computation the roots held
//! still reach, and the frames below it are not written.
//!
//! The bindings move the binders of the state away from the levels they
//! have in the machine: the pass records, for every level, the level of
//! its binder in the term, and for every binding the depth it is written
//! at.

use lambda_term::{Depth, Level};

use super::analysis::{Analysis, ElementId, Key};
use super::memory::vector_bytes;
use crate::machine::Machine;
use crate::machine::frame::Frame;

/// The frames between two bound computations in progress, or below the
/// first: one stretch of context of the shared form.
#[derive(Clone, Copy, Debug)]
pub(super) struct Path {
    /// The cut whose binding the path is the definition of; `None` for the
    /// path at the root.
    pub(super) cut: Option<usize>,
    /// The first frame of the path, and one past its last.
    pub(super) frames: (usize, usize),
    /// The bound cut that ends the path, or `None` if the control does, or
    /// the tuple of a session's roots, which ends a session's path at the
    /// root.
    pub(super) next: Option<usize>,
    /// The machine's depth at the first frame.
    pub(super) start_depth: Depth,
    /// The depth in the term at the first frame.
    pub(super) start_term_depth: u32,
    /// The machine's depth and the depth in the term above the last frame.
    pub(super) top_depth: Depth,
    pub(super) top_term_depth: u32,
}

/// Where everything of the shared form goes, kept between decodings for
/// its memory.
#[derive(Default)]
pub(super) struct Layout {
    /// The machine's free depth: the levels below it are outside the term.
    free_depth: u32,
    /// For every level from the free depth on, the level of its binder in
    /// the term.
    term_levels: Vec<u32>,
    /// The smallest level whose binder is not at its own level in the
    /// term: below it, the term numbers the levels as the machine does.
    pub(super) first_moved: u32,
    /// The bound elements, by the depth they are bound at and in order
    /// within one depth.
    bound: Vec<ElementId>,
    /// Where the bindings at each depth from the free depth on start in
    /// `bound`, and one more entry for where they end.
    starts: Vec<u32>,
    /// The depth in the term each bound element is written at, by element;
    /// `u32::MAX` for the elements that are not bound.
    locations: Vec<u32>,
    /// The paths, each laid out before the paths bound inside it.
    pub(super) paths: Vec<Path>,
    /// The deepest the term goes outside the decoded pieces.
    pub(super) deepest: u32,
    pub(super) effort: u64,
}

impl Layout {
    /// The bytes the tables of the pass take.
    pub(super) fn bytes(&self) -> usize {
        vector_bytes(&self.term_levels)
            + vector_bytes(&self.bound)
            + vector_bytes(&self.starts)
            + vector_bytes(&self.locations)
            + vector_bytes(&self.paths)
    }

    /// The level of the binder of the machine's `level` in the term.
    pub(super) fn term_level(&self, level: Level) -> u32 {
        let level = level.get();
        if level < self.free_depth {
            level
        } else {
            self.term_levels[(level - self.free_depth) as usize]
        }
    }

    /// The bound elements at the machine's `depth`, in order.
    pub(super) fn bound_at(&self, depth: Depth) -> &[ElementId] {
        let bucket = (depth.get() - self.free_depth) as usize;
        &self.bound[self.starts[bucket] as usize..self.starts[bucket + 1] as usize]
    }

    /// The depth in the term an element is written at, if it is bound.
    pub(super) fn location(&self, element: ElementId) -> Option<u32> {
        let location = self.locations[element.position()];
        (location != u32::MAX).then_some(location)
    }
}

impl Machine {
    /// Lays out the shared form of the analysed state.
    pub(super) fn lay_out(&self, analysis: &Analysis, layout: &mut Layout) {
        let free = self.free_depth.get();
        let buckets = (self.depth.get() - free) as usize + 1;
        layout.free_depth = free;
        layout.effort = 0;
        layout.term_levels.clear();
        layout.term_levels.resize(buckets - 1, 0);
        layout.locations.clear();
        layout.locations.resize(analysis.elements.len(), u32::MAX);
        layout.paths.clear();

        // The bound elements, bucketed by depth in the analysis's order.
        layout.starts.clear();
        layout.starts.resize(buckets + 1, 0);
        let placement = |element: ElementId| -> Option<usize> {
            let element = &analysis.elements[element.position()];
            let shared = element.bound;
            shared.then(|| (element.scope.get().max(free) - free) as usize)
        };
        for &element in &analysis.order {
            if let Some(bucket) = placement(element) {
                layout.starts[bucket + 1] += 1;
            }
        }
        for bucket in 0..buckets {
            layout.starts[bucket + 1] += layout.starts[bucket];
        }
        layout.bound.clear();
        layout.bound.resize(layout.starts[buckets] as usize, ElementId::from_position(0));
        let mut filled = layout.starts.clone();
        for &element in &analysis.order {
            layout.effort += 1;
            if let Some(bucket) = placement(element) {
                layout.bound[filled[bucket] as usize] = element;
                filled[bucket] += 1;
            }
        }

        // The paths: one at the root, and one for each bound cut.
        let bound_cuts: Vec<usize> =
            (0..analysis.cuts.len()).filter(|&cut| analysis.is_bound_cut(cut)).collect();
        let session = analysis.session;
        let path_of = |cut: Option<usize>| -> Path {
            if session && cut.is_none() {
                let depth = self.free_depth;
                return Path {
                    cut,
                    frames: (0, 0),
                    next: None,
                    start_depth: depth,
                    start_term_depth: 0,
                    top_depth: depth,
                    top_term_depth: 0,
                };
            }
            let index = cut.map(|cut| bound_cuts.binary_search(&cut).expect("the cut is bound"));
            let next = index.map_or(0, |index| index + 1);
            let next = bound_cuts.get(next).copied();
            let start = cut.map_or(0, |cut| analysis.cuts[cut].position + 1);
            let end = next.map_or(self.stack.len(), |next| analysis.cuts[next].position);
            let start_depth = cut.map_or(self.free_depth, |cut| analysis.cuts[cut].depth);
            Path {
                cut,
                frames: (start, end),
                next,
                start_depth,
                start_term_depth: 0,
                top_depth: start_depth,
                top_term_depth: 0,
            }
        };

        let mut pending: Vec<Path> = Vec::new();
        let mut term_depth = free;
        let root = Depth::new(free);
        layout.place(analysis, root, term_depth, &mut pending, &path_of);
        term_depth += layout.bound_at(root).len() as u32;
        let mut main = path_of(None);
        main.start_term_depth = term_depth;
        pending.push(main);
        // A session's tuple has a binder of its own.
        let mut deepest = term_depth + u32::from(session);
        while let Some(mut path) = pending.pop() {
            let mut depth = path.start_depth;
            let mut term_depth = path.start_term_depth;
            for position in path.frames.0..path.frames.1 {
                layout.effort += 1;
                if self.stack[position] == Frame::Abstraction {
                    layout.term_levels[(depth.get() - free) as usize] = term_depth;
                    depth = depth.inside_binder();
                    term_depth += 1;
                    layout.place(analysis, depth, term_depth, &mut pending, &path_of);
                    term_depth += layout.bound_at(depth).len() as u32;
                }
            }
            path.top_depth = depth;
            path.top_term_depth = term_depth;
            deepest = deepest.max(term_depth);
            layout.paths.push(path);
        }
        layout.deepest = deepest;
        layout.first_moved = (0..buckets as u32 - 1)
            .find(|&bucket| layout.term_levels[bucket as usize] != free + bucket)
            .map_or(self.depth.get(), |bucket| free + bucket);
    }
}

impl Layout {
    /// Gives the bindings at `depth`, which start at `term_depth` in the
    /// term, their locations, and queues the paths of those that are
    /// computations in progress.
    fn place(
        &mut self,
        analysis: &Analysis,
        depth: Depth,
        term_depth: u32,
        pending: &mut Vec<Path>,
        path_of: &impl Fn(Option<usize>) -> Path,
    ) {
        let bucket = (depth.get() - self.free_depth) as usize;
        for offset in 0..self.starts[bucket + 1] - self.starts[bucket] {
            let element = self.bound[(self.starts[bucket] + offset) as usize];
            let location = term_depth + offset;
            self.locations[element.position()] = location;
            if let Key::Thunk(thunk) = analysis.elements[element.position()].key
                && let Some(cut) = analysis.cut_of(thunk)
            {
                let mut path = path_of(Some(cut));
                path.start_term_depth = location;
                pending.push(path);
            }
        }
    }
}
