//! The lit pixels of a subterm row by row, for the subterms the walk draws
//! whole although they reach over several rows of the frame.
//!
//! A subterm that lies in one column of output pixels adds, to each output
//! pixel of that column it reaches, its lit pixels in the rows of the
//! picture that pixel stands for. Its *profile* says how many of its
//! pixels are lit in each row of its box, kept as running sums from the
//! top so that the lit pixels of any run of rows are one difference. It
//! takes eight bytes a row and is worked out once for every subterm that
//! needs one.
//!
//! # Working one out
//!
//! A profile is drawn the way the walk draws a frame, in one dimension:
//! from the subterm down, each part adds its lines, links and stems to
//! the rows they are in. A part that is referred to more than once in the
//! graph gets a profile of its own, which is added row by row instead of
//! being drawn again; a part referred to once is met once for every time
//! the subterm is, and is drawn. So a profile costs its rows, the parts
//! drawn and the rows of the profiles added.
//!
//! The abstractions straight below a subterm are always drawn, whatever
//! their references, and so is the term below the last of them. Each of
//! them then has its profile in the subterm's, at an offset: the rows of
//! the box of `λ. b` from the third on are exactly the box of `b`. One
//! array serves a whole chain of abstractions, and a tower of binders
//! costs its height once, not the sum of the heights of its floors.
//!
//! # Split by marks
//!
//! A subterm with marked subterms inside it gets a profile for each of
//! those marks and one for the mark around it, kept for one frame: its
//! parts are drawn into the profile of the mark they lie in, the stems of
//! its variables into that of the variable, and a part with a profile of
//! its own adds each of its rows where its marks say. A chain of
//! abstractions shares the arrays only down to the first marked one.

use lambda_term::{Node, StoreId, TermId, TermStore, TermTable};

use super::free::FreeLists;
use super::marks::{Marks, Slots};
use super::sharing::Sharing;
use super::split::{self, Splits};
use super::summary::Summaries;
use crate::diagram::Style;

/// A part of the subterm being profiled, waiting to be drawn.
#[derive(Clone, Copy, Debug)]
struct Part {
    term: TermId,
    /// The band of the part, counted from the band of the subterm.
    band: u64,
    /// Whether only abstractions lie between the subterm and the part.
    chain: bool,
    /// Whether no marked subterm lies between the subterm and the part,
    /// the part included: whether its rows of the subterm's profiles are
    /// its own profiles.
    unmarked: bool,
    /// The slot of the mark it lies in.
    slot: usize,
}

/// Where the profiles of a subterm split by marks are: one array of
/// running sums a slot, the mark around first, each `stride` long, from
/// `start` on in the first; the subterm's rows may begin past the first
/// row of the arrays.
#[derive(Clone, Copy, Debug)]
struct MarkedStart {
    start: usize,
    stride: usize,
    slots: Slots,
}

/// What profiles split by marks are worked out from.
pub(super) struct Marking<'a> {
    pub(super) marks: &'a Marks,
    pub(super) splits: &'a mut Splits,
}

/// What a pass over the parts of a subterm is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Pass {
    /// To find the parts that need a profile and have none yet.
    Scan,
    /// To draw the profile.
    Draw,
}

/// The profiles of the subterms that have needed one.
#[derive(Clone, Debug, Default)]
pub(super) struct Profiles {
    /// Where the running sums of each profiled subterm start in `sums`.
    starts: TermTable<usize>,
    /// The running sums of every profile, one array after another: the
    /// lit pixels of rows `a` to `b − 1` of a subterm whose sums start at
    /// `s` are `sums[s + b] − sums[s + a]`, modulo 2⁶⁴.
    sums: Vec<u64>,
    /// The store the profiles are about.
    store: Option<StoreId>,
    /// The subterms whose profiles are being worked out, innermost last.
    wanted: Vec<TermId>,
    /// The parts still to be drawn.
    parts: Vec<Part>,
    /// Lit pixels added to single rows.
    counts: Vec<u64>,
    /// Changes at the first and after the last row of runs of rows.
    row_changes: Vec<u64>,
    /// Changes at the first and after the last band of runs of upper rows.
    band_changes: Vec<u64>,
    /// The rows of the profile being drawn, and so the length of each
    /// slot's part of `counts`.
    length: usize,
    /// The profiles split by marks of the subterms that hold marks, for
    /// one frame.
    marked: TermTable<MarkedStart>,
    /// Their running sums, as in `sums`.
    marked_sums: Vec<u64>,
}

impl Profiles {
    /// No profiles yet.
    pub(super) const fn new() -> Self {
        Self {
            starts: TermTable::new(),
            sums: Vec::new(),
            store: None,
            wanted: Vec::new(),
            parts: Vec::new(),
            counts: Vec::new(),
            row_changes: Vec::new(),
            band_changes: Vec::new(),
            length: 0,
            marked: TermTable::new(),
            marked_sums: Vec::new(),
        }
    }

    /// The rows of every profile, over all of them, those split by marks
    /// included.
    pub(super) fn rows(&self) -> usize {
        self.sums.len() + self.marked_sums.len()
    }

    /// The bytes the profiles take, scratch space included.
    pub(super) fn bytes(&self) -> usize {
        let words = self.sums.capacity()
            + self.marked_sums.capacity()
            + self.counts.capacity()
            + self.row_changes.capacity()
            + self.band_changes.capacity();
        words * 8
            + self.starts.len() * size_of::<usize>()
            + self.starts.index_cells() * 4
            + self.marked.len() * size_of::<MarkedStart>()
            + self.marked.index_cells() * 4
            + self.wanted.capacity() * size_of::<TermId>()
            + self.parts.capacity() * size_of::<Part>()
    }

    /// Forgets every profile and keeps the memory.
    pub(super) fn clear(&mut self) {
        self.starts.clear();
        self.sums.clear();
        self.clear_marked();
    }

    /// Forgets the profiles split by marks, for a frame with other marks.
    pub(super) fn clear_marked(&mut self) {
        self.marked.clear();
        self.marked_sums.clear();
    }

    /// Whether `term` has profiles split by marks.
    pub(super) fn contains_marked(&self, term: TermId) -> bool {
        self.marked.contains(term)
    }

    /// The slots of the profiles of `term`, which has them split by marks.
    pub(super) fn marked_slots(&self, term: TermId) -> Slots {
        self.marked[term].slots
    }

    /// The lit pixels of rows `from` to `to − 1` of the box of `term`,
    /// which has profiles split by marks, that lie in slot `slot`, modulo
    /// 2⁶⁴.
    pub(super) fn marked_lit(&self, term: TermId, slot: usize, from: u64, to: u64) -> u64 {
        let MarkedStart { start, stride, .. } = self.marked[term];
        let start = start + slot * stride;
        let at =
            |row: u64| self.marked_sums[start + usize::try_from(row).expect("a row of a profile")];
        at(to).wrapping_sub(at(from))
    }

    /// Whether `term` has a profile.
    pub(super) fn contains(&self, term: TermId) -> bool {
        self.starts.contains(term)
    }

    /// The lit pixels of rows `from` to `to − 1` of the box of `term`,
    /// which has a profile, modulo 2⁶⁴.
    pub(super) fn lit(&self, term: TermId, from: u64, to: u64) -> u64 {
        let start = self.starts[term];
        let at = |row: u64| self.sums[start + usize::try_from(row).expect("a row of a profile")];
        at(to).wrapping_sub(at(from))
    }

    /// Works out the profile of `term`, which `sharing` has counted, and
    /// those of the parts it needs, unless they are known; adds the parts
    /// drawn and the rows written to `steps`.
    pub(super) fn ensure(
        &mut self,
        store: &TermStore,
        (summaries, lists): (&Summaries, &mut FreeLists),
        sharing: &Sharing,
        term: TermId,
        steps: &mut u64,
    ) {
        self.ensure_with(store, (summaries, lists), sharing, None, term, steps);
    }

    /// Works out the profiles split by marks of `term`, which holds a
    /// marked subterm strictly inside it, and those of the parts it needs,
    /// split or not, unless they are known; adds the parts drawn and split
    /// and the rows written to `steps`.
    pub(super) fn ensure_marked(
        &mut self,
        store: &TermStore,
        (summaries, lists): (&Summaries, &mut FreeLists),
        sharing: &Sharing,
        marking: Marking<'_>,
        term: TermId,
        steps: &mut u64,
    ) {
        debug_assert!(marking.marks.inside(store, term), "a subterm with marks inside it");
        self.ensure_with(store, (summaries, lists), sharing, Some(marking), term, steps);
    }

    fn ensure_with(
        &mut self,
        store: &TermStore,
        (summaries, lists): (&Summaries, &mut FreeLists),
        sharing: &Sharing,
        mut marking: Option<Marking<'_>>,
        term: TermId,
        steps: &mut u64,
    ) {
        if self.store != Some(store.identity()) {
            self.clear();
            self.store = Some(store.identity());
        }
        self.starts.attach(store);
        self.marked.attach(store);
        self.wanted.clear();
        self.wanted.push(term);
        while let Some(&subterm) = self.wanted.last() {
            if self.has_profile(store, marking.as_ref(), subterm) {
                self.wanted.pop();
                continue;
            }
            let before = self.wanted.len();
            let marked = marking.as_mut();
            let scan = (subterm, Pass::Scan);
            self.pass(store, (summaries, &mut *lists), sharing, marked, scan, steps);
            if self.wanted.len() == before {
                let marked = marking.as_mut();
                let draw = (subterm, Pass::Draw);
                self.pass(store, (summaries, &mut *lists), sharing, marked, draw, steps);
                self.wanted.pop();
            }
        }
    }

    /// Whether `term` has the profile a pass needs of it: split by marks
    /// if it holds marks strictly inside it, plain if not.
    fn has_profile(&self, store: &TermStore, marking: Option<&Marking<'_>>, term: TermId) -> bool {
        match marking {
            Some(marking) if marking.marks.inside(store, term) => self.marked.contains(term),
            _ => self.starts.contains(term),
        }
    }

    /// One pass over the parts of `subterm`: finding the parts that need a
    /// profile first, or drawing its profile once they all have one. With
    /// `marking`, a subterm with marks inside it gets its profiles split
    /// by marks.
    fn pass(
        &mut self,
        store: &TermStore,
        (summaries, lists): (&Summaries, &mut FreeLists),
        sharing: &Sharing,
        mut marking: Option<&mut Marking<'_>>,
        (subterm, pass): (TermId, Pass),
        steps: &mut u64,
    ) {
        let style = summaries.style();
        let slots = match &marking {
            Some(marking) => marking.marks.slots(store, subterm),
            None => Slots::new(0),
        };
        let split = slots.len() > 1;
        let rows = summaries.get(store, subterm).rows(style);
        let length = usize::try_from(rows).expect("the rows of a profile fit memory");
        if pass == Pass::Draw {
            self.length = length;
            for (scratch, length) in [
                (&mut self.counts, length),
                (&mut self.row_changes, length + 1),
                (&mut self.band_changes, length / 2 + 2),
            ] {
                scratch.clear();
                scratch.resize(length * slots.len(), 0);
            }
        }
        // The parts drawn into the profile's arrays, at their offsets.
        let mut chained: Vec<(TermId, u64)> = Vec::new();
        self.parts.clear();
        self.parts.push(Part { term: subterm, band: 0, chain: true, unmarked: true, slot: 0 });
        while let Some(Part { term, band, chain, unmarked, slot }) = self.parts.pop() {
            *steps += 1;
            let (slot, unmarked) = if term == subterm || !split {
                (slot, unmarked)
            } else {
                match marking.as_ref().and_then(|marking| marking.marks.mark(term)) {
                    Some(mark) => (slots.of(mark), false),
                    None => (slot, unmarked),
                }
            };
            if term != subterm {
                if self.has_profile(store, marking.as_deref(), term) {
                    if pass == Pass::Draw {
                        let marking = marking.as_deref_mut();
                        let at = (band, slot, slots);
                        self.add_profile(store, (summaries, &mut *lists), marking, term, at, steps);
                    }
                    continue;
                }
                if !chain && sharing.is_shared(term) {
                    if pass == Pass::Scan {
                        self.wanted.push(term);
                    }
                    continue;
                }
            }
            if chain && unmarked {
                chained.push((term, band));
            }
            let summary = summaries.get(store, term);
            match store.node(term) {
                Node::Var(index) => {
                    if pass == Pass::Draw {
                        let first = band.saturating_sub(u64::from(index.get()));
                        match style {
                            Style::Standard => {
                                self.upper_rows(slot, first, band);
                                self.add_to_row(slot, 2 * band + 1, 1);
                            }
                            Style::Alternative => {
                                if band > 0 {
                                    self.upper_rows(slot, first, band - 1);
                                }
                            }
                        }
                    }
                }
                Node::Abs(body) => {
                    if pass == Pass::Draw {
                        self.add_to_row(slot, 2 * band + 1, summary.width());
                    }
                    let part = Part { term: body, band: band + 1, chain, unmarked, slot };
                    self.parts.push(part);
                }
                Node::App(function, argument) => {
                    if pass == Pass::Draw {
                        let (left, right) =
                            (summaries.get(store, function), summaries.get(store, argument));
                        let link_band = u64::from(left.height.max(right.height));
                        let (function_end, argument_end) =
                            (u64::from(left.height), u64::from(right.height));
                        let link = match style {
                            Style::Standard => {
                                self.whole_bands(
                                    slot,
                                    band + function_end + 1,
                                    band + link_band + 1,
                                );
                                if argument_end < link_band {
                                    self.whole_bands(
                                        slot,
                                        band + argument_end + 1,
                                        band + link_band,
                                    );
                                }
                                left.pitch().wrapping_sub(1)
                            }
                            Style::Alternative => {
                                self.whole_bands(slot, band + function_end, band + link_band);
                                self.whole_bands(slot, band + argument_end, band + link_band);
                                let (left_stems, right_stems) = (
                                    summaries.stems(store, function),
                                    summaries.stems(store, argument),
                                );
                                left.pitch()
                                    .wrapping_add(right_stems.argument)
                                    .wrapping_sub(left_stems.function)
                                    .wrapping_sub(1)
                            }
                        };
                        self.add_to_row(slot, 2 * (band + link_band) + 1, link);
                    }
                    let unmarked = false;
                    self.parts.push(Part { term: argument, band, chain: false, unmarked, slot });
                    self.parts.push(Part { term: function, band, chain: false, unmarked, slot });
                }
            }
        }
        if pass == Pass::Scan {
            return;
        }
        let sums = if split { &mut self.marked_sums } else { &mut self.sums };
        let start = sums.len();
        sums.reserve((length + 1) * slots.len());
        let band_length = length / 2 + 2;
        for slot in 0..slots.len() {
            let counts = &self.counts[slot * length..][..length];
            let row_changes = &self.row_changes[slot * (length + 1)..][..length + 1];
            let band_changes = &self.band_changes[slot * band_length..][..band_length];
            sums.push(0);
            let (mut total, mut run, mut upper) = (0_u64, 0_u64, 0_u64);
            for row in 0..length {
                run = run.wrapping_add(row_changes[row]);
                let mut lit = counts[row].wrapping_add(run);
                if row % 2 == 0 {
                    upper = upper.wrapping_add(band_changes[row / 2]);
                    lit = lit.wrapping_add(upper);
                }
                total = total.wrapping_add(lit);
                sums.push(total);
            }
        }
        *steps += rows * slots.len() as u64;
        if split {
            let marks = marking.as_ref().map(|marking| marking.marks).expect("split by marks");
            self.marked.attach(store);
            for (term, band) in chained {
                // A part of the chain with no mark inside it has a plain
                // profile, worked out when it is needed.
                if !self.marked.contains(term) && marks.inside(store, term) {
                    let start = start + usize_of(2 * band);
                    self.marked.insert(term, MarkedStart { start, stride: length + 1, slots });
                }
            }
        } else {
            self.starts.attach(store);
            for (term, band) in chained {
                if !self.starts.contains(term) {
                    self.starts.insert(term, start + usize_of(2 * band));
                }
            }
        }
    }

    /// Adds the profile of `term`, a part at `band` of the subterm being
    /// drawn, lying in slot `slot` of the subterm's `slots`, row by row,
    /// and the stems that leave it at the top up to their binders or the
    /// top of the subterm; split by its marks if it holds marks inside it.
    fn add_profile(
        &mut self,
        store: &TermStore,
        (summaries, lists): (&Summaries, &mut FreeLists),
        marking: Option<&mut Marking<'_>>,
        term: TermId,
        (band, slot, slots): (u64, usize, Slots),
        steps: &mut u64,
    ) {
        let rows = summaries.get(store, term).rows(summaries.style());
        let top = usize_of(2 * band);
        let marking = marking.filter(|marking| marking.marks.inside(store, term));
        let Some(marking) = marking else {
            let start = self.starts[term];
            for row in 0..usize_of(rows) {
                let lit = self.sums[start + row + 1].wrapping_sub(self.sums[start + row]);
                self.add_to_row(slot, (top + row) as u64, lit);
            }
            *steps += rows;
            if band > 0 {
                for (index, count) in lists.list(store, term).iter() {
                    if index.get() > 0 {
                        self.stems_above(slot, band, index.get(), count);
                        *steps += 1;
                    }
                }
            }
            return;
        };
        let MarkedStart { start, stride, slots: own } = self.marked[term];
        for own_slot in 0..own.len() {
            let into = own.mark(own_slot).map_or(slot, |mark| slots.of(mark));
            let start = start + own_slot * stride;
            for row in 0..usize_of(rows) {
                let lit =
                    self.marked_sums[start + row + 1].wrapping_sub(self.marked_sums[start + row]);
                self.add_to_row(into, (top + row) as u64, lit);
            }
            *steps += rows;
        }
        if band == 0 {
            return;
        }
        let sources = split::Sources { store, summaries, marks: marking.marks };
        let marked = marking.splits.split(sources, lists, term, steps).stems.clone();
        let mut inside = marked.iter().peekable();
        for (index, count) in lists.list(store, term).iter() {
            let index = index.get();
            let mut rest = count;
            while let Some(&&(at, mark, taken)) = inside.peek() {
                if at > index {
                    break;
                }
                if at == index {
                    self.stems_above(slots.of(mark), band, index, taken);
                    rest = rest.wrapping_sub(taken);
                }
                inside.next();
            }
            if index > 0 {
                self.stems_above(slot, band, index, rest);
                *steps += 1;
            }
        }
    }

    /// Lights, in slot `slot`, the upper rows of the bands a part at band
    /// `band` is below, up to the binder of index `index` or the top of
    /// the subterm, for `count` stems that leave the part at the top.
    fn stems_above(&mut self, slot: usize, band: u64, index: u32, count: u64) {
        if index == 0 || count == 0 {
            // Bound just above the part: its stems start in the part.
            return;
        }
        let first = band.saturating_sub(u64::from(index));
        let at = slot * (self.length / 2 + 2);
        let changes = &mut self.band_changes[at..];
        changes[usize_of(first)] = changes[usize_of(first)].wrapping_add(count);
        changes[usize_of(band)] = changes[usize_of(band)].wrapping_sub(count);
    }

    /// Adds `lit` pixels to row `row` of slot `slot`.
    fn add_to_row(&mut self, slot: usize, row: u64, lit: u64) {
        let count = &mut self.counts[slot * self.length + usize_of(row)];
        *count = count.wrapping_add(lit);
    }

    /// Lights the upper rows of the bands from `first` to `last` in slot
    /// `slot`, for one stem.
    fn upper_rows(&mut self, slot: usize, first: u64, last: u64) {
        if first > last {
            return;
        }
        let changes = &mut self.band_changes[slot * (self.length / 2 + 2)..];
        changes[usize_of(first)] = changes[usize_of(first)].wrapping_add(1);
        changes[usize_of(last + 1)] = changes[usize_of(last + 1)].wrapping_sub(1);
    }

    /// Lights both rows of the bands from `first` to `last` in slot
    /// `slot`, for one stem.
    fn whole_bands(&mut self, slot: usize, first: u64, last: u64) {
        if first > last {
            return;
        }
        let changes = &mut self.row_changes[slot * (self.length + 1)..];
        changes[usize_of(2 * first)] = changes[usize_of(2 * first)].wrapping_add(1);
        changes[usize_of(2 * last + 2)] = changes[usize_of(2 * last + 2)].wrapping_sub(1);
    }
}

/// A row or band of a profile as a position in memory, which it is
/// known to fit.
fn usize_of(value: u64) -> usize {
    usize::try_from(value).expect("a row of a profile fits memory")
}
