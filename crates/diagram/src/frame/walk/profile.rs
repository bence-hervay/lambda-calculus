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

use lambda_term::{Node, StoreId, TermId, TermStore, TermTable};

use super::free::FreeLists;
use super::sharing::Sharing;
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
        }
    }

    /// The rows of every profile, over all of them.
    pub(super) fn rows(&self) -> usize {
        self.sums.len()
    }

    /// The bytes the profiles take, scratch space included.
    pub(super) fn bytes(&self) -> usize {
        let words = self.sums.capacity()
            + self.counts.capacity()
            + self.row_changes.capacity()
            + self.band_changes.capacity();
        words * 8
            + self.starts.len() * size_of::<usize>()
            + self.starts.index_cells() * 4
            + self.wanted.capacity() * size_of::<TermId>()
            + self.parts.capacity() * size_of::<Part>()
    }

    /// Forgets every profile and keeps the memory.
    pub(super) fn clear(&mut self) {
        self.starts.clear();
        self.sums.clear();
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
        if self.store != Some(store.identity()) {
            self.clear();
            self.store = Some(store.identity());
        }
        self.starts.attach(store);
        self.wanted.clear();
        self.wanted.push(term);
        while let Some(&subterm) = self.wanted.last() {
            if self.starts.contains(subterm) {
                self.wanted.pop();
                continue;
            }
            let before = self.wanted.len();
            self.pass(store, (summaries, &mut *lists), sharing, subterm, Pass::Scan, steps);
            if self.wanted.len() == before {
                self.pass(store, (summaries, &mut *lists), sharing, subterm, Pass::Draw, steps);
                self.wanted.pop();
            }
        }
    }

    /// One pass over the parts of `subterm`: finding the parts that need a
    /// profile first, or drawing its profile once they all have one.
    fn pass(
        &mut self,
        store: &TermStore,
        (summaries, lists): (&Summaries, &mut FreeLists),
        sharing: &Sharing,
        subterm: TermId,
        pass: Pass,
        steps: &mut u64,
    ) {
        let style = summaries.style();
        let rows = summaries.get(store, subterm).rows(style);
        let length = usize::try_from(rows).expect("the rows of a profile fit memory");
        if pass == Pass::Draw {
            for (scratch, length) in [
                (&mut self.counts, length),
                (&mut self.row_changes, length + 1),
                (&mut self.band_changes, length / 2 + 2),
            ] {
                scratch.clear();
                scratch.resize(length, 0);
            }
        }
        // The parts drawn into the profile's array, at their offsets.
        let start = self.sums.len();
        let mut chained: Vec<(TermId, u64)> = Vec::new();
        self.parts.clear();
        self.parts.push(Part { term: subterm, band: 0, chain: true });
        while let Some(Part { term, band, chain }) = self.parts.pop() {
            *steps += 1;
            if term != subterm {
                if self.starts.contains(term) {
                    if pass == Pass::Draw {
                        self.add_profile(store, (summaries, &mut *lists), term, band, steps);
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
            if chain {
                chained.push((term, band));
            }
            let summary = summaries.get(store, term);
            match store.node(term) {
                Node::Var(index) => {
                    if pass == Pass::Draw {
                        let first = band.saturating_sub(u64::from(index.get()));
                        match style {
                            Style::Standard => {
                                self.upper_rows(first, band);
                                self.counts[usize_of(2 * band + 1)] += 1;
                            }
                            Style::Alternative => {
                                if band > 0 {
                                    self.upper_rows(first, band - 1);
                                }
                            }
                        }
                    }
                }
                Node::Abs(body) => {
                    if pass == Pass::Draw {
                        let line = &mut self.counts[usize_of(2 * band + 1)];
                        *line = line.wrapping_add(summary.width());
                    }
                    self.parts.push(Part { term: body, band: band + 1, chain });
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
                                self.whole_bands(band + function_end + 1, band + link_band + 1);
                                if argument_end < link_band {
                                    self.whole_bands(band + argument_end + 1, band + link_band);
                                }
                                left.pitch().wrapping_sub(1)
                            }
                            Style::Alternative => {
                                self.whole_bands(band + function_end, band + link_band);
                                self.whole_bands(band + argument_end, band + link_band);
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
                        let row = &mut self.counts[usize_of(2 * (band + link_band) + 1)];
                        *row = row.wrapping_add(link);
                    }
                    self.parts.push(Part { term: argument, band, chain: false });
                    self.parts.push(Part { term: function, band, chain: false });
                }
            }
        }
        if pass == Pass::Scan {
            return;
        }
        self.sums.reserve(length + 1);
        self.sums.push(0);
        let (mut total, mut run, mut upper) = (0_u64, 0_u64, 0_u64);
        for row in 0..length {
            run = run.wrapping_add(self.row_changes[row]);
            let mut lit = self.counts[row].wrapping_add(run);
            if row % 2 == 0 {
                upper = upper.wrapping_add(self.band_changes[row / 2]);
                lit = lit.wrapping_add(upper);
            }
            total = total.wrapping_add(lit);
            self.sums.push(total);
        }
        *steps += rows;
        self.starts.attach(store);
        for (term, band) in chained {
            if !self.starts.contains(term) {
                self.starts.insert(term, start + usize_of(2 * band));
            }
        }
    }

    /// Adds the profile of `term`, a part at `band` of the subterm being
    /// drawn, row by row, and the stems that leave it at the top up to
    /// their binders or the top of the subterm.
    fn add_profile(
        &mut self,
        store: &TermStore,
        (summaries, lists): (&Summaries, &mut FreeLists),
        term: TermId,
        band: u64,
        steps: &mut u64,
    ) {
        let rows = summaries.get(store, term).rows(summaries.style());
        let start = self.starts[term];
        let top = usize_of(2 * band);
        for row in 0..usize_of(rows) {
            let lit = self.sums[start + row + 1].wrapping_sub(self.sums[start + row]);
            let count = &mut self.counts[top + row];
            *count = count.wrapping_add(lit);
        }
        *steps += rows;
        if band == 0 {
            return;
        }
        for (index, count) in lists.list(store, term).iter() {
            let index = u64::from(index.get());
            if index == 0 {
                // Bound just above the part: its stems start in the part.
                continue;
            }
            let first = band.saturating_sub(index);
            self.band_changes[usize_of(first)] =
                self.band_changes[usize_of(first)].wrapping_add(count);
            self.band_changes[usize_of(band)] =
                self.band_changes[usize_of(band)].wrapping_sub(count);
            *steps += 1;
        }
    }

    /// Lights the upper rows of the bands from `first` to `last`, for one
    /// stem.
    fn upper_rows(&mut self, first: u64, last: u64) {
        if first > last {
            return;
        }
        self.band_changes[usize_of(first)] = self.band_changes[usize_of(first)].wrapping_add(1);
        self.band_changes[usize_of(last + 1)] =
            self.band_changes[usize_of(last + 1)].wrapping_sub(1);
    }

    /// Lights both rows of the bands from `first` to `last`, for one stem.
    fn whole_bands(&mut self, first: u64, last: u64) {
        if first > last {
            return;
        }
        self.row_changes[usize_of(2 * first)] =
            self.row_changes[usize_of(2 * first)].wrapping_add(1);
        self.row_changes[usize_of(2 * last + 2)] =
            self.row_changes[usize_of(2 * last + 2)].wrapping_sub(1);
    }
}

/// A row or band of a profile as a position in memory, which it is
/// known to fit.
fn usize_of(value: u64) -> usize {
    usize::try_from(value).expect("a row of a profile fits memory")
}
