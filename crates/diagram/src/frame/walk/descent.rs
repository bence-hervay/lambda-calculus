//! The descent: from the root down, as far as the frame needs it to go.
//!
//! A subterm that lies in one column of output pixels is drawn whole: its
//! lit pixels go to the output pixels of that column, all at once if its
//! box lies in one output pixel, row by row from its
//! [profile](super::profile) if it reaches over several and is shared,
//! and the stems that leave it at the top go up its column to their
//! binders, so many for each index. Any other subterm draws its own lines,
//! links and stems, which cost a few steps each however long they are,
//! and hands its parts on. A subterm that reaches over two columns, even
//! by part of a pixel of the picture at a scale that is not whole, is
//! never drawn whole; a variable then draws its own stem. In a picture cut
//! into bands a column is one of a band, and a subterm that reaches over
//! the edge of a band is never drawn whole either.
//!
//! A subterm with marked subterms inside it is drawn whole the same way,
//! each mark taking what its [split](super::split) says, row by row from
//! profiles split by marks; it costs a step more for each mark it holds.

use lambda_term::{Node, TermId, TermStore};

use super::free::FreeLists;
use super::marks::{Marks, Slots};
use super::profile::{Marking, Profiles};
use super::sharing::Sharing;
use super::split::{self, Split, Splits};
use super::summary::{Summaries, Summary, VARIABLE_STEM};
use crate::diagram::Style;
use crate::frame::accumulate::Accumulator;

/// A subterm waiting to be drawn, and where.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pending {
    term: TermId,
    /// The column of the left edge of its picture.
    left: u64,
    /// The binders around it, the invisible ones of the free variables of
    /// the whole term included: its band.
    depth: u64,
    /// The mark of the innermost marked subterm it lies inside, from 1,
    /// or 0.
    mark: u8,
}

/// A column of output pixels in one band of the picture.
#[derive(Clone, Copy, Debug)]
struct Cell {
    band: u64,
    column: u64,
}

/// Everything the walk reads, and what it writes to.
pub(super) struct Walk<'walk, 'sums> {
    pub(super) store: &'walk TermStore,
    pub(super) summaries: &'walk Summaries,
    /// The free lists of the subterms drawn whole.
    pub(super) lists: &'walk mut FreeLists,
    pub(super) sharing: &'walk Sharing,
    pub(super) profiles: &'walk mut Profiles,
    pub(super) accumulator: &'walk mut Accumulator<'sums>,
    pub(super) marks: &'walk Marks,
    /// What the marks inside the parts drawn whole take of them.
    pub(super) splits: &'walk mut Splits,
    /// Whether a part with marks inside it is drawn whole, or gone into
    /// down to them: the walk as it was, which the tests compare with.
    pub(super) whole_inside_marks: bool,
    /// The invisible binders of the free variables of the whole term.
    pub(super) free_depth: u64,
    /// The steps taken: subterms visited, profile rows worked out and
    /// read, and stems drawn up from subterms drawn whole.
    pub(super) steps: u64,
}

impl Walk<'_, '_> {
    /// Draws `root` and everything in it, with `pending` as the stack.
    pub(super) fn run(&mut self, root: TermId, pending: &mut Vec<Pending>) {
        let style = self.summaries.style();
        let across = self.accumulator.across();
        let bands = self.accumulator.bands();
        pending.clear();
        let left = self.accumulator.lead_columns();
        let skips_rows = self.accumulator.skips_rows();
        pending.push(Pending { term: root, left, depth: self.free_depth, mark: 0 });
        while let Some(part) = pending.pop() {
            self.steps += 1;
            let part = Pending { mark: self.marks.of(part.term, part.mark), ..part };
            self.accumulator.select(usize::from(part.mark));
            let summary = self.summaries.get(self.store, part.term);
            let band = bands.of(part.left);
            if !bands.contains(band) {
                // Right of the last band, with everything that leaves it.
                continue;
            }
            let right = part.left + summary.width() - 1;
            if bands.of(right) == band {
                let first_column = bands.first_column(band);
                let (start, end) = across.span(part.left - first_column, right - first_column);
                if end <= across.start() || skips_rows && self.is_above(part, summary, band, style)
                {
                    // Before the window, with everything that leaves it.
                    continue;
                }
                let first = across.output_at(start.max(across.start()));
                if first >= across.pixels() {
                    // Right of the frame, with everything that leaves it.
                    continue;
                }
                let cell = Cell { band, column: first };
                let holding = self.marks.inside(self.store, part.term);
                if start >= across.start()
                    && first == across.output_at(end - 1)
                    && (self.whole_inside_marks || !holding)
                    && self.drawn_whole(part, summary, cell, (style, holding))
                {
                    continue;
                }
            }
            self.summaries.enter(self.store, part.term);
            self.draw_own(part, summary, style, pending);
        }
    }

    /// Whether `part`, which lies in band `band`, lies above it: above
    /// the window a frame shows of the picture, where the stems that
    /// leave it go too. A part without rows of its own, a variable in the
    /// alternative style, is where its top is.
    fn is_above(&self, part: Pending, summary: Summary, band: u64, style: Style) -> bool {
        let down = self.accumulator.down(band);
        let (top, skipped) = if part.depth == 0 { (0, 1) } else { (2 * part.depth - 1, 0) };
        let rows = summary.rows(style).saturating_sub(skipped);
        down.span(top, top + rows.saturating_sub(1)).1 <= down.start()
    }

    /// Draws `part`, which lies in one column of output pixels and holds
    /// marks inside it if `holding`, whole if that is cheap, and says
    /// whether it did.
    fn drawn_whole(
        &mut self,
        part: Pending,
        summary: Summary,
        cell: Cell,
        (style, holding): (Style, bool),
    ) -> bool {
        let down = self.accumulator.down(cell.band);
        let rows = summary.rows(style);
        // A term at depth 0 is closed, and its first row, which would be
        // above the picture, is empty.
        let (top, skipped) = if part.depth == 0 { (0, 1) } else { (2 * part.depth - 1, 0) };
        if rows <= skipped {
            self.stems_above(part, cell, holding);
            return true;
        }
        let bottom = top + rows - skipped - 1;
        let (start, end) = down.span(top, bottom);
        let (first, last) = (down.output_at(start.max(down.start())), down.output_at(end - 1));
        if first >= down.pixels() {
            // Below the frame or the band: only stems that leave it can be
            // seen.
            self.stems_above(part, cell, holding);
            return true;
        }
        let across = self.accumulator.across();
        let column = cell.column;
        if first == last && start >= down.start() {
            self.stems_above(part, cell, holding);
            let cells = across.numerator().wrapping_mul(down.numerator());
            if !holding {
                self.accumulator.pixel(first, column, summary.lit.wrapping_mul(cells));
                return true;
            }
            let lit = self.split(part.term).lit;
            let mut rest = summary.lit;
            for (mark, taken) in (1..).zip(lit) {
                if taken != 0 {
                    self.accumulator.select(mark);
                    self.accumulator.pixel(first, column, taken.wrapping_mul(cells));
                    rest = rest.wrapping_sub(taken);
                }
            }
            self.accumulator.select(usize::from(part.mark));
            self.accumulator.pixel(first, column, rest.wrapping_mul(cells));
            return true;
        }
        let profiled = if holding {
            self.profiles.contains_marked(part.term)
        } else {
            self.profiles.contains(part.term)
        };
        if !self.sharing.is_shared(part.term) && !profiled {
            return false;
        }
        let lists = (self.summaries, &mut *self.lists);
        let slots = if holding {
            let marking = Marking { marks: self.marks, splits: &mut *self.splits };
            let steps = &mut self.steps;
            self.profiles.ensure_marked(self.store, lists, self.sharing, marking, part.term, steps);
            self.profiles.marked_slots(part.term)
        } else {
            self.profiles.ensure(self.store, lists, self.sharing, part.term, &mut self.steps);
            Slots::new(0)
        };
        self.stems_above(part, cell, holding);
        let row_of = |pixel: u64| pixel - top + skipped;
        let last = last.min(down.pixels() - 1);
        for output in first..=last {
            self.steps += 1;
            let low = start.max(down.box_start(output));
            let high = end.min(down.box_start(output + 1));
            let (upper, lower) = (down.pixel_at(low), down.pixel_at(high - 1));
            for slot in 0..slots.len() {
                let lit = |from: u64, to: u64| {
                    let (from, to) = (row_of(from), row_of(to));
                    if holding {
                        self.profiles.marked_lit(part.term, slot, from, to)
                    } else {
                        self.profiles.lit(part.term, from, to)
                    }
                };
                let cells = if upper == lower {
                    lit(upper, upper + 1).wrapping_mul(high - low)
                } else {
                    let upper_cells = down.start_of(upper + 1) - low;
                    let lower_cells = high - down.start_of(lower);
                    lit(upper, upper + 1)
                        .wrapping_mul(upper_cells)
                        .wrapping_add(lit(upper + 1, lower).wrapping_mul(down.numerator()))
                        .wrapping_add(lit(lower, lower + 1).wrapping_mul(lower_cells))
                };
                if holding {
                    let mark = slots.mark(slot).unwrap_or(part.mark);
                    self.accumulator.select(usize::from(mark));
                }
                self.accumulator.pixel(output, column, cells.wrapping_mul(across.numerator()));
            }
        }
        if holding {
            self.accumulator.select(usize::from(part.mark));
        }
        true
    }

    /// The split of `term`, which holds marks inside it.
    fn split(&mut self, term: TermId) -> &Split {
        let sources =
            split::Sources { store: self.store, summaries: self.summaries, marks: self.marks };
        self.splits.split(sources, self.lists, term, &mut self.steps)
    }

    /// Draws the stems that leave `part`, which lies in the column of
    /// output pixels `cell`, at the top: up the odd rows of the bands of
    /// the picture between it and each binder, where the lines of the
    /// binders in between own the even ones, and up both rows where those
    /// binders are invisible; if the part holds marks inside it,
    /// `holding`, each in its variable's mark, as the part's split says.
    fn stems_above(&mut self, part: Pending, cell: Cell, holding: bool) {
        if holding {
            self.marked_stems_above(part, cell);
            return;
        }
        let list = self.lists.list(self.store, part.term);
        for (index, count) in list.iter() {
            let index = u64::from(index.get());
            if index == 0 {
                // Bound just above the part: the stem starts in its box.
                continue;
            }
            self.steps += 1;
            stems_up(self.accumulator, self.free_depth, (part, cell), index, count);
        }
    }

    /// Draws the stems that leave `part`, which holds marks inside it, at
    /// the top, each in its variable's mark.
    fn marked_stems_above(&mut self, part: Pending, cell: Cell) {
        let marked = self.split(part.term).stems.clone();
        let list: Vec<(u32, u64)> = self
            .lists
            .list(self.store, part.term)
            .iter()
            .map(|(index, count)| (index.get(), count))
            .collect();
        let mut inside = marked.iter().peekable();
        for (index, count) in list {
            let mut rest = count;
            while let Some(&&(at, mark, taken)) = inside.peek() {
                if at > index {
                    break;
                }
                if at == index && index > 0 {
                    self.accumulator.select(usize::from(mark));
                    stems_up(self.accumulator, self.free_depth, (part, cell), index.into(), taken);
                    rest = rest.wrapping_sub(taken);
                }
                inside.next();
            }
            if index == 0 {
                // Bound just above the part: the stems start in its box.
                continue;
            }
            self.steps += 1;
            self.accumulator.select(usize::from(part.mark));
            stems_up(self.accumulator, self.free_depth, (part, cell), index.into(), rest);
        }
        self.accumulator.select(usize::from(part.mark));
    }

    /// Draws the lines, links and stems of `part` itself, and hands its
    /// parts on.
    fn draw_own(
        &mut self,
        part: Pending,
        summary: Summary,
        style: Style,
        pending: &mut Vec<Pending>,
    ) {
        let Pending { term, left, depth, mark } = part;
        match self.store.node(term) {
            Node::Var(index) => {
                let binder = depth - 1 - u64::from(index.get());
                let top = 2 * binder + 1;
                let bottom = match style {
                    // Through both rows of its own band.
                    Style::Standard => 2 * depth,
                    // To the line of the innermost binder.
                    Style::Alternative => 2 * depth - 2,
                };
                if top <= bottom {
                    self.stem(left + VARIABLE_STEM, top, 2 * depth - 2, bottom);
                }
            }
            Node::Abs(body) => {
                let row = 2 * depth;
                self.accumulator.block((row, row), (left, left + summary.width() - 1));
                pending.push(Pending { term: body, left, depth: depth + 1, mark });
            }
            Node::App(function, argument) => {
                let (left_part, right_part) = (
                    self.summaries.get(self.store, function),
                    self.summaries.get(self.store, argument),
                );
                let argument_left = left + left_part.pitch();
                let (function_stem, argument_stem) = {
                    let (left_stems, right_stems) = (
                        self.summaries.stems(self.store, function),
                        self.summaries.stems(self.store, argument),
                    );
                    (left + left_stems.function, argument_left + right_stems.argument)
                };
                let function_end = depth + u64::from(left_part.height);
                let argument_end = depth + u64::from(right_part.height);
                let link = function_end.max(argument_end);
                let (function_bands, argument_bands) = match style {
                    Style::Standard => ((function_end + 1, link + 1), (argument_end + 1, link)),
                    Style::Alternative => ((function_end, link), (argument_end, link)),
                };
                for (column, (first, last)) in
                    [(function_stem, function_bands), (argument_stem, argument_bands)]
                {
                    if first <= last {
                        self.accumulator.block((2 * first - 1, 2 * last), (column, column));
                    }
                }
                let row = 2 * link;
                self.accumulator.block((row, row), (function_stem + 1, argument_stem - 1));
                pending.push(Pending { term: argument, left: argument_left, depth, mark });
                pending.push(Pending { term: function, left, depth, mark });
            }
        }
    }

    /// Draws a variable's stem in `column` from row `top` to row `bottom`,
    /// less the even rows up to `last_line` on which visible binders draw
    /// their lines.
    fn stem(&mut self, column: u64, top: u64, last_line: u64, bottom: u64) {
        let first_line = (top + 1).max(2 * self.free_depth);
        if first_line > last_line || last_line < top {
            self.accumulator.block((top, bottom), (column, column));
            return;
        }
        self.accumulator.block((top, first_line - 1), (column, column));
        self.accumulator.odd_rows(column, first_line, last_line);
        if last_line < bottom {
            self.accumulator.block((last_line + 1, bottom), (column, column));
        }
    }
}

/// Draws `count` stems of index `index`, which leave `part`, lying in the
/// column of output pixels `cell`, at the top: up the odd rows of the
/// bands of the picture between it and their binder, where the lines of
/// the binders in between own the even ones, and up both rows where those
/// binders are invisible, `free_depth` of them.
fn stems_up(
    accumulator: &mut Accumulator<'_>,
    free_depth: u64,
    (part, cell): (Pending, Cell),
    index: u64,
    count: u64,
) {
    let across_cells = accumulator.across().numerator();
    let lines_from = 2 * free_depth;
    let Cell { band, column } = cell;
    let binder = part.depth - 1 - index;
    let (top, bottom) = (2 * binder + 1, 2 * part.depth - 2);
    let width = count.wrapping_mul(across_cells);
    let first_line = (top + 1).max(lines_from);
    if first_line > bottom {
        accumulator.column_block(band, column, (top, bottom), width);
    } else {
        accumulator.column_block(band, column, (top, first_line - 1), width);
        accumulator.column_odd_rows(band, column, (first_line, bottom), width);
    }
}
