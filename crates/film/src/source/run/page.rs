//! The page a run shows at its beta-steps, and which page lit each block
//! of its display as the text scrolls.

use std::fmt;
use std::rc::Rc;

use lambda_diagram::{Layouter, Style};
use lambda_emulate::run::journal::Unpacker;
use lambda_library::Encoding;
use lambda_library::components::display::grid::Shape;
use lambda_library::components::display::interleaved::{InterleavedPage, InterleavedPageState};
use lambda_reduce::MachineOptions;
use lambda_term::{TermId, TermStore};

use super::RecordedRun;
use super::blocks::{Blocks, page_blocks};
use crate::source::SourceError;

/// A page of a run: the empty page is 0, and each append shown makes the
/// next.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct PageNumber(pub u32);

impl PageNumber {
    /// Its place among the pages.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// For each pixel of a display of `shape`, row after row, the page that
/// lit it, on page `page`, which lights `lit`, after a page that lit
/// `previous` on the pages it gives: a pixel lit before keeps its page, if
/// it has moved up the rows of text that the display has scrolled by, of
/// `pitch` pixel rows each, and a pixel lit for the first time is this
/// page's. The scroll is the least by which every pixel lit before and
/// still on the display is lit again; text is only added.
fn writers_after(
    previous: (&[bool], &[PageNumber]),
    lit: &[bool],
    (shape, pitch): (Shape, u32),
    page: PageNumber,
) -> Vec<PageNumber> {
    let (before, written) = previous;
    let columns = shape.columns as usize;
    let rows = shape.rows as usize;
    let pitch = (pitch as usize).max(1);
    let kept = |shift: usize| {
        (shift..rows).all(|row| {
            (0..columns).all(|column| {
                !before[row * columns + column] || lit[(row - shift) * columns + column]
            })
        })
    };
    let shift = (0..=rows / pitch).map(|scrolled| scrolled * pitch).find(|&shift| kept(shift));
    let shift = shift.unwrap_or(0);
    (0..rows * columns)
        .map(|at| {
            if !lit[at] {
                return PageNumber::default();
            }
            let from = at + shift * columns;
            if from < rows * columns && before[from] { written[from] } else { page }
        })
        .collect()
}

/// The page a run shows at its beta-steps: the empty page before the
/// first, then the result of every append once it is reduced, each with
/// its display's blocks.
pub struct RunPage {
    run: Rc<RecordedRun>,
    unpacker: Unpacker,
    layouter: Layouter,
    store: TermStore,
    /// The empty page's term and blocks, then every page's, once made.
    pages: Vec<Option<(TermId, Blocks)>>,
    /// For each page, once known, the page that lit each block of its
    /// display, as [`RunPage::writers`] gives them.
    writers: Vec<Option<Vec<PageNumber>>>,
    current: usize,
}

impl fmt::Debug for RunPage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RunPage")
            .field("run", &self.run)
            .field("current", &self.current)
            .finish_non_exhaustive()
    }
}

impl RunPage {
    /// The pages of `run`, at its start.
    ///
    /// # Errors
    ///
    /// Fails if the empty page's display cannot be averaged.
    pub fn new(run: Rc<RecordedRun>) -> Result<Self, SourceError> {
        let mut store = TermStore::new();
        let empty = InterleavedPageState::empty(&run.terminal);
        let empty = InterleavedPage::encode(&empty, &mut store).term();
        let mut layouter = Layouter::new(Style::Standard);
        let blocks = page_blocks(&mut layouter, &store, empty, run.layout())?;
        let mut pages = vec![Some((empty, blocks))];
        pages.resize(run.pages.len() + 1, None);
        let writers = vec![None; pages.len()];
        let unpacker = Unpacker::new(MachineOptions::DEFAULT);
        Ok(Self { run, unpacker, layouter, store, pages, writers, current: 0 })
    }

    /// The store the pages' terms are in.
    #[must_use]
    pub fn store(&self) -> &TermStore {
        &self.store
    }

    /// Makes the page shown after `beta_steps` beta-steps of the run.
    ///
    /// # Errors
    ///
    /// Fails if the page cannot be made from the journal or its display
    /// averaged.
    pub fn reach(&mut self, beta_steps: u64) -> Result<(), SourceError> {
        self.current = self.page_at(beta_steps).index();
        self.make(self.current)
    }

    /// Makes page `page`, if it is not made.
    fn make(&mut self, page: usize) -> Result<(), SourceError> {
        if self.pages[page].is_some() {
            return Ok(());
        }
        let run = &*self.run;
        // A page is shown from the beta-steps at which its append ends.
        let beta_steps = page.checked_sub(1).map_or(0, |append| run.pages[append].0);
        let term = run.page(beta_steps, &mut self.unpacker, &mut self.store)?;
        let blocks = page_blocks(&mut self.layouter, &self.store, term, run.layout())?;
        self.pages[page] = Some((term, blocks));
        Ok(())
    }

    /// The page shown after `beta_steps` beta-steps of the run.
    #[must_use]
    pub fn page_at(&self, beta_steps: u64) -> PageNumber {
        let shown = self.run.pages.partition_point(|&(from, _)| from <= beta_steps);
        PageNumber(u32::try_from(shown).expect("a run's pages are counted in 32 bits"))
    }

    /// For each block of the display of the page shown last, row after
    /// row, the page whose append lit it: text keeps the page that wrote
    /// it as the display scrolls, and a block of an unlit pixel gives the
    /// empty page.
    ///
    /// # Errors
    ///
    /// Fails if a page before it cannot be made from the journal or its
    /// display averaged.
    pub fn writers(&mut self) -> Result<&[PageNumber], SourceError> {
        let lit = |pages: &[Option<(TermId, Blocks)>], page: usize| -> Vec<bool> {
            let (_, blocks) = pages[page].as_ref().expect("made");
            blocks.levels.iter().map(|level| level.is_lit()).collect()
        };
        let known = (0..=self.current).rev().find(|&page| self.writers[page].is_some());
        let first = match known {
            Some(page) => page + 1,
            None => {
                // The empty page lights nothing a page writes.
                self.make(0)?;
                let empty = lit(&self.pages, 0);
                self.writers[0] = Some(vec![PageNumber::default(); empty.len()]);
                1
            }
        };
        for page in first..=self.current {
            self.make(page - 1)?;
            self.make(page)?;
            let shape = self.pages[page].as_ref().expect("made").1.shape;
            // A row of text is as many rows of blocks as of pixels, times
            // the blocks a pixel has down.
            let pitch = self.run.terminal.line() * shape.rows / self.run.layout().shape().rows;
            let before = lit(&self.pages, page - 1);
            let now = lit(&self.pages, page);
            let written = self.writers[page - 1].as_deref().expect("known");
            let number = PageNumber(u32::try_from(page).expect("counted in 32 bits"));
            let writers = writers_after((&before, written), &now, (shape, pitch), number);
            self.writers[page] = Some(writers);
        }
        Ok(self.writers[self.current].as_deref().expect("known"))
    }

    /// The run.
    #[must_use]
    pub fn run(&self) -> &RecordedRun {
        &self.run
    }

    /// The page shown last, its term and its display's blocks.
    #[must_use]
    pub fn current(&self) -> (TermId, &Blocks) {
        let (term, blocks) = self.pages[self.current].as_ref().expect("made when reached");
        (*term, blocks)
    }

    /// The beta-steps of the run.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.run.total()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pixel_keeps_the_page_that_lit_it_as_the_text_scrolls() {
        // Four columns, two rows of text of two pixel rows each.
        let shape = Shape { columns: 4, rows: 4 };
        let pages = |numbers: [u32; 16]| numbers.map(PageNumber).to_vec();
        let lit = |rows: [&str; 4]| -> Vec<bool> {
            rows.iter().flat_map(|row| row.chars().map(|pixel| pixel == '#')).collect()
        };
        let empty = lit(["....", "....", "....", "...."]);
        let first = lit(["##..", "#...", "....", "...."]);
        let none = pages([0; 16]);
        let written = writers_after((&empty, &none), &first, (shape, 2), PageNumber(1));
        assert_eq!(written, pages([1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
        // The second page writes on the second row of text.
        let second = lit(["##..", "#...", ".#..", "##.."]);
        let written = writers_after((&first, &written), &second, (shape, 2), PageNumber(2));
        assert_eq!(written, pages([1, 1, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 2, 2, 0, 0]));
        // The third scrolls up a row of text and writes on the last.
        let third = lit([".#..", "##..", "..##", "...."]);
        let written = writers_after((&second, &written), &third, (shape, 2), PageNumber(3));
        assert_eq!(written, pages([0, 2, 0, 0, 2, 2, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0]));
    }
}
