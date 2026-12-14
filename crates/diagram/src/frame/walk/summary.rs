//! What the walk knows of every distinct subterm before it starts: the
//! measures of its picture in 64 bits.
//!
//! A subterm's picture is the same wherever the subterm is drawn, except
//! for the stems of its free variables above it, so its width, how far
//! down it reaches, how many of its pixels are lit and how many stems
//! leave it at the top are worked out once per distinct subterm,
//! bottom-up: one step for every node of the term as a graph. Which
//! binders those stems go to is not kept: see [`free`](super::free).
//!
//! The *box* of a subterm at depth `d` whose picture reaches `h` bands
//! below its own is the rows from `2d − 1`, the upper row of its band, to
//! the last row its picture reaches: `2h + 2` rows in the standard style
//! and `2h` in the alternative one, where a variable ends a band higher
//! and so has no rows of its own. Its lit pixels are counted as the
//! [exclusive](crate::layout::exclusive) rule gives them out: a line owns
//! where a stem crosses it, a stem owns where a link ends on it. Inside
//! the box that is every line, link and extension of the subterm, and of
//! every stem the part from the top of the box down, those of its free
//! variables included.
//!
//! # Counts
//!
//! The width saturates, so `u64::MAX` means at least that much, and a
//! picture that wide is refused before anything is drawn. The lit pixels
//! and the free occurrences are counted modulo 2⁶⁴: every count the walk
//! hands on is a sum and difference of them that ends as the lit cells of
//! one output pixel, which are fewer than 2⁶⁴, so it comes out exact
//! whatever the parts wrapped around to on the way.

use lambda_term::traversal::{Folded, tabulate};
use std::cell::{Cell, RefCell};

use lambda_term::{Node, StoreId, TermId, TermStore, TermTable};

use super::free::FreeLists;
use crate::diagram::Style;

/// The pixels from the left edge of a variable to the left edge of the next.
pub(super) const VARIABLE_PITCH: u64 = 4;

/// The column of a variable's stem, from the left edge of the variable.
pub(super) const VARIABLE_STEM: u64 = 1;

/// The position-independent facts about the picture of one term.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Summary {
    /// The variable occurrences of the term as a tree. Saturating.
    pub(super) variables: u64,
    /// The lit pixels of the box, modulo 2⁶⁴.
    pub(super) lit: u64,
    /// The free occurrences, modulo 2⁶⁴: as many stems leave the box at
    /// its top.
    pub(super) free: u64,
    /// How many bands below its own the picture reaches. Saturating.
    pub(super) height: u32,
}

impl Summary {
    /// The distance from the left edge of the term to the left edge of
    /// whatever is drawn to its right. Saturating.
    pub(super) const fn pitch(self) -> u64 {
        self.variables.saturating_mul(VARIABLE_PITCH)
    }

    /// The width of the picture. Saturating.
    pub(super) const fn width(self) -> u64 {
        match self.pitch() {
            u64::MAX => u64::MAX,
            pitch => pitch - 1,
        }
    }

    /// The rows of the box: of the term's band and of every band below it
    /// that its picture reaches.
    pub(super) const fn rows(self, style: Style) -> u64 {
        let bands = self.height as u64;
        match style {
            Style::Standard => 2 * bands + 2,
            Style::Alternative => 2 * bands,
        }
    }
}

/// Where the stems of a term are that links reach in the alternative
/// style, in columns from its left edge; in the standard style both are
/// always [`VARIABLE_STEM`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Stems {
    /// The stem a link starts from when the term is a function.
    /// Saturating.
    pub(super) function: u64,
    /// The stem a link ends at when the term is an argument. Saturating.
    pub(super) argument: u64,
}

impl Stems {
    /// The stems of a variable, and those of every term in the standard
    /// style.
    const VARIABLE: Self = Self { function: VARIABLE_STEM, argument: VARIABLE_STEM };
}

/// The summaries of one table, and the scratch space that works them out.
#[derive(Clone, Debug)]
struct Measure {
    summaries: TermTable<Summary>,
    /// The stems of every subterm, in the alternative style only.
    stems: TermTable<Stems>,
    /// What finds the occurrences each new abstraction binds.
    lists: FreeLists,
    /// Those occurrences, for the abstractions of the measure under way.
    binds: TermTable<u64>,
}

impl Measure {
    const fn new() -> Self {
        Self {
            summaries: TermTable::new(),
            stems: TermTable::new(),
            lists: FreeLists::new(),
            binds: TermTable::new(),
        }
    }

    fn len(&self) -> usize {
        self.summaries.len()
    }

    fn bytes(&self) -> usize {
        let records = self.summaries.len() * size_of::<Summary>()
            + self.stems.len() * size_of::<Stems>()
            + self.binds.len() * size_of::<u64>();
        let indices =
            (self.summaries.index_cells() + self.stems.index_cells() + self.binds.index_cells())
                * 4;
        records + indices + self.lists.bytes()
    }

    fn clear(&mut self) {
        self.summaries.clear();
        self.stems.clear();
        self.lists.clear();
        self.binds.clear();
    }

    /// Empties a scratch space that holds more than [`SCRATCH_SUBTERMS`],
    /// and gives back its memory: one constant of a model, its output
    /// layer, can take gigabytes to measure, which the frames after it
    /// need for other things.
    fn make_room(&mut self) {
        if self.len() > SCRATCH_SUBTERMS || self.binds.len() > SCRATCH_SUBTERMS {
            *self = Self::new();
        }
    }

    /// The stems of a term in this table, in the alternative style.
    fn stems(&self, term: TermId) -> Option<Stems> {
        self.stems.get(term).copied()
    }

    /// Summarises `term` and every subterm of it not in the table yet,
    /// counts those in `measured`, and returns the summary of `term`.
    fn measure(
        &mut self,
        style: Style,
        store: &TermStore,
        term: TermId,
        measured: &mut u64,
    ) -> Summary {
        let Self { summaries, stems, lists, binds } = self;
        summaries.attach(store);
        stems.attach(store);
        // What each new abstraction binds, from free lists that are not
        // kept.
        binds.attach(store);
        binds.clear();
        let new = |term: TermId| !summaries.contains(term);
        lists.bound(store, term, new, |abstraction, count| {
            if !summaries.contains(abstraction) {
                binds.insert(abstraction, count);
            }
        });
        tabulate(store, term, summaries, |term, folded| {
            *measured += 1;
            match folded {
                Folded::Var(_) => {
                    if style == Style::Alternative {
                        stems.insert(term, Stems::VARIABLE);
                    }
                    Summary {
                        variables: 1,
                        lit: match style {
                            // Both rows of its band.
                            Style::Standard => 2,
                            // It ends a band higher: nothing of it is in its band.
                            Style::Alternative => 0,
                        },
                        free: 1,
                        height: 0,
                    }
                }
                Folded::Abs(body) => {
                    if style == Style::Alternative {
                        let Node::Abs(inner) = store.node(term) else { unreachable!() };
                        stems.insert(term, stems_of(stems, inner));
                    }
                    let bound = *binds.get(term).expect("every new abstraction is counted");
                    let free = body.free.wrapping_sub(bound);
                    // The upper row of its band holds the stems of its free
                    // variables, the lower one its line.
                    let line = body.width();
                    Summary {
                        variables: body.variables,
                        lit: body.lit.wrapping_add(free).wrapping_add(line),
                        free,
                        height: body.height.saturating_add(1),
                    }
                }
                Folded::App(function, argument) => {
                    let link_band = function.height.max(argument.height);
                    let (function_tail, argument_tail) = (
                        u64::from(link_band - function.height),
                        u64::from(link_band - argument.height),
                    );
                    let (extensions, link) = match style {
                        // The function's stem is carried from below the
                        // function to a band below the link, the argument's
                        // to the link; the link's ends are the stems'.
                        Style::Standard => (
                            2 * (function_tail + 1) + 2 * argument_tail,
                            function.pitch().wrapping_sub(1),
                        ),
                        // Both stems from the band the part ends in down to
                        // the link, which joins the inner ends of the parts.
                        Style::Alternative => {
                            let Node::App(left, right) = store.node(term) else { unreachable!() };
                            let (left, right) = (stems_of(stems, left), stems_of(stems, right));
                            let pitch = function.pitch();
                            stems.insert(
                                term,
                                Stems {
                                    function: pitch.saturating_add(right.argument),
                                    argument: left.function,
                                },
                            );
                            let link = pitch
                                .wrapping_add(right.argument)
                                .wrapping_sub(left.function)
                                .wrapping_sub(1);
                            (2 * function_tail + 2 + 2 * argument_tail + 2, link)
                        }
                    };
                    Summary {
                        variables: function.variables.saturating_add(argument.variables),
                        lit: function
                            .lit
                            .wrapping_add(argument.lit)
                            .wrapping_add(extensions)
                            .wrapping_add(link),
                        free: function.free.wrapping_add(argument.free),
                        height: link_band.saturating_add(1),
                    }
                }
            }
        })
    }
}

/// The subterms of constants whose summaries are kept in the
/// scratch space at most, past which it is emptied before it measures
/// another: about 150 MB. The crate's own tests take a handful, so that
/// every picture they draw goes into constants measured again.
const SCRATCH_SUBTERMS: usize = if cfg!(test) { 16 } else { 1 << 22 };

/// The summaries of the subterms met so far, in one style.
///
/// Those of the insides of a constant, a subterm closed and in normal
/// form, are not kept. A model's weights are constants in every frame of
/// its run, and as many subterms as the model has weights: kept, their
/// summaries would take several times the memory of the store that holds
/// them. Only the subterms outside constants are kept, and the constants
/// that border them; the insides of those are measured in a scratch
/// space, which is emptied once it holds [`SCRATCH_SUBTERMS`], and
/// measured again when the walk goes into them. It goes into few: only
/// into those that reach over a boundary between output pixels. A term
/// that runs, a frame of a run, has redexes along its spine, which are
/// not constants and are kept.
#[derive(Clone, Debug)]
pub(super) struct Summaries {
    style: Style,
    /// The summaries of the subterms outside constants, and of the
    /// constants next to them.
    kept: Measure,
    /// The summaries of the insides of constants, while they last.
    scratch: RefCell<Measure>,
    /// The subterms measured into the scratch space by the walk, not yet
    /// counted.
    remeasured: Cell<u64>,
    /// The subterms met looking for the constants, and the stack of that
    /// search.
    seen: TermTable<()>,
    stack: Vec<TermId>,
    /// The store the summaries are about.
    store: Option<StoreId>,
}

impl Summaries {
    /// Nothing summarised yet.
    pub(super) const fn new(style: Style) -> Self {
        Self {
            style,
            kept: Measure::new(),
            scratch: RefCell::new(Measure::new()),
            remeasured: Cell::new(0),
            seen: TermTable::new(),
            stack: Vec::new(),
            store: None,
        }
    }

    /// The style the summaries are of.
    pub(super) const fn style(&self) -> Style {
        self.style
    }

    /// The number of subterms summarised: kept, and in the scratch space.
    pub(super) fn len(&self) -> usize {
        self.kept.len() + self.scratch.borrow().len()
    }

    /// The number of subterms whose summaries are kept.
    pub(super) fn kept(&self) -> usize {
        self.kept.len()
    }

    /// The bytes the summaries take: the records, the indices that find
    /// them, and the scratch space of the free lists.
    pub(super) fn bytes(&self) -> usize {
        self.kept.bytes()
            + self.scratch.borrow().bytes()
            + self.seen.len()
            + self.seen.index_cells() * 4
            + self.stack.capacity() * size_of::<TermId>()
    }

    /// The most entries of free lists the measures held at once.
    pub(super) fn peak_free_entries(&self) -> u64 {
        self.kept.lists.peak().max(self.scratch.borrow().lists.peak())
    }

    /// Forgets every summary and keeps the memory.
    pub(super) fn clear(&mut self) {
        self.kept.clear();
        self.scratch.get_mut().clear();
        self.seen.clear();
    }

    /// The subterms the walk measured into the scratch space since the
    /// last call.
    pub(super) fn take_remeasured(&self) -> u64 {
        self.remeasured.replace(0)
    }

    /// Summarises `term` and every subterm of it not summarised yet,
    /// counts those in `measured`, and returns the summary of `term`. The
    /// constants are measured in the scratch space, and only their own
    /// summaries kept.
    pub(super) fn measure(
        &mut self,
        store: &TermStore,
        term: TermId,
        measured: &mut u64,
    ) -> Summary {
        if self.store != Some(store.identity()) {
            self.clear();
            self.store = Some(store.identity());
        }
        self.kept.summaries.attach(store);
        if let Some(&summary) = self.kept.summaries.get(term) {
            return summary;
        }
        self.keep_constants(store, term, measured);
        self.scratch.get_mut().make_room();
        self.kept.measure(self.style, store, term, measured)
    }

    /// Keeps the summaries of the constants of `root` that are not inside
    /// constants, and that are not kept: each measured in the scratch
    /// space.
    fn keep_constants(&mut self, store: &TermStore, root: TermId, measured: &mut u64) {
        let Self { style, kept, scratch, seen, stack, .. } = self;
        let scratch = scratch.get_mut();
        seen.attach(store);
        seen.clear();
        stack.clear();
        stack.push(root);
        while let Some(term) = stack.pop() {
            if kept.summaries.contains(term) || seen.insert(term, ()).is_some() {
                continue;
            }
            if is_constant(store, term) {
                scratch.make_room();
                let summary = scratch.measure(*style, store, term, measured);
                kept.summaries.insert(term, summary);
                if let Some(stems) = scratch.stems(term) {
                    kept.stems.attach(store);
                    kept.stems.insert(term, stems);
                }
                continue;
            }
            match store.node(term) {
                Node::Var(_) => {}
                Node::Abs(body) => stack.push(body),
                Node::App(function, argument) => stack.extend([function, argument]),
            }
        }
    }

    /// The summary of a subterm of a term that has been
    /// [measured](Self::measure): kept, or in the scratch space, where it
    /// is measured again if it has gone.
    pub(super) fn get(&self, store: &TermStore, term: TermId) -> Summary {
        if let Some(&summary) = self.kept.summaries.get(term) {
            return summary;
        }
        let mut scratch = self.scratch.borrow_mut();
        if let Some(&summary) = scratch.summaries.get(term) {
            return summary;
        }
        scratch.make_room();
        let mut measured = 0;
        let summary = scratch.measure(self.style, store, term, &mut measured);
        self.remeasured.set(self.remeasured.get() + measured);
        summary
    }

    /// Readies the summaries of the insides of `term`, which the walk is
    /// about to go into: if it is a constant and not in the scratch space,
    /// the space is emptied and it is measured there. The walk goes into a
    /// subterm's parts one after another, depth first, so the space holds
    /// the insides of one constant at a time.
    pub(super) fn enter(&self, store: &TermStore, term: TermId) {
        if !is_constant(store, term) {
            return;
        }
        let mut scratch = self.scratch.borrow_mut();
        if scratch.summaries.contains(term) {
            return;
        }
        scratch.make_room();
        scratch.clear();
        let mut measured = 0;
        scratch.measure(self.style, store, term, &mut measured);
        self.remeasured.set(self.remeasured.get() + measured);
    }

    /// The stems links reach in a subterm of a term that has been
    /// measured.
    pub(super) fn stems(&self, store: &TermStore, term: TermId) -> Stems {
        match self.style {
            Style::Standard => Stems::VARIABLE,
            Style::Alternative => {
                if let Some(stems) = self.kept.stems(term) {
                    return stems;
                }
                self.get(store, term);
                let stems = self.scratch.borrow().stems(term);
                stems.expect("a measured term has its stems")
            }
        }
    }
}

/// Whether `term` is a constant, closed and in normal form, whose insides
/// are not kept.
fn is_constant(store: &TermStore, term: TermId) -> bool {
    store.is_closed(term) && store.is_normal(term)
}

/// The stems of a term measured in the alternative style.
fn stems_of(stems: &TermTable<Stems>, term: TermId) -> Stems {
    *stems.get(term).expect("a part is measured before the term it is part of")
}
