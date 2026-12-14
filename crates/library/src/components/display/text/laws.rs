//! How the cost of writing text grows: with the bytes written, the same
//! for each whatever came before, but for scrolling.
//!
//! A byte costs the test for a line feed and a level of the font's trie,
//! and a character the stamp of its glyph, which writes its lit pixels a
//! row of the display at a time; the cursor moves on by taking the head of
//! a list. On a terminal of one cell every character after the first goes
//! on to the next row, which is not there, and scrolls, so appending `n`
//! bytes of one character costs a polynomial of degree one in `n`, and
//! appending one more to a page of any length costs the same, a polynomial
//! of degree zero. A run of `k` pieces of one byte each costs as much a
//! piece: an append, and the page taken apart once to be a value before
//! the next. The exact counts are in the
//! [table of closed forms](crate::cost::law).
//!
//! A run holds one page at a time: each is taken apart into the next, and
//! the paths of the display that a write did not rebuild are shared with
//! the page before. So on a page of one cell what survives a collection
//! stays under a ceiling however many pieces are written, on a machine
//! that collects whenever its heap has doubled. A page of three or more
//! rows does not yet: its scroll makes the new trie inside a binder for
//! every node of the old one, more than the 62 innermost binders of an
//! environment that the machine's collector tells apart, so each node it
//! makes keeps them all, the old trie with them, and so every display
//! before. The law of a page of six rows waits on the collector (see the
//! ignored test of a run on a tall page).

use std::ops::RangeInclusive;
use std::rc::Rc;

use lambda_reduce::{CollectionPolicy, MachineOptions};

use super::checks::layout;
use super::{DisplayText, Page, PageState, Terminal, TextLayout, font_term};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::cost::law::{Growth, Pattern, Shape as LawShape, Unit, Workload};
use crate::encoding::Encoding;
use crate::reference::Specified;
use crate::typed::{Byte, Function3, List};

/// `count` bytes of `a`.
fn letters(count: u64) -> Vec<u8> {
    vec![b'a'; usize::try_from(count).expect("a law's size is small")]
}

/// The machine of the law of memory: it collects whenever the heap has
/// doubled, from the start.
const COLLECTING: MachineOptions =
    MachineOptions { collection: CollectionPolicy::STRESS, ..MachineOptions::DEFAULT };

/// The pieces of a run in the law of memory, for each unit of the size.
const PIECES_PER_SIZE: u64 = 16;

/// A terminal of 4 × 6 cells of unscii-8's letters, its pixels of the
/// smallest size: a page whose scroll binds rows more than 62 binders
/// deep.
#[cfg(test)]
fn tall() -> Rc<TextLayout> {
    use super::{GlyphSet, Leading};
    use crate::components::display::grid::Shape;
    use crate::components::display::pixel::{Binary, PixelSize};

    let glyphs = Rc::new(GlyphSet::unscii_8().in_range('a'..='z'));
    let binary = Binary::new(PixelSize::new(PixelSize::MIN).expect("the smallest size"));
    let cells = Shape { columns: 4, rows: 6 };
    Rc::new(TextLayout::new(glyphs, cells, Leading(1), binary).expect("a terminal"))
}

/// The law of memory of `display_text_run` from an empty page of the
/// terminal of `layout`, written a piece of one byte at a time: what
/// survives a collection lies in `leading` however many pieces there are.
fn held_pages(
    name: &'static str,
    run: Specified<Function3<Terminal, Page, List<List<Byte>>, Page>>,
    layout: fn() -> Rc<TextLayout>,
    leading: RangeInclusive<u64>,
) -> Growth {
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input| {
            let layout = layout();
            let page = PageState::empty(&layout);
            let store = library.store_mut();
            let terminal = layout.term(store, DEFAULT_NODE_LIMIT).expect("a small font");
            let page = Specified::value(page, store);
            let count = PIECES_PER_SIZE * input.size;
            let count = usize::try_from(count).expect("a law's size is small");
            let pieces: Specified<List<List<Byte>>> =
                Specified::value(vec![letters(1); count], store);
            run.apply(&terminal, store).apply(&page, store).apply(&pieces, store).term().term()
        }),
        patterns: vec![Pattern::Ones],
        sizes: 2..=8,
        unit: Unit::PeakSurvivors,
        machine: COLLECTING,
        shape: LawShape::Bounded { degree: 0, leading },
    }
}

/// The law of memory of a run on a [tall](tall) page, which does not hold
/// yet: see the [module](self). Checked by an ignored test, and one of the
/// group's laws once it holds.
#[cfg(test)]
pub(super) fn tall_page(group: &DisplayText) -> Growth {
    held_pages(
        "display_text_run (an empty page of 4 × 6 cells of unscii-8, 16k pieces of a byte)",
        group.run(),
        tall,
        8_000..=14_000,
    )
}

/// The laws of the group.
pub(super) fn laws(group: &DisplayText) -> Vec<Growth> {
    let (append, after, glyphs, run) =
        (group.append(), group.append(), group.glyphs(), group.run());
    vec![
        Growth {
            name: "display_text_append (an empty page of one cell, n bytes)".into(),
            workload: Workload::new(move |library, input| {
                let layout = layout(1, 1);
                let page = PageState::empty(&layout);
                let store = library.store_mut();
                let terminal = layout.term(store, DEFAULT_NODE_LIMIT).expect("a small font");
                let page = Specified::value(page, store);
                let bytes: Specified<List<Byte>> = Specified::value(letters(input.size), store);
                append
                    .apply(&terminal, store)
                    .apply(&page, store)
                    .apply(&bytes, store)
                    .term()
                    .term()
            }),
            patterns: vec![Pattern::Ones],
            sizes: 2..=9,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: LawShape::Polynomial { degree: 1, leading: 190..=280 },
        },
        Growth {
            name: "display_text_append (a page of one cell after n bytes, one more)".into(),
            workload: Workload::new(move |library, input| {
                let layout = layout(1, 1);
                let page = PageState::empty(&layout)
                    .appended(&layout, &letters(input.size))
                    .expect("a page of the terminal");
                let store = library.store_mut();
                let terminal = layout.term(store, DEFAULT_NODE_LIMIT).expect("a small font");
                let page = Specified::value(page, store);
                let bytes: Specified<List<Byte>> = Specified::value(letters(1), store);
                after.apply(&terminal, store).apply(&page, store).apply(&bytes, store).term().term()
            }),
            patterns: vec![Pattern::Ones],
            sizes: 1..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: LawShape::Polynomial { degree: 0, leading: 230..=340 },
        },
        Growth {
            name: "display_text_glyphs (n bytes)".into(),
            workload: Workload::new(move |library, input| {
                let font = layout(1, 1).glyphs().clone();
                let store = library.store_mut();
                let font = font_term(&font, store, DEFAULT_NODE_LIMIT).expect("a small font");
                let bytes = <List<Byte>>::encode(&letters(input.size), store);
                glyphs.term().apply(font.term(), store).apply(bytes, store).term()
            }),
            patterns: vec![Pattern::Ones],
            sizes: 1..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: LawShape::Polynomial { degree: 1, leading: 40..=70 },
        },
        Growth {
            name: "display_text_run (an empty page of one cell, k pieces of a byte)".into(),
            workload: Workload::new(move |library, input| {
                let layout = layout(1, 1);
                let page = PageState::empty(&layout);
                let store = library.store_mut();
                let terminal = layout.term(store, DEFAULT_NODE_LIMIT).expect("a small font");
                let page = Specified::value(page, store);
                let count = usize::try_from(input.size).expect("a law's size is small");
                let pieces: Specified<List<List<Byte>>> =
                    Specified::value(vec![letters(1); count], store);
                run.apply(&terminal, store).apply(&page, store).apply(&pieces, store).term().term()
            }),
            patterns: vec![Pattern::Ones],
            sizes: 1..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: LawShape::Polynomial { degree: 1, leading: 240..=360 },
        },
        // The run holds one page: as many objects survive after 32 pieces
        // as after 128, a few more with closed sharing than without.
        held_pages(
            "display_text_run (an empty page of one cell, 16k pieces of a byte)",
            group.run(),
            || layout(1, 1),
            110..=200,
        ),
    ]
}
