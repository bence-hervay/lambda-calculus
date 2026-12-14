use std::collections::HashSet;
use std::num::NonZeroU32;
use std::rc::Rc;

use lambda_reduce::{Fuel, Machine, MachineOptions, Outcome, ReadBackLimit};
use lambda_syntax::LineNumber;
use lambda_term::operations::Instantiator;
use lambda_term::{Node, NodeLimit, TermId, TermStore};

use super::build::Terms;
use super::checks::{byte_strings, font, layout};
use super::glyph::{self, Writes};
use super::*;
use crate::StandardLibrary;
use crate::components::display::grid::{Display, Position, Shape};
use crate::components::display::pixel::{Binary, PixelSize};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::encoding::{Encoding, Found};
use crate::reference::Specified;
use crate::typed::{Byte, List};

fn height(rows: u32) -> NonZeroU32 {
    NonZeroU32::new(rows).unwrap()
}

#[test]
fn a_hex_file_is_read_a_glyph_a_line_whatever_the_width() {
    let source = "0041:81FF\r\n\n2500:00FF0000\n10FFFF:0000\n";
    let glyphs = read_hex(source, height(2)).unwrap();
    assert_eq!(glyphs.len(), 3);
    assert_eq!(glyphs[0].character, 'A');
    assert_eq!(glyphs[0].bitmap.to_string(), "#......#\n########\n");
    assert_eq!(glyphs[1].bitmap.size(), GlyphSize::new(16, 2).unwrap());
    assert_eq!(
        glyphs[1].bitmap.to_string(),
        format!("{}{}\n{}\n", ".".repeat(8), "#".repeat(8), ".".repeat(16))
    );
    assert_eq!(glyphs[2].character, '\u{10FFFF}');
}

#[test]
fn every_malformed_line_of_a_hex_file_is_refused_with_its_number() {
    let line = |number: u32| LineNumber::new(number);
    let error = |source: &str, rows: u32| read_hex(source, height(rows)).unwrap_err();
    assert_eq!(
        error("0041:00\n0042 00\n", 1),
        HexError { line: line(2), kind: HexErrorKind::NoColon }
    );
    assert_eq!(
        error("\n\n:00\n", 1),
        HexError { line: line(3), kind: HexErrorKind::CodePoint { found: String::new() } }
    );
    assert_eq!(error("0000041:00\n", 1).kind, HexErrorKind::CodePoint { found: "0000041".into() });
    assert_eq!(error("00G1:00\n", 1).kind, HexErrorKind::CodePoint { found: "00G1".into() });
    assert_eq!(error("D800:00\n", 1).kind, HexErrorKind::NoCharacter { code: 0xD800 });
    assert_eq!(error("110000:00\n", 1).kind, HexErrorKind::NoCharacter { code: 0x11_0000 });
    assert_eq!(error("0041:0x\n", 1).kind, HexErrorKind::NotHexadecimal { column: 7 });
    assert_eq!(error("0041:\n", 1).kind, HexErrorKind::Length { digits: 0, height: height(1) });
    assert_eq!(error("0041:000\n", 1).kind, HexErrorKind::Length { digits: 3, height: height(1) });
    assert_eq!(error("0041:0000\n", 4).kind, HexErrorKind::Length { digits: 4, height: height(4) });
    assert_eq!(
        error("0041:00\n0042:00\n41:FF\n", 1),
        HexError { line: line(3), kind: HexErrorKind::Repeated { character: 'A', first: line(1) } }
    );
    assert_eq!(
        error("0041:00\n0041:00\n", 1).to_string(),
        "line 2: U+0041 has a glyph already, on line 1"
    );
}

#[test]
fn a_font_from_hex_keeps_its_narrowest_glyphs_and_a_replacement() {
    let glyphs = read_hex("0000:0000\n0041:81\nFFFD:FF\n2500:00FF\n", height(1)).unwrap();
    let font = GlyphSet::from_hex(&glyphs).unwrap();
    assert_eq!(font.size(), GlyphSize::new(8, 1).unwrap());
    assert_eq!(font.len(), 2);
    assert_eq!(font.left_out(), 2);
    assert_eq!(font.replacement().to_string(), "########\n");
    assert_eq!(font.drawn('Z'), font.replacement());
    let cut = font.for_text("AB");
    assert_eq!((cut.len(), cut.left_out()), (1, 3));
    assert_eq!(cut.replacement(), font.replacement());
    assert_eq!(GlyphSet::from_hex(&[]), Err(FontError::NoGlyphs));
    let wide = GlyphBitmap::blank(GlyphSize::new(2, 1).unwrap());
    assert!(matches!(
        GlyphSet::new(GlyphSize::new(1, 1).unwrap(), [('x', wide)]),
        Err(FontError::WrongSize { character: 'x', .. })
    ));
    // Without a replacement character of its own, a font draws the outline.
    assert_eq!(super::checks::font().replacement().to_string(), "##\n##\n##\n");
}

#[test]
fn a_glyph_is_a_program_that_reads_back() {
    let mut store = TermStore::new();
    for glyph in font().characters().map(|character| font().drawn(character).clone()) {
        let term = Glyph::encode(&glyph, &mut store).term();
        assert_eq!(Glyph::decode(&store, term).as_ref(), Ok(&glyph));
    }
    let empty = GlyphBitmap::blank(GlyphSize::new(3, 2).unwrap());
    let term = Glyph::encode(&empty, &mut store).term();
    assert_eq!(Glyph::decode(&store, term), Ok(empty));
    let other = store.var(lambda_term::Index::ZERO);
    let other = store.abs(other);
    assert!(Glyph::decode(&store, other).is_err());
}

#[test]
fn a_glyph_s_program_in_a_font_reduces_to_the_glyph() {
    let mut store = TermStore::new();
    let font = font();
    let mut glyphs: Vec<GlyphBitmap> =
        font.characters().map(|character| font.drawn(character).clone()).collect();
    glyphs.extend([GlyphBitmap::blank(font.size()), GlyphBitmap::full(font.size())]);
    let writes = Writes::new(&mut Terms::new(&mut store));
    for glyph in glyphs {
        let program = glyph::program(&mut Terms::new(&mut store), &writes, &glyph);
        let reduced =
            lambda_reduce::normalize(&mut store, program, Fuel::UNLIMITED, ReadBackLimit::DEFAULT);
        let Outcome::Finished(normal_form) = reduced.unwrap().outcome else {
            panic!("a program ends")
        };
        assert_eq!(normal_form, Glyph::encode(&glyph, &mut store).term(), "{glyph}");
    }
}

#[test]
#[ignore = "waits on the machine's collector telling apart every binder a closure's code uses, \
            not only the 62 innermost: a tall page's scroll makes its trie deeper, so every \
            page it makes keeps the one before"]
fn a_run_on_a_tall_page_holds_one_page_at_a_time() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let law = super::laws::tall_page(&components.display.text);
    if let Err(failure) = law.check(&mut library, Fuel::UNLIMITED) {
        panic!("{failure}");
    }
}

#[test]
fn the_default_terminal_is_made_within_the_default_limit_on_nodes() {
    let layout = Rc::new(TextLayout::default());
    let nodes = layout.glyphs().term_nodes();
    assert!(DEFAULT_NODE_LIMIT.allows(nodes as u64), "the default font takes {nodes} nodes");
    let mut store = TermStore::new();
    layout.term(&mut store, DEFAULT_NODE_LIMIT).expect("the default terminal fits");
    assert!(DEFAULT_NODE_LIMIT.allows(store.len() as u64), "with its display, {}", store.len());
}

#[test]
fn a_font_term_is_counted_before_it_is_made() {
    let glyphs = Rc::new(font());
    let nodes = glyphs.term_nodes();
    let mut store = TermStore::new();
    let before = store.len();
    let refused = font_term(&glyphs, &mut store, lambda_term::NodeLimit::nodes(nodes as u64 - 1));
    assert_eq!(refused.err().map(|error| error.nodes), Some(nodes));
    assert_eq!(store.len(), before, "nothing is made");
    font_term(&glyphs, &mut store, lambda_term::NodeLimit::nodes(nodes as u64)).unwrap();
    assert!(store.len() - before <= nodes);
}

#[test]
fn a_font_term_grows_with_its_glyphs_and_their_starts() {
    let whole = font();
    let ascii = whole.only(|character| character.is_ascii());
    let one_start = whole.only(|character| character.is_ascii() || character == 'é');
    // A level of 511 nodes for the first byte, and one for every start
    // that a glyph has: é starts with one byte, ─ and 😀 with two and three.
    assert!(ascii.term_nodes() < one_start.term_nodes());
    assert!(one_start.term_nodes() < whole.term_nodes());
}

#[test]
fn appending_in_pieces_split_anywhere_draws_what_appending_the_whole_does() {
    let layout = layout(3, 2);
    let empty = PageState::empty(&layout);
    for bytes in byte_strings() {
        let whole = empty.appended(&layout, &bytes).unwrap();
        for split in 0..=bytes.len() {
            let (first, second) = bytes.split_at(split);
            let halves = empty.appended(&layout, first).unwrap().appended(&layout, second).unwrap();
            assert_eq!(halves, whole, "{bytes:?} split at {split}");
        }
        let one_at_a_time = bytes
            .iter()
            .fold(empty.clone(), |page, &byte| page.appended(&layout, &[byte]).unwrap());
        assert_eq!(one_at_a_time, whole, "{bytes:?} a byte at a time");
    }
}

#[test]
fn appending_in_pieces_as_terms_reduces_to_the_page_of_the_whole() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let text = &components.display.text;
    let layout = layout(3, 2);
    let terminal = layout.term(library.store_mut(), DEFAULT_NODE_LIMIT).unwrap();
    let bytes = "a─b\n😀éab".as_bytes();
    let whole = PageState::empty(&layout).appended(&layout, bytes).unwrap();
    for split in 0..=bytes.len() {
        let mut page = text.empty().apply(&terminal, library.store_mut());
        for piece in [&bytes[..split], &bytes[split..]] {
            let piece: Specified<List<Byte>> =
                Specified::value(piece.to_vec(), library.store_mut());
            let append = text.append().apply(&terminal, library.store_mut());
            page = append.apply(&page, library.store_mut()).apply(&piece, library.store_mut());
        }
        assert_eq!(
            library.evaluate(page.term(), Fuel::DEFAULT).as_ref(),
            Ok(&whole),
            "split at {split}"
        );
    }
}

/// The shared form with every binding of a closed abstraction on its
/// spine of bindings contracted: what the machine shows once it writes a
/// closed value wherever it is used, however large. Until it does, a value
/// used twice is bound at the root and every use written as a variable: a
/// pixel, and a part of the display the page shares with the terminal's
/// blank one, which is as large as a row.
fn constants_in_place(store: &mut TermStore, term: TermId) -> TermId {
    let mut instantiator = Instantiator::new();
    let mut kept = Vec::new();
    let mut now = term;
    while let Node::App(function, definition) = store.node(now) {
        let Node::Abs(body) = store.node(function) else { break };
        if matches!(store.node(definition), Node::Abs(_)) && store.is_closed(definition) {
            now = instantiator.instantiate(store, body, definition).unwrap().term;
        } else {
            kept.push(definition);
            now = body;
        }
    }
    while let Some(definition) = kept.pop() {
        let function = store.abs(now);
        now = store.app(function, definition);
    }
    now
}

/// Whether `part` is a subterm of `term`.
fn occurs(store: &TermStore, term: TermId, part: TermId) -> bool {
    let mut seen = HashSet::new();
    let mut pending = vec![term];
    while let Some(now) = pending.pop() {
        if now == part {
            return true;
        }
        if seen.insert(now) {
            match store.node(now) {
                Node::Var(_) => {}
                Node::Abs(body) => pending.push(body),
                Node::App(function, argument) => pending.extend([function, argument]),
            }
        }
    }
    false
}

/// Runs `display_text_run` on the machine a beta-step at a time and
/// checks that its shared form shows every page the pieces make, whole, in
/// turn: each page a value, its display and cursor built, before the next
/// piece is appended to it.
fn check_pages_between_pieces(constants_written_in_place: bool) {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let layout = layout(3, 2);
    let pieces: Vec<Vec<u8>> =
        vec![b"ab".to_vec(), vec![b' ', 0xC3], vec![0xA9, b'b', b'a'], b"\nab".to_vec()];
    let mut page = PageState::empty(&layout);
    let mut pages = Vec::new();
    for piece in &pieces {
        page = page.appended(&layout, piece).unwrap();
        pages.push(page.clone());
    }
    let store = library.store_mut();
    let terminal = layout.term(store, DEFAULT_NODE_LIMIT).unwrap();
    let start = Specified::value(PageState::empty(&layout), store);
    let pieces: Specified<List<List<Byte>>> = Specified::value(pieces, store);
    let run = components.display.text.run();
    let term = run.apply(&terminal, store).apply(&start, store).apply(&pieces, store).term().term();
    let linked = library.link(term).term;
    let store = library.store_mut();
    let wanted: Vec<TermId> = pages.iter().map(|page| Page::encode(page, store).term()).collect();
    let mut machine = Machine::new(store, linked, MachineOptions::DEFAULT).unwrap();
    let mut seen = 0;
    while seen < wanted.len() {
        let outcome = machine.run(store, Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap();
        if let Outcome::Finished(_) = outcome {
            break;
        }
        let shared = machine.shared_form(store, NodeLimit::UNLIMITED).unwrap().term();
        let shown =
            if constants_written_in_place { constants_in_place(store, shared) } else { shared };
        if occurs(store, shown, wanted[seen]) {
            seen += 1;
        }
    }
    assert_eq!(seen, wanted.len(), "the page after piece {} was never shown whole", seen + 1);
}

#[test]
fn on_the_machine_every_page_of_a_run_is_a_value_shown_whole() {
    check_pages_between_pieces(true);
}

#[test]
fn on_the_machine_every_page_of_a_run_is_drawn_whole() {
    check_pages_between_pieces(false);
}

#[test]
fn a_page_s_display_is_its_first_field_and_only_a_page_has_one() {
    let layout = layout(3, 2);
    let page = PageState::empty(&layout).appended(&layout, b"ab\nb").unwrap();
    let mut store = TermStore::new();
    let term = Page::encode(&page, &mut store).term();
    let display = Display::encode(page.canvas(), &mut store).term();
    assert_eq!(Page::display(&store, term), Ok(display));
    let parse = |text: &str, store: &mut TermStore| {
        lambda_syntax::de_bruijn::parse(text, store, lambda_syntax::de_bruijn::IndexBase::Zero)
            .unwrap()
    };
    let applied = parse("(λ 0) (λ 0)", &mut store);
    let found = Page::display(&store, applied).unwrap_err().found;
    assert_eq!(found, Found::Binders { expected: 1, found: 0 });
    for other in ["λ 0 (λ 0)", "λ (λ 0) (λ 0) (λ 0) (λ 0) (λ 0) (λ 0) (λ 0)"] {
        let other = parse(other, &mut store);
        assert_eq!(Page::display(&store, other).unwrap_err().found, Found::Body, "{other:?}");
    }
}

#[test]
fn a_page_keeps_the_last_rows_of_a_long_text() {
    let layout = layout(2, 2);
    let page = PageState::empty(&layout).appended(&layout, b"aa\nbb\nab").unwrap();
    let last = PageState::empty(&layout).appended(&layout, b"bb\nab").unwrap();
    assert_eq!(page, last);
    assert_eq!(page.cursor(), Cursor { column: 2, row: 1 });
    let full = page.appended(&layout, b"\n").unwrap();
    assert_eq!(full.cursor(), Cursor { column: 0, row: 1 });
    assert_eq!(full, PageState::empty(&layout).appended(&layout, b"ab\n").unwrap());
}

#[test]
fn a_page_reads_back_and_refuses_another_terminal() {
    let layout = layout(3, 2);
    let mut store = TermStore::new();
    for before in [&b""[..], b"aba", &[b'a', 0xF0, 0x9F], b"\n\n\n"] {
        let page = PageState::empty(&layout).appended(&layout, before).unwrap();
        let term = Page::encode(&page, &mut store).term();
        assert_eq!(Page::decode(&store, term).as_ref(), Ok(&page));
    }
    let other = super::checks::layout(2, 2);
    assert_eq!(PageState::empty(&layout).appended(&other, b"a"), Err(OtherTerminal));
    let binary = Binary::new(PixelSize::new(3).unwrap());
    let cells = Shape { columns: 3, rows: 2 };
    let larger = TextLayout::new(Rc::new(font()), cells, Leading(1), binary).unwrap();
    let tighter = super::checks::layout_with(3, 2, Leading(0));
    assert_eq!(PageState::empty(&layout).appended(&tighter, b"a"), Err(OtherTerminal));
    assert_eq!(PageState::empty(&layout).appended(&larger, b"a"), Err(OtherTerminal));
}

#[test]
fn a_terminal_needs_cells() {
    let binary = Binary::new(PixelSize::new(2).unwrap());
    let glyphs = Rc::new(font());
    assert_eq!(
        TextLayout::new(glyphs.clone(), Shape { columns: 0, rows: 1 }, Leading(0), binary),
        Err(TextLayoutError::NoCells)
    );
    assert!(matches!(
        TextLayout::new(glyphs.clone(), Shape { columns: u32::MAX, rows: 1 }, Leading(0), binary),
        Err(TextLayoutError::TooLarge { .. })
    ));
    assert!(matches!(
        TextLayout::new(glyphs, Shape { columns: 1, rows: 2 }, Leading(u32::MAX), binary),
        Err(TextLayoutError::TooLarge { .. })
    ));
}

#[test]
fn the_leading_leaves_blank_rows_below_every_row_of_text() {
    let layout = super::checks::layout_with(1, 2, Leading(2));
    // `b` lights rows 0 to 2 of its cell, and is the glyph of the second row.
    let page = PageState::empty(&layout).appended(&layout, b"b\nb").unwrap();
    let canvas = page.canvas();
    assert_eq!((canvas.shape().columns, canvas.shape().rows), (2, 10));
    let on = layout.binary().on();
    let lit_rows: Vec<u32> = (0..10)
        .filter(|&row| (0..2).any(|column| canvas.shade(Position { column, row }) == on))
        .collect();
    assert_eq!(lit_rows, [0, 1, 2, 5, 6, 7]);
    // Scrolling moves the rows of text up by the glyphs and the leading.
    let scrolled = page.appended(&layout, b"\na").unwrap();
    assert_eq!(scrolled, PageState::empty(&layout).appended(&layout, b"b\na").unwrap());
}

#[test]
fn unscii_8_is_the_default_and_ordinary_text_has_two_blank_rows_between_lines() {
    let layout = TextLayout::default();
    let font = layout.glyphs();
    assert_eq!(
        (font.len(), font.left_out(), font.size()),
        (3190, 1, GlyphSize::new(8, 8).unwrap())
    );
    assert_eq!(font.glyph(REPLACEMENT_CHARACTER), None);
    assert_eq!(font.replacement(), &GlyphBitmap::outline(font.size()));
    assert_eq!((layout.cells(), layout.leading()), (TextLayout::DEFAULT_CELLS, Leading(1)));
    assert_eq!(layout.binary().size(), PixelSize::new(4).unwrap());
    let rows = |character: char| -> Vec<u32> {
        let glyph = font.glyph(character).unwrap();
        (0..8).filter(|&row| (0..8).any(|column| glyph.is_lit(column, row))).collect()
    };
    for character in (' '..='~').filter(|character| !",;_gjpqy".contains(*character)) {
        assert!(rows(character).iter().all(|&row| row < 7), "{character:?} lights row 7");
    }
    for character in ",;_gjpqy".chars() {
        assert!(rows(character).contains(&7), "{character:?} has no descender");
    }
    // Two blank rows from the bottom of an `x` to the top of an `H` below
    // it, the glyph's own seventh and the leading; one below a `g`.
    let page = PageState::empty(&layout).appended(&layout, b"x g\nH H").unwrap();
    let canvas = page.canvas();
    let lit =
        |column: u32, row: u32| canvas.shade(Position { column, row }) == layout.binary().on();
    let column_lit = |cell: u32, row: u32| (cell * 8..cell * 8 + 8).any(|column| lit(column, row));
    assert!(column_lit(0, 6) && !column_lit(0, 7) && !column_lit(0, 8) && column_lit(0, 9));
    assert!(column_lit(2, 7) && !column_lit(2, 8) && column_lit(2, 9));
}

#[test]
fn the_laws_of_the_group_hold() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    for law in laws::laws(&components.display.text) {
        law.check(&mut library, Fuel::steps(10_000_000)).unwrap();
    }
}
