use std::num::NonZeroU32;
use std::rc::Rc;

use lambda_reduce::Fuel;
use lambda_syntax::LineNumber;
use lambda_term::TermStore;

use super::checks::{byte_strings, font, layout};
use super::*;
use crate::StandardLibrary;
use crate::components::display::grid::Shape;
use crate::components::display::pixel::{Binary, PixelSize};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::encoding::Encoding;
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
    let larger = TextLayout::new(Rc::new(font()), Shape { columns: 3, rows: 2 }, binary).unwrap();
    assert_eq!(PageState::empty(&layout).appended(&larger, b"a"), Err(OtherTerminal));
}

#[test]
fn a_terminal_needs_cells() {
    let binary = Binary::new(PixelSize::new(2).unwrap());
    let glyphs = Rc::new(font());
    assert_eq!(
        TextLayout::new(glyphs.clone(), Shape { columns: 0, rows: 1 }, binary),
        Err(TextLayoutError::NoCells)
    );
    assert!(matches!(
        TextLayout::new(glyphs, Shape { columns: u32::MAX, rows: 1 }, binary),
        Err(TextLayoutError::TooLarge { .. })
    ));
}

#[test]
fn the_laws_of_the_group_hold() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    for law in laws::laws(&components.display.text) {
        law.check(&mut library, Fuel::steps(10_000_000)).unwrap();
    }
}
