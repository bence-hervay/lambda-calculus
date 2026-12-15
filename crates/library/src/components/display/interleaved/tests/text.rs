//! Text on an interleaved display: the terminal, the pages and their
//! terms, the display a page holds after an append, on the machine and on
//! the stepper.

use std::rc::Rc;

use lambda_reduce::{Fuel, Reducer, Stepper, Strategy};
use lambda_term::{NodeLimit, TermId, TermStore};

use super::super::checks::{terminal, text};
use super::super::{Bits, Cycles, InterleavedPage, InterleavedPageState, InterleavedText};
use super::{EXAMPLE_B, bits, layout};
use crate::StandardLibrary;
use crate::components::ComponentGroup;
use crate::components::display::grid::Shape;
use crate::components::display::text::{GlyphBitmap, GlyphSet, Leading};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::testing::FUEL;
use crate::typed::{Byte, List};

#[test]
fn every_component_of_the_group_agrees_with_its_reference() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let checked = components
        .display
        .interleaved
        .check(&mut library, FUEL)
        .unwrap_or_else(|disagreement| panic!("{}", disagreement.render(&library)));
    assert_eq!(checked.len(), 4);
    assert!(checked.iter().all(|checked| checked.evaluations > 0));
}

/// The text of example B: one cell of four by four pixels, its glyph `B`
/// the picture of example B, no leading, two cycles a pixel.
fn example_b() -> Rc<InterleavedText> {
    let rows: Vec<String> =
        EXAMPLE_B.iter().map(|row| row.replace('1', "#").replace('0', ".")).collect();
    let rows: Vec<&str> = rows.iter().map(String::as_str).collect();
    let glyph = GlyphBitmap::drawn(&rows).expect("a glyph");
    let glyphs = GlyphSet::new(glyph.size(), [('B', glyph)]).expect("a font");
    let cells = Shape { columns: 1, rows: 1 };
    let cycles = Cycles::new(2).expect("two cycles");
    Rc::new(InterleavedText::new(Rc::new(glyphs), cells, Leading(0), cycles).expect("a terminal"))
}

/// `display_interleaved_append terminal page bytes` on the empty page of
/// `text`, in `library`'s store.
fn appended(library: &mut Library, text: &Rc<InterleavedText>, bytes: &[u8]) -> TermId {
    let append = library.lookup("display_interleaved_append").expect("the append");
    let terminal = terminal(text, library).term().term();
    let store = library.store_mut();
    let empty = library_empty(store, text);
    let bytes = <List<Byte>>::encode(&bytes.to_vec(), store).term();
    store.app_many(append, [terminal, empty, bytes])
}

/// The empty page of `text`, natively.
fn library_empty(store: &mut TermStore, text: &Rc<InterleavedText>) -> TermId {
    InterleavedPage::encode(&InterleavedPageState::empty(text), store).term()
}

#[test]
fn after_a_token_the_page_holds_the_display_of_example_b() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let text = example_b();
    let term = appended(&mut library, &text, b"B");
    let page = library.normalize(term, FUEL).expect("a page").term;
    let shown = InterleavedPage::display(library.store(), page).expect("a page's display");
    let expected = bits(layout(4, 4, 2), &EXAMPLE_B);
    let built = expected.term(library.store_mut(), NodeLimit::UNLIMITED).expect("no limit").term();
    assert_eq!(shown, built, "the display read back is example B's, the same term");
    let native = InterleavedPageState::empty(&text).appended(&text, b"B").expect("a page");
    assert_eq!(native.bits(), expected);
    assert_eq!(InterleavedPage::decode(library.store(), page).expect("a page"), native);
}

#[test]
fn the_stepper_reaches_the_display_of_example_b() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let text = example_b();
    let show = library.lookup("display_interleaved_show").expect("the show");
    let terminal = terminal(&text, &mut library);
    let store = library.store_mut();
    let bytes = <List<Byte>>::encode(&b"B".to_vec(), store).term();
    let term = store.app_many(show, [terminal.term().term(), bytes]);
    let expected = bits(layout(4, 4, 2), &EXAMPLE_B);
    let built = expected.term(store, NodeLimit::UNLIMITED).expect("no limit").term();
    let reduction = Stepper::new(Strategy::NormalOrder)
        .reduce(store, term, Fuel::steps(5_000_000))
        .expect("the stepper reduces it");
    assert_eq!(reduction.finished(), Some(built));
    let machine = library.normalize(term, FUEL).expect("a display");
    assert_eq!(machine.term, built);
}

#[test]
fn a_page_decodes_to_itself_and_nothing_else_does() {
    let mut store = TermStore::new();
    for cycles in [1, 2] {
        let text = text(3, 2, Leading(1), cycles);
        let empty = InterleavedPageState::empty(&text);
        for bytes in [&b""[..], b"ab", b"a\nbb", b"ab\nba\nab", &[b'a', 0xE2], b"abababab"] {
            let page = empty.appended(&text, bytes).expect("a page");
            let term = InterleavedPage::encode(&page, &mut store).term();
            assert_eq!(InterleavedPage::decode(&store, term), Ok(page));
        }
    }
    // A page whose display is another's is no page.
    let text = text(3, 2, Leading(1), 1);
    let page = InterleavedPageState::empty(&text).appended(&text, b"ab").expect("a page");
    let other = InterleavedPageState::empty(&text);
    let [term, other] =
        [&page, &other].map(|page| InterleavedPage::encode(page, &mut store).term());
    let stale = swap_display(&mut store, term, other);
    assert!(InterleavedPage::decode(&store, stale).is_err());
}

/// The page `page` with the display of `other`'s state in place of its
/// own.
fn swap_display(store: &mut TermStore, page: TermId, other: TermId) -> TermId {
    use lambda_term::{Index, Node};
    let fields = |store: &TermStore, term: TermId| {
        let Node::Abs(mut body) = store.node(term) else { panic!("a record") };
        let mut fields = Vec::new();
        while let Node::App(function, argument) = store.node(body) {
            fields.push(argument);
            body = function;
        }
        fields.reverse();
        fields
    };
    let page_fields = fields(store, page);
    let state = fields(store, page_fields[0]);
    let other_state = fields(store, fields(store, other)[0]);
    let selector = store.var(Index::ZERO);
    let body = store.app_many(selector, [state[0], other_state[1]]);
    let swapped = store.abs(body);
    let mut rebuilt = page_fields.clone();
    rebuilt[0] = swapped;
    let selector = store.var(Index::ZERO);
    let body = store.app_many(selector, rebuilt);
    store.abs(body)
}

#[test]
fn appending_in_pieces_holds_the_page_appending_at_once_does() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let text = text(3, 2, Leading(1), 1);
    let append = library.lookup("display_interleaved_append").expect("the append");
    let terminal = terminal(&text, &mut library).term().term();
    let whole = "ab\nbé─a😀b".as_bytes();
    let store = library.store_mut();
    let mut page = library_empty(store, &text);
    for piece in whole.chunks(3) {
        let bytes = <List<Byte>>::encode(&piece.to_vec(), store).term();
        page = store.app_many(append, [terminal, page, bytes]);
    }
    let pieces = library.normalize(page, FUEL).expect("a page").term;
    let at_once = InterleavedPageState::empty(&text).appended(&text, whole).expect("a page");
    let expected = InterleavedPage::encode(&at_once, library.store_mut()).term();
    assert_eq!(pieces, expected);
}

#[test]
fn the_terminal_is_no_larger_than_its_count() {
    for (columns, rows, leading, cycles) in [(1, 1, 0, 1), (3, 2, 1, 1), (3, 2, 1, 2), (2, 2, 0, 3)]
    {
        let text = text(columns, rows, Leading(leading), cycles);
        let mut store = TermStore::new();
        let before = store.len() as u64;
        text.term(&mut store, NodeLimit::UNLIMITED).expect("no limit");
        let made = store.len() as u64 - before;
        let counted = text.term_nodes();
        assert!(made <= counted, "{text}: made {made}, counted {counted}");
        let limit = NodeLimit::nodes(counted - 1);
        let mut store = TermStore::new();
        let empty = store.len();
        let Err(refused) = text.term(&mut store, limit) else { panic!("one node short") };
        assert_eq!(refused.nodes as u64, counted);
        assert_eq!(store.len(), empty, "nothing made");
    }
}

#[test]
fn the_blank_state_shows_the_blank_display() {
    let text = text(3, 2, Leading(1), 2);
    let mut store = TermStore::new();
    let page = InterleavedPage::encode(&InterleavedPageState::empty(&text), &mut store).term();
    let shown = InterleavedPage::display(&store, page).expect("a page");
    let blank = Bits::off(text.layout());
    assert_eq!(shown, blank.term(&mut store, NodeLimit::UNLIMITED).expect("no limit").term());
}
