use std::rc::Rc;

use lambda_library::components::display::grid::{Shape as Cells, screen_dimensions};
use lambda_library::components::display::pixel::{Binary, PixelSize};
use lambda_library::components::display::text::{GlyphSet, Leading, Page, PageState};
use lambda_library::{Encoding, StandardLibrary};
use lambda_syntax::blc::BitLimit;
use lambda_term::Index;

use super::*;
use crate::run::journal::{HeldTable, Journal};

/// Two cells of the letters, in pixels of the smallest size.
fn layout() -> TextLayout {
    let glyphs = Rc::new(GlyphSet::unscii_8().in_range('a'..='c'));
    let binary = Binary::new(PixelSize::new(2).expect("a size"));
    TextLayout::new(glyphs, Cells { columns: 2, rows: 1 }, Leading(1), binary).expect("cells")
}

#[test]
fn a_page_is_drawn_as_its_screen_and_a_term_that_is_no_page_is_refused() {
    let layout = Rc::new(layout());
    let mut store = TermStore::new();
    let empty = PageState::empty(&layout);
    let written = empty.appended(&layout, b"ab").expect("its terminal");
    let empty = <Page>::encode(&empty, &mut store).term();
    let written = <Page>::encode(&written, &mut store).term();
    let blank = page_screen(&store, empty, &layout).expect("a page");
    let shown = page_screen(&store, written, &layout).expect("a page");
    let size = layout.binary().size();
    assert_eq!(Some(blank.dimensions()), screen_dimensions(size, layout.shape()));
    assert_eq!(shown.dimensions(), blank.dimensions());
    assert!(shown != blank, "the letters show");
    // Of the size it is drawn at, an eighth of a cell a box.
    assert_eq!(eighth_of_a_cell(&layout).get(), cell_side(size) / 8);

    let innermost = store.var(Index::ZERO);
    let identity = store.abs(innermost);
    assert!(matches!(page_screen(&store, identity, &layout), Err(PageError::NotAPage(_))));
    // Two fields are no page; six whose display draws as no display are.
    let pair = store.app_many(innermost, vec![identity, identity]);
    let pair = store.abs(pair);
    assert!(matches!(page_screen(&store, pair, &layout), Err(PageError::NotAPage(_))));
    let fields = store.app_many(innermost, vec![identity; 6]);
    let fields = store.abs(fields);
    assert!(matches!(page_screen(&store, fields, &layout), Err(PageError::Screen(_))));
}

#[test]
fn frames_are_not_written_where_no_directory_can_be_made() {
    let StandardLibrary { library, .. } = StandardLibrary::new();
    let journal = Journal::new(BitLimit::DEFAULT);
    let held = HeldTable::new();
    let sources = Sources { journal: &journal, library: &library, held: &held };
    let file = std::env::temp_dir().join(format!("lambda-pages-{}", std::process::id()));
    std::fs::write(&file, b"a file").expect("written");
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    let written = write_page_frames(&mut unpacker, sources, &layout(), &file.join("frames"));
    std::fs::remove_file(&file).expect("removed");
    let Err(error @ PageError::Directory { .. }) = written else { panic!("{written:?}") };
    assert!(error.to_string().contains("lambda-pages"), "{error}");
    // A journal that shows nothing writes no frame.
    let directory = std::env::temp_dir().join(format!("lambda-pages-{}-empty", std::process::id()));
    let written = write_page_frames(&mut unpacker, sources, &layout(), &directory);
    std::fs::remove_dir(&directory).expect("made and empty");
    assert!(matches!(written, Ok(None)), "{written:?}");
}
