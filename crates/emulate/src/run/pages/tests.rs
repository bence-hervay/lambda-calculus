use std::rc::Rc;

use lambda_library::components::display::grid::{Shape as Cells, screen_dimensions};
use lambda_library::components::display::pixel::{Binary, PixelSize};
use lambda_library::components::display::text::{GlyphSet, Leading, Page, PageState};
use lambda_library::{Encoding, StandardLibrary};
use lambda_syntax::blc::BitLimit;

use super::*;
use crate::run::journal::{HeldTable, Journal};

/// Two cells of the letters, in pixels of the smallest size.
fn layout() -> TextLayout {
    let glyphs = Rc::new(GlyphSet::unscii_8().in_range('a'..='c'));
    let binary = Binary::new(PixelSize::new(2).expect("a size"));
    TextLayout::new(glyphs, Cells { columns: 2, rows: 1 }, Leading(1), binary).expect("cells")
}

#[test]
fn a_screen_is_averaged_in_whole_boxes_each_the_share_of_its_lit_pixels() {
    let dimensions = Dimensions::new(Width::new(5), Height::new(4));
    let mut screen = Bitmap::new(dimensions, PixelLimit::UNLIMITED).expect("small");
    for (column, row) in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (3, 1), (4, 3)] {
        screen.set(Column::new(column), Row::new(row), Pixel::Lit);
    }
    let greys = averaged(&screen, 2);
    // The fifth column is no whole box and is left out.
    assert_eq!(greys.dimensions(), Dimensions::new(Width::new(2), Height::new(2)));
    let grey = |column, row| greys.get(Column::new(column), Row::new(row)).map(Grey::get);
    assert_eq!(grey(0, 0), Some(255));
    assert_eq!(grey(1, 0), Some(128));
    assert_eq!(grey(0, 1), Some(0));
    assert_eq!(grey(1, 1), Some(0));
}

#[test]
#[should_panic(expected = "a box has pixels")]
fn a_box_of_no_pixels_is_a_broken_contract() {
    let dimensions = Dimensions::new(Width::new(1), Height::new(1));
    let screen = Bitmap::new(dimensions, PixelLimit::UNLIMITED).expect("small");
    let _ = averaged(&screen, 0);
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
    assert_eq!(eighth_of_a_cell(&layout), cell_side(size) / 8);

    let innermost = store.var(Index::ZERO);
    let identity = store.abs(innermost);
    assert!(matches!(page_screen(&store, identity, &layout), Err(PageError::NotAPage)));
    let pair = store.app(innermost, identity);
    let pair = store.app(pair, identity);
    let pair = store.abs(pair);
    assert!(matches!(page_screen(&store, pair, &layout), Err(PageError::Screen(_))));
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
