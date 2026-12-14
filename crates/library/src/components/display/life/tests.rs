use lambda_diagram::draw;
use lambda_term::TermStore;

use super::laws::glider;
use super::*;
use crate::StandardLibrary;
use crate::components::display::grid::{Display, read};
use crate::components::display::pixel::{Binary, PixelSize, Shade};
use crate::encoding::{Encoding, Found};
use crate::library::Library;
use crate::testing::FUEL;

fn layout(side: u32) -> Layout {
    Layout::binary(side, Binary::new(PixelSize::new(2).unwrap())).unwrap()
}

/// `display_life_run k screen board`, reduced: the display and the
/// beta-steps it took.
fn run_on(
    library: &mut Library,
    group: &DisplayLife,
    k: u64,
    layout: Layout,
    board: &Board,
) -> (Canvas, u64) {
    let store = library.store_mut();
    let generations = Church::encode(&k, store);
    let screen = Screen::encode(&layout, store);
    let grid = Grid::encode(board, store);
    let term = group.run().term().apply(generations, store).apply(screen, store).apply(grid, store);
    let normal = library.normalize(term.term(), FUEL).unwrap();
    let canvas = Display::decode(library.store(), normal.term).unwrap();
    (canvas, normal.metrics.beta_steps)
}

#[test]
fn a_layout_that_cannot_be_drawn_is_refused() {
    let (two, three) = (PixelSize::new(2).unwrap(), PixelSize::new(3).unwrap());
    assert_eq!(Layout::new(0, Shade::full(two), Shade::empty(two)), Err(LayoutError::NoCells));
    assert_eq!(
        Layout::new(4, Shade::full(two), Shade::empty(three)),
        Err(LayoutError::MixedSizes { alive: two, dead: three })
    );
    // A board as wide as the layout only.
    assert_eq!(layout(4).shown(&Board::dead(5)), None);
}

#[test]
fn a_screen_decodes_to_its_layout_and_nothing_else_does() {
    let mut store = TermStore::new();
    for side in [1, 2, 5, 8] {
        let layout = layout(side);
        assert_eq!(Screen::encode(&layout, &mut store).decode(&store), Ok(layout));
    }
    let parse = |text: &str, store: &mut TermStore| {
        lambda_syntax::de_bruijn::parse(text, store, lambda_syntax::de_bruijn::IndexBase::Zero)
            .unwrap()
    };
    let bare = parse("λ 0", &mut store);
    assert_eq!(Screen::decode(&store, bare).unwrap_err().found, Found::Body);
    let applied = parse("(λ 0) (λ 0)", &mut store);
    assert_eq!(
        Screen::decode(&store, applied).unwrap_err().found,
        Found::Binders { expected: 1, found: 0 }
    );
    // A layout whose blank display is another's.
    let good = Screen::encode(&layout(2), &mut store).term();
    let other = Display::encode(&layout(2).shown(&"O.\n..".parse().unwrap()).unwrap(), &mut store);
    let lambda_term::Node::Abs(body) = store.node(good) else { panic!("a screen is a binder") };
    let lambda_term::Node::App(fields, _) = store.node(body) else { panic!("five fields") };
    let swapped = store.app(fields, other.term());
    let swapped = store.abs(swapped);
    assert_eq!(Screen::decode(&store, swapped).unwrap_err().found, Found::Body);
}

#[test]
fn a_board_is_shown_as_its_live_cells_and_read_back_from_its_picture() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let show = components.display.life.show();
    let board = glider(6);
    let layout = layout(6);
    let store = library.store_mut();
    let screen = Screen::encode(&layout, store);
    let grid = Grid::encode(&board, store);
    let term = show.term().apply(screen, store).apply(grid, store);
    let normal = library.normalize(term.term(), FUEL).unwrap();
    let expected = layout.shown(&board).unwrap();
    assert_eq!(Display::decode(library.store(), normal.term), Ok(expected.clone()));
    let picture = draw(library.store(), normal.term).unwrap();
    let size = layout.alive().size();
    assert_eq!(read(&picture, size, layout.shape()), Ok(expected));
}

#[test]
fn a_run_shows_the_board_after_every_number_of_generations() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let group = components.display.life;
    let board = glider(8);
    for generations in 0..=8 {
        let (canvas, _) = run_on(&mut library, &group, generations, layout(8), &board);
        assert_eq!(Some(canvas), layout(8).shown(&board.after(generations)), "{generations}");
    }
}

#[test]
fn a_generation_writes_only_the_cells_that_changed() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let group = components.display.life;
    let block: Board = "......\n.OO...\n.OO...\n......\n......\n......".parse().unwrap();
    let blinker: Board = "......\n..O...\n..O...\n..O...\n......\n......".parse().unwrap();
    let per_generation = |library: &mut Library, board: &Board| {
        let steps: Vec<u64> =
            (1..=4).map(|k| run_on(library, &group, k, layout(6), board).1).collect();
        steps.windows(2).map(|pair| pair[1] - pair[0]).collect::<Vec<u64>>()
    };
    // A still life changes nothing, and every generation costs the same:
    // the step and the walk.
    let still = per_generation(&mut library, &block);
    assert!(still.windows(2).all(|pair| pair[0] == pair[1]), "{still:?}");
    // A blinker changes four cells a generation, and costs four writes more.
    let blinking = per_generation(&mut library, &blinker);
    assert!(blinking.iter().all(|&steps| steps > still[0]), "{blinking:?} against {still:?}");
}

#[test]
fn the_laws_of_the_group_hold() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    for law in laws::laws(&components.display.life) {
        law.check(&mut library, FUEL).unwrap();
    }
}
