//! Pixels drawn on a canvas: the display they make, on the machine and on
//! the stepper, the same term the bits make; a pixel drawn twice or off
//! the canvas; the canvas's count and its limit.

use lambda_reduce::{Fuel, Reducer, Stepper, Strategy};
use lambda_term::{NodeLimit, TermId, TermStore};

use super::super::checks::{canvas, every_drawing};
use super::super::{Bits, OffTheCanvas};
use super::layout;
use crate::StandardLibrary;
use crate::components::display::grid::Shape;
use crate::encoding::Encoding;
use crate::library::Library;
use crate::testing::FUEL;
use crate::typed::{List, Pair, Unary};

/// `display_interleaved_draw canvas positions` on a canvas of `side` by
/// `side` pixels, `cycles` a pixel, in `library`'s store.
fn drawn(library: &mut Library, side: u32, cycles: u32, positions: &[(u64, u64)]) -> TermId {
    let draw = library.lookup("display_interleaved_draw").expect("the draw");
    let canvas = canvas(side, side, cycles, library).term().term();
    let store = library.store_mut();
    let positions = <List<Pair<Unary, Unary>>>::encode(&positions.to_vec(), store).term();
    store.app_many(draw, [canvas, positions])
}

/// The term of `bits`, in `store`.
fn display(store: &mut TermStore, bits: &Bits) -> TermId {
    bits.term(store, NodeLimit::UNLIMITED).expect("no limit").term()
}

#[test]
fn every_set_of_pixels_up_to_three_by_three_draws_the_display_of_those_pixels() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let mut checked = 0;
    for side in 1..=3 {
        for cycles in [1, 2] {
            let layout = layout(side, side, cycles);
            for positions in every_drawing(Shape { columns: side, rows: side }) {
                let term = drawn(&mut library, side, cycles, &positions);
                let normal = library.normalize(term, FUEL).expect("a display").term;
                let bits = layout.drawn(&positions).expect("on the canvas");
                assert_eq!(
                    normal,
                    display(library.store_mut(), &bits),
                    "{positions:?} on {side} × {side}, {cycles} cycles a pixel"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 2 * (2 + 16 + 512));
}

#[test]
fn the_stepper_reaches_the_drawn_display_too() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    for cycles in [1, 2] {
        let layout = layout(2, 2, cycles);
        for positions in every_drawing(Shape { columns: 2, rows: 2 }) {
            let term = drawn(&mut library, 2, cycles, &positions);
            let bits = layout.drawn(&positions).expect("on the canvas");
            let store = library.store_mut();
            let expected = display(store, &bits);
            let reduction = Stepper::new(Strategy::NormalOrder)
                .reduce(store, term, Fuel::steps(1_000_000))
                .expect("the stepper reduces it");
            assert_eq!(reduction.finished(), Some(expected), "{positions:?}, {cycles} cycles");
        }
    }
}

#[test]
fn a_pixel_drawn_twice_or_in_another_order_draws_the_same_display() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let once = drawn(&mut library, 3, 1, &[(0, 0), (2, 1)]);
    let once = library.normalize(once, FUEL).expect("a display").term;
    for positions in [&[(2, 1), (0, 0)][..], &[(0, 0), (2, 1), (0, 0)], &[(2, 1), (2, 1), (0, 0)]] {
        let term = drawn(&mut library, 3, 1, positions);
        assert_eq!(library.normalize(term, FUEL).expect("a display").term, once, "{positions:?}");
        assert_eq!(layout(3, 3, 1).drawn(positions), layout(3, 3, 1).drawn(&[(0, 0), (2, 1)]));
    }
}

#[test]
fn a_pixel_off_the_canvas_is_refused_natively_and_lights_nothing_in_the_term() {
    let layout = layout(2, 3, 1);
    let shape = layout.shape();
    for (column, row) in [(2, 0), (0, 3), (5, 7), (0, u64::MAX), (u64::from(u32::MAX) + 1, 0)] {
        assert_eq!(
            layout.drawn(&[(0, 0), (column, row), (1, 1)]),
            Err(OffTheCanvas { column, row, shape }),
            "{column}, {row}"
        );
    }
    let refused = layout.drawn(&[(2, 0)]).expect_err("off the canvas").to_string();
    assert!(refused.contains("column 2, row 0"), "{refused}");
    assert!(refused.contains(&shape.to_string()), "{refused}");
    // The term walks off the end of a column or of the canvas and changes
    // nothing there.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let term = drawn(&mut library, 2, 1, &[(2, 0), (1, 1), (0, 2), (3, 3)]);
    let normal = library.normalize(term, FUEL).expect("a display").term;
    let square = super::layout(2, 2, 1).drawn(&[(1, 1)]).expect("on the canvas");
    assert_eq!(normal, display(library.store_mut(), &square));
}

#[test]
fn the_canvas_is_no_larger_than_its_count_and_refuses_a_limit_below_it() {
    for (columns, rows, cycles) in [(1, 1, 1), (2, 2, 1), (2, 2, 2), (3, 2, 3), (8, 5, 1)] {
        let layout = layout(columns, rows, cycles);
        let mut store = TermStore::new();
        let before = store.len() as u64;
        layout.canvas(&mut store, NodeLimit::UNLIMITED).expect("no limit");
        let (made, counted) = (store.len() as u64 - before, layout.canvas_nodes());
        assert!(made <= counted, "{layout}: made {made}, counted {counted}");
        let mut store = TermStore::new();
        let empty = store.len();
        let Err(refused) = layout.canvas(&mut store, NodeLimit::nodes(counted - 1)) else {
            panic!("{layout}: one node short")
        };
        assert_eq!(refused.nodes as u64, counted);
        assert_eq!(store.len(), empty, "nothing made");
        assert!(layout.canvas(&mut store, NodeLimit::nodes(counted)).is_ok());
    }
}
