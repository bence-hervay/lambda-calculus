//! What cannot be made, and what says so.

use lambda_term::{NodeLimit, TermStore};

use super::super::{Axis, Bits, BitsError, Cycles, Layout, LayoutError};
use super::{EXAMPLE_B, bits, layout};
use crate::components::display::grid::{Position, Shape};

#[test]
fn a_display_needs_a_cycle_and_a_pixel() {
    assert_eq!(Cycles::new(0), Err(LayoutError::NoCycles));
    assert_eq!(Cycles::new(1), Ok(Cycles::ONE));
    for shape in [Shape { columns: 0, rows: 3 }, Shape { columns: 3, rows: 0 }] {
        assert_eq!(Layout::new(shape, Cycles::ONE), Err(LayoutError::Empty(shape)));
    }
    assert_eq!(
        LayoutError::Empty(Shape { columns: 0, rows: 3 }).to_string(),
        "a display of 0 × 3 has no pixels"
    );
    assert_eq!(LayoutError::NoCycles.to_string(), "a display needs at least one cycle a pixel");
}

#[test]
fn a_diagram_wider_or_higher_than_its_coordinates_go_is_refused() {
    // One row of one cycle: pixels twelve columns wide, and a margin of
    // `4G − 1 = 71` once the tree of cycles has 29 levels, `G = 1 + 17`.
    let widest = (u32::MAX - 71) / 12;
    let row = |columns| Shape { columns, rows: 1 };
    let layout = Layout::new(row(widest), Cycles::ONE).unwrap();
    assert_eq!(layout.padding().0, 18);
    assert_eq!(layout.dimensions().width.get(), widest * 12 + 71);
    let refused = Layout::new(row(widest + 1), Cycles::ONE);
    let pixels = u64::from(widest + 1) * 12 + 71;
    assert_eq!(refused, Err(LayoutError::TooLarge { axis: Axis::Across, pixels }));
    assert_eq!(
        refused.unwrap_err().to_string(),
        format!(
            "the diagram would be {pixels} pixels wide, more than the 4294967295 a diagram can have"
        )
    );
    let tall = Shape { columns: 1, rows: 1 << 16 };
    let Err(LayoutError::TooLarge { axis: Axis::Down, pixels }) = Layout::new(tall, Cycles::ONE)
    else {
        panic!("a diagram of 2¹⁶ rows of pixels 2¹⁸ rows high and wide is too high");
    };
    assert!(pixels > u64::from(u32::MAX));
    let cycles = Cycles::new(u32::MAX).unwrap();
    assert!(Layout::new(Shape { columns: 1, rows: 1 }, cycles).is_err());
}

#[test]
fn bits_must_be_one_a_pixel_and_on_the_display() {
    let layout = layout(4, 4, 2);
    assert_eq!(
        Bits::new(layout, vec![true; 15]),
        Err(BitsError::Length { expected: 16, found: 15 })
    );
    let mut display = bits(layout, &EXAMPLE_B);
    let off = Position { column: 4, row: 0 };
    assert_eq!(display.set(off, true), Err(BitsError::OutOfBounds { position: off, layout }));
    assert_eq!(display, bits(layout, &EXAMPLE_B));
    assert_eq!(
        BitsError::Length { expected: 16, found: 15 }.to_string(),
        "15 bits were given for 16 pixels"
    );
}

#[test]
#[should_panic(expected = "is off a display of 4 × 4")]
fn a_cell_off_the_display_is_a_mistake() {
    let _ = layout(4, 4, 2).cell(Position { column: 0, row: 4 });
}

#[test]
fn a_term_over_its_limit_on_nodes_is_not_made() {
    let display = bits(layout(4, 4, 2), &EXAMPLE_B);
    let nodes = display.term_nodes();
    let mut store = TermStore::new();
    let refused = display.term(&mut store, NodeLimit::nodes(nodes - 1)).unwrap_err();
    assert_eq!((refused.nodes as u64, refused.limit), (nodes, NodeLimit::nodes(nodes - 1)));
    assert_eq!(store.len(), 0, "nothing was made");
    display.term(&mut store, NodeLimit::nodes(nodes)).unwrap();
    assert_eq!(store.len() as u64, nodes);
}
