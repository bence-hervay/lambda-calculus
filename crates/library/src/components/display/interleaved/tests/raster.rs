//! The pictures: drawn by the diagram crate, their pixels counted.

use lambda_diagram::{Bitmap, draw};

use super::super::{Bits, Layout};
use super::{EXAMPLE_B, SMALL_DISPLAYS, at, bits, built, every_display, layout, small_layouts};
use crate::components::display::grid::Position;

/// A picture with the lit pixels of every rectangle from its top left
/// corner counted, so that any rectangle is counted at once.
pub(super) struct Counted {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) pixels: Vec<u8>,
    sums: Vec<u64>,
}

impl Counted {
    pub(super) fn new(picture: &Bitmap) -> Self {
        let width = picture.dimensions().width.get() as usize;
        let height = picture.dimensions().height.get() as usize;
        let pixels = picture.to_unpacked().unwrap();
        let mut sums = vec![0; (width + 1) * (height + 1)];
        for y in 0..height {
            for x in 0..width {
                sums[(y + 1) * (width + 1) + x + 1] = u64::from(pixels[y * width + x])
                    + sums[y * (width + 1) + x + 1]
                    + sums[(y + 1) * (width + 1) + x]
                    - sums[y * (width + 1) + x];
            }
        }
        Self { width, height, pixels, sums }
    }

    /// The lit pixels of the `width × height` rectangle at `x`, `y`.
    pub(super) fn lit(&self, x: usize, y: usize, width: usize, height: usize) -> u64 {
        let at = |x: usize, y: usize| self.sums[y * (self.width + 1) + x];
        at(x + width, y + height) + at(x, y) - at(x + width, y) - at(x, y + height)
    }
}

/// The picture of `display`, drawn.
pub(super) fn drawn(display: &Bits) -> Counted {
    let (store, term) = built(display);
    Counted::new(&draw(&store, term).unwrap())
}

/// Checks the picture of `display`: its size; every logical pixel lighting
/// its count where the layout puts it; and, with `blocks`, every square of
/// a cycle's side inside a pixel lighting its count, wherever it lies.
fn check(display: &Bits, picture: &Counted, blocks: bool) {
    let layout = display.layout();
    let dimensions = layout.dimensions();
    assert_eq!(
        (picture.width as u32, picture.height as u32),
        (dimensions.width.get(), dimensions.height.get()),
        "{layout}"
    );
    let cycle = layout.cycle_side().0 as usize;
    let shape = layout.shape();
    for row in 0..shape.rows {
        for column in 0..shape.columns {
            let on = at(display, column, row);
            let cell = layout.cell(Position { column, row });
            let (x, y) = (cell.corner.column.get() as usize, cell.corner.row.get() as usize);
            let side = cell.dimensions.width.get() as usize;
            let pixel = layout.pixel_density(on);
            assert_eq!(pixel.area, (side * side) as u64);
            assert_eq!(
                picture.lit(x, y, side, side),
                pixel.lit,
                "{layout}: the pixel ({column}, {row}), {on}, of {:?}",
                display.bits()
            );
            if blocks {
                let block = layout.block_density(on).lit;
                for dy in 0..=side - cycle {
                    for dx in 0..=side - cycle {
                        assert_eq!(
                            picture.lit(x + dx, y + dy, cycle, cycle),
                            block,
                            "{layout}: a block at ({dx}, {dy}) in the pixel ({column}, {row})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn the_designs_examples_light_their_counts() {
    let a = layout(1, 1, 1);
    let lit = |pixel| {
        let picture = drawn(&bits(a, &[pixel]));
        assert_eq!((picture.width, picture.height), (23, 23));
        picture.lit(0, 2, 12, 12)
    };
    assert_eq!((lit("0"), lit("1")), (48, 60));
    let b = bits(layout(4, 4, 2), &EXAMPLE_B);
    let picture = drawn(&b);
    assert_eq!((picture.width, picture.height), (183, 183));
    for row in 0..4 {
        for column in 0..4 {
            let (x, y) = (column * 40, 2 + row * 40);
            let on = at(&b, column as u32, row as u32);
            assert_eq!(picture.lit(x, y, 40, 40), if on { 640 } else { 560 });
            for (dx, dy) in [(0, 0), (5, 9), (20, 20), (13, 1)] {
                assert_eq!(picture.lit(x + dx, y + dy, 20, 20), if on { 160 } else { 140 });
            }
        }
    }
    check(&b, &picture, true);
}

#[test]
fn the_densities_differ_by_one_over_a_cycles_side() {
    for (rows, cycles, off, on) in
        [(1, 1, (1, 3), (5, 12)), (4, 2, (7, 20), (2, 5)), (64, 1, (97, 260), (98, 260))]
    {
        let layout = layout(2, rows, cycles);
        for (on_, (numerator, denominator)) in [(false, off), (true, on)] {
            for density in [layout.block_density(on_), layout.pixel_density(on_)] {
                assert_eq!(density.lit * denominator, density.area * numerator, "{layout}");
            }
        }
        // `ρ₀ = 3/8 − 1/(2T)` and `ρ₁ = 3/8 + 1/(2T)`.
        let side = u64::from(layout.cycle_side().0);
        let block = |on| layout.block_density(on).lit;
        assert_eq!(8 * block(false) + 4 * side, 3 * side * side);
        assert_eq!(8 * block(true) - 4 * side, 3 * side * side);
        let cycles = u64::from(layout.cycles().get());
        let pixel_side = u64::from(layout.pixel_side().0);
        assert_eq!(
            layout.pixel_density(true).lit - layout.pixel_density(false).lit,
            cycles * pixel_side
        );
    }
}

#[test]
fn every_small_display_lights_its_pixels_and_every_block_inside_them() {
    let mut checked = 0;
    for layout in small_layouts() {
        for display in every_display(layout) {
            check(&display, &drawn(&display), true);
            checked += 1;
        }
    }
    assert_eq!(checked, SMALL_DISPLAYS);
}

#[test]
fn outside_the_grid_the_picture_is_the_same_for_every_display_but_the_rods_ends() {
    for layout in small_layouts() {
        let pictures: Vec<Counted> = every_display(layout).map(|display| drawn(&display)).collect();
        let origin = layout.display_origin();
        let (top, grid) = (origin.row.get() as usize, layout.display_dimensions());
        let (right, bottom) = (grid.width.get() as usize, top + grid.height.get() as usize);
        // Below the grid, the short rods' wires and the neutral rods' lines
        // go on to the last line of the long rods, `2L − 1` rows down from
        // their top; from there, and right of the grid, nothing depends on
        // the bits.
        let ends = top + 2 * layout.rod_height().0 as usize - 1;
        let first = &pictures[0];
        for picture in &pictures {
            for y in 0..first.height {
                for x in 0..first.width {
                    if x >= right || y >= ends || y < top {
                        let index = y * first.width + x;
                        assert_eq!(
                            picture.pixels[index], first.pixels[index],
                            "{layout}: ({x}, {y})"
                        );
                    }
                }
            }
        }
        assert!(bottom < ends, "{layout}");
    }
}

#[test]
fn a_layout_measures_the_picture_its_display_draws() {
    for (columns, rows, cycles) in [(7, 5, 1), (3, 8, 3), (5, 2, 4), (33, 1, 1), (1, 17, 1)] {
        let layout: Layout = layout(columns, rows, cycles);
        let mut display = Bits::off(layout);
        for index in (0..layout.shape().pixels() as u32).filter(|index| index % 3 != 1) {
            let position = Position { column: index % columns, row: index / columns };
            display.set(position, true).unwrap();
        }
        check(&display, &drawn(&display), false);
    }
}
