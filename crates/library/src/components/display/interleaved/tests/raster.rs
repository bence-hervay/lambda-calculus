//! The pictures: drawn by the diagram crate, their pixels counted.

use lambda_diagram::{Bitmap, draw};

use super::super::{Bits, Form, Layout};
use super::{EXAMPLE_B, at, bits, built, every_display, layout, small_layouts};

/// A picture with the lit pixels of every rectangle from its top left
/// corner counted, so that any rectangle is counted at once.
struct Counted {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
    sums: Vec<u64>,
}

impl Counted {
    fn new(picture: &Bitmap) -> Self {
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
    fn lit(&self, x: usize, y: usize, width: usize, height: usize) -> u64 {
        let at = |x: usize, y: usize| self.sums[y * (self.width + 1) + x];
        at(x + width, y + height) + at(x, y) - at(x + width, y) - at(x, y + height)
    }
}

/// The picture of `display`, drawn.
fn drawn(display: &Bits) -> Counted {
    let (store, term) = built(display);
    Counted::new(&draw(&store, term).unwrap())
}

/// Checks the picture of `display`: its size; every logical pixel lighting
/// its density's pixels; and, with `blocks`, every square of a cycle's side
/// inside a pixel lighting its share, wherever it lies.
fn check(display: &Bits, picture: &Counted, blocks: bool) {
    let layout = display.layout();
    let dimensions = layout.dimensions();
    assert_eq!(
        (picture.width as u32, picture.height as u32),
        (dimensions.width.get(), dimensions.height.get()),
        "{layout}"
    );
    let origin = layout.display_origin();
    let (left, top) = (origin.column.get() as usize, origin.row.get() as usize);
    let side = layout.pixel_side().0 as usize;
    let cycle = layout.cycle_side().0 as usize;
    let shape = layout.shape();
    for row in 0..shape.rows {
        for column in 0..shape.columns {
            let on = at(display, column, row);
            let (x, y) = (left + column as usize * side, top + row as usize * side);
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
    let a = layout(Form::Picture, 1, 1, 1);
    let lit = |pixel| drawn(&bits(a, &[pixel])).lit(0, 0, 8, 8);
    assert_eq!((lit("0"), lit("1")), (24, 32));
    let b = bits(layout(Form::Picture, 4, 4, 2), &EXAMPLE_B);
    let picture = drawn(&b);
    assert_eq!((picture.width, picture.height), (143, 143));
    for row in 0..4 {
        for column in 0..4 {
            let (x, y) = (column * 32, row * 32);
            let expected = if at(&b, column as u32, row as u32) { 448 } else { 384 };
            assert_eq!(picture.lit(x, y, 32, 32), expected);
            assert_eq!(picture.lit(x + 5, y + 9, 16, 16), expected / 4);
        }
    }
    check(&b, &picture, true);
    check(&bits(layout(Form::Value, 4, 4, 2), &EXAMPLE_B), &drawn(&b_value()), true);
}

fn b_value() -> Bits {
    bits(layout(Form::Value, 4, 4, 2), &EXAMPLE_B)
}

#[test]
fn the_densities_are_three_eighths_and_a_third_and_on_adds_one_cycle_a_pair_of_rows() {
    for (form, rows, off, on) in [
        (Form::Picture, 4, (3, 8), (7, 16)),
        (Form::Picture, 1, (3, 8), (1, 2)),
        (Form::Value, 4, (1, 3), (3, 8)),
        (Form::Value, 1, (1, 3), (5, 12)),
    ] {
        let layout = layout(form, 2, rows, 3);
        for (on_, (numerator, denominator)) in [(false, off), (true, on)] {
            for density in [layout.block_density(on_), layout.pixel_density(on_)] {
                assert_eq!(density.lit * denominator, density.area * numerator, "{layout}");
            }
        }
        let side = u64::from(layout.pixel_side().0);
        let cycles = u64::from(layout.cycles().get());
        assert_eq!(layout.pixel_density(true).lit - layout.pixel_density(false).lit, cycles * side);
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
    // Two forms, two numbers of cycles, and the displays of every shape up
    // to three by three: 2 + 4 + 8 + 4 + 16 + 64 + 8 + 64 + 512 of them.
    assert_eq!(checked, 2 * 2 * 682);
}

#[test]
fn outside_the_display_the_picture_is_the_same_for_every_display_but_the_rods_ends() {
    for layout in small_layouts() {
        let pictures: Vec<Counted> = every_display(layout).map(|display| drawn(&display)).collect();
        let origin = layout.display_origin();
        let (top, display) = (origin.row.get() as usize, layout.display_dimensions());
        let (right, bottom) = (display.width.get() as usize, top + display.height.get() as usize);
        // Below the display, the short rods' wires and the long rods' lines
        // go on to the row of the links, `2L − 1` rows down from the rods'
        // top; from there, and right of the display, nothing depends on
        // the bits.
        let links = top + 2 * layout.rod_height().0 as usize - 1;
        let first = &pictures[0];
        for picture in &pictures {
            for y in 0..first.height {
                for x in 0..first.width {
                    let outside = x >= right || y >= links || y < top;
                    if outside {
                        let index = y * first.width + x;
                        assert_eq!(
                            picture.pixels[index], first.pixels[index],
                            "{layout}: ({x}, {y})"
                        );
                    }
                }
            }
        }
        assert!(bottom < links, "{layout}");
    }
}

#[test]
fn a_layout_measures_the_picture_its_display_draws() {
    for (form, columns, rows, cycles) in [
        (Form::Picture, 7, 5, 1),
        (Form::Picture, 3, 8, 3),
        (Form::Value, 7, 5, 1),
        (Form::Value, 5, 2, 4),
        (Form::Picture, 33, 1, 1),
        (Form::Value, 1, 17, 1),
    ] {
        let layout = layout(form, columns, rows, cycles);
        let mut display = Bits::off(layout);
        for index in (0..layout.shape().pixels() as u32).filter(|index| index % 3 != 1) {
            let position = crate::components::display::grid::Position {
                column: index % columns,
                row: index / columns,
            };
            display.set(position, true).unwrap();
        }
        check(&display, &drawn(&display), false);
    }
}

#[test]
fn the_brightness_keeps_off_and_stretches_on_to_five_eighths() {
    for layout in [layout(Form::Picture, 4, 4, 2), layout(Form::Value, 4, 7, 1)] {
        let (off, on) = (layout.block_density(false).ratio(), layout.block_density(true).ratio());
        assert!((layout.brightness(off) - 0.375).abs() < 1e-12);
        assert!((layout.brightness(on) - 0.625).abs() < 1e-12);
        assert!((layout.brightness((off + on) / 2.0) - 0.5).abs() < 1e-12);
    }
    // For a picture, `b = 3/8 + 2Q(ρ − 3/8)`.
    let picture: Layout = layout(Form::Picture, 3, 6, 1);
    let q = f64::from(picture.intervals().0);
    assert!((picture.brightness(0.4) - (0.375 + 2.0 * q * (0.4 - 0.375))).abs() < 1e-12);
}
