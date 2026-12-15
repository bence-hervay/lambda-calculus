//! The diagram averaged over blocks, and the blocks' brightness.

use lambda_diagram::{Column, Coverage, Coverages, Layouter, PixelLimit, Row, Style};

use super::super::{Bits, BlockSide, OFF_BRIGHTNESS, ON_BRIGHTNESS};
use super::raster::{Counted, drawn};
use super::{EXAMPLE_B, at, bits, built, every_display, layout};

/// The diagram of `display` averaged over blocks of `side`.
fn averaged(display: &Bits, side: BlockSide) -> Coverages {
    let (store, term) = built(display);
    let frame = display.layout().averaging(side);
    Layouter::new(Style::Standard).frame_coverage(&store, term, frame, PixelLimit::DEFAULT).unwrap()
}

/// The lit pixels of the block at `column` and `row` of blocks of `side`
/// starting `lead` rows above the picture, counted on the bitmap, whatever
/// lies beyond it unlit.
fn counted(picture: &Counted, side: usize, lead: usize, column: usize, row: usize) -> u64 {
    let (x, y) = (column * side, (row * side).saturating_sub(lead));
    let bottom = ((row + 1) * side).saturating_sub(lead).min(picture.height);
    let right = ((column + 1) * side).min(picture.width);
    if x >= right || y >= bottom {
        return 0;
    }
    picture.lit(x, y, right - x, bottom - y)
}

fn side(pixels: u32) -> BlockSide {
    BlockSide::new(pixels).unwrap()
}

#[test]
fn blocks_start_on_the_grids_top_and_cover_the_diagram() {
    let layout = layout(4, 4, 2);
    for (pixels, lead, columns, rows) in
        [(1, 0, 183, 183), (2, 0, 92, 92), (3, 1, 61, 62), (5, 3, 37, 38), (20, 18, 10, 11)]
    {
        let frame = layout.averaging(side(pixels));
        assert_eq!(frame.lead.rows, lead, "{pixels}");
        assert_eq!((frame.lead.rows + 2) % u64::from(pixels), 0, "a block starts on row 2");
        let size = (frame.dimensions.width.get(), frame.dimensions.height.get());
        assert_eq!(size, (columns, rows), "{pixels}");
    }
    assert_eq!(BlockSide::new(0), None);
    assert_eq!(layout.calibration_side(), side(20));
}

#[test]
fn the_blocks_are_the_bitmaps_counted_with_unlit_padding() {
    let displays = [bits(layout(4, 4, 2), &EXAMPLE_B), bits(layout(3, 1, 1), &["101"])];
    for display in &displays {
        let picture = drawn(display);
        for pixels in [1, 2, 3, 4, 5, 7, 12, 20, 40, 64, 500] {
            let coverages = averaged(display, side(pixels));
            let lead = display.layout().averaging(side(pixels)).lead.rows as usize;
            let size = coverages.dimensions();
            for row in 0..size.height.get() {
                for column in 0..size.width.get() {
                    let coverage = coverages.get(Column::new(column), Row::new(row)).unwrap();
                    assert_eq!(coverage.area(), u128::from(pixels * pixels));
                    let expected =
                        counted(&picture, pixels as usize, lead, column as usize, row as usize);
                    assert_eq!(coverage.lit(), u128::from(expected), "{pixels}: ({column}, {row})");
                }
            }
        }
    }
}

#[test]
fn at_a_cycles_side_every_block_in_the_grid_is_its_pixels_count() {
    for (layout, step) in [(layout(4, 4, 2), 997), (layout(2, 3, 3), 7), (layout(3, 2, 1), 3)] {
        let cycles = layout.cycles().get();
        for display in every_display(layout).step_by(step) {
            let coverages = averaged(&display, layout.calibration_side());
            let shape = layout.shape();
            for row in 0..shape.rows * cycles {
                for column in 0..shape.columns * cycles {
                    let on = at(&display, column / cycles, row / cycles);
                    // One row of blocks lies above the grid.
                    let coverage = coverages.get(Column::new(column), Row::new(row + 1)).unwrap();
                    assert_eq!(coverage.lit(), u128::from(layout.block_density(on).lit));
                    let brightness = layout.brightness(coverage);
                    let expected = if on { ON_BRIGHTNESS } else { OFF_BRIGHTNESS };
                    assert!((brightness - expected).abs() < 1e-12, "{layout}");
                }
            }
        }
    }
}

#[test]
fn the_brightness_keeps_its_ends_for_every_display_and_clips() {
    for layout in [layout(4, 4, 2), layout(328, 64, 1), layout(1, 1, 1)] {
        let side = u128::from(layout.cycle_side().0);
        let area = side * side;
        let coverage = |lit| Coverage::new(lit, area).unwrap();
        let (off, on) = (layout.block_density(false).lit, layout.block_density(true).lit);
        let (off, on) = (u128::from(off), u128::from(on));
        assert!((layout.brightness(coverage(off)) - 0.375).abs() < 1e-12);
        assert!((layout.brightness(coverage(on)) - 0.625).abs() < 1e-12);
        // Half way: half a step, `T/2` pixels, up.
        assert!((layout.brightness(coverage(off + side / 2)) - 0.5).abs() < 1e-12);
        assert!(layout.brightness(coverage(0)).abs() < f64::EPSILON);
        assert!((layout.brightness(coverage(area)) - 1.0).abs() < f64::EPSILON);
        // The same density at twice the side is as bright.
        let double = Coverage::new(4 * on, 4 * area).unwrap();
        assert!((layout.brightness(double) - 0.625).abs() < 1e-12);
    }
}
