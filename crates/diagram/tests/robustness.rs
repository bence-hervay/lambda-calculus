//! Deep terms cost heap, never host stack.
//!
//! Every test runs on a thread whose stack is far too small for any
//! recursion in proportion to the term.

mod support;

use lambda_diagram::export::{bmp, pbm, png, svg, text};
use lambda_diagram::{
    BitmapError, Column, Diagram, DrawOptions, ExportOptions, LayoutOptions, Layouter, Pixel,
    PixelLimit, Polarity, Role, Row, Scale, Segment, Style, draw, draw_with, layout, layout_with,
};
use lambda_term::TermStore;
use support::{dimensions, left_nested, right_nested, tower, with_small_stack};

const NESTING: u32 = 200_000;

fn count(diagram: &Diagram, role: Role) -> usize {
    diagram.segments().iter().filter(|segment| segment.role() == role).count()
}

fn styled(style: Style) -> LayoutOptions {
    LayoutOptions { style, ..LayoutOptions::default() }
}

#[test]
fn deeply_nested_abstractions_are_laid_out_drawn_and_exported() {
    with_small_stack(|| {
        // λ. λ. … λ. 0 with the variable bound by the outermost abstraction.
        let mut store = TermStore::new();
        let term = tower(&mut store, NESTING);

        for style in Style::ALL {
            let diagram = layout_with(&store, term, styled(style)).unwrap();
            assert_eq!(diagram.segments().len(), NESTING as usize + 1);
            let height = match style {
                Style::Standard => 2 * NESTING + 1,
                Style::Alternative => 2 * NESTING - 1,
            };
            assert_eq!(diagram.dimensions(), dimensions(3, height));

            // A tower three pixels wide: every other row is a line, and the
            // stem runs through all of them.
            let bitmap = diagram.bitmap(PixelLimit::DEFAULT).unwrap();
            assert_eq!(bitmap.get(Column::new(0), Row::new(0)), Some(Pixel::Lit));
            assert_eq!(bitmap.get(Column::new(0), Row::new(1)), Some(Pixel::Unlit));
            assert_eq!(bitmap.get(Column::new(1), Row::new(height - 1)), Some(Pixel::Lit));
            let stem_below_the_lines = height - (2 * NESTING - 1);
            assert_eq!(bitmap.lit_pixel_count(), u64::from(4 * NESTING - 1 + stem_below_the_lines));
            let direct = draw_with(&store, term, DrawOptions { style, ..DrawOptions::default() });
            assert_eq!(direct.unwrap(), bitmap);

            let mut sink = std::io::sink();
            let twice =
                ExportOptions { polarity: Polarity::DarkOnLight, scale: Scale::new(2).unwrap() };
            pbm::write_raw(&bitmap, &mut sink).unwrap();
            pbm::write_raw_with(&bitmap, twice, &mut sink).unwrap();
            pbm::write_plain_with(&bitmap, twice, &mut sink).unwrap();
            bmp::write_with(&bitmap, twice, &mut sink).unwrap();
            png::write_with(&bitmap, twice, png::Compression::Fast, &mut sink).unwrap();
            text::write_blocks(&bitmap, &mut sink).unwrap();
            text::write_ascii(&bitmap, &mut sink).unwrap();
            svg::write(&diagram, &mut sink).unwrap();
        }
    });
}

#[test]
fn a_deep_left_nested_application_chain_is_laid_out() {
    with_small_stack(|| {
        let mut store = TermStore::new();
        let term = left_nested(&mut store, NESTING);
        for style in Style::ALL {
            let diagram = layout_with(&store, term, styled(style)).unwrap();
            assert_eq!(count(&diagram, Role::ApplicationLink), NESTING as usize);
            assert_eq!(count(&diagram, Role::FunctionStemExtension), NESTING as usize);
            // Every function but the innermost is taller than its argument.
            let lengthened = match style {
                Style::Standard => NESTING as usize - 1,
                Style::Alternative => NESTING as usize,
            };
            assert_eq!(count(&diagram, Role::ArgumentStemExtension), lengthened);
            let height = match style {
                Style::Standard => 2 * (NESTING + 1) + 1,
                Style::Alternative => 2 * (NESTING + 1) - 1,
            };
            let expected = dimensions(4 * (NESTING + 1) - 1, height);
            assert_eq!(diagram.dimensions(), expected);

            // A staircase 800 003 pixels wide and 400 003 high is no bitmap.
            assert_eq!(
                diagram.bitmap(PixelLimit::DEFAULT).unwrap_err(),
                BitmapError::TooManyPixels { dimensions: expected, limit: PixelLimit::DEFAULT }
            );
            svg::write(&diagram, std::io::sink()).unwrap();
        }
    });
}

#[test]
fn a_deep_right_nested_application_chain_is_laid_out() {
    with_small_stack(|| {
        let mut store = TermStore::new();
        let term = right_nested(&mut store, NESTING);
        for style in Style::ALL {
            let diagram = layout_with(&store, term, styled(style)).unwrap();
            assert_eq!(count(&diagram, Role::ApplicationLink), NESTING as usize);
            // No argument is shorter than its function, a single variable.
            let lengthened = match style {
                Style::Standard => 0,
                Style::Alternative => NESTING as usize,
            };
            assert_eq!(count(&diagram, Role::ArgumentStemExtension), lengthened);
            let height = match style {
                Style::Standard => 2 * (NESTING + 1) + 1,
                Style::Alternative => 2 * (NESTING + 1) - 1,
            };
            assert_eq!(diagram.dimensions(), dimensions(4 * (NESTING + 1) - 1, height));
            assert!(diagram.bitmap(PixelLimit::DEFAULT).is_err());
        }
    });
}

#[test]
fn a_deep_term_is_placed_for_a_consumer_without_a_list() {
    with_small_stack(|| {
        // Both chains, handed to a consumer that only counts.
        let mut store = TermStore::new();
        for term in [left_nested(&mut store, NESTING), right_nested(&mut store, NESTING)] {
            for style in Style::ALL {
                let mut layouter = Layouter::new(style);
                let mut links = 0_u32;
                let mut count_links = |segment: Segment| {
                    links += u32::from(segment.role() == Role::ApplicationLink);
                    std::ops::ControlFlow::<()>::Continue(())
                };
                let flow = layouter.place(&store, term, &mut count_links).unwrap();
                assert!(flow.is_continue());
                assert_eq!(links, NESTING);
                assert_eq!(layouter.metrics().nodes_placed, u64::from(2 * NESTING + 2));
            }
        }
    });
}

#[test]
fn a_shorter_chain_is_drawn_in_full() {
    with_small_stack(|| {
        // 2 000 applications: an 8 003 by 4 003 staircase, 32 megapixels.
        let mut store = TermStore::new();
        for term in [left_nested(&mut store, 2_000), right_nested(&mut store, 2_000)] {
            let bitmap = layout(&store, term).unwrap().bitmap(PixelLimit::DEFAULT).unwrap();
            assert_eq!(bitmap.dimensions(), dimensions(8_003, 4_003));
            assert_eq!(draw(&store, term).unwrap(), bitmap);
            // The stem of the whole term ends in the bottom row, in column 1.
            assert_eq!(bitmap.get(Column::new(1), Row::new(4_002)), Some(Pixel::Lit));
            assert_eq!(bitmap.get(Column::new(5), Row::new(4_002)), Some(Pixel::Unlit));
            let mut file = Vec::new();
            png::write(&bitmap, &mut file).unwrap();
            assert!(file.len() < bitmap.as_bytes().len() / 20, "line art compresses well");
        }
    });
}
