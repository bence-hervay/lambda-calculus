//! Deep terms cost heap, never host stack.
//!
//! Every test runs on a thread whose stack is far too small for any
//! recursion in proportion to the term.

use lambda_diagram::export::{Polarity, pbm, png, svg, text};
use lambda_diagram::{
    BitmapError, Column, Dimensions, Height, Limits, Options, Role, Row, Scale, Style, Width,
    layout,
};
use lambda_term::{Index, TermId, TermStore};

/// Runs `test` on a thread with a deliberately small stack, so that any
/// recursion proportional to the input fails loudly.
fn with_small_stack(test: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(test)
        .expect("thread spawns")
        .join()
        .expect("test passes on a small stack");
}

const NESTING: u32 = 200_000;

fn dimensions(width: u32, height: u32) -> Dimensions {
    Dimensions::new(Width::new(width), Height::new(height))
}

fn count(diagram: &lambda_diagram::Diagram, role: Role) -> usize {
    diagram.segments().iter().filter(|segment| segment.role == role).count()
}

/// `x x x … x` under one abstraction: `applications` applications nested to
/// the left.
fn left_nested(store: &mut TermStore, applications: u32) -> TermId {
    let variable = store.var(Index::ZERO);
    let chain = store.app_many(variable, (0..applications).map(|_| variable));
    store.abs(chain)
}

/// `x (x (x … x))` under one abstraction: `applications` applications nested
/// to the right.
fn right_nested(store: &mut TermStore, applications: u32) -> TermId {
    let variable = store.var(Index::ZERO);
    let mut chain = variable;
    for _ in 0..applications {
        chain = store.app(variable, chain);
    }
    store.abs(chain)
}

#[test]
fn deeply_nested_abstractions_are_laid_out_drawn_and_exported() {
    with_small_stack(|| {
        // λ. λ. … λ. 0 with the variable bound by the outermost abstraction.
        let mut store = TermStore::new();
        let variable = store.var(Index::new(NESTING - 1));
        let term = store.abs_many(NESTING, variable);
        let limits = Limits::default();

        for style in Style::ALL {
            let diagram = layout(&store, term, &Options { style, limits }).unwrap();
            assert_eq!(diagram.segments().len(), NESTING as usize + 1);
            let height = match style {
                Style::Standard => 2 * NESTING + 1,
                Style::Alternative => 2 * NESTING - 1,
            };
            assert_eq!(diagram.dimensions(), dimensions(3, height));

            // A tower three pixels wide: every other row is a line, and the
            // stem runs through all of them.
            let bitmap = diagram.bitmap(&limits).unwrap();
            assert_eq!(bitmap.get(Column::new(0), Row::new(0)), Some(true));
            assert_eq!(bitmap.get(Column::new(0), Row::new(1)), Some(false));
            assert_eq!(bitmap.get(Column::new(1), Row::new(height - 1)), Some(true));
            let stem_below_the_lines = height - (2 * NESTING - 1);
            assert_eq!(bitmap.lit_pixel_count(), u64::from(4 * NESTING - 1 + stem_below_the_lines));

            let mut sink = std::io::sink();
            pbm::write_raw(&bitmap, Polarity::LightOnDark, &mut sink).unwrap();
            pbm::write_plain(&bitmap, Polarity::DarkOnLight, &mut sink).unwrap();
            png::write(&bitmap, Polarity::DarkOnLight, &mut sink).unwrap();
            text::write_blocks(&bitmap, &mut sink).unwrap();
            text::write_ascii(&bitmap, &mut sink).unwrap();
            svg::write(&diagram, Polarity::LightOnDark, Scale::ONE, &mut sink).unwrap();
        }
    });
}

#[test]
fn a_deep_left_nested_application_chain_is_laid_out() {
    with_small_stack(|| {
        let mut store = TermStore::new();
        let term = left_nested(&mut store, NESTING);
        for style in Style::ALL {
            let limits = Limits::default();
            let diagram = layout(&store, term, &Options { style, limits }).unwrap();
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
                diagram.bitmap(&limits).unwrap_err(),
                BitmapError::TooManyPixels {
                    dimensions: expected,
                    limit: Limits::DEFAULT_MAXIMUM_PIXELS
                }
            );
            svg::write(&diagram, Polarity::LightOnDark, Scale::ONE, std::io::sink()).unwrap();
        }
    });
}

#[test]
fn a_deep_right_nested_application_chain_is_laid_out() {
    with_small_stack(|| {
        let mut store = TermStore::new();
        let term = right_nested(&mut store, NESTING);
        for style in Style::ALL {
            let limits = Limits::default();
            let diagram = layout(&store, term, &Options { style, limits }).unwrap();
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
            assert!(diagram.bitmap(&limits).is_err());
        }
    });
}

#[test]
fn a_shorter_chain_is_drawn_in_full() {
    with_small_stack(|| {
        // 2 000 applications: an 8 003 by 4 003 staircase, 32 megapixels.
        let mut store = TermStore::new();
        let limits = Limits::default();
        for term in [left_nested(&mut store, 2_000), right_nested(&mut store, 2_000)] {
            let diagram = layout(&store, term, &Options::default()).unwrap();
            let bitmap = diagram.bitmap(&limits).unwrap();
            assert_eq!(bitmap.dimensions(), dimensions(8_003, 4_003));
            // The stem of the whole term ends in the bottom row, in column 1.
            assert_eq!(bitmap.get(Column::new(1), Row::new(4_002)), Some(true));
            assert_eq!(bitmap.get(Column::new(5), Row::new(4_002)), Some(false));
            let mut file = Vec::new();
            png::write(&bitmap, Polarity::LightOnDark, &mut file).unwrap();
            assert!(file.len() < bitmap.as_bytes().len() / 20, "line art compresses well");
        }
    });
}
