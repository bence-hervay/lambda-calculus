//! Every limit, hit from outside the crate.
//!
//! A diagram is as large as its term written out as a tree, and a bitmap
//! grows with the product of the tree's variables and its nesting. Each of
//! the terms here is small in the store and enormous as a picture; each
//! must be refused quickly, with an error that says what was asked for.

use std::time::{Duration, Instant};

use lambda_diagram::export::{Polarity, svg};
use lambda_diagram::{
    Bitmap, BitmapError, Dimensions, Height, LayoutError, Limits, Options, Scale, Style, Width,
    layout,
};
use lambda_term::{Index, TermId, TermStore};

/// The Church numeral `λf x. f (f (… (f x)))` with `count` applications.
fn church_numeral(store: &mut TermStore, count: u32) -> TermId {
    let function = store.var(Index::new(1));
    let mut body = store.var(Index::ZERO);
    for _ in 0..count {
        body = store.app(function, body);
    }
    store.abs_many(2, body)
}

/// `λx. t` where `t` is `x` doubled `doublings` times by `t ↦ t t`: a tree
/// of 2^`doublings` variables in a graph of `doublings + 2` nodes.
fn doubled(store: &mut TermStore, doublings: u32) -> TermId {
    let mut term = store.var(Index::ZERO);
    for _ in 0..doublings {
        term = store.app(term, term);
    }
    store.abs(term)
}

fn dimensions(width: u32, height: u32) -> Dimensions {
    Dimensions::new(Width::new(width), Height::new(height))
}

#[test]
fn a_large_church_numeral_has_a_modest_segment_list_and_an_impossible_bitmap() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 100_000);
    let limits = Limits::default();
    let diagram = layout(&store, term, &Options::default()).unwrap();
    // Two lines, a stem for each of 100 001 variables, and a link and a
    // function extension for each application.
    assert_eq!(diagram.segments().len(), 2 + 100_001 + 2 * 100_000);
    assert_eq!(diagram.dimensions(), dimensions(400_003, 200_005));

    // 80 gigabits: ten gigabytes that must never be asked of the allocator.
    let started = Instant::now();
    let error = diagram.bitmap(&limits).unwrap_err();
    assert!(started.elapsed() < Duration::from_secs(1));
    let expected = BitmapError::TooManyPixels {
        dimensions: dimensions(400_003, 200_005),
        limit: Limits::DEFAULT_MAXIMUM_PIXELS,
    };
    assert_eq!(error, expected);
    assert_eq!(
        error.to_string(),
        "a bitmap of 400003 × 200005 pixels, 80002600015 in all, was asked for, \
         more than the limit of 268435456"
    );

    // The segments are still good for a vector image.
    let mut image = Vec::new();
    svg::write(&diagram, Polarity::default(), Scale::ONE, &mut image).unwrap();
    assert!(image.starts_with(b"<svg "));
    assert!(image.len() > 300_003 * 60);
}

#[test]
fn the_pixel_limit_is_exact() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 2);
    let diagram = layout(&store, term, &Options::default()).unwrap();
    assert_eq!(diagram.dimensions().pixel_count(), 11 * 9);
    let enough = Limits { maximum_pixels: 99, ..Limits::default() };
    assert_eq!(diagram.bitmap(&enough).unwrap().dimensions(), dimensions(11, 9));
    let too_few = Limits { maximum_pixels: 98, ..Limits::default() };
    assert_eq!(
        diagram.bitmap(&too_few).unwrap_err(),
        BitmapError::TooManyPixels { dimensions: dimensions(11, 9), limit: 98 }
    );
}

#[test]
fn enlarging_is_held_to_the_same_limit() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 2);
    let limits = Limits { maximum_pixels: 99 * 16, ..Limits::default() };
    let bitmap = layout(&store, term, &Options::default()).unwrap().bitmap(&limits).unwrap();
    let four = Scale::new(4).unwrap();
    assert_eq!(bitmap.upscaled(four, &limits).unwrap().dimensions(), dimensions(44, 36));
    let five = Scale::new(5).unwrap();
    assert_eq!(
        bitmap.upscaled(five, &limits).unwrap_err(),
        BitmapError::TooManyPixels { dimensions: dimensions(55, 45), limit: 99 * 16 }
    );
    let absurd = Scale::new(u32::MAX).unwrap();
    assert_eq!(
        bitmap.upscaled(absurd, &limits).unwrap_err(),
        BitmapError::ScaleTooLarge { dimensions: dimensions(11, 9), scale: absurd }
    );
}

#[test]
fn a_bitmap_is_never_allocated_beyond_the_limit_whatever_its_shape() {
    let limits = Limits::default();
    for refused in [
        dimensions(u32::MAX, u32::MAX),
        dimensions(u32::MAX, 1),
        dimensions(1, u32::MAX),
        dimensions(16_385, 16_384),
    ] {
        let started = Instant::now();
        let error = Bitmap::new(refused, &limits).unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(
            error,
            BitmapError::TooManyPixels {
                dimensions: refused,
                limit: Limits::DEFAULT_MAXIMUM_PIXELS
            }
        );
    }
}

#[test]
fn the_segment_limit_is_exact() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 100);
    let segments = 2 + 101 + 2 * 100;
    let enough = Limits { maximum_segments: segments, ..Limits::default() };
    let options = Options { style: Style::Standard, limits: enough };
    assert_eq!(layout(&store, term, &options).unwrap().segments().len() as u64, segments);
    let too_few = Limits { maximum_segments: segments - 1, ..Limits::default() };
    let options = Options { style: Style::Standard, limits: too_few };
    assert_eq!(
        layout(&store, term, &options).unwrap_err(),
        LayoutError::TooManySegments { term, segments, limit: segments - 1 }
    );
}

#[test]
fn a_term_exponentially_larger_than_its_graph_is_refused_at_once() {
    let mut store = TermStore::new();
    // From four million variables, which would merely be slow, to 2^1000.
    for doublings in [22, 40, 63, 64, 100, 1000] {
        let term = doubled(&mut store, doublings);
        for style in Style::ALL {
            let started = Instant::now();
            let result = layout(&store, term, &Options { style, ..Options::default() });
            assert!(started.elapsed() < Duration::from_secs(1), "2^{doublings} variables");
            let Err(LayoutError::TooManySegments { term: refused, segments, limit }) = result
            else {
                panic!("2^{doublings} variables were not refused for their segments");
            };
            assert_eq!(refused, term);
            assert_eq!(limit, Limits::DEFAULT_MAXIMUM_SEGMENTS);
            // Three segments or so for each variable, as far as 64 bits go.
            let variables = 1_u64.checked_shl(doublings).unwrap_or(u64::MAX);
            assert!(segments >= variables, "{segments} segments for 2^{doublings} variables");
        }
    }
}

#[test]
fn the_largest_term_within_the_default_limits_is_laid_out() {
    // One line, 2^20 stems, and a link and an extension for each of the
    // 2^20 − 1 applications: 3 · 2^20 − 1 segments, under the limit of 2^22.
    let mut store = TermStore::new();
    let term = doubled(&mut store, 20);
    let diagram = layout(&store, term, &Options::default()).unwrap();
    assert_eq!(diagram.segments().len(), 3 * (1 << 20) - 1);
    assert_eq!(diagram.dimensions(), dimensions((1 << 22) - 1, 2 * 21 + 1));
    // 4 194 303 × 43 pixels fit as well.
    let bitmap = diagram.bitmap(&Limits::default()).unwrap();
    // The line, 2^20 stems of two pixels, and the links and extensions,
    // which overlap one another only where a link meets a stem.
    assert!(bitmap.lit_pixel_count() > (1 << 22) + (1 << 21));
}
