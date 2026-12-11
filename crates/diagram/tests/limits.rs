//! Every limit, hit from outside the crate.
//!
//! A diagram is as large as its term written out as a tree, and a bitmap
//! grows with the product of the tree's variables and its nesting. Each of
//! the terms here is small in the store and enormous as a picture; each
//! must be refused before anything is built, with an error that says what
//! was asked for. "Before anything is built" is checked by counting: a
//! worker that refuses a term has measured its subterms and placed nothing.

mod support;

use lambda_diagram::export::{bmp, pbm, png, svg};
use lambda_diagram::{
    Bitmap, BitmapError, DrawOptions, Error, ExportError, ExportOptions, Extent, LayoutError,
    LayoutMetrics, LayoutOptions, Layouter, PixelLimit, RasterFormat, Scale, SegmentLimit, Style,
    draw, draw_with, layout, layout_with,
};
use lambda_term::TermStore;
use support::{church_numeral, dimensions, doubled, tower};

#[test]
fn a_large_church_numeral_has_a_modest_segment_list_and_an_impossible_bitmap() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 100_000);
    let diagram = layout(&store, term).unwrap();
    // Two lines, a stem for each of 100 001 variables, and a link and a
    // function extension for each application.
    assert_eq!(diagram.segments().len(), 2 + 100_001 + 2 * 100_000);
    assert_eq!(diagram.dimensions(), dimensions(400_003, 200_005));

    // 80 gigabits: ten gigabytes that must never be asked of the allocator.
    let error = diagram.bitmap(PixelLimit::DEFAULT).unwrap_err();
    let expected = BitmapError::TooManyPixels {
        dimensions: dimensions(400_003, 200_005),
        limit: PixelLimit::DEFAULT,
    };
    assert_eq!(error, expected);
    assert_eq!(
        error.to_string(),
        "a bitmap of 400003 × 200005 pixels, 80002600015 in all, was asked for, \
         more than the limit of 268435456"
    );
    // The direct way refuses the same picture, having placed nothing.
    let mut layouter = Layouter::new(Style::Standard);
    let error = layouter.draw(&store, term, PixelLimit::DEFAULT).unwrap_err();
    assert!(matches!(error, Error::Bitmap(refused) if refused == expected));
    assert_eq!(layouter.metrics().nodes_placed, 0);

    // The segments are still good for a vector image.
    let mut image = Vec::new();
    svg::write(&diagram, &mut image).unwrap();
    assert!(image.starts_with(b"<svg "));
    assert!(image.len() > 300_003 * 60);
}

#[test]
fn the_pixel_limit_is_exact() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 2);
    let diagram = layout(&store, term).unwrap();
    assert_eq!(diagram.dimensions().pixel_count(), 11 * 9);
    let enough = PixelLimit::pixels(99);
    let too_few = PixelLimit::pixels(98);
    let refused = BitmapError::TooManyPixels { dimensions: dimensions(11, 9), limit: too_few };

    assert_eq!(diagram.bitmap(enough).unwrap().dimensions(), dimensions(11, 9));
    assert_eq!(diagram.bitmap(too_few).unwrap_err(), refused);

    let direct = |limit| draw_with(&store, term, DrawOptions { limit, ..DrawOptions::default() });
    assert_eq!(direct(enough).unwrap().dimensions(), dimensions(11, 9));
    assert!(matches!(direct(too_few), Err(Error::Bitmap(error)) if error == refused));
}

#[test]
fn enlarging_is_held_to_the_same_limit() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 2);
    let limit = PixelLimit::pixels(99 * 16);
    let bitmap = draw(&store, term).unwrap();
    let four = Scale::new(4).unwrap();
    assert_eq!(bitmap.upscaled(four, limit).unwrap().dimensions(), dimensions(44, 36));
    let five = Scale::new(5).unwrap();
    assert_eq!(
        bitmap.upscaled(five, limit).unwrap_err(),
        BitmapError::TooManyPixels { dimensions: dimensions(55, 45), limit }
    );
    let absurd = Scale::new(u32::MAX).unwrap();
    assert_eq!(
        bitmap.upscaled(absurd, limit).unwrap_err(),
        BitmapError::ScaleTooLarge { dimensions: dimensions(11, 9), scale: absurd }
    );
}

#[test]
fn a_bitmap_is_never_allocated_beyond_the_limit_whatever_its_shape() {
    let limit = PixelLimit::DEFAULT;
    for refused in [
        dimensions(u32::MAX, u32::MAX),
        dimensions(u32::MAX, 1),
        dimensions(1, u32::MAX),
        dimensions(16_385, 16_384),
    ] {
        let error = Bitmap::new(refused, limit).unwrap_err();
        assert_eq!(error, BitmapError::TooManyPixels { dimensions: refused, limit });
    }
    assert!(Bitmap::new(dimensions(16_384, 16_384), limit).is_ok());
}

#[test]
fn the_segment_limit_is_exact() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 100);
    let segments = 2 + 101 + 2 * 100;
    let with_limit =
        |limit| layout_with(&store, term, LayoutOptions { style: Style::Standard, limit });
    let enough = SegmentLimit::segments(segments);
    assert_eq!(with_limit(enough).unwrap().segments().len() as u64, segments);
    let too_few = SegmentLimit::segments(segments - 1);
    let extent = Extent { width: 403, height: 205, segments };
    assert_eq!(
        with_limit(too_few).unwrap_err(),
        LayoutError::TooManySegments { term, extent, limit: too_few }
    );
}

#[test]
fn a_term_exponentially_larger_than_its_graph_is_refused_before_anything_is_built() {
    let mut store = TermStore::new();
    // From four million variables, which would merely be slow, to 2^1000.
    for doublings in [22, 40, 63, 64, 100, 1000] {
        let term = doubled(&mut store, doublings);
        for style in Style::ALL {
            let mut layouter = Layouter::new(style);
            let result = layouter.layout(&store, term, SegmentLimit::DEFAULT);
            let Err(LayoutError::TooManySegments { term: refused, extent, limit }) = result else {
                panic!("2^{doublings} variables were not refused for their segments");
            };
            assert_eq!(refused, term);
            assert_eq!(limit, SegmentLimit::DEFAULT);
            // Three segments or so for each variable, and four columns, as
            // far as 64 bits go.
            let variables = 1_u64.checked_shl(doublings).unwrap_or(u64::MAX);
            assert!(extent.segments >= variables, "{extent} for 2^{doublings} variables");
            assert!(extent.width >= variables, "{extent} for 2^{doublings} variables");
            assert_eq!(extent, layouter.extent(&store, term));

            // The direct way has no limit on segments, and refuses the
            // picture for its pixels or for being no picture at all.
            let drawn = layouter.draw(&store, term, PixelLimit::DEFAULT);
            assert!(matches!(drawn, Err(Error::Bitmap(_) | Error::Layout(_))), "2^{doublings}");

            // All of that took one step per node of the graph and built
            // nothing: `doublings + 2` subterms measured, not one placed.
            let expected = LayoutMetrics {
                subterms_measured: u64::from(doublings) + 2,
                ..LayoutMetrics::default()
            };
            assert_eq!(layouter.metrics(), expected, "2^{doublings} variables");
        }
    }
}

#[test]
fn the_true_size_of_a_refused_diagram_is_in_the_message() {
    let mut store = TermStore::new();
    let term = doubled(&mut store, 40);
    let error = layout(&store, term).unwrap_err();
    assert_eq!(
        error.to_string(),
        format!(
            "the diagram of term {term:?} consists of 3298534883327 segments, \
             more than the limit of 4194304"
        )
    );
    assert_eq!(
        error.extent().to_string(),
        "4398046511103 pixels wide and 83 pixels high, in 3298534883327 segments"
    );
    let astronomical = doubled(&mut store, 1000);
    assert_eq!(
        layout(&store, astronomical).unwrap_err().to_string(),
        format!(
            "the diagram of term {astronomical:?} consists of at least 18446744073709551615 \
             segments, more than the limit of 4194304"
        )
    );
}

#[test]
fn the_largest_term_within_the_default_limits_is_laid_out() {
    // One line, 2^20 stems, and a link and an extension for each of the
    // 2^20 − 1 applications: 3 · 2^20 − 1 segments, under the limit of 2^22.
    let mut store = TermStore::new();
    let term = doubled(&mut store, 20);
    let diagram = layout(&store, term).unwrap();
    assert_eq!(diagram.segments().len(), 3 * (1 << 20) - 1);
    assert_eq!(diagram.dimensions(), dimensions((1 << 22) - 1, 2 * 21 + 1));
    // 4 194 303 × 43 pixels fit as well.
    let bitmap = diagram.bitmap(PixelLimit::DEFAULT).unwrap();
    // The line, 2^20 stems of two pixels, and the links and extensions,
    // which overlap one another only where a link meets a stem.
    assert!(bitmap.lit_pixel_count() > (1 << 22) + (1 << 21));
    assert_eq!(draw(&store, term).unwrap(), bitmap);
}

#[test]
fn a_file_format_refuses_what_it_cannot_hold_before_writing() {
    // A tower three pixels wide and two million high is a fine bitmap.
    let mut store = TermStore::new();
    let term = tower(&mut store, 1 << 20);
    let bitmap = draw(&store, term).unwrap();
    assert_eq!(bitmap.dimensions(), dimensions(3, (1 << 21) + 1));

    // At 1024 times its size it has more rows than PNG and BMP can count.
    let scale = Scale::new(1024).unwrap();
    let options = ExportOptions { scale, ..ExportOptions::default() };
    let mut file = Vec::new();
    for format in [RasterFormat::Png, RasterFormat::Bmp] {
        let error = match format {
            RasterFormat::Png => {
                png::write_with(&bitmap, options, png::Compression::Fast, &mut file).unwrap_err()
            }
            RasterFormat::Bmp => bmp::write_with(&bitmap, options, &mut file).unwrap_err(),
            RasterFormat::Pbm | RasterFormat::PlainPbm => unreachable!("not in the list"),
        };
        assert!(matches!(
            error,
            ExportError::TooLargeForFormat { format: refused, dimensions, scale: at }
                if refused == format && dimensions == bitmap.dimensions() && at == scale
        ));
        assert!(format.check(bitmap.dimensions(), scale).is_err());
        assert!(format.check(bitmap.dimensions(), Scale::ONE).is_ok());
    }
    assert!(file.is_empty(), "a refused file has no first byte");
    assert_eq!(
        png::write_with(&bitmap, options, png::Compression::Fast, &mut file)
            .unwrap_err()
            .to_string(),
        "a picture of 3 × 2097153 pixels at scale 1024 is 3072 × 2147484672 pixels, \
         and a png file holds at most 2147483647 pixels a side"
    );

    // A portable bitmap has no such limit: at twice the size it is written.
    let twice = ExportOptions { scale: Scale::new(2).unwrap(), ..ExportOptions::default() };
    let mut written = support::CountingWriter::default();
    pbm::write_raw_with(&bitmap, twice, &mut written).unwrap();
    assert_eq!(written.bytes, "P4\n6 4194306\n".len() as u64 + 4_194_306);
    assert!(RasterFormat::Pbm.check(bitmap.dimensions(), Scale::new(u32::MAX).unwrap()).is_ok());
}
