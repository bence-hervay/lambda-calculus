//! The whole way from a term to a file, checked against its stages, its
//! limits and what it costs.

use std::io;

use lambda_term::testing::{church_numeral, doubled, tower, trees};
use lambda_term::{Index, TermId, TermStore};
use proptest::prelude::*;

use super::*;
use crate::bitmap::{Bitmap, BitmapError, PixelLimit};
use crate::diagram::Style;
use crate::export::png::Compression;
use crate::export::{
    BitmapEncoding, ExportError, ExportOptions, Polarity, RasterFormat, bmp, pbm, pgm, png, svg,
    text,
};
use crate::frame::{
    Anchor, FrameError, FrameOptions, Framing, Rounding, frame_with, specification,
};
use crate::geometry::{Column, Height, PictureSize, Position, Row, Scale, ScaleRatio};
use crate::layout::{
    DrawOptions, LayoutError, LayoutMetrics, LayoutOptions, SegmentLimit, draw_with, layout_with,
};
use crate::testing::{FailingWriter, dimensions};

/// `λx. x`: 3 × 3 pixels, two segments.
fn identity(store: &mut TermStore) -> TermId {
    let x = store.var(Index::ZERO);
    store.abs(x)
}

/// `K = λx y. x`: 3 × 5 pixels, three segments.
fn k(store: &mut TermStore) -> TermId {
    let x = store.var(Index::new(1));
    store.abs_many(2, x)
}

fn style_of(alternative: bool) -> Style {
    if alternative { Style::Alternative } else { Style::Standard }
}

fn rendered(store: &TermStore, term: TermId, options: RenderOptions) -> Vec<u8> {
    let mut file = Vec::new();
    render_with(store, term, options, &mut file).unwrap();
    file
}

fn written(picture: &Picture) -> Vec<u8> {
    let mut file = Vec::new();
    picture.write(&mut file).unwrap();
    file
}

/// The file of `term` in `format`, made by calling the stages one by one
/// with their defaults.
fn by_stages(store: &TermStore, term: TermId, style: Style, format: PictureFormat) -> Vec<u8> {
    let bitmap = draw_with(store, term, DrawOptions { style, ..DrawOptions::default() }).unwrap();
    let mut file = Vec::new();
    match format {
        PictureFormat::Pbm => pbm::write_raw(&bitmap, &mut file).unwrap(),
        PictureFormat::PlainPbm => pbm::write_plain(&bitmap, &mut file).unwrap(),
        PictureFormat::Pgm | PictureFormat::PlainPgm => {
            let framing = Framing::Scaled(ScaleRatio::ONE);
            let options = FrameOptions { style, ..FrameOptions::new(framing) };
            let greymap = frame_with(store, term, options).unwrap();
            match format {
                PictureFormat::Pgm => pgm::write_raw(&greymap, &mut file).unwrap(),
                _ => pgm::write_plain(&greymap, &mut file).unwrap(),
            }
        }
        PictureFormat::Bmp => bmp::write(&bitmap, &mut file).unwrap(),
        PictureFormat::Png => png::write(&bitmap, &mut file).unwrap(),
        PictureFormat::Blocks => text::write_blocks(&bitmap, &mut file).unwrap(),
        PictureFormat::Ascii => text::write_ascii(&bitmap, &mut file).unwrap(),
        PictureFormat::Svg => {
            let options = LayoutOptions { style, ..LayoutOptions::default() };
            svg::write(&layout_with(store, term, options).unwrap(), &mut file).unwrap();
        }
    }
    file
}

/// The renderings of every format that is made from a bitmap, with a limit
/// of `pixels` pixels.
fn bitmap_renderings(pixels: u64) -> impl Iterator<Item = Rendering> {
    PictureFormat::ALL.into_iter().filter_map(move |format| {
        let rendering = Rendering::of(format).with_pixel_limit(PixelLimit::pixels(pixels))?;
        matches!(rendering, Rendering::Bitmap { .. }).then_some(rendering)
    })
}

/// The renderings of every format that holds greys, drawn into a frame at
/// the original size with a limit of `pixels` pixels.
fn greymap_renderings(pixels: u64) -> impl Iterator<Item = Rendering> {
    let framing = Framing::Scaled(ScaleRatio::ONE);
    PictureFormat::ALL.into_iter().filter_map(move |format| {
        Rendering::of(format).with_framing(framing)?.with_pixel_limit(PixelLimit::pixels(pixels))
    })
}

fn svg_within(segments: u64) -> Rendering {
    Rendering::Svg { export: ExportOptions::default(), limit: SegmentLimit::segments(segments) }
}

// One call, and its stages.

#[test]
fn the_one_shot_form_writes_k_in_every_format() {
    let mut store = TermStore::new();
    let term = k(&mut store);
    for format in PictureFormat::ALL {
        let mut file = Vec::new();
        render(&store, term, format, &mut file).unwrap();
        assert_eq!(file, by_stages(&store, term, Style::Standard, format), "{format}");
        assert_eq!(file, rendered(&store, term, RenderOptions::of(format)), "{format}");
        assert!(!file.is_empty(), "{format}");
    }
    let mut ascii = Vec::new();
    render(&store, term, PictureFormat::Ascii, &mut ascii).unwrap();
    assert_eq!(ascii, b"___\n_|_\n |\n");
}

proptest! {
    #[test]
    fn a_rendering_writes_what_the_stages_of_its_format_write(
        tree in trees(40, 2),
        alternative in any::<bool>(),
    ) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let style = style_of(alternative);
        // One worker for every format: what it remembers changes nothing.
        let mut layouter = Layouter::new(style);
        for format in PictureFormat::ALL {
            let expected = by_stages(&store, term, style, format);
            let options = RenderOptions { style, rendering: Rendering::of(format) };
            prop_assert_eq!(&rendered(&store, term, options), &expected, "{}", format);
            let mut file = Vec::new();
            layouter.render(&store, term, options.rendering, &mut file).unwrap();
            prop_assert_eq!(&file, &expected, "the worker, {}", format);
            let picture = layouter.picture(&store, term, options.rendering).unwrap();
            prop_assert_eq!(&written(&picture), &expected, "the picture, {}", format);
        }
    }
}

#[test]
fn the_options_of_a_rendering_reach_the_file() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 2);
    let export = ExportOptions { polarity: Polarity::DarkOnLight, scale: Scale::new(3).unwrap() };
    let style = Style::Alternative;
    let bitmap = draw_with(&store, term, DrawOptions { style, ..DrawOptions::default() }).unwrap();

    let png_rendering = Rendering::Bitmap {
        encoding: BitmapEncoding::Png { export, compression: Compression::Fast },
        limit: PixelLimit::DEFAULT,
    };
    let mut expected = Vec::new();
    png::write_with(&bitmap, export, Compression::Fast, &mut expected).unwrap();
    assert_eq!(rendered(&store, term, RenderOptions { style, rendering: png_rendering }), expected);

    let svg_rendering = Rendering::Svg { export, limit: SegmentLimit::DEFAULT };
    let diagram =
        layout_with(&store, term, LayoutOptions { style, ..LayoutOptions::default() }).unwrap();
    let mut expected = Vec::new();
    svg::write_with(&diagram, export, &mut expected).unwrap();
    assert_eq!(rendered(&store, term, RenderOptions { style, rendering: svg_rendering }), expected);
}

#[test]
fn a_picture_knows_its_format_its_size_and_what_it_is_made_from() {
    let mut store = TermStore::new();
    let term = k(&mut store);
    let mut layouter = Layouter::new(Style::Standard);
    for format in PictureFormat::ALL {
        let picture = layouter.picture(&store, term, Rendering::of(format)).unwrap();
        assert_eq!(picture.format(), format);
        assert_eq!(picture.dimensions(), dimensions(3, 5), "{format}");
        // Pixels, greys or segments, never two of them.
        let greys = matches!(format, PictureFormat::Pgm | PictureFormat::PlainPgm);
        let segments = format == PictureFormat::Svg;
        assert_eq!(picture.bitmap().is_some(), !greys && !segments, "{format}");
        assert_eq!(picture.greymap().is_some(), greys, "{format}");
        assert_eq!(picture.frame().is_some(), greys, "{format}");
        assert_eq!(picture.segments().is_some(), segments, "{format}");
    }
    let png = layouter.picture(&store, term, Rendering::of(PictureFormat::Png)).unwrap();
    assert_eq!(png.bitmap(), Some(&layouter.draw(&store, term, PixelLimit::DEFAULT).unwrap()));
    assert_eq!(format!("{png:?}"), "Picture { format: Png, width: 3, height: 5, lit_pixels: 9 }");
    let svg = layouter.picture(&store, term, Rendering::of(PictureFormat::Svg)).unwrap();
    let diagram = layouter.layout(&store, term, SegmentLimit::DEFAULT).unwrap();
    assert_eq!(svg.segments(), Some(diagram.segments()));
    assert_eq!(format!("{svg:?}"), "Picture { format: Svg, width: 3, height: 5, segments: 3 }");
}

// The limits, each met exactly and passed by one.

#[test]
fn a_bitmap_of_exactly_the_pixel_limit_is_made_and_one_pixel_more_is_refused() {
    let mut store = TermStore::new();
    let term = k(&mut store);
    let mut layouter = Layouter::new(Style::Standard);
    for rendering in bitmap_renderings(15) {
        let picture = layouter.picture(&store, term, rendering).unwrap();
        assert_eq!(picture.dimensions().pixel_count(), 15);
    }
    for rendering in bitmap_renderings(14) {
        let mut file = Vec::new();
        let error = layouter.render(&store, term, rendering, &mut file).unwrap_err();
        assert!(
            matches!(error, Error::Bitmap(BitmapError::TooManyPixels { dimensions: asked, limit })
                if asked == dimensions(3, 5) && limit == PixelLimit::pixels(14)),
            "{error}"
        );
        assert_eq!(
            error.to_string(),
            "a bitmap of 3 × 5 pixels, 15 in all, was asked for, more than the limit of 14"
        );
        assert!(file.is_empty(), "nothing is written for a picture that is refused");
    }
}

#[test]
fn a_frame_of_exactly_the_pixel_limit_is_made_and_one_pixel_more_is_refused() {
    let mut store = TermStore::new();
    let term = k(&mut store);
    let mut layouter = Layouter::new(Style::Standard);
    let renderings: Vec<Rendering> = greymap_renderings(15).collect();
    assert_eq!(renderings.len(), 3, "pgm, plain-pgm and png");
    for rendering in renderings {
        let picture = layouter.picture(&store, term, rendering).unwrap();
        assert_eq!(picture.dimensions().pixel_count(), 15);
        // At the original size every grey is black or white, and the
        // lit pixels are those of the bitmap.
        let greymap = picture.greymap().unwrap();
        let bitmap = layouter.draw(&store, term, PixelLimit::DEFAULT).unwrap();
        assert_eq!(greymap.lit_pixel_count(), bitmap.lit_pixel_count());
        assert!(greymap.as_bytes().iter().all(|&grey| grey == 0 || grey == 255));
    }
    for rendering in greymap_renderings(14) {
        let mut file = Vec::new();
        let error = layouter.render(&store, term, rendering, &mut file).unwrap_err();
        assert!(
            matches!(error, Error::Frame(FrameError::TooManyPixels { frame, limit })
                if frame == dimensions(3, 5) && limit == PixelLimit::pixels(14)),
            "{error}"
        );
        assert_eq!(
            error.to_string(),
            "a frame of 3 × 5 pixels, 15 in all, was asked for, more than the limit of 14"
        );
        assert!(file.is_empty(), "nothing is written for a picture that is refused");
    }
}

#[test]
fn a_diagram_of_exactly_the_segment_limit_is_made_and_one_segment_more_is_refused() {
    let mut store = TermStore::new();
    let term = k(&mut store);
    let mut layouter = Layouter::new(Style::Standard);
    let picture = layouter.picture(&store, term, svg_within(3)).unwrap();
    assert_eq!(picture.segments().map(<[_]>::len), Some(3));

    let mut file = Vec::new();
    let error = layouter.render(&store, term, svg_within(2), &mut file).unwrap_err();
    assert!(
        matches!(&error, Error::Layout(LayoutError::TooManySegments { term: refused, limit, .. })
            if *refused == term && *limit == SegmentLimit::segments(2)),
        "{error}"
    );
    assert_eq!(error.to_string(), "the diagram consists of 3 segments, more than the limit of 2");
    assert!(file.is_empty());
}

#[test]
fn a_term_shared_into_an_astronomical_tree_is_refused_at_once_in_every_format() {
    let mut store = TermStore::new();
    let term = doubled(&mut store, 200);
    let mut layouter = Layouter::new(Style::Standard);
    for format in PictureFormat::ALL {
        let mut file = Vec::new();
        let error = layouter.render(&store, term, Rendering::of(format), &mut file).unwrap_err();
        match format {
            PictureFormat::Svg => assert!(
                matches!(error, Error::Layout(LayoutError::TooManySegments { .. })),
                "{error}"
            ),
            // A greymap at its own size is a frame as large as the picture.
            PictureFormat::Pgm | PictureFormat::PlainPgm => {
                assert!(matches!(error, Error::Frame(FrameError::TooLarge { .. })), "{error}");
            }
            _ => assert!(matches!(error, Error::Layout(LayoutError::TooLarge { .. })), "{error}"),
        }
        assert!(file.is_empty(), "{format}");
    }
    // Every subterm was measured once for laying out and once for drawing
    // into a frame, and nothing was placed or drawn.
    let expected = LayoutMetrics { subterms_measured: 2 * 202, ..LayoutMetrics::default() };
    assert_eq!(layouter.metrics(), expected);
}

#[test]
fn a_picture_drawn_into_a_frame_may_be_wider_than_a_built_one() {
    // 2^33 variables are 2^35 − 1 pixels across: no picture can be built
    // so wide, and a frame of it can.
    let mut store = TermStore::new();
    let narrower = doubled(&mut store, 32);
    let wide = doubled(&mut store, 33);
    let mut layouter = Layouter::new(Style::Standard);
    assert!(layouter.dimensions(&store, wide).is_err());
    let fit = Framing::fit(dimensions(64, 36));
    let framed = Rendering::of(PictureFormat::Png).with_framing(fit).unwrap();
    let picture = layouter.picture(&store, wide, framed).unwrap();
    assert_eq!(picture.dimensions(), dimensions(64, 36));
    assert!(picture.greymap().unwrap().lit_pixel_count() > 0);
    // On a canvas for both, each at the scale of the wider.
    let mut canvas = layouter.canvas(&store, [narrower, wide], framed).unwrap();
    assert_eq!(canvas.frame(), picture.frame());
    layouter.redraw(&store, narrower, &mut canvas).unwrap();
    layouter.redraw(&store, wide, &mut canvas).unwrap();
    assert_eq!(canvas, picture);
    // The wider on a canvas made for the narrower is refused, with both
    // sizes.
    let mut small = layouter.canvas(&store, [narrower], framed).unwrap();
    let error = layouter.redraw(&store, wide, &mut small).unwrap_err();
    assert!(
        matches!(error, Error::Export(ExportError::DoesNotFit { picture, canvas })
            if picture.width == (1 << 35) - 1 && canvas.width == (1 << 34) - 1),
        "{error}"
    );
}

#[test]
fn what_the_format_cannot_hold_is_refused_before_the_bitmap_is_asked_for() {
    // 2^30 variables are 2^32 − 1 pixels across: a picture, with far more
    // pixels than the limit, and wider than a PNG image can say. The
    // format is checked first, on the dimensions alone.
    let mut store = TermStore::new();
    let wide = doubled(&mut store, 30);
    let mut layouter = Layouter::new(Style::Standard);
    let mut file = Vec::new();
    let png = Rendering::of(PictureFormat::Png);
    let error = layouter.render(&store, wide, png, &mut file).unwrap_err();
    assert!(
        matches!(
            error,
            Error::Export(ExportError::TooLargeForFormat { format: RasterFormat::Png, .. })
        ),
        "{error}"
    );
    assert!(file.is_empty());
    // A portable bitmap can say any size, so there the limit speaks.
    let pbm = Rendering::of(PictureFormat::Pbm);
    let error = layouter.render(&store, wide, pbm, &mut file).unwrap_err();
    assert!(matches!(error, Error::Bitmap(BitmapError::TooManyPixels { .. })), "{error}");
    assert_eq!(layouter.metrics().bitmap_bytes_written, 0);
    assert_eq!(layouter.metrics().nodes_placed, 0);

    // A small picture enlarged past what the format can say.
    let term = k(&mut store);
    let enlarged = png.with_scale(Scale::new(u32::MAX).unwrap()).unwrap();
    let error = layouter.picture(&store, term, enlarged).unwrap_err();
    assert!(
        matches!(error, Error::Export(ExportError::TooLargeForFormat { dimensions: asked, .. })
            if asked == dimensions(3, 5)),
        "{error}"
    );
}

#[test]
fn a_failing_writer_is_reported_in_every_format() {
    let mut store = TermStore::new();
    let term = k(&mut store);
    for format in PictureFormat::ALL {
        let error = render(&store, term, format, FailingWriter::after(2)).unwrap_err();
        assert!(
            matches!(&error, Error::Export(ExportError::Io(inner))
                if inner.kind() == io::ErrorKind::StorageFull),
            "{format}: {error}"
        );
    }
}

// A canvas for several terms.

#[test]
fn a_canvas_is_blank_and_as_large_as_the_widest_and_the_highest_diagram() {
    let mut store = TermStore::new();
    let wide = church_numeral(&mut store, 2); // 11 × 9
    let high = tower(&mut store, 6); // 3 × 13
    let mut layouter = Layouter::new(Style::Standard);
    assert_eq!(layouter.dimensions(&store, wide), Ok(dimensions(11, 9)));
    assert_eq!(layouter.dimensions(&store, high), Ok(dimensions(3, 13)));
    for format in PictureFormat::ALL {
        let canvas = layouter.canvas(&store, [wide, high], Rendering::of(format)).unwrap();
        assert_eq!(canvas.format(), format);
        assert_eq!(canvas.dimensions(), dimensions(11, 13), "{format}");
        match (canvas.bitmap(), canvas.greymap(), canvas.segments()) {
            (Some(bitmap), None, None) => assert_eq!(bitmap.lit_pixel_count(), 0),
            (None, Some(greymap), None) => assert_eq!(greymap.lit_pixel_count(), 0),
            (None, None, Some(segments)) => assert!(segments.is_empty()),
            other => panic!("pixels, greys or segments, not {other:?}"),
        }
        // The order of the terms does not matter, nor does a term twice.
        let again = layouter.canvas(&store, [high, wide, high], Rendering::of(format)).unwrap();
        assert_eq!(again, canvas);
    }
}

#[test]
fn a_canvas_costs_one_step_for_every_distinct_subterm_and_places_nothing() {
    let mut store = TermStore::new();
    let two = church_numeral(&mut store, 2);
    let three = church_numeral(&mut store, 3);
    let mut layouter = Layouter::new(Style::Standard);
    let rendering = Rendering::of(PictureFormat::Pbm);
    layouter.canvas(&store, [two, three], rendering).unwrap();
    // `f`, `x`, `f x`, `f (f x)` and the two abstractions of the numeral
    // two; one application and two abstractions more for three.
    let expected = LayoutMetrics { subterms_measured: 9, ..LayoutMetrics::default() };
    assert_eq!(layouter.metrics(), expected);
    // Terms the worker knows cost nothing.
    layouter.canvas(&store, [three, two, three], rendering).unwrap();
    assert_eq!(layouter.metrics(), expected);
}

#[test]
fn a_canvas_for_no_terms_has_no_pixels() {
    let store = TermStore::new();
    let mut layouter = Layouter::new(Style::Standard);
    for format in PictureFormat::ALL {
        let canvas = layouter.canvas(&store, [], Rendering::of(format));
        match format {
            // Neither format has an image without pixels.
            PictureFormat::Png | PictureFormat::Bmp => {
                let error = canvas.unwrap_err();
                assert!(matches!(error, Error::Export(ExportError::EmptyImage { .. })), "{error}");
            }
            _ => assert_eq!(canvas.unwrap().dimensions(), dimensions(0, 0), "{format}"),
        }
    }
    let blocks = layouter.canvas(&store, [], Rendering::of(PictureFormat::Blocks)).unwrap();
    assert_eq!(written(&blocks), b"");
}

#[test]
fn a_canvas_of_exactly_the_pixel_limit_is_made_and_one_pixel_more_is_refused() {
    let mut store = TermStore::new();
    let wide = church_numeral(&mut store, 2); // 11 × 9
    let high = tower(&mut store, 6); // 3 × 13
    let mut layouter = Layouter::new(Style::Standard);
    // Either diagram alone is smaller than the canvas of both: 11 × 13.
    for rendering in bitmap_renderings(143) {
        assert!(layouter.canvas(&store, [wide, high], rendering).is_ok());
    }
    for rendering in bitmap_renderings(142) {
        assert!(layouter.canvas(&store, [wide], rendering).is_ok());
        assert!(layouter.canvas(&store, [high], rendering).is_ok());
        let error = layouter.canvas(&store, [wide, high], rendering).unwrap_err();
        assert!(
            matches!(error, Error::Bitmap(BitmapError::TooManyPixels { dimensions: asked, limit })
                if asked == dimensions(11, 13) && limit == PixelLimit::pixels(142)),
            "{error}"
        );
    }
    // A frame is the canvas at the original size, and so bounded alike.
    for rendering in greymap_renderings(142) {
        assert!(layouter.canvas(&store, [wide], rendering).is_ok());
        let error = layouter.canvas(&store, [wide, high], rendering).unwrap_err();
        assert!(
            matches!(error, Error::Frame(FrameError::TooManyPixels { frame, .. })
                if frame == dimensions(11, 13)),
            "{error}"
        );
    }
    // Segments are counted when a diagram is shown, not for the canvas.
    assert!(layouter.canvas(&store, [wide, high], svg_within(0)).is_ok());
}

#[test]
fn a_canvas_is_refused_for_the_first_term_that_has_no_picture_and_for_what_the_format_cannot_hold()
{
    let mut store = TermStore::new();
    let small = k(&mut store);
    let wide = doubled(&mut store, 30);
    let astronomical = doubled(&mut store, 200);
    let mut layouter = Layouter::new(Style::Standard);
    for format in PictureFormat::ALL {
        let rendering = Rendering::of(format);
        let error = layouter.canvas(&store, [small, astronomical, wide], rendering).unwrap_err();
        match format {
            // A greymap is only measured, and its frame at the scale of one
            // is refused.
            PictureFormat::Pgm | PictureFormat::PlainPgm => assert!(
                matches!(&error, Error::Frame(FrameError::TooLarge { picture, .. })
                    if picture.width == u64::MAX),
                "{format}: {error}"
            ),
            _ => assert!(
                matches!(&error, Error::Layout(LayoutError::TooLarge { term, .. })
                    if *term == astronomical),
                "{format}: {error}"
            ),
        }
    }
    let png = Rendering::of(PictureFormat::Png);
    let error = layouter.canvas(&store, [small, wide], png).unwrap_err();
    assert!(
        matches!(
            error,
            Error::Export(ExportError::TooLargeForFormat { format: RasterFormat::Png, .. })
        ),
        "{error}"
    );
    // A canvas of segments is no more than its size.
    let canvas = layouter.canvas(&store, [small, wide], Rendering::of(PictureFormat::Svg)).unwrap();
    assert_eq!(canvas.dimensions(), dimensions(u32::MAX, 63));
}

// One term after another on a canvas.

proptest! {
    #[test]
    fn a_term_redrawn_on_a_canvas_is_its_diagram_in_the_corner_of_a_blank_canvas(
        frames in proptest::collection::vec(trees(30, 2), 1..5),
        alternative in any::<bool>(),
    ) {
        let mut store = TermStore::new();
        let terms: Vec<TermId> = frames.iter().map(|tree| store.insert_tree(tree)).collect();
        let style = style_of(alternative);
        let mut layouter = Layouter::new(style);

        let rendering = Rendering::of(PictureFormat::Pbm);
        let mut picture = layouter.canvas(&store, terms.iter().copied(), rendering).unwrap();
        let size = picture.dimensions();
        for &term in &terms {
            layouter.redraw(&store, term, &mut picture).unwrap();
            // Nothing is left of the frame before: the canvas is what a
            // fresh one shows.
            let mut expected = Bitmap::new(size, PixelLimit::DEFAULT).unwrap();
            layouter.draw_onto(&store, term, &mut expected, Position::ORIGIN).unwrap();
            prop_assert_eq!(picture.bitmap(), Some(&expected));
            prop_assert_eq!(picture.dimensions(), size);
            let mut file = Vec::new();
            pbm::write_raw(&expected, &mut file).unwrap();
            prop_assert_eq!(written(&picture), file);
        }

        let rendering = Rendering::of(PictureFormat::Svg);
        let mut picture = layouter.canvas(&store, terms.iter().copied(), rendering).unwrap();
        for &term in &terms {
            layouter.redraw(&store, term, &mut picture).unwrap();
            let diagram = layouter.layout(&store, term, SegmentLimit::DEFAULT).unwrap();
            prop_assert_eq!(picture.segments(), Some(diagram.segments()));
            prop_assert_eq!(picture.dimensions(), size);
            let mut file = Vec::new();
            svg::write_on(&diagram, size, ExportOptions::default(), &mut file).unwrap();
            prop_assert_eq!(written(&picture), file);
        }
    }
}

#[test]
fn a_picture_as_large_as_its_term_can_be_redrawn_with_that_term() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 3);
    let mut layouter = Layouter::new(Style::Standard);
    for format in PictureFormat::ALL {
        let original = layouter.picture(&store, term, Rendering::of(format)).unwrap();
        let mut picture = original.clone();
        layouter.redraw(&store, term, &mut picture).unwrap();
        assert_eq!(picture, original, "{format}");
    }
}

#[test]
fn redrawing_a_bitmap_keeps_its_memory() {
    let mut store = TermStore::new();
    let two = church_numeral(&mut store, 2);
    let three = church_numeral(&mut store, 3);
    let mut layouter = Layouter::new(Style::Standard);
    let rendering = Rendering::of(PictureFormat::Png);
    let mut picture = layouter.canvas(&store, [two, three], rendering).unwrap();
    let pixels =
        |picture: &Picture| picture.bitmap().expect("made from a bitmap").as_bytes().as_ptr();
    let memory = pixels(&picture);
    for term in [three, two, three] {
        layouter.redraw(&store, term, &mut picture).unwrap();
        assert_eq!(pixels(&picture), memory);
    }
}

#[test]
fn a_term_that_does_not_fit_the_picture_is_refused_and_the_picture_stays_as_it_was() {
    let mut store = TermStore::new();
    let small = identity(&mut store); // 3 × 3
    let larger = k(&mut store); // 3 × 5
    let mut layouter = Layouter::new(Style::Standard);
    for format in PictureFormat::ALL {
        let mut picture = layouter.picture(&store, small, Rendering::of(format)).unwrap();
        let before = picture.clone();
        let error = layouter.redraw(&store, larger, &mut picture).unwrap_err();
        match format {
            PictureFormat::Svg | PictureFormat::Pgm | PictureFormat::PlainPgm => assert!(
                matches!(error, Error::Export(ExportError::DoesNotFit { picture, canvas })
                    if picture == dimensions(3, 5).into() && canvas == dimensions(3, 3).into()),
                "{error}"
            ),
            _ => assert!(
                matches!(error, Error::Bitmap(BitmapError::DoesNotFit { picture, origin, canvas })
                    if picture == dimensions(3, 5)
                        && origin == Position::ORIGIN
                        && canvas == dimensions(3, 3)),
                "{format}: {error}"
            ),
        }
        assert_eq!(picture, before, "{format}");
    }
}

#[test]
fn a_term_without_a_picture_is_refused_and_the_picture_stays_as_it_was() {
    let mut store = TermStore::new();
    let small = identity(&mut store);
    let astronomical = doubled(&mut store, 200);
    let mut layouter = Layouter::new(Style::Standard);
    for format in PictureFormat::ALL {
        let mut picture = layouter.picture(&store, small, Rendering::of(format)).unwrap();
        let before = picture.clone();
        let error = layouter.redraw(&store, astronomical, &mut picture).unwrap_err();
        match format {
            // A greymap is only measured, and the picture is wider than
            // its canvas.
            PictureFormat::Pgm | PictureFormat::PlainPgm => assert!(
                matches!(&error, Error::Export(ExportError::DoesNotFit { picture, .. })
                    if picture.width == u64::MAX),
                "{format}: {error}"
            ),
            _ => assert!(
                matches!(&error, Error::Layout(LayoutError::TooLarge { term, .. })
                    if *term == astronomical),
                "{format}: {error}"
            ),
        }
        assert_eq!(picture, before, "{format}");
    }
}

#[test]
fn segments_are_redrawn_within_the_limit_the_picture_was_made_with() {
    let mut store = TermStore::new();
    let two_segments = identity(&mut store);
    let three_segments = k(&mut store);
    let mut layouter = Layouter::new(Style::Standard);
    let mut picture =
        layouter.canvas(&store, [two_segments, three_segments], svg_within(2)).unwrap();
    layouter.redraw(&store, two_segments, &mut picture).unwrap();
    let before = picture.clone();
    let error = layouter.redraw(&store, three_segments, &mut picture).unwrap_err();
    assert!(
        matches!(&error, Error::Layout(LayoutError::TooManySegments { term, limit, .. })
            if *term == three_segments && *limit == SegmentLimit::segments(2)),
        "{error}"
    );
    assert_eq!(picture, before);
    // One segment more allowed and the same canvas shows it.
    let mut picture =
        layouter.canvas(&store, [two_segments, three_segments], svg_within(3)).unwrap();
    layouter.redraw(&store, three_segments, &mut picture).unwrap();
    assert_eq!(picture.segments().map(<[_]>::len), Some(3));
}

// Pictures drawn into a frame.

#[test]
fn a_framed_canvas_draws_every_term_at_the_scale_of_the_largest() {
    let mut store = TermStore::new();
    let small = k(&mut store); // 3 × 5
    let large = church_numeral(&mut store, 2); // 11 × 9
    let mut layouter = Layouter::new(Style::Standard);
    let framing = Framing::fit(dimensions(22, 22));
    let rendering = Rendering::of(PictureFormat::Png).with_framing(framing).unwrap();
    let mut canvas = layouter.canvas(&store, [small, large], rendering).unwrap();
    // The canvas is 11 × 9; twice that is the largest whole scale that fits.
    let frame = canvas.frame().unwrap();
    assert_eq!(canvas.dimensions(), dimensions(22, 22));
    assert_eq!(frame.horizontal, ScaleRatio::new(2, 1).unwrap());
    assert_eq!(
        frame.origin,
        Position::new(crate::geometry::Column::new(0), crate::geometry::Row::new(2))
    );
    for term in [small, large, small] {
        layouter.redraw(&store, term, &mut canvas).unwrap();
        let alone =
            layouter.draw_frame(&store, term, frame, Rounding::Visible, PixelLimit::DEFAULT);
        assert_eq!(canvas.greymap(), Some(&alone.unwrap()));
    }
    // Drawn alone, the small term would be fitted larger.
    let alone = layouter.picture(&store, small, rendering).unwrap();
    assert_eq!(alone.frame().unwrap().horizontal, ScaleRatio::new(4, 1).unwrap());
    // What is written is an eight-bit PNG of the greys.
    let mut file = Vec::new();
    canvas.write(&mut file).unwrap();
    let mut expected = Vec::new();
    png::write_greymap(canvas.greymap().unwrap(), &mut expected).unwrap();
    assert_eq!(file, expected);
}

#[test]
fn a_framed_rendering_refuses_what_its_format_cannot_hold() {
    let mut store = TermStore::new();
    let term = k(&mut store);
    let mut layouter = Layouter::new(Style::Standard);
    let empty = Framing::fit(dimensions(0, 10));
    let png = Rendering::of(PictureFormat::Png).with_framing(empty).unwrap();
    let error = layouter.picture(&store, term, png).unwrap_err();
    assert!(matches!(error, Error::Export(ExportError::EmptyImage { .. })), "{error}");
    let pgm = Rendering::of(PictureFormat::Pgm).with_framing(empty).unwrap();
    let picture = layouter.picture(&store, term, pgm).unwrap();
    assert_eq!(written(&picture), b"P5\n0 10\n255\n");
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 60, ..ProptestConfig::default() })]

    /// On a canvas made with an anchor, every term is drawn with that
    /// corner where the canvas has it: as a bitmap, at the corner of the
    /// canvas; in a frame, exactly as the definition draws its bitmap into
    /// the frame of the largest, aligned.
    #[test]
    fn a_canvas_holds_the_corner_of_every_term_its_anchor_names(
        first in trees(40, 2),
        second in trees(40, 2),
        anchor in proptest::sample::select(Anchor::ALL.to_vec()),
        banded in any::<bool>(),
    ) {
        let mut store = TermStore::new();
        let terms = [store.insert_tree(&first), store.insert_tree(&second)];
        let mut layouter = Layouter::new(Style::Standard);
        let plain = Rendering::of(PictureFormat::PlainPbm);
        let mut canvas = layouter.canvas_with(&store, terms, plain, anchor).unwrap();
        let size = canvas.dimensions();
        for term in terms {
            layouter.redraw(&store, term, &mut canvas).unwrap();
            let own = layouter.draw(&store, term, PixelLimit::DEFAULT).unwrap();
            let spare = |edge: crate::frame::Edge, canvas: u32, own: u32| {
                u32::try_from(edge.before(u64::from(canvas - own))).unwrap()
            };
            let (column, row) = (
                spare(anchor.across(), size.width.get(), own.dimensions().width.get()),
                spare(anchor.down(), size.height.get(), own.dimensions().height.get()),
            );
            let bitmap = canvas.bitmap().unwrap();
            prop_assert_eq!(bitmap.lit_pixel_count(), own.lit_pixel_count());
            for y in 0..own.dimensions().height.get() {
                for x in 0..own.dimensions().width.get() {
                    let at = |bitmap: &Bitmap, x, y| bitmap.get(Column::new(x), Row::new(y));
                    prop_assert_eq!(at(bitmap, x + column, y + row), at(&own, x, y));
                }
            }
        }
        let framing = match banded {
            true => Framing::bands(dimensions(40, 30), None, Height::new(1)),
            false => Framing::fit(dimensions(40, 30)),
        };
        let framing = framing.with_anchor(anchor).unwrap();
        let framed = Rendering::of(PictureFormat::PlainPgm).with_framing(framing).unwrap();
        let mut canvas = layouter.canvas_with(&store, terms, framed, anchor).unwrap();
        let largest = terms.iter().fold(PictureSize::default(), |largest, &term| {
            largest.enclosing(layouter.picture_size(&store, term))
        });
        let frame = canvas.frame().unwrap();
        for term in terms {
            layouter.redraw(&store, term, &mut canvas).unwrap();
            let own = layouter.draw(&store, term, PixelLimit::DEFAULT).unwrap();
            let aligned = frame.aligned(largest, own.dimensions().into(), anchor);
            let expected = specification::coverages(&own, aligned).greymap(Rounding::Visible);
            prop_assert_eq!(canvas.greymap().unwrap(), &expected.unwrap());
        }
    }
}
