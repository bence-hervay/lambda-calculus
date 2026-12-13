//! The renderer against the definition, the frames, and the limits.

use lambda_corpus::{Expectation, SUITES, Suite};
use lambda_term::testing::{church_numeral, doubled, trees};
use lambda_term::{Index, TermId, TermStore};
use proptest::prelude::*;

use super::*;
use crate::bitmap::PixelLimit;
use crate::diagram::Style;
use crate::geometry::{Column, Position, Row, ScaleRatio};
use crate::layout::{LayoutError, Layouter};
use crate::testing::dimensions;

fn ratio(numerator: u64, denominator: u64) -> ScaleRatio {
    ScaleRatio::new(numerator, denominator).expect("neither is zero")
}

fn style_of(alternative: bool) -> Style {
    if alternative { Style::Alternative } else { Style::Standard }
}

/// The coverages of `term` in `frame` by the renderer, and by the
/// definition from its bitmap.
fn both(store: &TermStore, term: TermId, style: Style, frame: Frame) -> (Coverages, Coverages) {
    let mut layouter = Layouter::new(style);
    let rendered = layouter.frame_coverage(store, term, frame, PixelLimit::DEFAULT).unwrap();
    let bitmap = layouter.draw(store, term, PixelLimit::DEFAULT).unwrap();
    (rendered, specification::coverages(&bitmap, frame))
}

/// The frame of a framing for the picture of `term`.
fn framed(store: &TermStore, term: TermId, style: Style, framing: Framing) -> Frame {
    Layouter::new(style).frame_for(store, term, framing).unwrap()
}

/// Framings of every kind, frames of one pixel and of extreme proportions,
/// and frames larger than any picture here.
fn framings() -> impl Strategy<Value = Framing> {
    let size = (1_u32..=48, 1_u32..=48).prop_map(|(width, height)| dimensions(width, height));
    let extreme = prop_oneof![
        Just(dimensions(1, 1)),
        (1_u32..=200).prop_map(|width| dimensions(width, 1)),
        (1_u32..=200).prop_map(|height| dimensions(1, height)),
        (200_u32..=900, 200_u32..=900).prop_map(|(width, height)| dimensions(width, height)),
    ];
    let scale =
        (1_u64..=9, 1_u64..=9).prop_map(|(numerator, denominator)| ratio(numerator, denominator));
    prop_oneof![
        size.clone().prop_map(Framing::Fit),
        size.prop_map(Framing::Stretch),
        extreme.clone().prop_map(Framing::Fit),
        extreme.prop_map(Framing::Stretch),
        scale.prop_map(Framing::Scaled),
    ]
}

/// Frames of no framing: any scales on the two axes, any origin, so that
/// the picture may stick out of the frame on the right or at the bottom.
fn free_frames() -> impl Strategy<Value = Frame> {
    let scale =
        (1_u64..=7, 1_u64..=7).prop_map(|(numerator, denominator)| ratio(numerator, denominator));
    (1_u32..=40, 1_u32..=40, scale.clone(), scale, 0_u32..12, 0_u32..12).prop_map(
        |(width, height, horizontal, vertical, column, row)| Frame {
            dimensions: dimensions(width, height),
            horizontal,
            vertical,
            origin: Position::new(Column::new(column), Row::new(row)),
        },
    )
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 400, ..ProptestConfig::default() })]

    /// The renderer counts exactly what the definition counts from the
    /// bitmap, for open and closed terms in both styles and every kind of
    /// frame.
    #[test]
    fn a_frame_is_the_box_filter_of_the_bitmap(
        tree in trees(100, 3),
        alternative in any::<bool>(),
        framing in framings(),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let frame = framed(&store, term, style, framing);
        let (rendered, defined) = both(&store, term, style, frame);
        prop_assert_eq!(rendered, defined);
    }

    #[test]
    fn a_frame_that_cuts_the_picture_off_shows_what_falls_inside(
        tree in trees(80, 2),
        alternative in any::<bool>(),
        frame in free_frames(),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let (rendered, defined) = both(&store, term, style, frame);
        prop_assert_eq!(rendered, defined);
    }

    /// The greys are the coverages rounded, by either rule.
    #[test]
    fn the_greys_of_a_frame_are_its_coverages_rounded(
        tree in trees(80, 2),
        framing in framings(),
        nearest in any::<bool>(),
    ) {
        let rounding = if nearest { Rounding::Nearest } else { Rounding::Visible };
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let mut layouter = Layouter::new(Style::Standard);
        let frame = layouter.frame_for(&store, term, framing).unwrap();
        let greymap = layouter.draw_frame(&store, term, frame, rounding, PixelLimit::DEFAULT).unwrap();
        let coverages = layouter.frame_coverage(&store, term, frame, PixelLimit::DEFAULT).unwrap();
        prop_assert_eq!(greymap.dimensions(), frame.dimensions);
        for row in 0..frame.dimensions.height.get() {
            for column in 0..frame.dimensions.width.get() {
                let (column, row) = (Column::new(column), Row::new(row));
                let coverage = coverages.get(column, row).unwrap();
                prop_assert_eq!(greymap.get(column, row), Some(coverage.grey(rounding)));
            }
        }
        prop_assert_eq!(&coverages.greymap(rounding).unwrap(), &greymap);
    }

    /// The scale of a fitted frame is the largest that fits: exact below
    /// one, whole from one on, and the picture is centred.
    #[test]
    fn a_fitted_picture_is_as_large_as_fits_and_centred(
        picture in (1_u32..5000, 1_u32..5000),
        frame in (1_u32..3000, 1_u32..3000),
        stretch in any::<bool>(),
    ) {
        let (picture, size) = (dimensions(picture.0, picture.1), dimensions(frame.0, frame.1));
        let framing = if stretch { Framing::Stretch(size) } else { Framing::Fit(size) };
        let frame = framing.frame(picture).unwrap();
        prop_assert_eq!(frame.dimensions, size);
        if !stretch {
            prop_assert_eq!(frame.horizontal, frame.vertical);
        }
        let axes = [
            (frame.horizontal, picture.width.get(), size.width.get(), frame.origin.column.get()),
            (frame.vertical, picture.height.get(), size.height.get(), frame.origin.row.get()),
        ];
        let mut tight = false;
        for (scale, picture, size, origin) in axes {
            let scaled = scale.scaled_length(u64::from(picture));
            prop_assert!(scaled <= u128::from(size));
            prop_assert_eq!(u128::from(origin), (u128::from(size) - scaled) / 2);
            prop_assert!(scale <= ScaleRatio::ONE || scale.is_whole());
            // One more step of scale would not fit this axis.
            let larger = if scale.is_whole() {
                ratio(scale.numerator() + 1, 1)
            } else {
                ScaleRatio::ONE.min(ratio(u64::from(size) + 1, u64::from(picture)))
            };
            let fits_larger = larger.scaled_length(u64::from(picture)) <= u128::from(size)
                && larger > scale;
            tight |= !fits_larger;
            if stretch {
                prop_assert!(!fits_larger || scale == ScaleRatio::ONE && larger == ScaleRatio::ONE);
            }
        }
        prop_assert!(tight, "at least one axis is as large as it fits");
    }
}

/// The corpus, its terms and their normal forms, in frames of several
/// sizes: those whose bitmap the definition can afford.
#[test]
fn the_frames_of_the_corpus_are_the_box_filter_of_its_bitmaps() {
    let framings = [
        Framing::Fit(dimensions(1, 1)),
        Framing::Fit(dimensions(7, 5)),
        Framing::Fit(dimensions(64, 36)),
        Framing::Stretch(dimensions(50, 3)),
        Framing::Fit(dimensions(300, 300)),
        Framing::Scaled(ratio(2, 3)),
    ];
    let mut checked = 0;
    for case in SUITES.iter().flat_map(Suite::cases) {
        let case = case.unwrap_or_else(|error| panic!("{error}"));
        let mut store = TermStore::new();
        let decoded = case.decode(&mut store).unwrap_or_else(|error| panic!("{error}"));
        let mut terms = vec![decoded.term];
        if let Expectation::NormalForm(normal_form) = decoded.expectation {
            terms.push(normal_form);
        }
        for term in terms {
            for style in Style::ALL {
                let mut layouter = Layouter::new(style);
                let Ok(picture) = layouter.dimensions(&store, term) else { continue };
                if picture.pixel_count() > 60_000 {
                    continue;
                }
                let bitmap = layouter.draw(&store, term, PixelLimit::DEFAULT).unwrap();
                for framing in framings {
                    let frame = layouter.frame_for(&store, term, framing).unwrap();
                    let rendered =
                        layouter.frame_coverage(&store, term, frame, PixelLimit::DEFAULT).unwrap();
                    let defined = specification::coverages(&bitmap, frame);
                    assert_eq!(
                        rendered,
                        defined,
                        "{} {} in {framing:?}",
                        case.suite(),
                        case.name()
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 1000, "only {checked} frames were checked");
}

#[test]
fn a_frame_at_the_original_size_is_the_bitmap() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 5);
    let mut layouter = Layouter::new(Style::Standard);
    let bitmap = layouter.draw(&store, term, PixelLimit::DEFAULT).unwrap();
    let frame = layouter.frame_for(&store, term, Framing::Scaled(ScaleRatio::ONE)).unwrap();
    assert_eq!(frame, Frame::actual(bitmap.dimensions()));
    for rounding in Rounding::ALL {
        let greymap =
            layouter.draw_frame(&store, term, frame, rounding, PixelLimit::DEFAULT).unwrap();
        let expected: Vec<u8> = bitmap
            .to_unpacked()
            .unwrap()
            .iter()
            .map(|&lit| if lit != 0 { 255 } else { 0 })
            .collect();
        assert_eq!(greymap.as_bytes(), expected);
    }
}

#[test]
fn a_small_picture_is_enlarged_by_a_whole_factor_and_centred() {
    let mut store = TermStore::new();
    let x = store.var(Index::ZERO);
    let identity = store.abs(x);
    let framing = Framing::Fit(dimensions(8, 7));
    let greymap = frame(&store, identity, framing).unwrap();
    // `###`, `.#.`, `.#.` twice as large, one column in from the left; of
    // the one spare row, none goes above, rounded down, and one below.
    let expected =
        [".######.", ".######.", "...##...", "...##...", "...##...", "...##...", "........"];
    let shown: Vec<String> = greymap
        .as_bytes()
        .chunks(8)
        .map(|row| row.iter().map(|&grey| if grey == 255 { '#' } else { '.' }).collect())
        .collect();
    assert_eq!(shown, expected);
    assert!(greymap.as_bytes().iter().all(|&grey| grey == 0 || grey == 255), "no grey edges");
}

#[test]
fn a_lone_line_stays_visible_unless_exact_rounding_is_asked_for() {
    // `λx. x` is three pixels wide and three high; in a frame of one pixel
    // at a scale of 1/1000 its five pixels are five of a million cells.
    let mut store = TermStore::new();
    let x = store.var(Index::ZERO);
    let identity = store.abs(x);
    let mut layouter = Layouter::new(Style::Standard);
    let frame = Frame { dimensions: dimensions(1, 1), ..Frame::actual(dimensions(1, 1)) };
    let frame = Frame { horizontal: ratio(1, 1000), vertical: ratio(1, 1000), ..frame };
    let coverage = layouter.frame_coverage(&store, identity, frame, PixelLimit::DEFAULT).unwrap();
    assert_eq!(coverage.get(Column::new(0), Row::new(0)), Coverage::new(5, 1_000_000));
    let draw = |layouter: &mut Layouter, rounding| {
        layouter
            .draw_frame(&store, identity, frame, rounding, PixelLimit::DEFAULT)
            .unwrap()
            .as_bytes()
            .to_vec()
    };
    assert_eq!(draw(&mut layouter, Rounding::Visible), [1]);
    assert_eq!(draw(&mut layouter, Rounding::Nearest), [0]);
}

#[test]
fn a_frame_over_the_pixel_limit_is_refused_before_anything_is_drawn() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 3);
    let mut layouter = Layouter::new(Style::Standard);
    let frame = layouter.frame_for(&store, term, Framing::Fit(dimensions(40, 30))).unwrap();
    let limit = PixelLimit::pixels(1199);
    let placed = layouter.metrics().nodes_placed;
    let refusal = FrameError::TooManyPixels { frame: dimensions(40, 30), limit };
    let error = layouter.draw_frame(&store, term, frame, Rounding::Visible, limit).unwrap_err();
    assert!(matches!(error, crate::Error::Frame(inner) if inner == refusal));
    let error = layouter.frame_coverage(&store, term, frame, limit).unwrap_err();
    assert!(matches!(error, crate::Error::Frame(inner) if inner == refusal));
    assert_eq!(layouter.metrics().nodes_placed, placed, "nothing was placed");
    assert!(
        layouter
            .draw_frame(&store, term, frame, Rounding::Visible, PixelLimit::pixels(1200))
            .is_ok()
    );
}

#[test]
fn a_scaled_frame_beyond_the_coordinates_is_refused_with_its_size() {
    let picture = dimensions(3_000_000, 7);
    let scale = ratio(2000, 1);
    assert_eq!(Framing::Scaled(scale).frame(picture), Err(FrameError::TooLarge { picture, scale }));
    assert!(Framing::Scaled(ratio(1, 2000)).frame(picture).is_ok());
}

#[test]
fn a_frame_too_fine_to_count_is_refused_before_anything_is_drawn() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 2);
    let mut layouter = Layouter::new(Style::Standard);
    let picture = layouter.dimensions(&store, term).unwrap();
    let frame = Frame {
        dimensions: dimensions(1 << 20, 1),
        horizontal: ratio(1, 1 << 50),
        vertical: ScaleRatio::ONE,
        origin: Position::ORIGIN,
    };
    let error = layouter
        .draw_frame(&store, term, frame, Rounding::Visible, PixelLimit::UNLIMITED)
        .unwrap_err();
    assert!(
        matches!(error, crate::Error::Frame(FrameError::TooFine { picture: seen, frame: asked })
        if seen == picture && asked == frame)
    );
}

#[test]
fn a_picture_wider_than_coordinates_reach_is_refused_with_its_size() {
    // A tree of 2³³ variables: far wider than columns reach, a graph of a
    // few dozen nodes.
    let mut store = TermStore::new();
    let term = doubled(&mut store, 33);
    let mut layouter = Layouter::new(Style::Standard);
    let error = layouter.frame_for(&store, term, Framing::Fit(dimensions(1920, 1080))).unwrap_err();
    let crate::Error::Layout(LayoutError::TooLarge { extent, .. }) = error else {
        panic!("refused for its size: {error:?}");
    };
    assert!(extent.width > u64::from(u32::MAX));
    let error = layouter.draw_frame(
        &store,
        term,
        Frame::actual(dimensions(9, 9)),
        Rounding::Visible,
        PixelLimit::DEFAULT,
    );
    assert!(matches!(error, Err(crate::Error::Layout(LayoutError::TooLarge { .. }))));
}

#[test]
fn a_picture_with_nothing_lit_leaves_its_frame_background() {
    // A lone free variable has nothing to show in the alternative style:
    // three pixels by one, none of them lit.
    let mut store = TermStore::new();
    let x = store.var(Index::ZERO);
    let mut layouter = Layouter::new(Style::Alternative);
    assert_eq!(layouter.dimensions(&store, x).unwrap(), dimensions(3, 1));
    let frame = layouter.frame_for(&store, x, Framing::Fit(dimensions(4, 3))).unwrap();
    let greymap =
        layouter.draw_frame(&store, x, frame, Rounding::Visible, PixelLimit::DEFAULT).unwrap();
    assert_eq!(greymap.as_bytes(), [0; 12]);
}

#[test]
fn a_picture_or_a_frame_without_pixels_is_all_background_at_the_original_size() {
    for (picture, frame) in
        [(dimensions(0, 5), dimensions(4, 3)), (dimensions(7, 5), dimensions(4, 0))]
    {
        for framing in [Framing::Fit(frame), Framing::Stretch(frame)] {
            assert_eq!(
                framing.frame(picture),
                Ok(Frame { dimensions: frame, ..Frame::actual(frame) })
            );
        }
    }
    let scaled = Framing::Scaled(ratio(5, 1)).frame(dimensions(0, 3)).unwrap();
    assert_eq!(scaled.dimensions, dimensions(0, 15));
}

#[test]
fn a_greymap_redrawn_keeps_its_memory_and_shows_only_the_new_term() {
    let mut store = TermStore::new();
    let first = church_numeral(&mut store, 6);
    let second = church_numeral(&mut store, 1);
    let mut layouter = Layouter::new(Style::Standard);
    let frame = layouter.frame_for(&store, first, Framing::Fit(dimensions(30, 20))).unwrap();
    let mut greymap =
        layouter.draw_frame(&store, first, frame, Rounding::Visible, PixelLimit::DEFAULT).unwrap();
    let bytes = greymap.as_bytes().as_ptr();
    layouter.redraw_frame(&store, second, frame, Rounding::Visible, &mut greymap).unwrap();
    assert_eq!(greymap.as_bytes().as_ptr(), bytes);
    let fresh =
        layouter.draw_frame(&store, second, frame, Rounding::Visible, PixelLimit::DEFAULT).unwrap();
    assert_eq!(greymap, fresh);
}

#[test]
#[should_panic(expected = "the greymap is the size of the frame")]
fn redrawing_onto_a_greymap_of_another_size_is_a_broken_contract() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 1);
    let mut layouter = Layouter::new(Style::Standard);
    let frame = layouter.frame_for(&store, term, Framing::Fit(dimensions(30, 20))).unwrap();
    let mut greymap = crate::Greymap::new(dimensions(3, 2), PixelLimit::DEFAULT).unwrap();
    let _ = layouter.redraw_frame(&store, term, frame, Rounding::Visible, &mut greymap);
}

/// A segment costs one step per output row it crosses, not one per pixel
/// of the picture: a picture of billions of lit pixels into a small frame
/// takes a few steps for each of its segments.
#[test]
fn a_frame_of_a_large_picture_costs_its_segments_not_its_pixels() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 100_000);
    let mut layouter = Layouter::new(Style::Standard);
    let size = dimensions(64, 48);
    let frame = layouter.frame_for(&store, term, Framing::Fit(size)).unwrap();
    // The pixels of the picture, counted from the segments.
    let mut lit = 0_u64;
    let mut count = |segment| {
        let owned =
            crate::layout::exclusive::exclusive(segment, Style::Standard, store.free_depth(term));
        lit += owned.pixel_count();
        std::ops::ControlFlow::<()>::Continue(())
    };
    let _ = layouter.place(&store, term, &mut count).unwrap();
    let before = layouter.metrics();
    let greymap =
        layouter.draw_frame(&store, term, frame, Rounding::Visible, PixelLimit::DEFAULT).unwrap();
    let after = layouter.metrics();
    assert!(greymap.lit_pixel_count() > 0);
    let segments = after.segments_emitted - before.segments_emitted;
    let steps = after.frame_steps - before.frame_steps;
    // A horizontal segment crosses at most two output rows here, and a
    // vertical one at most two columns of two more rows than its length at
    // the scale of the frame.
    let scaled_lengths = u128::from(lit) * u128::from(frame.vertical.numerator())
        / u128::from(frame.vertical.denominator());
    let bound = u128::from(8 * segments + size.pixel_count()) + 2 * scaled_lengths;
    assert!(u128::from(steps) <= bound, "{steps} steps for {segments} segments");
    assert!(lit > 1000 * steps, "{lit} lit pixels, {steps} steps");
}
