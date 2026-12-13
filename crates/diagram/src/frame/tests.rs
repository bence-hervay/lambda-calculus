//! The renderer against the definition, the frames, and the limits.

use std::num::{NonZeroU32, NonZeroU64};

use lambda_corpus::{Expectation, SUITES, Suite};
use lambda_term::testing::{church_numeral, trees};
use lambda_term::{Index, TermId, TermStore};
use proptest::prelude::*;

use super::*;
use crate::bitmap::PixelLimit;
use crate::diagram::Style;
use crate::geometry::{Column, Height, PictureSize, Position, Row, ScaleRatio};
use crate::layout::Layouter;
use crate::testing::dimensions;

fn ratio(numerator: u64, denominator: u64) -> ScaleRatio {
    ScaleRatio::new(numerator, denominator).expect("neither is zero")
}

pub(super) fn style_of(alternative: bool) -> Style {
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
pub(super) fn framings() -> impl Strategy<Value = Framing> {
    let size = (1_u32..=48, 1_u32..=48).prop_map(|(width, height)| dimensions(width, height));
    let extreme = prop_oneof![
        Just(dimensions(1, 1)),
        (1_u32..=200).prop_map(|width| dimensions(width, 1)),
        (1_u32..=200).prop_map(|height| dimensions(1, height)),
        (200_u32..=900, 200_u32..=900).prop_map(|(width, height)| dimensions(width, height)),
    ];
    let scale =
        (1_u64..=9, 1_u64..=9).prop_map(|(numerator, denominator)| ratio(numerator, denominator));
    // Bands: as many as fill the frame best, or a count that fits.
    let bands = (size.clone(), 0_u32..4, proptest::option::of(1_u32..=12)).prop_map(
        |(frame, gap, count)| {
            let most = (frame.height.get() + gap) / (1 + gap);
            let count = count.map(|count| NonZeroU32::new(count.min(most)).expect("a band"));
            Framing::bands(frame, count, Height::new(gap))
        },
    );
    let sized = prop_oneof![
        size.clone().prop_map(Framing::fit),
        size.prop_map(Framing::stretch),
        extreme.clone().prop_map(Framing::fit),
        extreme.prop_map(Framing::stretch),
        bands,
    ];
    // Every framing of a given size at every anchor.
    let anchored =
        (sized, proptest::sample::select(Anchor::ALL.to_vec())).prop_map(|(framing, anchor)| {
            framing.with_anchor(anchor).expect("a framing of a given size")
        });
    prop_oneof![anchored, scale.prop_map(Framing::Scaled)]
}

/// Frames of no framing: any scales on the two axes, any origin and any
/// lead, so that the picture may stick out of the frame on the right or at
/// the bottom,
/// cut into bands half of the time, which may be narrower or wider than
/// the frame, more or fewer than the picture needs, and lower than the
/// picture, so that it is cut at the top of the next band.
pub(super) fn free_frames() -> impl Strategy<Value = Frame> {
    let scale =
        (1_u64..=7, 1_u64..=7).prop_map(|(numerator, denominator)| ratio(numerator, denominator));
    let bands = prop_oneof![
        Just(Bands::ONE),
        (1_u32..=6, 1_u64..=40, 1_u32..=30).prop_map(|(count, width, pitch)| Bands {
            count: NonZeroU32::new(count).expect("a band"),
            width: NonZeroU64::new(width).expect("a column"),
            pitch: NonZeroU32::new(pitch).expect("a row"),
        }),
    ];
    let origin = (0_u32..12, 0_u32..12)
        .prop_map(|(column, row)| Position::new(Column::new(column), Row::new(row)));
    let lead = prop_oneof![
        Just(Lead::NONE),
        (0_u64..12, 0_u64..12).prop_map(|(columns, rows)| Lead { columns, rows }),
    ];
    (1_u32..=40, 1_u32..=40, scale.clone(), scale, origin, bands, lead).prop_map(
        |(width, height, horizontal, vertical, origin, bands, lead)| Frame {
            dimensions: dimensions(width, height),
            horizontal,
            vertical,
            origin,
            bands,
            lead,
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
        let framing = if stretch { Framing::stretch(size) } else { Framing::fit(size) };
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

    /// Bands fit the frame, one scale on both axes, centred, and their
    /// count makes the scale the largest of every count that fits, the
    /// fewest of those that tie; a count that is given is kept unless the
    /// last bands would have no columns.
    #[test]
    fn bands_are_as_large_as_fits_and_their_count_the_best(
        picture in (1_u64..3000, 1_u64..300),
        frame in (1_u32..400, 1_u32..300),
        gap in 0_u32..6,
        count in proptest::option::of(1_u32..40),
    ) {
        let picture = PictureSize { width: picture.0, height: picture.1 };
        let size = dimensions(frame.0, frame.1);
        let most = (frame.1 + gap) / (1 + gap);
        let count = count.map(|count| NonZeroU32::new(count.min(most)).expect("a band"));
        let framing = Framing::bands(size, count, Height::new(gap));
        let frame = framing.frame(picture).unwrap();
        let bands = frame.bands;
        prop_assert_eq!(frame.dimensions, size);
        prop_assert_eq!(frame.horizontal, frame.vertical);
        let scale = frame.horizontal;
        prop_assert!(scale <= ScaleRatio::ONE || scale.is_whole());
        // The bands cover the picture, and the last has columns.
        let (count_of, width) = (u64::from(bands.count.get()), bands.width.get());
        prop_assert!(count_of * width >= picture.width);
        prop_assert!((count_of - 1) * width < picture.width);
        // They fit, and are centred.
        let rows = scale.scaled_length(picture.height);
        let across = scale.scaled_length(width);
        prop_assert_eq!(u128::from(bands.pitch.get()), rows + u128::from(gap));
        let block = u128::from(bands.pitch.get()) * u128::from(count_of) - u128::from(gap);
        prop_assert!(across <= u128::from(size.width.get()));
        prop_assert!(block <= u128::from(size.height.get()));
        prop_assert_eq!(
            u128::from(frame.origin.column.get()),
            (u128::from(size.width.get()) - across) / 2
        );
        prop_assert_eq!(u128::from(frame.origin.row.get()), (u128::from(size.height.get()) - block) / 2);
        // The best scale of a count, as the definition has it.
        let largest = |side: u64, picture: u64| {
            if side >= picture { ratio(side / picture, 1) } else { ratio(side, picture) }
        };
        let scale_of = |bands: u64| {
            let rows = (u64::from(size.height.get()) + u64::from(gap)) / bands - u64::from(gap);
            largest(u64::from(size.width.get()), picture.width.div_ceil(bands))
                .min(largest(rows, picture.height))
        };
        match count {
            Some(count) => {
                let asked = u64::from(count.get()).min(picture.width);
                prop_assert_eq!(scale, scale_of(asked));
                prop_assert_eq!(width, picture.width.div_ceil(asked));
            }
            None => {
                let candidates = 1..=u64::from(most).min(picture.width);
                let best = candidates.clone().map(scale_of).max().expect("one band fits");
                let fewest = candidates.clone().find(|&bands| scale_of(bands) == best);
                prop_assert_eq!(scale, best);
                prop_assert_eq!(width, picture.width.div_ceil(fewest.expect("the best")));
            }
        }
    }
}

#[test]
fn more_bands_than_the_frame_has_rows_for_are_refused() {
    let picture = dimensions(1000, 10);
    let bands =
        |count, gap| Framing::bands(dimensions(64, 10), NonZeroU32::new(count), Height::new(gap));
    // Ten rows: ten bands of one row, or four with two rows between them.
    assert_eq!(bands(10, 0).frame(picture).unwrap().bands.count.get(), 10);
    assert_eq!(bands(4, 2).frame(picture).unwrap().bands.pitch.get(), 3);
    assert_eq!(
        bands(5, 2).frame(picture),
        Err(FrameError::TooManyBands {
            count: NonZeroU32::new(5).unwrap(),
            frame: dimensions(64, 10),
            gap: Height::new(2),
            most: 4,
        })
    );
    // A picture of three columns has three bands at most, whatever is asked.
    let narrow = bands(10, 0).frame(dimensions(3, 1)).unwrap();
    assert_eq!((narrow.bands.count.get(), narrow.bands.width.get()), (3, 1));
    // Bands of a picture without pixels, or in a frame without any, are
    // the picture at its size.
    let empty = Framing::bands(dimensions(0, 5), None, Height::new(1));
    assert_eq!(empty.frame(picture).unwrap(), Frame::actual(dimensions(0, 5)));
    assert_eq!(bands(4, 2).frame(dimensions(0, 0)).unwrap(), Frame::actual(dimensions(64, 10)));
}

#[test]
fn bands_too_fine_to_count_fall_back_to_whole_pixels_of_the_picture() {
    // Nine bands of 2³⁵ + 1 columns into 1920: the exact scale is
    // 640 / ((2³⁵ + 1) / 3), and the square of its denominator, the cells
    // of an output pixel, is past 2⁶⁴.
    let width = (1_u64 << 35) + 1;
    let picture = PictureSize { width: 9 * width, height: 1 };
    let count = NonZeroU32::new(9);
    let framing = Framing::bands(dimensions(1920, 9), count, Height::new(0));
    let frame = framing.frame(picture).unwrap();
    assert_eq!(frame.bands.width.get(), width);
    assert_eq!(frame.horizontal, ratio(1, width.div_ceil(1920)));
    assert!(error::is_countable(picture, frame));
    let exact = Frame { horizontal: ratio(1920, width), vertical: ratio(1920, width), ..frame };
    assert!(!error::is_countable(picture, exact));
}

/// The corpus, its terms and their normal forms, in frames of several
/// sizes: those whose bitmap the definition can afford.
#[test]
fn the_frames_of_the_corpus_are_the_box_filter_of_its_bitmaps() {
    let framings = [
        Framing::fit(dimensions(1, 1)),
        Framing::fit(dimensions(7, 5)),
        Framing::fit(dimensions(64, 36)),
        Framing::stretch(dimensions(50, 3)),
        Framing::fit(dimensions(300, 300)),
        Framing::Scaled(ratio(2, 3)),
        Framing::bands(dimensions(64, 36), None, Height::new(1)),
        Framing::bands(dimensions(9, 40), NonZeroU32::new(5), Height::new(2)),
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
    let framing = Framing::fit(dimensions(8, 7));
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
    let frame = layouter.frame_for(&store, term, Framing::fit(dimensions(40, 30))).unwrap();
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
    assert_eq!(
        Framing::Scaled(scale).frame(picture),
        Err(FrameError::TooLarge { picture: picture.into(), scale })
    );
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
        bands: Bands::ONE,
        lead: Lead::NONE,
    };
    let error = layouter
        .draw_frame(&store, term, frame, Rounding::Visible, PixelLimit::UNLIMITED)
        .unwrap_err();
    assert!(
        matches!(error, crate::Error::Frame(FrameError::TooFine { picture: seen, frame: asked })
        if seen == picture.into() && asked == frame)
    );
}

#[test]
fn a_picture_with_nothing_lit_leaves_its_frame_background() {
    // A lone free variable has nothing to show in the alternative style:
    // three pixels by one, none of them lit.
    let mut store = TermStore::new();
    let x = store.var(Index::ZERO);
    let mut layouter = Layouter::new(Style::Alternative);
    assert_eq!(layouter.dimensions(&store, x).unwrap(), dimensions(3, 1));
    let frame = layouter.frame_for(&store, x, Framing::fit(dimensions(4, 3))).unwrap();
    let greymap =
        layouter.draw_frame(&store, x, frame, Rounding::Visible, PixelLimit::DEFAULT).unwrap();
    assert_eq!(greymap.as_bytes(), [0; 12]);
}

#[test]
fn a_picture_or_a_frame_without_pixels_is_all_background_at_the_original_size() {
    for (picture, frame) in
        [(dimensions(0, 5), dimensions(4, 3)), (dimensions(7, 5), dimensions(4, 0))]
    {
        for framing in [Framing::fit(frame), Framing::stretch(frame)] {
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
    let frame = layouter.frame_for(&store, first, Framing::fit(dimensions(30, 20))).unwrap();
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
    let frame = layouter.frame_for(&store, term, Framing::fit(dimensions(30, 20))).unwrap();
    let mut greymap = crate::Greymap::new(dimensions(3, 2), PixelLimit::DEFAULT).unwrap();
    let _ = layouter.redraw_frame(&store, term, frame, Rounding::Visible, &mut greymap);
}

#[test]
fn an_anchor_puts_a_fitted_picture_at_its_corner_of_the_frame() {
    // Four by four at twice its size leaves 12 columns and 2 rows of a
    // frame of 20 by 10.
    let origin = |anchor: Anchor| {
        let framing = Framing::fit(dimensions(20, 10)).with_anchor(anchor).unwrap();
        let frame = framing.frame(dimensions(4, 4)).unwrap();
        assert_eq!((frame.horizontal, frame.lead), (ratio(2, 1), Lead::NONE));
        (frame.origin.column.get(), frame.origin.row.get())
    };
    assert_eq!(origin(Anchor::TopLeft), (0, 0));
    assert_eq!(origin(Anchor::TopRight), (12, 0));
    assert_eq!(origin(Anchor::BottomLeft), (0, 2));
    assert_eq!(origin(Anchor::BottomRight), (12, 2));
    assert_eq!(origin(Anchor::Centre), (6, 1));
    // The default is the centre, and a framing that fills its frame has
    // no anchor.
    assert_eq!(
        Framing::fit(dimensions(20, 10)),
        Framing::Fit { frame: dimensions(20, 10), anchor: Anchor::Centre }
    );
    assert_eq!(Framing::Scaled(ScaleRatio::ONE).with_anchor(Anchor::TopLeft), None);
}

#[test]
fn bands_held_at_the_right_are_cut_from_the_right_and_stacked_from_the_anchored_edge() {
    // 25 columns in bands of 9: 3 bands, 2 spare columns.
    let frame = |anchor: Anchor| {
        let framing = Framing::bands(dimensions(9, 20), NonZeroU32::new(3), Height::new(1));
        framing.with_anchor(anchor).unwrap().frame(dimensions(25, 2)).unwrap()
    };
    for anchor in Anchor::ALL {
        let frame = frame(anchor);
        assert_eq!((frame.bands.count.get(), frame.bands.width.get()), (3, 9), "{anchor}");
        let block = 3 * frame.bands.pitch.get() - 1;
        let row = frame.origin.row.get();
        match anchor.across() {
            // The first band is two short, and the last ends the picture.
            Edge::End => assert_eq!(frame.lead, Lead { columns: 2, rows: 0 }, "{anchor}"),
            Edge::Start | Edge::Middle => assert_eq!(frame.lead, Lead::NONE, "{anchor}"),
        }
        match anchor.down() {
            Edge::Start => assert_eq!(row, 0, "{anchor}"),
            Edge::Middle => assert_eq!(row, (20 - block) / 2, "{anchor}"),
            Edge::End => assert_eq!(row + block, 20, "{anchor}"),
        }
    }
}

proptest! {
    /// A smaller picture in the frame of a larger one keeps the corner the
    /// anchor names where the larger has it: unbanded, its edges at those
    /// edges; banded and held at the right, its last band full, and its
    /// bands the first, the middle or the last of the frame's.
    #[test]
    fn an_aligned_frame_keeps_the_anchored_corner_of_a_smaller_picture(
        canvas in (1_u64..200, 1_u64..50),
        share in (0_u64..=100, 0_u64..=100),
        anchor in proptest::sample::select(Anchor::ALL.to_vec()),
        banded in any::<bool>(),
    ) {
        let canvas = PictureSize { width: canvas.0, height: canvas.1 };
        let picture = PictureSize {
            width: (canvas.width * share.0 / 100).max(1),
            height: (canvas.height * share.1 / 100).max(1),
        };
        let framing = match banded {
            true => Framing::bands(dimensions(48, 48), None, Height::new(1)),
            false => Framing::fit(dimensions(48, 48)),
        };
        let frame = framing.with_anchor(anchor).unwrap().frame(canvas).unwrap();
        let aligned = frame.aligned(canvas, picture, anchor);
        prop_assert_eq!((aligned.origin, aligned.bands), (frame.origin, frame.bands));
        // Aligned to itself, a picture keeps its own frame.
        prop_assert_eq!(frame.aligned(canvas, canvas, anchor), frame);
        let Lead { columns, rows } = aligned.lead;
        let spare_rows = canvas.height - picture.height;
        prop_assert_eq!(rows, anchor.down().before(spare_rows));
        let end = columns + picture.width;
        if frame.bands == Bands::ONE {
            prop_assert_eq!(columns, anchor.across().before(canvas.width - picture.width));
        } else {
            let (count, width) = (u64::from(frame.bands.count.get()), frame.bands.width.get());
            let own = picture.width.div_ceil(width);
            let first = columns / width;
            prop_assert_eq!(first, anchor.down().before(count - own));
            prop_assert_eq!(end.div_ceil(width), first + own);
            if anchor.across() == Edge::End {
                prop_assert_eq!(end % width, 0);
            } else {
                prop_assert_eq!(columns % width, 0);
            }
        }
    }
}
