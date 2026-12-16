//! The walk against the renderer from segments, the summaries against the
//! pictures they summarise, and what the walk costs.

use std::num::NonZeroU32;

use lambda_corpus::{Expectation, SUITES, Suite};
use lambda_term::analysis::measure;
use lambda_term::testing::{church_numeral, doubled_term, tower, trees};
use lambda_term::{Index, TermId, TermStore, TermTree};
use proptest::prelude::*;

use super::free::FreeLists;
use super::summary::Summaries;
use crate::bitmap::{Bitmap, Pixel, PixelLimit};
use crate::diagram::Style;
use crate::frame::tests::{framings, free_frames, style_of};
use crate::frame::{
    Coverage, Coverages, Frame, Framing, LocateOptions, MarkedCoverages, Placement, Skip,
    specification,
};
use crate::geometry::{Column, Height, PictureSize, Row, ScaleRatio, ScaleRatios};
use crate::layout::{Layouter, SegmentLimit};
use crate::testing::dimensions;

/// The coverages of `term` in `frame` by the walk and by the renderer
/// from segments.
fn walked_and_placed(
    store: &TermStore,
    term: TermId,
    style: Style,
    frame: Frame,
) -> (Coverages, Coverages) {
    let walked = Layouter::new(style).frame_coverage(store, term, frame, PixelLimit::DEFAULT);
    let placed = Layouter::new(style).frame_coverage_from_segments(store, term, frame);
    (walked.unwrap(), placed.unwrap())
}

/// Steps to build a graph with sharing: each makes a variable of a small
/// index, an abstraction over a term built before, or an application of
/// two terms built before.
fn recipes() -> impl Strategy<Value = Vec<(u8, u16, u16)>> {
    prop::collection::vec((0_u8..5, any::<u16>(), any::<u16>()), 1..48)
}

/// The last term of `recipe` whose tree has at most `nodes` nodes.
fn graph(store: &mut TermStore, recipe: &[(u8, u16, u16)], nodes: u64) -> TermId {
    let mut built = vec![store.var(Index::ZERO)];
    for &(kind, first, second) in recipe {
        let pick = |choice: u16| built[usize::from(choice) % built.len()];
        let term = match kind {
            0 => store.var(Index::new(u32::from(first % 3))),
            1 | 2 => store.abs(pick(first)),
            _ => store.app(pick(first), pick(second)),
        };
        if measure(store, term).tree_nodes <= nodes {
            built.push(term);
        }
    }
    *built.last().expect("a variable at least")
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 300, ..ProptestConfig::default() })]

    /// Terms with sharing, open and closed, in both styles and every kind
    /// of framing: the walk counts exactly what the segments count.
    #[test]
    fn the_walk_counts_what_the_segments_count(
        recipe in recipes(),
        alternative in any::<bool>(),
        framing in framings(),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = graph(&mut store, &recipe, 3000);
        let frame = Layouter::new(style).frame_for(&store, term, framing).unwrap();
        let (walked, placed) = walked_and_placed(&store, term, style, frame);
        prop_assert_eq!(walked, placed);
    }

    #[test]
    fn the_walk_counts_what_the_segments_count_in_a_frame_that_cuts_the_picture(
        recipe in recipes(),
        alternative in any::<bool>(),
        frame in free_frames(),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = graph(&mut store, &recipe, 1500);
        let (walked, placed) = walked_and_placed(&store, term, style, frame);
        prop_assert_eq!(walked, placed);
    }

    /// What a worker keeps from one term to the next, its summaries,
    /// profiles and counts of references, changes nothing it draws.
    #[test]
    fn a_worker_draws_each_of_many_terms_as_a_fresh_one_does(
        recipes in prop::collection::vec(recipes(), 1..5),
        alternative in any::<bool>(),
        framing in framings(),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let terms: Vec<TermId> =
            recipes.iter().map(|recipe| graph(&mut store, recipe, 2000)).collect();
        let mut kept = Layouter::new(style);
        for &term in terms.iter().chain(terms.iter().rev()) {
            let frame = kept.frame_for(&store, term, framing).unwrap();
            let again = kept.frame_coverage(&store, term, frame, PixelLimit::DEFAULT).unwrap();
            let fresh =
                Layouter::new(style).frame_coverage(&store, term, frame, PixelLimit::DEFAULT);
            prop_assert_eq!(again, fresh.unwrap());
        }
    }

    /// The summary of a term says how wide and high its picture is, how
    /// many of its pixels are lit and which of its variables are free.
    #[test]
    fn a_summary_is_the_size_the_lit_pixels_and_the_free_variables_of_the_picture(
        tree in trees(100, 3),
        alternative in any::<bool>(),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let mut layouter = Layouter::new(style);
        let extent = layouter.extent(&store, term);
        let size = layouter.picture_size(&store, term);
        prop_assert_eq!(size, PictureSize { width: extent.width, height: extent.height });
        let bitmap = layouter.draw(&store, term, PixelLimit::DEFAULT).unwrap();
        let mut summaries = Summaries::new(style);
        let summary = summaries.measure(&store, term, &mut 0);
        if store.free_depth(term).get() == 0 {
            // A closed term's box is its whole picture.
            prop_assert_eq!(summary.lit, bitmap.lit_pixel_count());
        }
        let mut free = free_occurrences(&tree);
        free.sort_unstable();
        let mut listed = Vec::new();
        let mut lists = FreeLists::new();
        for (index, count) in lists.list(&store, term).iter() {
            listed.extend(std::iter::repeat_n(index.get(), usize::try_from(count).unwrap()));
        }
        prop_assert_eq!(summary.free, free.len() as u64);
        prop_assert_eq!(listed, free);
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 200, ..ProptestConfig::default() })]

    /// Copies of a term side by side in a narrow, tall frame: each copy
    /// lies in one column and reaches over many rows, so it is drawn from
    /// its profile, at scales down that are rarely whole.
    #[test]
    fn a_shared_part_over_many_rows_is_drawn_from_its_profile_exactly(
        recipe in recipes(),
        doublings in 1_u32..6,
        alternative in any::<bool>(),
        width in 1_u32..6,
        height in 5_u32..400,
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let part = graph(&mut store, &recipe, 120);
        let term = doubled_term(&mut store, part, doublings);
        let framing = Framing::stretch(dimensions(width, height));
        let frame = Layouter::new(style).frame_for(&store, term, framing).unwrap();
        let (walked, placed) = walked_and_placed(&store, term, style, frame);
        prop_assert_eq!(walked, placed);
    }
}

/// The index of every free occurrence of `tree`, as seen from its top.
fn free_occurrences(tree: &TermTree) -> Vec<u32> {
    let mut free = Vec::new();
    let mut stack = vec![(tree, 0_u32)];
    while let Some((tree, depth)) = stack.pop() {
        match tree {
            TermTree::Var(index) => {
                if index.get() >= depth {
                    free.push(index.get() - depth);
                }
            }
            TermTree::Abs(body) => stack.push((body, depth + 1)),
            TermTree::App(function, argument) => {
                stack.push((function, depth));
                stack.push((argument, depth));
            }
        }
    }
    free
}

#[test]
fn every_term_of_the_corpus_is_walked_as_its_segments_are_placed() {
    let ratio = |numerator, denominator| ScaleRatio::new(numerator, denominator).unwrap();
    let framings = [
        Framing::fit(dimensions(64, 48)),
        Framing::fit(dimensions(7, 5)),
        Framing::stretch(dimensions(50, 30)),
        Framing::stretch(dimensions(3, 40)),
        Framing::scaled(ratio(2, 7)),
        Framing::scaled(ratio(3, 1)),
        Framing::bands(dimensions(64, 48), None, Height::new(1)),
        Framing::bands(dimensions(30, 30), NonZeroU32::new(7), Height::new(0)),
    ];
    let mut drawn = 0;
    for case in SUITES.iter().flat_map(Suite::cases) {
        let case = case.unwrap_or_else(|error| panic!("{error}"));
        let mut store = TermStore::new();
        let decoded = case.decode(&mut store).unwrap_or_else(|error| panic!("{error}"));
        let mut terms = vec![decoded.term];
        if let Expectation::NormalForm(normal_form) = decoded.expectation {
            terms.push(normal_form);
        }
        for term in terms {
            if measure(&store, term).tree_nodes > 20_000 {
                continue;
            }
            for style in Style::ALL {
                for framing in framings {
                    let frame = Layouter::new(style).frame_for(&store, term, framing).unwrap();
                    if frame.dimensions.pixel_count() > 200_000 {
                        continue;
                    }
                    let (walked, placed) = walked_and_placed(&store, term, style, frame);
                    assert_eq!(walked, placed, "{} in {style} style, {framing:?}", case.name());
                    drawn += 1;
                }
            }
        }
    }
    assert!(drawn > 100, "only {drawn} frames drawn");
}

/// The steps one frame of `term` costs a fresh worker, and the rows of
/// profiles it worked out.
fn frame_steps(store: &TermStore, term: TermId, framing: Framing) -> (u64, u64) {
    let mut layouter = Layouter::new(Style::Standard);
    let frame = layouter.frame_for(store, term, framing).unwrap();
    let before = layouter.metrics();
    layouter.frame_coverage(store, term, frame, PixelLimit::DEFAULT).unwrap();
    let after = layouter.metrics();
    let steps = (after.frame_steps - before.frame_steps)
        + (after.subterms_measured - before.subterms_measured);
    (steps, layouter.frame_memory().profile_rows)
}

/// A term whose tree doubles while its graph grows by one node costs a
/// few steps more for every column of the frame, whether it is flat and
/// lies in a row or two of the frame, or tall, stretched over all of them,
/// so that its shared parts are drawn from their profiles, or cut into
/// bands, where a column is one of a band.
#[test]
fn a_tree_that_doubles_on_one_more_node_costs_a_few_steps_more_a_column() {
    let size = dimensions(64, 48);
    let columns = u64::from(size.width.get()) + 1;
    let bands = Framing::bands(size, None, Height::new(1));
    for (name, floors, framing) in [
        ("flat", 1, Framing::fit(size)),
        ("tall", 300, Framing::stretch(size)),
        ("bands", 1, bands),
    ] {
        let mut store = TermStore::new();
        // x, or a tower whose innermost variable is bound outside it.
        let x = store.var(Index::new(floors - 1));
        let base = store.abs_many(floors - 1, x);
        let mut most_bands = 1;
        let (costs, profiles): (Vec<u64>, Vec<u64>) = (8..=24)
            .map(|doublings| {
                let doubled = doubled_term(&mut store, base, doublings);
                let term = store.abs(doubled);
                let frame =
                    Layouter::new(Style::Standard).frame_for(&store, term, framing).unwrap();
                most_bands = most_bands.max(u64::from(frame.bands.count.get()));
                frame_steps(&store, term, framing)
            })
            .unzip();
        if name != "bands" {
            let drawn_from_profiles = profiles.iter().all(|&rows| rows > 0);
            assert_eq!(drawn_from_profiles, name == "tall", "{name}: {profiles:?}");
        }
        let more: Vec<u64> = costs.windows(2).map(|pair| pair[1].saturating_sub(pair[0])).collect();
        // Once a column holds a whole copy of the base, a doubling adds
        // about the same few steps for every column.
        for &added in &more[6..] {
            let bound = match name {
                "flat" => 16 * columns,
                "bands" => 16 * columns * most_bands,
                // Each new boundary between columns meets a part drawn
                // from its profile, one step a row it reaches.
                _ => 16 * columns + 2 * columns * u64::from(size.height.get()),
            };
            assert!(added <= bound, "{name}: a doubling added {added} steps: {costs:?}");
        }
        let last = *costs.last().unwrap();
        assert!(last < (1 << 24) / 8, "{name}: {last} steps for 2^24 copies");
    }
}

/// A shared tower drawn whole over many rows has one profile, as high as
/// the tower: its floors read theirs from it.
#[test]
fn a_tower_drawn_from_its_profile_costs_its_height_once() {
    let mut store = TermStore::new();
    let floors = 5000;
    let high = tower(&mut store, floors);
    let pair = store.app(high, high);
    let term = doubled_term(&mut store, pair, 12);
    let mut layouter = Layouter::new(Style::Standard);
    let frame = layouter.frame_for(&store, term, Framing::stretch(dimensions(40, 30))).unwrap();
    layouter.frame_coverage(&store, term, frame, PixelLimit::DEFAULT).unwrap();
    let rows = layouter.frame_memory().profile_rows;
    let tower_rows = 2 * u64::from(floors) + 2;
    assert!(rows > tower_rows, "the tower has a profile: {rows} rows");
    assert!(rows < 20 * tower_rows, "{rows} rows of profiles for a tower of {tower_rows}");
}

/// A Church numeral shares nothing: the walk goes down its spine once,
/// a few steps a node, and never by its pixels.
#[test]
fn a_frame_of_a_term_that_shares_nothing_costs_its_graph_not_its_pixels() {
    let mut store = TermStore::new();
    let count = 100_000;
    let term = church_numeral(&mut store, count);
    let nodes = measure(&store, term).tree_nodes;
    for size in [dimensions(64, 48), dimensions(1920, 1080)] {
        let (steps, _) = frame_steps(&store, term, Framing::fit(size));
        assert!(steps <= 40 * nodes + size.pixel_count(), "{steps} steps, {nodes} nodes");
    }
}

/// A picture far wider than columns are numbered is drawn into a frame;
/// one whose width only saturates is refused.
#[test]
fn a_picture_wider_than_coordinates_reach_is_drawn_into_a_frame() {
    let doubled = |store: &mut TermStore, doublings| {
        let x = store.var(Index::ZERO);
        let body = doubled_term(store, x, doublings);
        store.abs(body)
    };
    let mut store = TermStore::new();
    let wide = doubled(&mut store, 33);
    let narrow = doubled(&mut store, 5);
    let mut layouter = Layouter::new(Style::Standard);
    assert!(layouter.dimensions(&store, wide).is_err());
    assert_eq!(layouter.picture_size(&store, wide).width, (1 << 35) - 1);
    // Its top left corner is that of any copy with a few doublings.
    let corner = Frame::actual(dimensions(9, 9));
    let walked = layouter.frame_coverage(&store, wide, corner, PixelLimit::DEFAULT).unwrap();
    let bitmap = layouter.draw(&store, narrow, PixelLimit::DEFAULT).unwrap();
    assert_eq!(walked, specification::coverages(&bitmap, corner));
    let frame = layouter.frame_for(&store, wide, Framing::fit(dimensions(1920, 1080))).unwrap();
    // The exact ratio would split an output pixel into 2⁷⁰ cells: each
    // stands for a whole number of pixels of the picture instead.
    let whole = ((1_u64 << 35) - 1).div_ceil(1920);
    assert_eq!(frame.horizontal, ScaleRatio::new(1, whole).unwrap());
    assert_eq!(frame.vertical, frame.horizontal);
    let before = layouter.metrics().frame_steps;
    let greymap = layouter
        .draw_frame(&store, wide, frame, crate::Rounding::Visible, PixelLimit::DEFAULT)
        .unwrap();
    assert!(greymap.lit_pixel_count() > 0);
    // A pass over the frame, and a few steps a boundary between columns
    // for every level of the doubling.
    let steps = layouter.metrics().frame_steps - before;
    assert!(steps < frame.dimensions.pixel_count() + 64 * 1921 * 34, "{steps} steps");

    let saturated = doubled(&mut store, 62);
    let size = layouter.picture_size(&store, saturated);
    assert_eq!(size.width, u64::MAX);
    let frame = layouter.frame_for(&store, saturated, Framing::fit(dimensions(19, 10))).unwrap();
    let error = layouter.frame_coverage(&store, saturated, frame, PixelLimit::DEFAULT).unwrap_err();
    assert!(
        error.to_string().starts_with("a picture of at least 18446744073709551615 × 127 pixels"),
        "{error}"
    );
}

/// The summaries kept of a term are those of its part outside constants,
/// closed and in normal form, and of the constants next to it; the
/// insides of a constant are measured again when a frame goes into them,
/// and the frame is the same. A redex is not a constant, closed or not.
#[test]
fn a_constants_insides_are_not_kept_and_its_frames_are_the_same() {
    let mut store = TermStore::new();
    let constant = church_numeral(&mut store, 2_000);
    // (λx. x C) I, closed, with a redex at the top.
    let x = store.var(Index::ZERO);
    let applied = store.app(x, constant);
    let function = store.abs(applied);
    let identity = store.abs(x);
    let term = store.app(function, identity);
    let constant_nodes = measure(&store, constant).distinct_nodes as u64;
    for style in [Style::Standard, Style::Alternative] {
        let mut layouter = Layouter::new(style);
        layouter.picture_size(&store, term);
        let memory = layouter.frame_memory();
        // The redex, and the constants λx. x C and I. Measured: the redex,
        // and in the scratch space λx. x C, x C and C, whose x is the
        // numeral's, and I.
        assert_eq!(memory.kept, 3, "{style:?}");
        let measured = layouter.metrics().subterms_measured;
        assert_eq!(measured, 4 + constant_nodes, "{style:?}");
        for framing in [Framing::fit(dimensions(64, 48)), Framing::fit(dimensions(1920, 40))] {
            let frame = layouter.frame_for(&store, term, framing).unwrap();
            let drawn = layouter.frame_coverage(&store, term, frame, PixelLimit::DEFAULT).unwrap();
            let mut fresh = Layouter::new(style);
            let again = fresh.frame_coverage(&store, term, frame, PixelLimit::DEFAULT).unwrap();
            assert_eq!(drawn, again, "{style:?}");
            assert_eq!(layouter.frame_memory().kept, 3, "{style:?}");
        }
    }
}

/// The boxes of `λx. x x`, worked out by hand: the root's is the picture,
/// the body's the rows below the root's line, and each `x`'s that of a
/// variable, the second four columns right of the first.
#[test]
fn a_subterm_is_located_by_the_box_of_each_occurrence() {
    let mut store = TermStore::new();
    let x = store.var(Index::ZERO);
    let body = store.app(x, x);
    let term = store.abs(body);
    let mut layouter = Layouter::new(Style::Standard);
    let size = |width, height| PictureSize { width, height };
    let at = |left, top, width, height| Placement { left, top, size: size(width, height) };
    let all = LocateOptions { occurrences: 10 };
    let found = layouter.locate_with(&store, term, &[term, body, x], all);
    let expected =
        [vec![at(0, 0, 7, 5)], vec![at(0, 1, 7, 4)], vec![at(0, 1, 3, 2), at(4, 1, 3, 2)]];
    assert_eq!(found, expected);
    assert_eq!(layouter.picture_size(&store, term), size(7, 5));
    // The first of each, and none of a part the term does not hold.
    let other = store.var(Index::new(3));
    assert_eq!(layouter.locate(&store, term, &[x, other]), [Some(at(0, 1, 3, 2)), None]);
    let one = LocateOptions { occurrences: 1 };
    assert_eq!(layouter.locate_with(&store, term, &[x, x], one), [[at(0, 1, 3, 2)]; 2]);
}

/// Every occurrence of every subterm of the terms of the corpus is found,
/// and its box holds its picture: each pixel lit in the subterm's own
/// picture, from the top of its box down, is lit where the box puts it in
/// the picture of the whole.
#[test]
fn every_occurrence_of_a_subterm_is_located_where_its_picture_is_drawn() {
    let mut located = 0;
    for case in SUITES.iter().flat_map(Suite::cases) {
        let case = case.unwrap_or_else(|error| panic!("{error}"));
        let mut store = TermStore::new();
        let term = case.decode(&mut store).unwrap_or_else(|error| panic!("{error}")).term;
        if measure(&store, term).tree_nodes > 400 {
            continue;
        }
        let parts = subterms(&store, term);
        for style in Style::ALL {
            let mut layouter = Layouter::new(style);
            let whole = picture(&mut layouter, &store, term);
            let all = LocateOptions { occurrences: u32::MAX };
            let found = layouter.locate_with(&store, term, &parts, all);
            for (&part, placements) in parts.iter().zip(&found) {
                assert_eq!(placements.len() as u64, occurrences(&store, term, part));
                let own = picture(&mut layouter, &store, part);
                let depth = store.free_depth(part).get();
                let own_top = if depth == 0 { 0 } else { 2 * depth - 1 };
                for placement in placements {
                    let size = layouter.picture_size(&store, part);
                    // Below the top, a closed part's box has the upper row
                    // of its band too, where no stem comes in.
                    let above = u64::from(depth == 0 && placement.top > 0);
                    let rows = size.height - u64::from(own_top) + above;
                    assert_eq!(placement.size, PictureSize { width: size.width, height: rows });
                    for row in own_top..size.height as u32 {
                        for column in 0..size.width as u32 {
                            if own.get(Column::new(column), Row::new(row)) != Some(Pixel::Lit) {
                                continue;
                            }
                            let (x, y) = (
                                placement.left + u64::from(column),
                                placement.top + above + u64::from(row - own_top),
                            );
                            let lit = whole.get(Column::new(x as u32), Row::new(y as u32));
                            assert_eq!(lit, Some(Pixel::Lit), "{} in {style}", case.name());
                        }
                    }
                    located += 1;
                }
            }
        }
    }
    assert!(located > 1000, "only {located} located");
}

/// A window shows what the whole picture shows where it lies, at the same
/// scale: for every term of the corpus, in both styles and at whole and
/// fractional scales, windows at the corner, inside, at the far edges and
/// past them are the parts of the whole frame they cover.
#[test]
fn a_window_shows_the_part_of_the_whole_picture_it_covers() {
    let (width, height) = (17, 11);
    let mut compared = 0;
    for case in SUITES.iter().flat_map(Suite::cases) {
        let case = case.unwrap_or_else(|error| panic!("{error}"));
        let mut store = TermStore::new();
        let term = case.decode(&mut store).unwrap_or_else(|error| panic!("{error}")).term;
        if measure(&store, term).tree_nodes > 3000 {
            continue;
        }
        for style in Style::ALL {
            let mut layouter = Layouter::new(style);
            let picture = layouter.picture_size(&store, term);
            for (numerator, denominator) in [(1, 1), (3, 1), (1, 2), (2, 3)] {
                let ratio = ScaleRatio::new(numerator, denominator).unwrap();
                let scale = ScaleRatios::uniform(ratio);
                let whole = Framing::Scaled(scale).frame(picture).unwrap();
                if whole.dimensions.pixel_count() > 1 << 20 {
                    continue;
                }
                let whole = layouter.frame_coverage(&store, term, whole, PixelLimit::DEFAULT);
                let whole = whole.unwrap();
                let area = u128::from(denominator * denominator);
                // Where the windows start, in output pixels of the whole:
                // a skip of whole output pixels.
                let (across, down) = (picture.width / denominator, picture.height / denominator);
                let starts =
                    [(0, 0), (1, 3), (across / 2, down / 3), (across, down), (across + 4, 0)];
                for (across, down) in starts {
                    let skip = Skip { columns: across * denominator, rows: down * denominator };
                    let window = Frame::window(dimensions(width, height), scale, skip);
                    let shown = layouter.frame_coverage(&store, term, window, PixelLimit::DEFAULT);
                    let shown = shown.unwrap();
                    for row in 0..height {
                        for column in 0..width {
                            let at = |x: u64, y: u64| {
                                let (x, y) = (u32::try_from(x).ok()?, u32::try_from(y).ok()?);
                                whole.get(Column::new(x), Row::new(y))
                            };
                            let (x, y) = (
                                u64::from(column) + across * numerator,
                                u64::from(row) + down * numerator,
                            );
                            let expected = at(x, y).unwrap_or(Coverage::new(0, area).unwrap());
                            let got = shown.get(Column::new(column), Row::new(row));
                            assert_eq!(
                                got,
                                Some(expected),
                                "{} in {style} at {ratio} from {skip:?}",
                                case.name()
                            );
                        }
                    }
                    compared += 1;
                }
            }
        }
    }
    assert!(compared > 500, "only {compared} windows compared");
}

/// A window costs the way down to it and what it shows, not the picture
/// it is a window onto: on a term whose tree doubles with every node, a
/// window of one size in the middle of the picture costs a few steps more
/// a doubling, up to a picture four trillion pixels wide.
#[test]
fn a_window_costs_the_way_down_to_it_not_the_whole_picture() {
    let mut store = TermStore::new();
    let x = store.var(Index::ZERO);
    let base = store.abs(x);
    let size = dimensions(64, 48);
    let costs: Vec<u64> = (8..=40)
        .map(|doublings| {
            let term = doubled_term(&mut store, base, doublings);
            let mut layouter = Layouter::new(Style::Standard);
            let picture = layouter.picture_size(&store, term);
            let skip = Skip { columns: picture.width / 2, rows: picture.height / 2 };
            let window = Frame::window(size, ScaleRatios::ONE, skip);
            let before = layouter.metrics().frame_steps;
            layouter.frame_coverage(&store, term, window, PixelLimit::DEFAULT).unwrap();
            layouter.metrics().frame_steps - before
        })
        .collect();
    for pair in costs.windows(2) {
        assert!(pair[1] <= pair[0] + 16, "a doubling added more than 16 steps: {costs:?}");
    }
    // The pass over the pixels, and a few steps for each part shown.
    let last = *costs.last().unwrap();
    assert!(last < 4 * size.pixel_count(), "{last} steps for a window of 2^40 copies");
}

/// The bitmap of the picture of `term`.
fn picture(layouter: &mut Layouter, store: &TermStore, term: TermId) -> Bitmap {
    let diagram = layouter.layout(store, term, SegmentLimit::DEFAULT).unwrap();
    diagram.bitmap(PixelLimit::DEFAULT).unwrap()
}

/// The distinct subterms of `term`.
fn subterms(store: &TermStore, term: TermId) -> Vec<TermId> {
    let mut seen = lambda_term::TermSet::new();
    let mut stack = vec![term];
    let mut found = Vec::new();
    while let Some(term) = stack.pop() {
        if seen.insert(term) {
            found.push(term);
            match store.node(term) {
                lambda_term::Node::Var(_) => {}
                lambda_term::Node::Abs(body) => stack.push(body),
                lambda_term::Node::App(function, argument) => stack.extend([function, argument]),
            }
        }
    }
    found
}

/// How many times `part` occurs in the tree of `term`.
fn occurrences(store: &TermStore, term: TermId, part: TermId) -> u64 {
    let mut stack = vec![term];
    let mut count = 0;
    while let Some(term) = stack.pop() {
        if term == part {
            count += 1;
        }
        match store.node(term) {
            lambda_term::Node::Var(_) => {}
            lambda_term::Node::Abs(body) => stack.push(body),
            lambda_term::Node::App(function, argument) => stack.extend([function, argument]),
        }
    }
    count
}

/// The coverage of `frame` split by `marks`, from a fresh worker.
fn marked(
    store: &TermStore,
    term: TermId,
    style: Style,
    frame: Frame,
    marks: &[TermId],
) -> MarkedCoverages {
    let mut layouter = Layouter::new(style);
    layouter.frame_coverage_marked(store, term, frame, marks, PixelLimit::DEFAULT).unwrap()
}

/// The lit cells of every pixel of `coverages`, row by row.
fn lit(coverages: &Coverages) -> Vec<u128> {
    let size = coverages.dimensions();
    let mut cells = Vec::new();
    for row in 0..size.height.get() {
        for column in 0..size.width.get() {
            cells.push(coverages.get(Column::new(column), Row::new(row)).unwrap().lit());
        }
    }
    cells
}

/// The bitmap of the picture of `term` in which only the pixels of the
/// own picture of `part`, closed and occurring once, are lit, where its
/// box puts them.
fn only_part(layouter: &mut Layouter, store: &TermStore, term: TermId, part: TermId) -> Bitmap {
    let size = layouter.dimensions(store, term).unwrap();
    let mut only = Bitmap::new(size, PixelLimit::DEFAULT).unwrap();
    let placement = layouter.locate(store, term, &[part])[0].unwrap();
    let own = picture(layouter, store, part);
    // Below the top, a closed part's box has the upper row of its band.
    let above = u32::from(placement.top > 0);
    let (left, top) = (placement.left as u32, placement.top as u32 + above);
    let own_size = own.dimensions();
    for row in 0..own_size.height.get() {
        for column in 0..own_size.width.get() {
            if own.get(Column::new(column), Row::new(row)) == Some(Pixel::Lit) {
                only.set(Column::new(left + column), Row::new(top + row), Pixel::Lit);
            }
        }
    }
    only
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 300, ..ProptestConfig::default() })]

    /// Added up pixel by pixel, the rest and the marks are the whole
    /// coverage, whatever is marked: open or closed subterms, nested ones,
    /// shared ones and the same one twice, whose second mark is empty.
    #[test]
    fn the_marked_parts_of_a_frame_add_up_to_its_coverage(
        recipe in recipes(),
        alternative in any::<bool>(),
        frame in free_frames(),
        choices in prop::collection::vec(any::<u16>(), 0..5),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = graph(&mut store, &recipe, 1500);
        let parts = subterms(&store, term);
        let mut marks: Vec<TermId> =
            choices.iter().map(|&choice| parts[usize::from(choice) % parts.len()]).collect();
        if let Some(&first) = marks.first() {
            marks.push(first);
        }
        let split = marked(&store, term, style, frame, &marks);
        let whole = Layouter::new(style).frame_coverage(&store, term, frame, PixelLimit::DEFAULT);
        let whole = lit(&whole.unwrap());
        let mut added = lit(&split.rest);
        for coverages in &split.marks {
            for (sum, cells) in added.iter_mut().zip(lit(coverages)) {
                *sum += cells;
            }
        }
        prop_assert_eq!(added, whole);
        if let Some(last) = split.marks.last() {
            prop_assert!(lit(last).iter().all(|&cells| cells == 0));
        }
    }

    /// A closed subterm that occurs once covers, marked, exactly what its
    /// own picture covers where its box lies, at every scale, cut by the
    /// frame or not: the parts holding it are gone into, not drawn whole.
    #[test]
    fn a_closed_mark_covers_its_own_picture_where_it_lies(
        recipe in recipes(),
        alternative in any::<bool>(),
        frame in free_frames(),
        choice in any::<u16>(),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = graph(&mut store, &recipe, 1500);
        let parts: Vec<TermId> = subterms(&store, term)
            .into_iter()
            .filter(|&part| store.is_closed(part) && occurrences(&store, term, part) == 1)
            .collect();
        prop_assume!(!parts.is_empty());
        let part = parts[usize::from(choice) % parts.len()];
        let mut layouter = Layouter::new(style);
        let only = only_part(&mut layouter, &store, term, part);
        let split = marked(&store, term, style, frame, &[part]);
        prop_assert_eq!(lit(&split.marks[0]), lit(&specification::coverages(&only, frame)));
    }
}

/// The coverage of `frame` split by `marks`, from a fresh worker that goes
/// into every part with marks inside it down to them, drawing nothing
/// whole that holds a mark: what each mark is, part by part.
fn marked_part_by_part(
    store: &TermStore,
    term: TermId,
    style: Style,
    frame: Frame,
    marks: &[TermId],
) -> MarkedCoverages {
    let mut layouter = Layouter::new(style);
    layouter.walker.going_into_marks();
    layouter.frame_coverage_marked(store, term, frame, marks, PixelLimit::DEFAULT).unwrap()
}

/// Whether two coverages split by marks are the same, pixel by pixel and
/// mark by mark.
fn same_marked(drawn: &MarkedCoverages, expected: &MarkedCoverages) -> bool {
    lit(&drawn.rest) == lit(&expected.rest)
        && drawn.marks.len() == expected.marks.len()
        && drawn
            .marks
            .iter()
            .zip(&expected.marks)
            .all(|(drawn, expected)| lit(drawn) == lit(expected))
}

/// Marks of `term`: the subterms `choices` picks, its variables among
/// them, the first given twice.
fn chosen_marks(store: &TermStore, term: TermId, choices: &[u16]) -> Vec<TermId> {
    let parts = subterms(store, term);
    let mut marks: Vec<TermId> =
        choices.iter().map(|&choice| parts[usize::from(choice) % parts.len()]).collect();
    if let Some(&first) = marks.first() {
        marks.push(first);
    }
    marks
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 300, ..ProptestConfig::default() })]

    /// A part with marks inside it, drawn whole by its split, gives every
    /// mark and the rest what going into it part by part gives them:
    /// open and closed marks, variables, nested and shared ones, in both
    /// styles and every kind of framing.
    #[test]
    fn a_part_drawn_whole_by_its_split_gives_each_mark_what_its_parts_give(
        recipe in recipes(),
        alternative in any::<bool>(),
        frame in free_frames(),
        choices in prop::collection::vec(any::<u16>(), 1..7),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = graph(&mut store, &recipe, 1500);
        let marks = chosen_marks(&store, term, &choices);
        let drawn = marked(&store, term, style, frame, &marks);
        let expected = marked_part_by_part(&store, term, style, frame, &marks);
        prop_assert!(same_marked(&drawn, &expected));
    }

    /// Copies of a term with marks inside it, side by side in a narrow,
    /// tall frame: each copy lies in one column over many rows, and is
    /// drawn from its profiles split by marks, exactly as part by part.
    #[test]
    fn a_shared_part_with_marks_inside_over_many_rows_is_drawn_from_its_split_profiles(
        recipe in recipes(),
        doublings in 1_u32..6,
        alternative in any::<bool>(),
        width in 1_u32..6,
        height in 5_u32..400,
        choices in prop::collection::vec(any::<u16>(), 1..7),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let part = graph(&mut store, &recipe, 120);
        let term = doubled_term(&mut store, part, doublings);
        let marks = chosen_marks(&store, part, &choices);
        let framing = Framing::stretch(dimensions(width, height));
        let frame = Layouter::new(style).frame_for(&store, term, framing).unwrap();
        let drawn = marked(&store, term, style, frame, &marks);
        let expected = marked_part_by_part(&store, term, style, frame, &marks);
        prop_assert!(same_marked(&drawn, &expected));
    }
}

/// The steps one frame of `term` with `marks` costs a fresh worker.
fn marked_frame_steps(store: &TermStore, term: TermId, framing: Framing, marks: &[TermId]) -> u64 {
    let mut layouter = Layouter::new(Style::Standard);
    let frame = layouter.frame_for(store, term, framing).unwrap();
    let before = layouter.metrics();
    layouter.frame_coverage_marked(store, term, frame, marks, PixelLimit::DEFAULT).unwrap();
    let after = layouter.metrics();
    (after.frame_steps - before.frame_steps) + (after.subterms_measured - before.subterms_measured)
}

/// A mark that every copy of a doubled term holds, its variable and the
/// copy itself, costs a frame about what no mark does, flat, tall or cut
/// into bands: the parts that hold it are drawn whole by their splits, and
/// not gone into down to each of the copies the tree repeats.
#[test]
fn a_mark_the_tree_repeats_everywhere_costs_a_frame_about_what_no_mark_does() {
    let size = dimensions(64, 48);
    let bands = Framing::bands(size, None, Height::new(1));
    let doublings = 20;
    for (name, floors, framing) in [
        ("flat", 1, Framing::fit(size)),
        ("tall", 300, Framing::stretch(size)),
        ("bands", 1, bands),
    ] {
        let mut store = TermStore::new();
        let x = store.var(Index::new(floors - 1));
        let base = store.abs_many(floors - 1, x);
        let doubled = doubled_term(&mut store, base, doublings);
        let term = store.abs(doubled);
        let (plain, _) = frame_steps(&store, term, framing);
        let marked = marked_frame_steps(&store, term, framing, &[base, x]);
        assert!(marked <= 3 * plain, "{name}: {marked} steps marked, {plain} not");
        assert!(marked < (1 << doublings) / 8, "{name}: {marked} steps for 2^{doublings} copies");
    }
}

/// `λx. x x` at its own size: the abstraction draws its line, on the top
/// row, and its body everything else; a mark inside another takes what
/// lies inside it.
#[test]
fn a_pixel_belongs_to_the_innermost_mark_around_what_draws_it() {
    let mut store = TermStore::new();
    let x = store.var(Index::ZERO);
    let body = store.app(x, x);
    let term = store.abs(body);
    let frame = Frame::actual(dimensions(7, 5));
    let lit_cells =
        |coverages: &Coverages| lit(coverages).iter().filter(|&&cells| cells > 0).count();
    let line: Vec<u128> = (0..35).map(|pixel| u128::from(pixel < 7)).collect();
    for style in Style::ALL {
        let whole = lit(&Layouter::new(style)
            .frame_coverage(&store, term, frame, PixelLimit::DEFAULT)
            .unwrap());
        let split = marked(&store, term, style, frame, &[body]);
        assert_eq!(lit(&split.rest), line, "{style}");
        let below: Vec<u128> = whole.iter().zip(&line).map(|(all, top)| all - top).collect();
        assert_eq!(lit(&split.marks[0]), below, "{style}");
        let nested = marked(&store, term, style, frame, &[term, body]);
        assert_eq!(lit_cells(&nested.rest), 0, "{style}");
        assert_eq!(lit(&nested.marks[0]), line, "{style}");
        assert_eq!(lit(&nested.marks[1]), below, "{style}");
    }
}

/// The coverage of `frame` split by `marks`, each a set of subterms, from
/// a fresh worker.
fn marked_sets(
    store: &TermStore,
    term: TermId,
    style: Style,
    frame: Frame,
    marks: &[&[TermId]],
) -> MarkedCoverages {
    let mut layouter = Layouter::new(style);
    layouter.frame_coverage_marked_sets(store, term, frame, marks, PixelLimit::DEFAULT).unwrap()
}

/// The lit cells of `coverages` added up, pixel by pixel.
fn added_up<'a>(coverages: impl IntoIterator<Item = &'a Coverages>, pixels: usize) -> Vec<u128> {
    coverages.into_iter().fold(vec![0; pixels], |mut sum, coverages| {
        for (sum, cells) in sum.iter_mut().zip(lit(coverages)) {
            *sum += cells;
        }
        sum
    })
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 300, ..ProptestConfig::default() })]

    /// Marks of several subterms each cover what their subterms, marked one
    /// a mark in the same order, cover added up, and leave the rest as
    /// they do: open and closed subterms, nested and shared ones, the same
    /// one twice, in both styles and every kind of framing.
    #[test]
    fn a_mark_of_several_subterms_covers_what_they_cover_marked_one_by_one(
        recipe in recipes(),
        alternative in any::<bool>(),
        frame in free_frames(),
        choices in prop::collection::vec(any::<u16>(), 1..8),
        cuts in prop::collection::vec(any::<bool>(), 8),
    ) {
        let style = style_of(alternative);
        let mut store = TermStore::new();
        let term = graph(&mut store, &recipe, 1500);
        let singles = chosen_marks(&store, term, &choices);
        // The subterms in order, cut into runs where `cuts` says.
        let mut sets: Vec<&[TermId]> = Vec::new();
        let mut start = 0;
        for end in 1..=singles.len() {
            if end == singles.len() || cuts[end] {
                sets.push(&singles[start..end]);
                start = end;
            }
        }
        let one_by_one = marked(&store, term, style, frame, &singles);
        let grouped = marked_sets(&store, term, style, frame, &sets);
        prop_assert_eq!(lit(&grouped.rest), lit(&one_by_one.rest));
        prop_assert_eq!(grouped.marks.len(), sets.len());
        let pixels = lit(&grouped.rest).len();
        let mut first = 0;
        for (set, coverages) in sets.iter().zip(&grouped.marks) {
            let members = &one_by_one.marks[first..first + set.len()];
            prop_assert_eq!(lit(coverages), added_up(members, pixels));
            first += set.len();
        }
    }
}

/// Numerals 1 to 24 side by side, each closed and distinct, marked in
/// three marks of eight: each mark covers what its numerals cover marked
/// one a mark, and the frame costs one walk, about what no mark does,
/// not one for each eight numerals.
#[test]
fn many_subterms_in_a_few_marks_cost_one_walk() {
    let mut store = TermStore::new();
    let numerals: Vec<TermId> = (1..=24).map(|count| church_numeral(&mut store, count)).collect();
    let x = store.var(Index::new(0));
    let row = numerals.iter().fold(x, |row, &numeral| store.app(row, numeral));
    let term = store.abs(row);
    let style = Style::Standard;
    let framing = Framing::stretch(dimensions(96, 24));
    let frame = Layouter::new(style).frame_for(&store, term, framing).unwrap();
    let sets: Vec<&[TermId]> = numerals.chunks(8).collect();
    let grouped = marked_sets(&store, term, style, frame, &sets);
    let pixels = lit(&grouped.rest).len();
    for (index, set) in sets.iter().enumerate() {
        let one_by_one = marked(&store, term, style, frame, set);
        assert_eq!(lit(&grouped.marks[index]), added_up(&one_by_one.marks, pixels));
        // What these eight leave is what the other marks and the rest take.
        let others = grouped.marks.iter().enumerate().filter(|&(other, _)| other != index);
        let others = others.map(|(_, coverages)| coverages).chain([&grouped.rest]);
        assert_eq!(added_up(others, pixels), lit(&one_by_one.rest));
    }
    let (plain, _) = frame_steps(&store, term, framing);
    let mut layouter = Layouter::new(style);
    layouter.frame_coverage_marked_sets(&store, term, frame, &sets, PixelLimit::DEFAULT).unwrap();
    let marked = layouter.metrics().frame_steps + layouter.metrics().subterms_measured;
    assert!(marked <= 3 * plain, "{marked} steps marked in three marks, {plain} not");
}

/// More marks than a frame keeps counts for are refused before anything
/// is drawn.
#[test]
fn more_than_eight_marks_are_refused() {
    let mut store = TermStore::new();
    let term = church_numeral(&mut store, 3);
    let mut layouter = Layouter::new(Style::Standard);
    let frame = Frame::actual(dimensions(8, 8));
    let marks = [term; 9];
    let refused = layouter.frame_coverage_marked(&store, term, frame, &marks, PixelLimit::DEFAULT);
    let refused = refused.unwrap_err();
    let expected = crate::FrameError::TooManyMarks { marks: 9, most: 8 };
    assert!(matches!(refused, crate::Error::Frame(error) if error == expected), "{refused}");
    assert_eq!(layouter.metrics().frame_steps, 0);
    assert!(
        layouter
            .frame_coverage_marked(&store, term, frame, &marks[..8], PixelLimit::DEFAULT)
            .is_ok()
    );
    // Eight marks of any number of subterms each are kept; nine are not.
    let parts = subterms(&store, term);
    let sets: Vec<&[TermId]> = vec![&parts; 9];
    let refused =
        layouter.frame_coverage_marked_sets(&store, term, frame, &sets, PixelLimit::DEFAULT);
    assert!(matches!(refused.unwrap_err(), crate::Error::Frame(error) if error == expected));
    let kept =
        layouter.frame_coverage_marked_sets(&store, term, frame, &sets[..8], PixelLimit::DEFAULT);
    assert_eq!(kept.unwrap().marks.len(), 8);
}
