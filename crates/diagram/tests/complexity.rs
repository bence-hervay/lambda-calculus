//! What each stage costs, counted.
//!
//! The crate claims that every stage is linear in what it reads or writes:
//!
//! | stage     | unit of work                 | claimed                                         |
//! |-----------|------------------------------|-------------------------------------------------|
//! | measuring | a subterm measured           | the distinct subterms the worker had not met    |
//! | placing   | a node placed                | the nodes of the term as a tree                 |
//! | emitting  | a segment handed on          | the segments of the diagram, at least the nodes placed less one |
//! | drawing   | a byte of the bitmap written | at most two a segment and nine for eight lit pixels |
//! | writing   | a byte handed to the file    | the bytes of the file, in pieces of a row or 64 KiB |
//!
//! No test here looks at a clock. Each reads the counts a [`Layouter`]
//! keeps, or counts what a writer is given, on a family of terms whose size
//! doubles, and checks the counts against what the family's shape says they
//! must be, and that they grow as the claim says when the input doubles.
//! The families are the ones that would show a mistake: a deep tower of
//! abstractions, long spines of applications in both directions, a Church
//! numeral, a graph shared so heavily that its tree is exponentially
//! larger, and a small term at the top of a store full of other things.

mod support;

use lambda_diagram::export::{bmp, pbm, png};
use lambda_diagram::{
    ExportOptions, LayoutMetrics, Layouter, PixelLimit, Polarity, Scale, SegmentLimit, Style, draw,
};
use lambda_term::{Index, TermId, TermStore};
use support::{
    CountingWriter, church_numeral, doubled, left_nested, right_nested, tower, unrelated_nodes,
};

/// What one term cost a worker that had met nothing before.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Cost {
    /// Subterms measured to learn the size of the diagram.
    measured: u64,
    /// Nodes placed to produce its segments once.
    placed: u64,
    /// Segments produced.
    segments: u64,
}

/// Lays out `term` with a new worker and reports what that cost, having
/// checked what holds for every term: measuring builds nothing, the list
/// has every segment the counts speak of, and a second layout costs the
/// placement again and nothing else.
fn layout_cost(store: &TermStore, term: TermId, style: Style) -> Cost {
    let mut layouter = Layouter::new(style);
    let extent = layouter.extent(store, term);
    let measured = layouter.metrics().subterms_measured;
    assert_eq!(
        layouter.metrics(),
        LayoutMetrics { subterms_measured: measured, ..Default::default() }
    );
    assert_eq!(layouter.remembered_subterms() as u64, measured);

    let diagram = layouter.layout(store, term, SegmentLimit::UNLIMITED).expect("a picture");
    let once = layouter.metrics();
    assert_eq!(once.subterms_measured, measured, "laying out measures nothing again");
    assert_eq!(once.segments_emitted, diagram.segments().len() as u64);
    assert_eq!(once.segments_emitted, extent.segments);
    assert!(once.nodes_placed <= once.segments_emitted + 1, "{once:?}");
    assert_eq!(once.bitmap_bytes_written, 0);

    drop(layouter.layout(store, term, SegmentLimit::UNLIMITED).expect("a picture"));
    let twice = layouter.metrics();
    assert_eq!(twice.subterms_measured, measured);
    assert_eq!(twice.nodes_placed, 2 * once.nodes_placed);
    assert_eq!(twice.segments_emitted, 2 * once.segments_emitted);

    Cost { measured, placed: once.nodes_placed, segments: once.segments_emitted }
}

/// Checks a family of terms at sizes that double from `smallest`, in both
/// styles: at every size the costs are exactly `expected`, and from one
/// size to the next each cost grows by exactly twice what it grew by the
/// time before, which is what growing in proportion to the size means.
fn assert_costs_grow_with_the_size(
    family: &str,
    smallest: u32,
    build: fn(&mut TermStore, u32) -> TermId,
    expected: fn(Style, u64) -> Cost,
) {
    for style in Style::ALL {
        let costs: Vec<Cost> = (0..6)
            .map(|doubling| {
                let size = smallest << doubling;
                let mut store = TermStore::new();
                let term = build(&mut store, size);
                let cost = layout_cost(&store, term, style);
                assert_eq!(cost, expected(style, u64::from(size)), "{family} of {size}, {style}");
                cost
            })
            .collect();
        for sizes in costs.windows(3) {
            let [small, medium, large] = sizes else { unreachable!("windows of three") };
            let grows_in_proportion = |count: fn(&Cost) -> u64| {
                count(large) - count(medium) == 2 * (count(medium) - count(small))
            };
            assert!(grows_in_proportion(|cost| cost.measured), "{family}, {style}: {sizes:?}");
            assert!(grows_in_proportion(|cost| cost.placed), "{family}, {style}: {sizes:?}");
            assert!(grows_in_proportion(|cost| cost.segments), "{family}, {style}: {sizes:?}");
        }
    }
}

#[test]
fn a_tower_of_abstractions_costs_one_step_a_level() {
    // `n` abstractions and one variable: `n + 1` nodes, each drawn as one
    // segment.
    assert_costs_grow_with_the_size("a tower", 1_000, tower, |_, levels| Cost {
        measured: levels + 1,
        placed: levels + 1,
        segments: levels + 1,
    });
}

#[test]
fn a_spine_of_applications_costs_a_fixed_number_of_steps_an_application() {
    // `λx. x x … x` with `n` applications is one variable, `n` applications
    // and an abstraction as a graph, and `n + 1` variables as a tree. Every
    // application has a link, and in the standard style a lengthened
    // function stem; whether the argument's stem is lengthened too depends
    // on which side the tall part is.
    assert_costs_grow_with_the_size("a left-nested spine", 500, left_nested, |style, n| Cost {
        measured: n + 2,
        placed: 2 * n + 2,
        segments: match style {
            // The line, n + 1 stems, n links, n function extensions and,
            // for every application but the innermost, an argument
            // extension.
            Style::Standard => 4 * n + 1,
            // The line, n links, and both stems of every application
            // lengthened to its link; the stem of a variable itself is
            // nothing, since it would end where it starts.
            Style::Alternative => 3 * n + 1,
        },
    });
    assert_costs_grow_with_the_size("a right-nested spine", 500, right_nested, |style, n| Cost {
        measured: n + 2,
        placed: 2 * n + 2,
        segments: match style {
            // No argument is shorter than its function, a lone variable.
            Style::Standard => 3 * n + 2,
            Style::Alternative => 3 * n + 1,
        },
    });
}

#[test]
fn a_church_numeral_costs_a_fixed_number_of_steps_an_application() {
    // `λf x. f (f (… (f x)))` with `n` applications: two variables, two
    // abstractions and `n` applications as a graph, `n + 1` variables as a
    // tree.
    assert_costs_grow_with_the_size("a Church numeral", 500, church_numeral, |style, n| Cost {
        measured: n + 4,
        placed: 2 * n + 3,
        segments: match style {
            Style::Standard => 3 * n + 3,
            Style::Alternative => 4 * n + 2,
        },
    });
}

#[test]
fn a_shared_graph_is_measured_by_its_nodes_and_placed_by_its_tree() {
    // The 22-node graph of the brief: a variable doubled 20 times under
    // one abstraction. One more doubling is one more node to measure and
    // twice the tree to place.
    for style in Style::ALL {
        let mut previous: Option<Cost> = None;
        for doublings in 8..=20_u32 {
            let mut store = TermStore::new();
            let term = doubled(&mut store, doublings);
            assert_eq!(store.len(), doublings as usize + 2);
            let cost = layout_cost(&store, term, style);
            let variables = 1_u64 << doublings;
            let expected = Cost {
                measured: u64::from(doublings) + 2,
                // 2^k variables, 2^k − 1 applications and the abstraction.
                placed: 2 * variables,
                segments: match style {
                    Style::Standard => 3 * variables - 1,
                    Style::Alternative => 3 * variables - 2,
                },
            };
            assert_eq!(cost, expected, "doubled {doublings} times, {style}");
            if let Some(previous) = previous {
                assert_eq!(cost.measured, previous.measured + 1);
                assert_eq!(cost.placed, 2 * previous.placed);
            }
            previous = Some(cost);
        }
    }
}

#[test]
fn a_shared_graph_too_large_to_place_costs_its_nodes_to_refuse() {
    // Twenty more doublings: a million times the tree, twenty more steps.
    for (doublings, style) in [(40_u32, Style::Standard), (1_000, Style::Alternative)] {
        let mut store = TermStore::new();
        let term = doubled(&mut store, doublings);
        let mut layouter = Layouter::new(style);
        assert!(layouter.layout(&store, term, SegmentLimit::DEFAULT).is_err());
        assert!(layouter.draw(&store, term, PixelLimit::DEFAULT).is_err());
        let measured = u64::from(doublings) + 2;
        assert_eq!(
            layouter.metrics(),
            LayoutMetrics { subterms_measured: measured, ..LayoutMetrics::default() }
        );
        assert_eq!(layouter.remembered_subterms() as u64, measured);
    }
}

/// `λx. x x`, of three nodes a store does not have until it is built.
fn self_application(store: &mut TermStore) -> TermId {
    let variable = store.var(Index::ZERO);
    let pair = store.app(variable, variable);
    store.abs(pair)
}

#[test]
fn a_small_term_costs_the_same_at_the_top_of_a_store_of_a_million_nodes() {
    let mut empty = TermStore::new();
    let alone = self_application(&mut empty);
    let mut crowded = TermStore::new();
    unrelated_nodes(&mut crowded, 1_000_000);
    assert!(crowded.len() >= 1_000_000);
    let before = crowded.len();
    let on_top = self_application(&mut crowded);
    assert_eq!(crowded.len(), before + 3, "the three nodes are new to the store");

    for style in Style::ALL {
        let cost = |store: &TermStore, term: TermId| {
            let mut layouter = Layouter::new(style);
            let extent = layouter.extent(store, term);
            let diagram = layouter.layout(store, term, SegmentLimit::DEFAULT).expect("a picture");
            let bitmap = layouter.draw(store, term, PixelLimit::DEFAULT).expect("a picture");
            (
                extent,
                diagram.segments().len(),
                bitmap,
                layouter.metrics(),
                layouter.remembered_subterms(),
            )
        };
        let (extent, segments, bitmap, metrics, remembered) = cost(&crowded, on_top);
        // Three subterms measured and remembered, four nodes placed, twice.
        assert_eq!(metrics.subterms_measured, 3);
        assert_eq!(remembered, 3);
        assert_eq!(metrics.nodes_placed, 2 * 4);
        assert_eq!(metrics.segments_emitted, 2 * segments as u64);
        // And nothing that tells the two stores apart.
        assert_eq!(cost(&empty, alone), (extent, segments, bitmap, metrics, remembered));
    }
}

#[test]
fn a_worker_that_knows_a_large_term_pays_for_a_new_one_by_its_new_nodes() {
    let mut store = TermStore::new();
    let large = church_numeral(&mut store, 1_000_000);
    let mut layouter = Layouter::new(Style::Standard);
    layouter.extent(&store, large);
    assert_eq!(layouter.metrics().subterms_measured, 1_000_004);

    // The successor of the numeral's body, as one more reduction step
    // might leave it: two new nodes on top of a million known ones.
    let function = store.var(Index::new(1));
    let body = match store.node(large) {
        lambda_term::Node::Abs(inner) => match store.node(inner) {
            lambda_term::Node::Abs(body) => body,
            other => panic!("a numeral has two abstractions, not {other:?}"),
        },
        other => panic!("a numeral has two abstractions, not {other:?}"),
    };
    let longer = store.app(function, body);
    let larger = store.abs_many(2, longer);
    let before = layouter.metrics();
    let extent = layouter.extent(&store, larger);
    assert_eq!(extent.segments, 3 * 1_000_001 + 3);
    assert_eq!(layouter.metrics().subterms_measured - before.subterms_measured, 3);
    assert_eq!(layouter.remembered_subterms(), 1_000_007);
}

#[test]
fn drawing_writes_no_more_bytes_than_its_segments_and_lit_pixels_account_for() {
    type Family = (&'static str, fn(&mut TermStore, u32) -> TermId, u32);
    let families: [Family; 5] = [
        ("a tower", tower, 1_000),
        ("a left-nested spine", left_nested, 250),
        ("a right-nested spine", right_nested, 250),
        ("a Church numeral", church_numeral, 250),
        ("a doubled term", doubled, 9),
    ];
    for style in Style::ALL {
        for (family, build, smallest) in families {
            for step in 0..4 {
                // The doubled term doubles with every step by itself.
                let size =
                    if family == "a doubled term" { smallest + step } else { smallest << step };
                let mut store = TermStore::new();
                let term = build(&mut store, size);
                let mut layouter = Layouter::new(style);
                let bitmap = layouter.draw(&store, term, PixelLimit::DEFAULT).expect("a picture");
                let metrics = layouter.metrics();
                let lit = bitmap.lit_pixel_count();
                // A vertical line writes a byte for each of its pixels; a
                // horizontal line a byte for every eight pixels and at
                // most two more for its ends. Lines of one direction never
                // overlap, so each direction lights no more than `lit`.
                assert!(
                    8 * metrics.bitmap_bytes_written <= 16 * metrics.segments_emitted + 9 * lit,
                    "{family} of {size}, {style}: {metrics:?} for {lit} lit pixels"
                );
                // Every segment lights two pixels or more of its own
                // direction: a diagram never has more segments than pixels.
                assert!(metrics.segments_emitted <= lit);
                assert!(metrics.segments_emitted <= bitmap.dimensions().pixel_count());
                // Drawing directly placed every node once and kept no list.
                assert_eq!(metrics.nodes_placed, layout_cost(&store, term, style).placed);
            }
        }
    }
}

#[test]
fn drawing_a_tower_writes_three_bytes_a_level() {
    // A line of three pixels is one byte, and the stem passes through two
    // rows a level: the picture that is all rows costs its rows, not its
    // rows times anything.
    let mut previous = 0;
    for levels in [1_000_u32, 2_000, 4_000, 8_000, 16_000] {
        let mut store = TermStore::new();
        let term = tower(&mut store, levels);
        let mut layouter = Layouter::new(Style::Standard);
        let bitmap = layouter.draw(&store, term, PixelLimit::DEFAULT).expect("a picture");
        let written = layouter.metrics().bitmap_bytes_written;
        assert_eq!(written, 3 * u64::from(levels));
        assert_eq!(bitmap.as_bytes().len() as u64, 2 * u64::from(levels) + 1);
        assert!(previous == 0 || written == 2 * previous);
        previous = written;
    }
}

#[test]
fn a_file_is_written_once_through_in_pieces_of_a_row_or_a_block() {
    // The most the writers hand on at once: 64 KiB, or one row if a row is
    // longer than half of that.
    const BLOCK: usize = 1 << 16;
    let mut store = TermStore::new();
    // 3 × 8001, 1603 × 805 and 4095 × 23 pixels: all rows, a square of
    // sorts, and all columns.
    let terms =
        [tower(&mut store, 4_000), church_numeral(&mut store, 400), doubled(&mut store, 10)];
    for term in terms {
        let bitmap = draw(&store, term).expect("a picture");
        let (width, height) = (
            u64::from(bitmap.dimensions().width.get()),
            u64::from(bitmap.dimensions().height.get()),
        );
        let mut previous: Option<(u64, u64)> = None;
        for factor in [1_u32, 2, 4, 8, 16] {
            let options = ExportOptions {
                polarity: Polarity::LightOnDark,
                scale: Scale::new(factor).expect("not zero"),
            };
            let (wide, high) = (width * u64::from(factor), height * u64::from(factor));

            let mut portable = CountingWriter::default();
            pbm::write_raw_with(&bitmap, options, &mut portable).expect("a sink");
            let row = wide.div_ceil(8);
            let header = format!("P4\n{wide} {high}\n").len() as u64;
            assert_eq!(portable.bytes, header + row * high);

            let mut windows = CountingWriter::default();
            bmp::write_with(&bitmap, options, &mut windows).expect("a sink");
            let padded_row = wide.div_ceil(32) * 4;
            assert_eq!(windows.bytes, 62 + padded_row * high);

            for (written, row) in [(&portable, row), (&windows, padded_row)] {
                let row = usize::try_from(row).expect("a short row");
                assert!(
                    written.largest_write <= BLOCK.max(row),
                    "{} at once",
                    written.largest_write
                );
                // No more pieces than rows, and no more than blocks that
                // are at least half full, besides the header.
                let data = written.bytes;
                let pieces = high.min(data.div_ceil((BLOCK / 2) as u64) + 1);
                assert!(written.writes <= pieces + 8, "{} writes for {data} bytes", written.writes);
            }

            // A PNG file is compressed, so its size is not known here, but
            // its pieces are: full blocks of 64 KiB and then what is left,
            // with at most one write more for the end of the file.
            for compression in png::Compression::ALL {
                let mut network = CountingWriter::default();
                png::write_with(&bitmap, options, compression, &mut network).expect("a sink");
                assert!(network.bytes < row * high / 8, "{} bytes of PNG", network.bytes);
                let blocks = network.bytes.div_ceil(BLOCK as u64);
                assert!(
                    network.writes == blocks || network.writes == blocks + 1,
                    "{} writes for {} bytes, {compression} at scale {factor}",
                    network.writes,
                    network.bytes
                );
                assert!(network.largest_write <= BLOCK, "{} at once", network.largest_write);
                if factor == 1 {
                    // At their own size all three compress to less than a
                    // block, and are written at once.
                    assert_eq!(network.writes, 1, "{compression}: {} bytes", network.bytes);
                }
            }

            // Twice the scale is four times the pixels: four times the
            // bytes, give or take the padding of the rows and the header.
            if let Some((portable_before, windows_before)) = previous {
                assert!(portable.bytes <= 4 * portable_before);
                assert!(portable.bytes + 2 * high + 16 >= 4 * (portable_before - 16));
                assert!(windows.bytes <= 4 * windows_before);
                assert!(windows.bytes + 8 * high + 248 >= 4 * (windows_before - 62));
            }
            previous = Some((portable.bytes, windows.bytes));
        }
    }
}

#[test]
fn a_png_file_is_written_in_blocks_however_many_rows_it_has() {
    const BLOCK: u64 = 1 << 16;
    let mut store = TermStore::new();
    let written = |bitmap: &lambda_diagram::Bitmap, compression, factor| {
        let options = ExportOptions {
            polarity: Polarity::LightOnDark,
            scale: Scale::new(factor).expect("not zero"),
        };
        let mut counted = CountingWriter::default();
        png::write_with(bitmap, options, compression, &mut counted).expect("a sink");
        counted
    };

    // A tower of 200 001 rows of one byte: one write, not one a row, at
    // either size.
    let term = tower(&mut store, 100_000);
    let tower = draw(&store, term).expect("a picture");
    assert_eq!(tower.dimensions().height.get(), 200_001);
    for compression in png::Compression::ALL {
        for factor in [1, 3] {
            let counted = written(&tower, compression, factor);
            assert_eq!(counted.writes, 1, "{compression} at scale {factor}");
            assert!(counted.bytes < BLOCK);
        }
    }

    // A Church numeral of 16 003 × 8 005 pixels, compressed fast, is more
    // than one block: every write but the last is a full block, and the
    // end of the file can take one write more.
    let term = church_numeral(&mut store, 4_000);
    let numeral = draw(&store, term).expect("a picture");
    assert_eq!(numeral.dimensions().height.get(), 8_005);
    let mut sizes = Vec::new();
    for compression in png::Compression::ALL {
        let counted = written(&numeral, compression, 1);
        let blocks = counted.bytes.div_ceil(BLOCK);
        assert!(
            counted.writes == blocks || counted.writes == blocks + 1,
            "{} writes for {} bytes",
            counted.writes,
            counted.bytes
        );
        assert!(counted.largest_write as u64 <= BLOCK);
        if counted.bytes > BLOCK {
            assert_eq!(counted.largest_write as u64, BLOCK);
        }
        sizes.push(counted.bytes);
    }
    let [fast, small] = sizes[..] else { panic!("two settings") };
    assert!(fast > 2 * BLOCK, "{fast} bytes: no longer a file of several blocks");
    assert!(small < fast);
}
