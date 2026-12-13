//! `lambda diagram`.

use lambda_cli::ExitStatus;

use crate::support::{Scratch, lambda, output, refusal, usage_error};

const TWO: &str = "λf x. f (f x)";

/// The standard diagram of Church two, 11 pixels by 9, as a plain PBM.
const TWO_PLAIN_PBM: &str = "P1\n11 9\n\
    00000000000\n10111011111\n00000000000\n10111011101\n10111000001\n\
    10111011111\n10000011111\n10111111111\n10111111111\n";

// The pictures made of characters end every line with its last character
// that is not a space: they are for people, in terminals and documents.

#[test]
fn the_picture_goes_to_standard_output_as_half_blocks() {
    let blocks = "▀█▀▀▀█▀▀▀▀▀\n▀█▀▀▀█▀▀▀█▀\n █   █▀▀▀▀\n █▀▀▀▀\n ▀\n";
    assert_eq!(output(&["diagram", TWO]), blocks);
    assert_eq!(output(&["diagram", "--format", "blocks", TWO]), blocks);
}

#[test]
fn ascii_draws_with_underscores_and_bars() {
    assert_eq!(
        output(&["diagram", "--format", "ascii", TWO]),
        "___________\n_|___|_____\n |   |___|\n |___|\n |\n"
    );
}

#[test]
fn the_alternative_style_links_the_nearest_variables() {
    assert_eq!(
        output(&["diagram", "--style", "alternative", TWO]),
        "▀█▀▀▀█▀▀▀▀▀\n▀█▀▀▀█▀▀▀█▀\n █   █▀▀▀▀\n ▀▀▀▀▀\n"
    );
    assert_eq!(output(&["diagram", "--style", "standard", TWO]), output(&["diagram", TWO]));
}

#[test]
fn plain_pbm_takes_polarity_and_scale() {
    assert_eq!(output(&["diagram", "--format", "plain-pbm", TWO]), TWO_PLAIN_PBM);
    let light = ["diagram", "--format", "plain-pbm", "--polarity", "light-on-dark", TWO];
    assert_eq!(output(&light), TWO_PLAIN_PBM);
    let dark = output(&["diagram", "--format", "plain-pbm", "--polarity", "dark-on-light", TWO]);
    let inverted: String = TWO_PLAIN_PBM
        .lines()
        .enumerate()
        .map(|(number, line)| match number {
            0 | 1 => format!("{line}\n"),
            _ => line.replace('0', "x").replace('1', "0").replace('x', "1") + "\n",
        })
        .collect();
    assert_eq!(dark, inverted);
    let doubled = output(&["diagram", "--format", "plain-pbm", "--scale", "2", TWO]);
    let lines: Vec<&str> = doubled.lines().collect();
    assert_eq!(lines[1], "22 18");
    assert_eq!(lines.len(), 2 + 18);
    assert_eq!(lines[4], "1100111111001111111111", "the second row of the diagram, twice as wide");
    assert_eq!(lines[4], lines[5], "and twice as high");
}

#[test]
fn svg_draws_the_segments() {
    let svg = output(&["diagram", "--format", "svg", TWO]);
    assert!(svg.starts_with(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"11\" height=\"9\" viewBox=\"0 0 11 9\""
    ));
    assert_eq!(svg.matches("<line ").count(), 9, "one line per segment");
    assert!(svg.ends_with("</svg>\n"));
    let scaled =
        output(&["diagram", "--format", "svg", "--scale", "4", "--polarity", "dark-on-light", TWO]);
    assert!(scaled.contains("width=\"44\" height=\"36\""), "{scaled}");
    assert!(scaled.contains("fill=\"#fff\""), "{scaled}");
}

#[test]
fn a_file_is_written_in_the_format_its_name_ends_with() {
    let scratch = Scratch::new("diagram-files");
    for (name, starts_with) in [
        ("two.png", &b"\x89PNG\r\n\x1a\n"[..]),
        ("two.bmp", b"BM"),
        ("two.pbm", b"P4\n11 9\n"),
        ("two.svg", b"<svg "),
        ("two.txt", "▀█▀▀▀█".as_bytes()),
        ("TWO.PNG", b"\x89PNG\r\n\x1a\n"),
    ] {
        let path = scratch.path(name);
        assert_eq!(output(&["diagram", "--output", &path, TWO]), "", "{name}");
        assert!(scratch.read(name).starts_with(starts_with), "{name}");
    }
}

#[test]
fn a_format_that_is_named_wins_over_the_name_of_the_file() {
    let scratch = Scratch::new("diagram-format-wins");
    let path = scratch.path("two.png");
    assert_eq!(output(&["diagram", "-o", &path, "--format", "plain-pbm", TWO]), "");
    assert_eq!(String::from_utf8(scratch.read("two.png")).as_deref(), Ok(TWO_PLAIN_PBM));
    let unnamed = scratch.path("two.picture");
    assert_eq!(
        usage_error(&["diagram", "-o", &unnamed, TWO]),
        format!("error: the name {unnamed} does not say which format to write; add --format\n")
    );
    assert_eq!(output(&["diagram", "-o", &unnamed, "--format", "ascii", TWO]), "");
    assert!(scratch.read("two.picture").starts_with(b"___________\n"));
}

#[test]
fn every_raster_format_goes_to_standard_output_when_asked() {
    for (format, starts_with) in
        [("png", &b"\x89PNG"[..]), ("bmp", b"BM"), ("pbm", b"P4\n"), ("plain-pbm", b"P1\n")]
    {
        let picture = lambda(&["diagram", "--format", format, TWO]);
        assert_eq!(picture.status, ExitStatus::Success, "{format}");
        assert!(picture.output.starts_with(starts_with), "{format}");
    }
}

#[test]
fn the_two_efforts_of_png_compression_draw_the_same_picture() {
    let fast =
        lambda(&["diagram", "--format", "png", "--compression", "fast", "--scale", "8", TWO]);
    let small =
        lambda(&["diagram", "--format", "png", "--compression", "small", "--scale", "8", TWO]);
    let default = lambda(&["diagram", "--format", "png", "--scale", "8", TWO]);
    assert_eq!(fast.status, ExitStatus::Success);
    assert_eq!(small.output, default.output, "small is the default");
    assert!(small.output.len() <= fast.output.len());
    // Both declare the same 88 by 72 pixels in the header.
    assert_eq!(fast.output[..24], small.output[..24]);
    assert_eq!(fast.output[16..24], [0, 0, 0, 88, 0, 0, 0, 72]);
}

#[test]
fn an_option_the_format_cannot_use_is_a_usage_error() {
    assert_eq!(
        usage_error(&["diagram", "--scale", "2", TWO]),
        "error: --scale is not for the format blocks: \
         it is for pbm, plain-pbm, pgm, plain-pgm, bmp, png, svg\n"
    );
    assert_eq!(
        usage_error(&["diagram", "--format", "ascii", "--polarity", "dark-on-light", TWO]),
        "error: --polarity is not for the format ascii: \
         it is for pbm, plain-pbm, pgm, plain-pgm, bmp, png, svg\n"
    );
    assert_eq!(
        usage_error(&["diagram", "--format", "bmp", "--compression", "fast", TWO]),
        "error: --compression is not for the format bmp: it is for png\n"
    );
}

#[test]
fn a_limit_that_would_bound_nothing_is_a_usage_error() {
    // A picture in svg is made of segments and has no bitmap to bound.
    assert_eq!(
        usage_error(&["diagram", "--format", "svg", "--pixel-limit", "1000000", TWO]),
        "error: --pixel-limit is not for the format svg: \
         it is for pbm, plain-pbm, pgm, plain-pgm, bmp, png, blocks, ascii\n"
    );
    // Every other picture is made of pixels, and its segments are never listed.
    for format in ["png", "plain-pbm", "blocks"] {
        assert_eq!(
            usage_error(&["diagram", "--format", format, "--segment-limit", "unlimited", TWO]),
            format!("error: --segment-limit is not for the format {format}: it is for svg\n")
        );
    }
    // The format a file name stands for counts as much as one that is named.
    let scratch = Scratch::new("diagram-limit-for-nothing");
    let path = scratch.path("two.svg");
    let message = usage_error(&["diagram", "-o", &path, "--pixel-limit", "5", TWO]);
    assert!(message.starts_with("error: --pixel-limit is not for the format svg"), "{message}");
    assert!(scratch.files("").is_empty(), "nothing is written for a command line that is wrong");
}

#[test]
fn unknown_values_are_answered_with_those_there_are() {
    let cases = [
        (
            "--format",
            "gif",
            "FORMAT",
            "pbm, plain-pbm, pgm, plain-pgm, bmp, png, svg, blocks, ascii",
        ),
        ("--style", "cubist", "STYLE", "standard, alternative"),
        ("--polarity", "sepia", "POLARITY", "light-on-dark, dark-on-light"),
        ("--compression", "none", "EFFORT", "fast, small"),
    ];
    for (option, value, name, accepted) in cases {
        assert_eq!(
            usage_error(&["diagram", option, value, TWO]),
            format!(
                "error: invalid value '{value}' for '{option} <{name}>'\n  \
                 [possible values: {accepted}]\n\nFor more information, try '--help'.\n"
            )
        );
    }
    assert_eq!(
        usage_error(&["diagram", "--format", "png", "--scale", "0", TWO]),
        "error: invalid value '0' for '--scale <FACTOR>': \"0\" is not a scale: \
         expected a whole number from 1 to 4294967295, or two joined by x, across then down\n\n\
         For more information, try '--help'.\n"
    );
}

#[test]
fn a_bitmap_is_drawn_up_to_the_pixel_limit_and_not_one_pixel_past_it() {
    // 11 by 9 pixels are 99.
    let exactly = ["diagram", "--format", "plain-pbm", "--pixel-limit", "99", TWO];
    assert_eq!(output(&exactly), TWO_PLAIN_PBM);
    assert_eq!(
        refusal(&["diagram", "--pixel-limit", "98", TWO]),
        "error: a bitmap of 11 × 9 pixels, 99 in all, was asked for, more than the limit of 98; \
         --pixel-limit sets the limit\n"
    );
    assert_eq!(
        output(&["diagram", "--format", "plain-pbm", "--pixel-limit", "unlimited", TWO]),
        TWO_PLAIN_PBM
    );
}

#[test]
fn an_svg_is_laid_out_up_to_the_segment_limit_and_not_one_segment_past_it() {
    let exactly = output(&["diagram", "--format", "svg", "--segment-limit", "9", TWO]);
    assert!(exactly.starts_with("<svg "));
    assert_eq!(
        refusal(&["diagram", "--format", "svg", "--segment-limit", "8", TWO]),
        "error: the diagram consists of 9 segments, more than the limit of 8; \
         --segment-limit sets the limit\n"
    );
}

#[test]
fn a_diagram_over_its_limit_leaves_an_existing_file_alone() {
    let scratch = Scratch::new("diagram-refused");
    let path = scratch.write("kept.png", b"kept");
    let refused = lambda(&["diagram", "-o", &path, "--pixel-limit", "10", TWO]);
    assert!(refused.failed(ExitStatus::Refused).contains("--pixel-limit"));
    assert_eq!(scratch.read("kept.png"), b"kept");
}

#[test]
fn a_file_that_cannot_be_written_is_an_output_failure() {
    let scratch = Scratch::new("diagram-unwritable");
    let path = scratch.path("missing/two.png");
    let message = lambda(&["diagram", "-o", &path, TWO]).failed(ExitStatus::InputOutput);
    assert!(message.starts_with(&format!("error: cannot write {path}: ")), "{message}");
}

#[test]
fn the_extent_is_reported_without_drawing() {
    assert_eq!(output(&["diagram", "--extent", TWO]), "width     11\nheight    9\nsegments  9\n");
    assert_eq!(
        output(&["diagram", "--extent", "--json", "--style", "alternative", TWO]),
        "{\n  \"width\": 11,\n  \"height\": 7,\n  \"segments\": 10\n}\n"
    );
}

#[test]
fn the_extent_does_not_mix_with_the_options_of_a_picture() {
    let alone = usage_error(&["diagram", "--json", TWO]);
    assert!(alone.contains("required arguments were not provided:\n  --extent"), "{alone}");
    // Nothing is drawn, so there is nothing for a limit to bound either.
    for option in [
        &["--scale", "2"][..],
        &["--format", "png"],
        &["--output", "two.png"],
        &["--pixel-limit", "1"],
        &["--segment-limit", "unlimited"],
    ] {
        let arguments: Vec<&str> = ["diagram", "--extent"]
            .into_iter()
            .chain(option.iter().copied())
            .chain([TWO])
            .collect();
        let message = usage_error(&arguments);
        assert!(message.contains("'--extent' cannot be used with"), "{message}");
    }
}

#[test]
fn an_open_term_is_drawn_with_its_free_variables() {
    assert_eq!(output(&["diagram", "--free", "x", "x"]), " ▄\n ▀\n");
    assert_eq!(refusal(&["diagram", "x"]), "error: <argument>:1:1: unbound variable `x`\nx\n^\n");
}

// A picture in greys, at the original size or in a frame.

#[test]
fn a_portable_greymap_at_the_original_size_is_the_bitmap_in_greys() {
    let pgm = output(&["diagram", "--format", "plain-pgm", TWO]);
    let pbm = output(&["diagram", "--format", "plain-pbm", TWO]);
    let greys: Vec<&str> = pgm.split_whitespace().skip(4).collect();
    let bits: Vec<char> = pbm.lines().skip(2).flat_map(str::chars).collect();
    assert!(pgm.starts_with("P2\n11 9\n255\n"), "{pgm}");
    assert_eq!(greys.len(), bits.len());
    // With light lines a lit pixel is white, which a PBM file writes as 0.
    for (grey, bit) in greys.iter().zip(&bits) {
        assert_eq!(*grey, if *bit == '0' { "255" } else { "0" });
    }
    let scratch = Scratch::new("diagram-pgm");
    let path = scratch.path("two.pgm");
    lambda(&["diagram", "--output", &path, TWO]).succeeded();
    assert!(scratch.read("two.pgm").starts_with(b"P5\n11 9\n255\n"));
}

#[test]
fn a_frame_fits_a_diagram_far_larger_than_itself() {
    let framed = output(&["diagram", "--format", "plain-pgm", "--frame", "4x3", TWO]);
    assert!(framed.starts_with("P2\n4 3\n255\n"), "{framed}");
    // Church two thousand is thousands of pixels wide.
    let thousands = format!("λf x. {}x{}", "f (".repeat(2_000), ")".repeat(2_000));
    let scratch = Scratch::new("diagram-frame");
    let path = scratch.path("large.png");
    lambda(&["diagram", "--output", &path, "--frame", "64x48", &thousands]).succeeded();
    let file = scratch.read("large.png");
    // A greyscale PNG, 64 pixels wide, eight bits a pixel; fitted, the
    // picture is as wide as the frame and less high.
    assert_eq!(&file[16..20], [0, 0, 0, 64]);
    assert_eq!((file[24], file[25]), (8, 0));
    let stretched = output(&[
        "diagram",
        "--format",
        "plain-pgm",
        "--frame",
        "4x3",
        "--stretch",
        "--rounding",
        "nearest",
        TWO,
    ]);
    assert!(stretched.starts_with("P2\n4 3\n255\n"), "{stretched}");
    let reduced = output(&["diagram", "--format", "plain-pgm", "--ratio", "1/3", TWO]);
    assert!(reduced.starts_with("P2\n4 3\n255\n"), "{reduced}");
}

#[test]
fn the_options_of_a_frame_are_refused_where_they_mean_nothing() {
    assert_eq!(
        usage_error(&["diagram", "--frame", "8x8", TWO]),
        "error: --frame is not for the format blocks: it is for pgm, plain-pgm, png\n"
    );
    assert_eq!(
        usage_error(&["diagram", "--format", "png", "--rounding", "nearest", TWO]),
        "error: --rounding is for a picture drawn into a frame, and the format png is not: \
         add --frame or --ratio, with a format of pgm, plain-pgm, png\n"
    );
    let extent = ["diagram", "--extent", "--rounding", "nearest", TWO];
    assert!(usage_error(&extent).contains("cannot be used with"), "{extent:?}");
    let refused = refusal(&[
        "diagram",
        "--format",
        "pgm",
        "--frame",
        "100x100",
        "--pixel-limit",
        "9999",
        TWO,
    ]);
    assert_eq!(
        refused,
        "error: a frame of 100 × 100 pixels, 10000 in all, was asked for, more than the limit \
         of 9999; --pixel-limit sets the limit\n"
    );
}

/// A balanced tree of 256 applications of the identity: a picture about
/// fifty times wider than high.
fn wide() -> String {
    let mut term = "(λx. x)".to_owned();
    for _ in 0..8 {
        term = format!("({term}) ({term})");
    }
    term
}

/// The number a JSON report gives for `key`.
fn number(report: &str, key: &str) -> u64 {
    let line = report.lines().find(|line| line.contains(&format!("\"{key}\""))).expect(key);
    line.trim().trim_end_matches(',').rsplit(' ').next().unwrap().parse().unwrap()
}

#[test]
fn the_extent_with_a_frame_says_the_frame_the_scale_and_the_bands() {
    // Two is 11 × 9: fitted into 22 × 9 at its own size.
    assert_eq!(
        output(&["diagram", "--extent", "--frame", "22x9", TWO]),
        "width         11\nheight        9\nsegments      9\nframe width   22\n\
         frame height  9\nscale         1\n"
    );
    let stretched = output(&["diagram", "--extent", "--frame", "4x3", "--stretch", TWO]);
    assert!(stretched.ends_with("scale         4/11 × 1/3\n"), "{stretched}");
    let reduced = output(&["diagram", "--extent", "--ratio", "1/3", TWO]);
    assert!(reduced.contains("frame width   4\nframe height  3\nscale         1/3\n"), "{reduced}");
    // A wide picture in bands: they cover its columns and fit the frame.
    let wide = wide();
    let report = output(&["diagram", "--extent", "--json", "--frame", "64x48", "--bands", &wide]);
    let (width, bands) = (number(&report, "width"), number(&report, "bands"));
    let band_width = number(&report, "band_width");
    assert!(bands > 1, "{report}");
    assert!(bands * band_width >= width && (bands - 1) * band_width < width, "{report}");
    assert_eq!((number(&report, "frame_width"), number(&report, "frame_height")), (64, 48));
    // So many bands as asked for.
    let four = output(&["diagram", "--extent", "--json", "--frame", "64x48", "--bands=4", &wide]);
    assert_eq!(number(&four, "bands"), 4, "{four}");
}

#[test]
fn a_picture_in_bands_fills_its_frame_line_by_line() {
    let wide = wide();
    let arguments = ["diagram", "--format", "plain-pgm", "--frame", "64x48", "--bands=4"];
    let framed =
        output(&arguments.into_iter().chain(["--band-gap", "3", &wide]).collect::<Vec<_>>());
    assert!(framed.starts_with("P2\n64 48\n255\n"), "{framed}");
    let greys: Vec<u32> =
        framed.split_whitespace().skip(4).map(|grey| grey.parse().unwrap()).collect();
    // Four runs of rows with something lit, three or more empty rows
    // between two.
    let lit: Vec<bool> = greys.chunks(64).map(|row| row.iter().any(|&grey| grey > 0)).collect();
    let runs = lit.windows(2).filter(|pair| pair[1] && !pair[0]).count() + usize::from(lit[0]);
    assert_eq!(runs, 4, "{lit:?}");
    // The term after --bands is the term, not a count.
    let blocks = output(&["diagram", "--format", "plain-pgm", "--frame", "4x3", "--bands", TWO]);
    assert!(blocks.starts_with("P2\n4 3\n255\n"), "{blocks}");
}

#[test]
fn the_options_of_bands_are_refused_where_they_mean_nothing() {
    let message = usage_error(&["diagram", "--format", "png", "--bands", TWO]);
    assert!(message.contains("--frame <WIDTHxHEIGHT>"), "{message}");
    let message = usage_error(&["diagram", "--frame", "8x8", "--bands", "--stretch", TWO]);
    assert!(message.contains("cannot be used with"), "{message}");
    let message = usage_error(&["diagram", "--frame", "8x8", "--band-gap", "1", TWO]);
    assert!(message.contains("--bands"), "{message}");
    let message = usage_error(&["diagram", "--frame", "8x8", "--bands=0", TWO]);
    assert!(message.contains("\"0\" is not a number of bands"), "{message}");
    assert_eq!(
        refusal(&["diagram", "--format", "pgm", "--frame", "8x8", "--bands=4", TWO]),
        "error: 4 bands were asked for in a frame of 8 × 8 pixels, and it holds at most 3: \
         one row each and 2 between two\n"
    );
}

/// The greys of a plain greymap, row by row.
fn plain_pgm_rows(file: &str) -> Vec<Vec<u32>> {
    let mut words = file.split_whitespace().skip(1);
    let width: usize = words.next().unwrap().parse().unwrap();
    let greys: Vec<u32> = words.skip(2).map(|grey| grey.parse().unwrap()).collect();
    greys.chunks(width).map(<[u32]>::to_vec).collect()
}

#[test]
fn an_anchor_holds_its_corner_of_the_picture_at_that_corner_of_the_frame() {
    // Two is 11 × 9: at its own size in a frame of 22 × 12, which leaves
    // 11 columns and 3 rows.
    let framed = |anchor: &str| {
        let arguments =
            ["diagram", "--format", "plain-pgm", "--frame", "22x12", "--anchor", anchor, TWO];
        plain_pgm_rows(&output(&arguments))
    };
    let top_left = framed("top-left");
    let picture: Vec<Vec<u32>> = top_left[..9].iter().map(|row| row[..11].to_vec()).collect();
    assert!(picture.iter().flatten().any(|&grey| grey > 0));
    for (anchor, (column, row)) in [
        ("top-right", (11, 0)),
        ("bottom-left", (0, 3)),
        ("bottom-right", (11, 3)),
        ("centre", (5, 1)),
    ] {
        let rows = framed(anchor);
        for (y, line) in rows.iter().enumerate() {
            for (x, &grey) in line.iter().enumerate() {
                let inside = (row..row + 9).contains(&y) && (column..column + 11).contains(&x);
                let expected = if inside { picture[y - row][x - column] } else { 0 };
                assert_eq!(grey, expected, "{anchor} at {x}, {y}");
            }
        }
    }
    // Without an anchor, centred.
    let plain = ["diagram", "--format", "plain-pgm", "--frame", "22x12", TWO];
    assert_eq!(plain_pgm_rows(&output(&plain)), framed("centre"));
}

#[test]
fn an_anchor_is_refused_where_it_holds_nothing() {
    assert_eq!(
        usage_error(&["diagram", "--format", "pgm", "--anchor", "top-left", TWO]),
        "error: --anchor places the picture in what it leaves of a frame: add --frame\n"
    );
    let message = usage_error(&["diagram", "--frame", "8x8", "--anchor", "center", TWO]);
    assert!(message.contains("[possible values: top-left, top-right"), "{message}");
}

#[test]
fn a_scale_and_a_ratio_may_differ_across_and_down() {
    // Two is 11 × 9.
    let taller = output(&["diagram", "--format", "plain-pbm", "--scale", "1x3", TWO]);
    let lines: Vec<&str> = taller.lines().collect();
    assert_eq!(lines[1], "11 27");
    let rows: Vec<&str> = TWO_PLAIN_PBM.lines().skip(2).collect();
    let tripled: Vec<&str> = rows.iter().flat_map(|row| [*row; 3]).collect();
    assert_eq!(lines[2..], tripled[..]);
    let reduced = output(&["diagram", "--extent", "--ratio", "1/2x1/3", TWO]);
    assert!(
        reduced.contains("frame width   6\nframe height  3\nscale         1/2 × 1/3\n"),
        "{reduced}"
    );
    // One value is both.
    assert_eq!(
        output(&["diagram", "--extent", "--ratio", "1/3x1/3", TWO]),
        output(&["diagram", "--extent", "--ratio", "1/3", TWO])
    );
}

#[test]
fn an_aspect_draws_a_pixel_taller_than_wide_at_the_largest_scale_that_fits() {
    // Two is eleven by nine. Twice as high as wide, it is eleven parts
    // by eighteen, which fit 44 × 36 twice: two columns and four rows a
    // pixel; twice as wide, four and two.
    let extent = |aspect: &str| {
        output(&["diagram", "--extent", "--frame", "44x36", "--aspect", aspect, TWO])
    };
    assert!(extent("2").ends_with("scale         2 × 4\n"), "{}", extent("2"));
    assert!(extent("1/2").ends_with("scale         4 × 2\n"), "{}", extent("1/2"));
    assert!(extent("1").ends_with("scale         4\n"), "{}", extent("1"));
    let banded = ["diagram", "--extent", "--frame", "44x36", "--bands", "--aspect", "2", TWO];
    assert!(output(&banded).contains("scale         2 × 4\n"), "{}", output(&banded));
}

#[test]
fn a_malformed_scale_ratio_or_aspect_is_refused() {
    let refused = |option: &str, value: &str| {
        usage_error(&["diagram", "--format", "pgm", "--frame", "8x8", option, value, TWO])
    };
    let message = usage_error(&["diagram", "--format", "pbm", "--scale", "2x0", TWO]);
    assert!(message.contains("\"2x0\" is not a scale: expected a whole number"), "{message}");
    let message = usage_error(&["diagram", "--format", "pgm", "--ratio", "1/2x", TWO]);
    assert!(message.contains("\"1/2x\" is not a scale"), "{message}");
    assert!(refused("--aspect", "0").contains("\"0\" is not an aspect"));
    assert!(refused("--aspect", "4294967296").contains("is not an aspect"));
    // An aspect is for a frame whose proportions are kept.
    let without = usage_error(&["diagram", "--format", "pgm", "--aspect", "4", TWO]);
    assert!(without.contains("--frame <WIDTHxHEIGHT>"), "{without}");
    let stretched =
        ["diagram", "--format", "pgm", "--frame", "8x8", "--stretch", "--aspect", "4", TWO];
    assert!(usage_error(&stretched).contains("cannot be used with"));
}
