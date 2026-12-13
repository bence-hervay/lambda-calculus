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
         expected a whole number from 1 to 4294967295\n\nFor more information, try '--help'.\n"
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
    for options in [["--frame", "8x8"], ["--ratio", "1/2"], ["--rounding", "nearest"]] {
        let arguments: Vec<&str> =
            ["diagram", "--extent"].into_iter().chain(options).chain([TWO]).collect();
        assert!(usage_error(&arguments).contains("cannot be used with"), "{options:?}");
    }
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
