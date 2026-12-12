//! `lambda frames`.

use lambda_cli::ExitStatus;

use crate::support::{Scratch, lambda, output, usage_error};

const TWO_TWO: &str = "(λf x. f (f x)) (λf x. f (f x))";

/// The width and the height a plain PBM file declares.
fn plain_pbm_size(file: &[u8]) -> (u32, u32) {
    let text = std::str::from_utf8(file).expect("a plain PBM is text");
    let mut size = text.lines().nth(1).expect("the size follows the magic number").split(' ');
    let mut number = || size.next().expect("two numbers").parse().expect("a number");
    (number(), number())
}

#[test]
fn every_term_of_the_reduction_becomes_a_numbered_picture() {
    let scratch = Scratch::new("frames-stepper");
    let directory = scratch.path("frames");
    let report =
        output(&["frames", "--engine", "stepper", "--directory", &directory, "(λx. x x) (λy. y)"]);
    assert_eq!(
        report,
        format!(
            "directory   {directory}\nformat      png\nframes      3\nbeta steps  2\n\
             outcome     finished\nwidth       11\nheight      7\n"
        )
    );
    let files = scratch.files("frames");
    assert_eq!(files, ["frame-000000.png", "frame-000001.png", "frame-000002.png"]);
    for file in files {
        assert!(scratch.read(&format!("frames/{file}")).starts_with(b"\x89PNG\r\n\x1a\n"));
    }
}

#[test]
fn a_frame_is_the_diagram_of_the_term_at_that_step() {
    let scratch = Scratch::new("frames-are-diagrams");
    let directory = scratch.path("frames");
    let arguments =
        ["frames", "-e", "stepper", "-d", &directory, "--format", "plain-pbm", "(λx. x x) (λy. y)"];
    lambda(&arguments).succeeded();
    // The steps are (λa. a a) (λa. a), then (λa. a) (λa. a), then λa. a.
    for (number, term) in ["(λx. x x) (λy. y)", "(λx. x) (λy. y)", "λx. x"].into_iter().enumerate()
    {
        let frame = String::from_utf8(scratch.read(&format!("frames/frame-{number:06}.pbm")));
        let diagram = output(&["diagram", "--format", "plain-pbm", term]);
        assert_eq!(frame.as_deref(), Ok(diagram.as_str()), "frame {number}");
    }
}

#[test]
fn the_machine_draws_a_frame_every_so_many_beta_steps() {
    let scratch = Scratch::new("frames-machine");
    let directory = scratch.path("frames");
    let arguments = ["frames", "-d", &directory, "--every", "4", "--format", "plain-pbm", TWO_TWO];
    assert_eq!(
        output(&arguments),
        format!(
            "directory   {directory}\nformat      plain-pbm\nframes      3\nbeta steps  5\n\
             outcome     finished\nwidth       23\nheight      17\n"
        )
    );
    // The start, the term after four beta-steps, and the end after five.
    assert_eq!(
        scratch.files("frames"),
        ["frame-000000.pbm", "frame-000001.pbm", "frame-000002.pbm"]
    );
    let last = String::from_utf8(scratch.read("frames/frame-000002.pbm")).unwrap();
    assert_eq!(last, output(&["diagram", "--format", "plain-pbm", "λf x. f (f (f (f x)))"]));
}

#[test]
fn frames_are_written_in_the_format_asked_for() {
    let scratch = Scratch::new("frames-formats");
    for (format, extension, starts_with) in [
        ("png", "png", &b"\x89PNG"[..]),
        ("bmp", "bmp", b"BM"),
        ("pbm", "pbm", b"P4\n"),
        ("svg", "svg", b"<svg "),
        ("blocks", "txt", "▀".as_bytes()),
        ("ascii", "txt", b"_"),
    ] {
        let directory = scratch.path(format);
        lambda(&["frames", "-d", &directory, "--format", format, "(λx. x) (λy. y)"]).succeeded();
        let files = scratch.files(format);
        assert_eq!(
            files,
            [format!("frame-000000.{extension}"), format!("frame-000001.{extension}")]
        );
        for file in files {
            assert!(scratch.read(&format!("{format}/{file}")).starts_with(starts_with), "{format}");
        }
    }
}

#[test]
fn frames_of_the_same_size_share_a_canvas_as_large_as_the_largest() {
    let scratch = Scratch::new("frames-same-size");
    let own = scratch.path("own");
    let shared = scratch.path("shared");
    let arguments = ["frames", "-e", "stepper", "--format", "plain-pbm", TWO_TWO];
    let own_arguments: Vec<&str> = arguments.iter().copied().chain(["-d", &own]).collect();
    let shared_arguments: Vec<&str> =
        arguments.iter().copied().chain(["-d", &shared, "--same-size", "--json"]).collect();
    lambda(&own_arguments).succeeded();
    let report = lambda(&shared_arguments).succeeded();

    let sizes: Vec<(u32, u32)> = scratch
        .files("own")
        .iter()
        .map(|file| plain_pbm_size(&scratch.read(&format!("own/{file}"))))
        .collect();
    assert_eq!(sizes.len(), 7, "six steps of normal order");
    let widest = sizes.iter().map(|size| size.0).max().unwrap();
    let highest = sizes.iter().map(|size| size.1).max().unwrap();
    assert!(sizes.iter().any(|size| *size != (widest, highest)), "the frames differ in size");
    for file in scratch.files("shared") {
        let size = plain_pbm_size(&scratch.read(&format!("shared/{file}")));
        assert_eq!(size, (widest, highest), "{file}");
    }
    assert_eq!(
        report,
        format!(
            "{{\n  \"directory\": \"{shared}\",\n  \"format\": \"plain-pbm\",\n  \"frames\": 7,\n  \
             \"beta_steps\": 6,\n  \"outcome\": \"finished\",\n  \"width\": {widest},\n  \
             \"height\": {highest}\n}}\n"
        )
    );
    // On the shared canvas a frame is its own picture in the top left corner.
    let own_last = String::from_utf8(scratch.read("own/frame-000006.pbm")).unwrap();
    let shared_last = String::from_utf8(scratch.read("shared/frame-000006.pbm")).unwrap();
    let (own_width, _) = sizes[6];
    for (own_row, shared_row) in own_last.lines().skip(2).zip(shared_last.lines().skip(2)) {
        assert_eq!(&shared_row[..own_width as usize], own_row);
        // In a PBM file a one is black: the background of the default polarity.
        assert!(shared_row[own_width as usize..].bytes().all(|pixel| pixel == b'1'));
    }
}

#[test]
fn running_out_of_fuel_keeps_the_frames_and_has_its_status() {
    let scratch = Scratch::new("frames-out-of-fuel");
    let directory = scratch.path("frames");
    let run = lambda(&[
        "frames",
        "-e",
        "stepper",
        "-d",
        &directory,
        "--fuel",
        "3",
        "--format",
        "ascii",
        "(λx. x x) (λx. x x)",
    ]);
    assert_eq!(run.status, ExitStatus::Unfinished);
    assert_eq!(
        run.text(),
        format!(
            "directory   {directory}\nformat      ascii\nframes      4\nbeta steps  3\n\
             outcome     out-of-fuel\nwidth       15\nheight      7\n"
        )
    );
    assert_eq!(
        run.error,
        "note: out of fuel after 3 beta-steps: the reduction is not finished, and the last \
         frame is the term it had reached; --fuel sets the limit\n"
    );
    let files = scratch.files("frames");
    assert_eq!(files.len(), 4);
    assert!(files.iter().all(|file| file.ends_with(".txt")), "{files:?}");
    // Omega reduces to itself: every frame is the same picture.
    assert_eq!(scratch.read("frames/frame-000000.txt"), scratch.read("frames/frame-000003.txt"));
}

#[test]
fn the_default_fuel_bounds_the_number_of_files() {
    let scratch = Scratch::new("frames-default-fuel");
    let directory = scratch.path("frames");
    let run = lambda(&[
        "frames",
        "-d",
        &directory,
        "--every",
        "250",
        "--format",
        "ascii",
        "(λx. x x) (λx. x x)",
    ]);
    assert_eq!(run.status, ExitStatus::Unfinished);
    assert!(run.text().contains("beta steps  1000\n"), "{}", run.text());
    assert_eq!(scratch.files("frames").len(), 5, "the start and every 250 steps up to 1000");
}

#[test]
fn a_frame_over_the_pixel_limit_is_refused_with_its_number() {
    let scratch = Scratch::new("frames-pixel-limit");
    let directory = scratch.path("frames");
    // The first frame has 23 by 11 pixels and fits; the term then grows.
    let run =
        lambda(&["frames", "-e", "stepper", "-d", &directory, "--pixel-limit", "253", TWO_TWO]);
    let message = run.failed(ExitStatus::Refused);
    assert!(message.starts_with("error: frame 1: a bitmap of "), "{message}");
    assert!(message.ends_with("more than the limit of 253; --pixel-limit sets the limit\n"));
    assert_eq!(scratch.files("frames"), ["frame-000000.png"]);

    let shared = scratch.path("shared");
    let run = lambda(&[
        "frames",
        "-e",
        "stepper",
        "-d",
        &shared,
        "--pixel-limit",
        "253",
        "--same-size",
        TWO_TWO,
    ]);
    let message = run.failed(ExitStatus::Refused);
    assert!(message.starts_with("error: a bitmap of "), "the canvas is refused: {message}");
    assert!(scratch.files("shared").is_empty(), "before any frame is written");
}

#[test]
fn a_shared_canvas_is_for_pixels() {
    let scratch = Scratch::new("frames-svg-canvas");
    let directory = scratch.path("frames");
    assert_eq!(
        usage_error(&["frames", "-d", &directory, "--format", "svg", "--same-size", TWO_TWO]),
        "error: --same-size draws on a canvas of pixels, and a picture in svg is as large as \
         its diagram\n"
    );
}

#[test]
fn the_directory_is_required_and_must_be_writable() {
    let missing = usage_error(&["frames", TWO_TWO]);
    assert!(missing.contains("required arguments were not provided:\n  --directory <DIRECTORY>"));
    let scratch = Scratch::new("frames-unwritable");
    let file = scratch.write("a-file", b"");
    let inside = format!("{file}/frames");
    let message = lambda(&["frames", "-d", &inside, TWO_TWO]).failed(ExitStatus::InputOutput);
    assert!(message.starts_with(&format!("error: cannot write {inside}: ")), "{message}");
}

#[test]
fn the_options_of_the_reduction_and_the_picture_are_checked() {
    let scratch = Scratch::new("frames-options");
    let directory = scratch.path("frames");
    let zero = usage_error(&["frames", "-d", &directory, "--every", "0", TWO_TWO]);
    assert!(zero.contains("is not a number of beta-steps of at least 1"), "{zero}");
    let strategy = usage_error(&["frames", "-d", &directory, "-s", "call-by-name", TWO_TWO]);
    assert!(strategy.contains("--strategy call-by-name is for the stepper"), "{strategy}");
    let compression = usage_error(&[
        "frames",
        "-d",
        &directory,
        "--format",
        "bmp",
        "--compression",
        "fast",
        TWO_TWO,
    ]);
    assert_eq!(compression, "error: --compression is for png, and the format is bmp\n");
    assert!(
        usage_error(&["frames", "-d", &directory, "--format", "txt", TWO_TWO])
            .contains("possible values")
    );
    assert!(
        !std::path::Path::new(&directory).exists(),
        "nothing is created for a wrong command line"
    );
}
