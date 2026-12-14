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
    let report = output(&["frames", "--directory", &directory, "(λx. x x) (λy. y)"]);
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
    let arguments = ["frames", "-d", &directory, "--format", "plain-pbm", "(λx. x x) (λy. y)"];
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
fn the_stepper_in_normal_order_reduces_unless_another_engine_is_named() {
    // Shared work shows the difference: the stepper contracts the argument
    // once for every copy of it, the machine once.
    let shared = "(λx. x x) ((λy. y) (λy. y))";
    let scratch = Scratch::new("frames-default-engine");
    let report = |name: &str, engine: &[&str]| {
        let directory = scratch.path(name);
        let arguments: Vec<&str> = ["frames", "-d", &directory, "--format", "ascii"]
            .into_iter()
            .chain(engine.iter().copied())
            .chain([shared])
            .collect();
        output(&arguments).replace(&directory, "<directory>")
    };
    let default = report("default", &[]);
    assert!(default.contains("frames      5\nbeta steps  4\n"), "{default}");
    assert_eq!(default, report("stepper", &["--engine", "stepper"]));
    assert_eq!(default, report("normal", &["-e", "stepper", "-s", "normal-order"]));
    // A strategy alone is a strategy of the stepper.
    assert_eq!(default, report("strategy", &["--strategy", "normal-order"]));
    let machine = report("machine", &["--engine", "machine"]);
    assert!(machine.contains("frames      4\nbeta steps  3\n"), "{machine}");
    // Frame by frame, the default is the trace of the stepper.
    for (number, term) in [
        "(λa. a a) ((λa. a) (λa. a))",
        "(λa. a) (λa. a) ((λa. a) (λa. a))",
        "(λa. a) ((λa. a) (λa. a))",
        "(λa. a) (λa. a)",
        "λa. a",
    ]
    .into_iter()
    .enumerate()
    {
        let frame = String::from_utf8(scratch.read(&format!("default/frame-{number:06}.txt")));
        let diagram = output(&["diagram", "--format", "ascii", term]);
        assert_eq!(frame.as_deref(), Ok(diagram.as_str()), "frame {number}");
    }
}

#[test]
fn the_machine_draws_a_frame_every_so_many_beta_steps() {
    let scratch = Scratch::new("frames-machine");
    let directory = scratch.path("frames");
    let arguments = [
        "frames",
        "--engine",
        "machine",
        "-d",
        &directory,
        "--every",
        "4",
        "--format",
        "plain-pbm",
        TWO_TWO,
    ];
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
    // On the shared canvas a frame is its own picture in the bottom left
    // corner, where the root of its term is.
    let own_last = String::from_utf8(scratch.read("own/frame-000006.pbm")).unwrap();
    let shared_last = String::from_utf8(scratch.read("shared/frame-000006.pbm")).unwrap();
    let (own_width, own_height) = sizes[6];
    assert!(own_height < highest, "the last frame is lower than the canvas");
    let above = (highest - own_height) as usize;
    let shared_rows: Vec<&str> = shared_last.lines().skip(2).collect();
    // In a PBM file a one is black: the background of the default polarity.
    assert!(shared_rows[..above].iter().all(|row| row.bytes().all(|pixel| pixel == b'1')));
    for (own_row, shared_row) in own_last.lines().skip(2).zip(&shared_rows[above..]) {
        assert_eq!(&shared_row[..own_width as usize], own_row);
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
    // The frame that was written stays, and the message says where it is.
    assert!(
        message.ends_with(&format!(
            "more than the limit of 253; --pixel-limit sets the limit; \
             the frame before it was written to {directory} and is kept\n"
        )),
        "{message}"
    );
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
    assert!(
        !std::path::Path::new(&shared).exists(),
        "before any frame is written or the directory made"
    );
}

#[test]
fn a_later_frame_that_is_refused_leaves_the_frames_before_it() {
    let scratch = Scratch::new("frames-kept");
    let directory = scratch.path("frames");
    // Church two applied to itself grows from 9 segments to more than 30.
    let run =
        lambda(&["frames", "-d", &directory, "--format", "svg", "--segment-limit", "30", TWO_TWO]);
    let message = run.failed(ExitStatus::Refused);
    let written = scratch.files("frames");
    assert!(written.len() >= 2, "{written:?}");
    assert!(
        message.starts_with(&format!("error: frame {}: the diagram consists of ", written.len())),
        "{message}"
    );
    assert!(
        message.ends_with(&format!(
            "more than the limit of 30; --segment-limit sets the limit; \
             the {} frames before it were written to {directory} and are kept\n",
            written.len()
        )),
        "{message}"
    );
    for file in written {
        assert!(scratch.read(&format!("frames/{file}")).ends_with(b"</svg>\n"), "{file}");
    }
}

/// The value of the attribute `name` of the `<svg>` element of a file.
fn svg_attribute<'file>(file: &'file str, name: &str) -> &'file str {
    let start = file.find(&format!(" {name}=\"")).expect("the attribute is there") + name.len() + 3;
    &file[start..start + file[start..].find('"').expect("the value is closed")]
}

#[test]
fn frames_of_the_same_size_share_a_canvas_in_svg_too() {
    let scratch = Scratch::new("frames-svg-canvas");
    let own = scratch.path("own");
    let shared = scratch.path("shared");
    lambda(&["frames", "-d", &own, "--format", "svg", "--scale", "3", TWO_TWO]).succeeded();
    let report = lambda(&[
        "frames",
        "-d",
        &shared,
        "--format",
        "svg",
        "--scale",
        "3",
        "--same-size",
        TWO_TWO,
    ])
    .succeeded();
    let read = |directory: &str, file: &str| {
        String::from_utf8(scratch.read(&format!("{directory}/{file}"))).expect("SVG is text")
    };
    let files = scratch.files("own");
    assert_eq!(files, scratch.files("shared"));
    assert_eq!(files.len(), 7);
    let boxes: Vec<String> =
        files.iter().map(|file| svg_attribute(&read("own", file), "viewBox").to_owned()).collect();
    let side = |index: usize| -> u32 {
        boxes
            .iter()
            .map(|view| {
                view.split(' ').nth(index).expect("four numbers").parse().expect("a number")
            })
            .max()
            .expect("there are frames")
    };
    let (width, height) = (side(2), side(3));
    assert!(boxes.iter().any(|view| *view != format!("0 0 {width} {height}")), "{boxes:?}");
    assert!(report.contains(&format!("width       {width}\nheight      {height}\n")), "{report}");
    for file in &files {
        let (own, shared) = (read("own", file), read("shared", file));
        // Every frame has the canvas of the largest, at the scale asked for.
        assert_eq!(svg_attribute(&shared, "viewBox"), format!("0 0 {width} {height}"), "{file}");
        assert_eq!(svg_attribute(&shared, "width"), (3 * width).to_string(), "{file}");
        assert_eq!(svg_attribute(&shared, "height"), (3 * height).to_string(), "{file}");
        // And on it the lines of its own diagram, moved down to the bottom
        // of the canvas.
        let lines = |file: &str| -> Vec<String> {
            file.lines().filter(|line| line.starts_with("<line ")).map(str::to_owned).collect()
        };
        let own_height: u32 = svg_attribute(&own, "viewBox")
            .split(' ')
            .nth(3)
            .expect("four numbers")
            .parse()
            .expect("a number");
        let below = f64::from(height - own_height);
        let moved: Vec<String> = lines(&own)
            .iter()
            .map(|line| {
                let mut line = line.clone();
                for name in ["y1", "y2"] {
                    let value: f64 = svg_attribute(&line, name).parse().expect("a number");
                    let old = format!(" {name}=\"{value}\"");
                    line = line.replace(&old, &format!(" {name}=\"{}\"", value + below));
                }
                line
            })
            .collect();
        assert_eq!(lines(&shared), moved, "{file}");
        assert!(!lines(&shared).is_empty());
    }
}

#[test]
fn a_run_of_the_specification_that_outgrows_it_draws_the_term_it_had_reached() {
    let scratch = Scratch::new("frames-outgrown");
    let directory = scratch.path("frames");
    let run = lambda(&[
        "frames",
        "-e",
        "specification",
        "-d",
        &directory,
        "--every",
        "200",
        "--format",
        "pbm",
        "(λx. x x x) (λx. x x x)",
    ]);
    assert_eq!(run.status, ExitStatus::Unfinished);
    assert!(run.text().contains("frames      3\nbeta steps  283\noutcome     outgrown\n"));
    assert_eq!(
        run.error,
        "note: the specification stopped after 283 beta-steps: the next term has 2001 nodes, \
         and it is run on at most 2000; the reduction is not finished, and the last frame is \
         the term it had reached\n"
    );
    // The start, the term after 200 beta-steps, and the term it stopped at.
    assert_eq!(scratch.files("frames").len(), 3);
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
    let strategy =
        usage_error(&["frames", "-d", &directory, "-e", "machine", "-s", "call-by-name", TWO_TWO]);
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
    assert_eq!(compression, "error: --compression is not for the format bmp: it is for png\n");
    // The frames are png unless another format is named: no segments to bound.
    let segments = usage_error(&["frames", "-d", &directory, "--segment-limit", "9", TWO_TWO]);
    assert_eq!(segments, "error: --segment-limit is not for the format png: it is for svg\n");
    assert!(
        usage_error(&["frames", "-d", &directory, "--format", "txt", TWO_TWO])
            .contains("possible values")
    );
    assert!(
        !std::path::Path::new(&directory).exists(),
        "nothing is created for a wrong command line"
    );
}

// Frames of a chosen size.

/// The width, the height and the greys of a plain PGM file.
fn plain_pgm(file: &[u8]) -> (u32, u32, Vec<u8>) {
    let text = std::str::from_utf8(file).expect("a plain PGM is text");
    let mut numbers = text.split_whitespace();
    assert_eq!(numbers.next(), Some("P2"));
    let mut number = || numbers.next().expect("a number").parse::<u32>().expect("a number");
    let (width, height, maximum) = (number(), number(), number());
    assert_eq!(maximum, 255);
    let greys: Vec<u8> = numbers.map(|grey| grey.parse().expect("a grey")).collect();
    assert_eq!(greys.len(), (width * height) as usize);
    (width, height, greys)
}

#[test]
fn every_picture_is_drawn_into_a_frame_of_the_size_asked_for() {
    let scratch = Scratch::new("frames-framed");
    let directory = scratch.path("frames");
    let report =
        output(&["frames", "-d", &directory, "--format", "plain-pgm", "--frame", "16x12", TWO_TWO]);
    assert!(report.contains("width       16\nheight      12\n"), "{report}");
    assert!(!report.contains("scale"), "each frame has a scale of its own: {report}");
    let files = scratch.files("frames");
    assert_eq!(files.len(), 7);
    for file in files {
        let (width, height, greys) = plain_pgm(&scratch.read(&format!("frames/{file}")));
        assert_eq!((width, height), (16, 12), "{file}");
        assert!(greys.iter().any(|&grey| grey > 0), "{file}: a line never vanishes");
    }
    // A PNG file in a frame has eight bits a pixel: the colour type is grey
    // and the depth eight.
    let png = scratch.path("png");
    lambda(&["frames", "-d", &png, "--frame", "16x12", TWO_TWO]).succeeded();
    let first = scratch.read("png/frame-000000.png");
    assert_eq!(&first[16..26], [0, 0, 0, 16, 0, 0, 0, 12, 8, 0]);
}

#[test]
fn frames_in_bands_keep_their_bands_for_the_whole_run() {
    let scratch = Scratch::new("frames-bands");
    let fixed = scratch.path("fixed");
    let arguments = ["--format", "plain-pgm", "--frame", "64x48", "--bands=3"];
    let with = |directory: &str, more: &[&str]| -> Vec<String> {
        ["frames", "-d", directory]
            .iter()
            .chain(&arguments)
            .chain(more)
            .chain(&[TWO_TWO])
            .map(|argument| (*argument).to_owned())
            .collect()
    };
    let run =
        |arguments: Vec<String>| output(&arguments.iter().map(String::as_str).collect::<Vec<_>>());
    let report = run(with(&fixed, &["--same-size"]));
    assert!(report.contains("bands       3\n"), "{report}");
    assert!(report.contains("band width  "), "{report}");
    for file in scratch.files("fixed") {
        let (width, height, greys) = plain_pgm(&scratch.read(&format!("fixed/{file}")));
        assert_eq!((width, height), (64, 48), "{file}");
        assert!(greys.iter().any(|&grey| grey > 0), "{file}");
    }
    // Without --same-size each picture is cut on its own: the run has no
    // bands to report.
    let own = scratch.path("own");
    let report = run(with(&own, &[]));
    assert!(!report.lines().any(|line| line.starts_with("band")), "{report}");
}

#[test]
fn frames_of_the_same_size_keep_one_scale_for_the_whole_run() {
    let scratch = Scratch::new("frames-fixed-scale");
    let fixed = scratch.path("fixed");
    let report = output(&[
        "frames",
        "-d",
        &fixed,
        "--format",
        "plain-pgm",
        "--frame",
        "40x40",
        "--same-size",
        "--json",
        TWO_TWO,
    ]);
    // The canvas of the run is the widest and the highest diagram, and
    // the largest whole scale that fits it into 40 × 40 is kept for every
    // frame.
    let canvas = scratch.path("canvas");
    let pictures = output(&[
        "frames",
        "-d",
        &canvas,
        "--format",
        "plain-pbm",
        "--same-size",
        "--json",
        TWO_TWO,
    ]);
    let number = |report: &str, key: &str| -> u32 {
        let line = report.lines().find(|line| line.contains(key)).expect(key);
        line.trim().trim_end_matches(',').rsplit(' ').next().unwrap().parse().unwrap()
    };
    let (width, height) = (number(&pictures, "\"width\""), number(&pictures, "\"height\""));
    let scale = (40 / width).min(40 / height);
    assert!(scale >= 1, "{width} × {height}");
    assert!(report.contains(&format!("\"scale\": \"{scale}\"")), "{report}");
    for file in scratch.files("fixed") {
        let (frame_width, frame_height, _) = plain_pgm(&scratch.read(&format!("fixed/{file}")));
        assert_eq!((frame_width, frame_height), (40, 40), "{file}");
    }
}

#[test]
fn frames_spread_evenly_are_counted_or_stated() {
    let scratch = Scratch::new("frames-evenly");
    let counted = scratch.path("counted");
    let report = output(&["frames", "-d", &counted, "--format", "ascii", "--frames", "3", TWO_TWO]);
    assert!(report.contains("frames      3\nbeta steps  6\n"), "{report}");
    // The frames are the start, the term after three steps and the end.
    let every = scratch.path("every");
    output(&["frames", "-d", &every, "--format", "ascii", TWO_TWO]);
    for (number, step) in [(0, 0), (1, 3), (2, 6)] {
        assert_eq!(
            scratch.read(&format!("counted/frame-{number:06}.txt")),
            scratch.read(&format!("every/frame-{step:06}.txt"))
        );
    }
    let stated = scratch.path("stated");
    let arguments = ["frames", "-d", &stated, "--format", "ascii", "--frames", "3", TWO_TWO];
    let stated_arguments: Vec<&str> = arguments.iter().copied().chain(["--total", "6"]).collect();
    assert_eq!(output(&stated_arguments), report.replace(&counted, &stated));

    let wrong = scratch.path("wrong");
    let error = usage_error(&[
        "frames", "-d", &wrong, "--format", "ascii", "--frames", "3", "--total", "9", TWO_TWO,
    ]);
    assert_eq!(
        error,
        "error: the reduction finished after 6 beta-steps, and 9 were stated, over which the \
         looks were spaced; state 6, or nothing to have them counted\n"
    );
    // The frames are written as the run reaches them, and the total is
    // known to be wrong only at its end.
    assert!(std::path::Path::new(&wrong).join("frame-000000.txt").exists());
}

#[test]
fn frames_at_listed_steps_have_the_first_and_the_last_besides() {
    let scratch = Scratch::new("frames-at");
    let directory = scratch.path("frames");
    let report = output(&["frames", "-d", &directory, "--format", "ascii", "--at", "4,1", TWO_TWO]);
    assert!(report.contains("frames      4\nbeta steps  6\n"), "{report}");
}

#[test]
fn the_machine_draws_its_shared_form_on_request() {
    let scratch = Scratch::new("frames-shared");
    let directory = scratch.path("frames");
    let arguments = ["frames", "-d", &directory, "--format", "plain-pbm", "--shared-form"];
    let stepper: Vec<&str> = arguments.iter().copied().chain([TWO_TWO]).collect();
    assert_eq!(
        usage_error(&stepper),
        "error: the shared form is a form of the machine's state, and the engine is the \
         stepper, whose states are terms; add `--engine machine`\n"
    );
    let machine: Vec<&str> = arguments.iter().copied().chain(["-e", "machine", TWO_TWO]).collect();
    let report = output(&machine);
    assert!(report.contains("outcome     finished\n"), "{report}");
    // The last frame is the normal form, which has no sharing left.
    let files = scratch.files("frames");
    let last = scratch.read(&format!("frames/{}", files.last().unwrap()));
    let four = output(&["diagram", "--format", "plain-pbm", "λf x. f (f (f (f x)))"]);
    assert_eq!(String::from_utf8(last).unwrap(), four);
    // A limit of no nodes refuses the first shared form after the start.
    let refused = scratch.path("refused");
    let limited = ["frames", "-d", &refused, "-e", "machine", "--shared-form", "--node-limit", "0"];
    let limited: Vec<&str> = limited.iter().copied().chain([TWO_TWO]).collect();
    let run = lambda(&limited);
    assert_eq!(run.status, ExitStatus::Refused, "{}", run.error);
}

/// A closed value computed once and used in four places is written in
/// each by default, and bound once, drawn as variables, with a copy limit
/// below its size; without a limit it is written in each as by default.
#[test]
fn the_shared_form_writes_closed_values_up_to_the_copy_limit() {
    let scratch = Scratch::new("frames-copied");
    let term = "(λx. x x x x) ((λa b. b (λc. c a)) (λd. d))";
    let frames = |name: &str, limit: Option<&str>| {
        let directory = scratch.path(name);
        let mut arguments = vec!["frames", "-d", &directory, "--format", "ascii", "-e", "machine"];
        arguments.extend(["--shared-form", "--every", "1"]);
        if let Some(limit) = limit {
            arguments.extend(["--copy-limit", limit]);
        }
        arguments.push(term);
        output(&arguments);
        let files = scratch.files(name);
        files.iter().map(|file| scratch.read(&format!("{name}/{file}"))).collect::<Vec<_>>()
    };
    let copied = frames("default", None);
    let bound = frames("bound", Some("0"));
    let unlimited = frames("unlimited", Some("unlimited"));
    assert_eq!(copied.len(), bound.len());
    assert_ne!(copied, bound);
    assert_eq!(copied, unlimited);
    // The last frame is the normal form, which has nothing left to bind.
    assert_eq!(copied.last(), bound.last());
}

#[test]
fn the_options_of_a_frame_are_refused_where_they_mean_nothing() {
    let scratch = Scratch::new("frames-refused");
    let directory = scratch.path("frames");
    let with = |options: &[&str]| -> String {
        let arguments: Vec<&str> =
            ["frames", "-d", &directory].iter().copied().chain(options.iter().copied()).collect();
        usage_error(&arguments)
    };
    assert_eq!(
        with(&["--format", "svg", "--frame", "8x8", TWO_TWO]),
        "error: --frame is not for the format svg: it is for pgm, plain-pgm, png\n"
    );
    assert!(with(&["--stretch", TWO_TWO]).contains("--frame <WIDTHxHEIGHT>"));
    assert!(with(&["--frame", "8x8", "--scale", "2", TWO_TWO]).contains("cannot be used with"));
    assert!(with(&["--frame", "8x8", "--ratio", "1/2", TWO_TWO]).contains("cannot be used with"));
    assert!(with(&["--frames", "3", "--at", "2", TWO_TWO]).contains("cannot be used with"));
    assert!(with(&["--frames", "3", "--every", "2", TWO_TWO]).contains("cannot be used with"));
    assert!(with(&["--total", "6", TWO_TWO]).contains("--frames <COUNT>"));
    assert!(with(&["--node-limit", "6", TWO_TWO]).contains("--shared-form"));
    assert!(with(&["--copy-limit", "6", TWO_TWO]).contains("--shared-form"));
    assert!(with(&["--frame", "0x8", TWO_TWO]).contains("is not the size of a frame"));
    assert!(with(&["--frames", "1", TWO_TWO]).contains("is not a number of frames"));
    assert!(!std::path::Path::new(&directory).exists());
}

#[test]
fn frames_on_one_canvas_hold_the_corner_their_anchor_names() {
    let scratch = Scratch::new("frames-anchor");
    let (own, held) = (scratch.path("own"), scratch.path("held"));
    let arguments = ["frames", "-e", "stepper", "--format", "plain-pbm", TWO_TWO];
    let run = |more: &[&str]| {
        let arguments: Vec<&str> = arguments.iter().copied().chain(more.iter().copied()).collect();
        lambda(&arguments).succeeded();
    };
    run(&["-d", &own]);
    run(&["-d", &held, "--same-size", "--anchor", "bottom-right"]);
    let rows = |file: &str| -> Vec<String> {
        let text = String::from_utf8(scratch.read(file)).unwrap();
        text.lines().skip(2).map(str::to_owned).collect()
    };
    for file in scratch.files("own") {
        let (own_rows, held_rows) = (rows(&format!("own/{file}")), rows(&format!("held/{file}")));
        let (width, height) = (own_rows[0].len(), own_rows.len());
        let (canvas_width, canvas_height) = (held_rows[0].len(), held_rows.len());
        // The picture in the bottom right corner, the rest background.
        for (y, row) in held_rows.iter().enumerate() {
            for (x, pixel) in row.bytes().enumerate() {
                let (left, top) = (canvas_width - width, canvas_height - height);
                let expected = match x >= left && y >= top {
                    true => own_rows[y - top].as_bytes()[x - left],
                    false => b'1',
                };
                assert_eq!(pixel, expected, "{file} at {x}, {y}");
            }
        }
    }
}

#[test]
fn an_anchor_is_refused_where_it_holds_nothing_in_a_run() {
    let scratch = Scratch::new("frames-anchor-refused");
    let directory = scratch.path("frames");
    let arguments = ["frames", "-d", &directory, "--anchor", "centre", TWO_TWO];
    assert_eq!(
        usage_error(&arguments),
        "error: --anchor places the picture in a frame, or every picture of a run on one \
         canvas: add --frame or --same-size\n"
    );
    assert!(!std::path::Path::new(&directory).exists());
}

#[test]
fn every_frame_of_a_run_is_held_at_its_bottom_left_unless_told_otherwise() {
    // The root of a term is at the bottom left of its diagram.
    let scratch = Scratch::new("frames-bottom-left");
    let run = |name: &str, more: &[&str]| -> Vec<Vec<u8>> {
        let directory = scratch.path(name);
        let arguments: Vec<&str> = ["frames", "-e", "stepper", "-d", &directory]
            .iter()
            .copied()
            .chain(more.iter().copied())
            .chain([TWO_TWO])
            .collect();
        lambda(&arguments).succeeded();
        scratch.files(name).iter().map(|file| scratch.read(&format!("{name}/{file}"))).collect()
    };
    for (name, options) in [
        ("canvas", &["--format", "plain-pbm", "--same-size"][..]),
        ("framed", &["--format", "plain-pgm", "--frame", "40x30"][..]),
        ("fixed", &["--format", "plain-pgm", "--frame", "40x30", "--same-size"][..]),
        ("bands", &["--format", "plain-pgm", "--frame", "40x30", "--bands=2", "--same-size"][..]),
    ] {
        let default = run(name, options);
        let held = run(&format!("{name}-held"), &[options, &["--anchor", "bottom-left"]].concat());
        let top = run(&format!("{name}-top"), &[options, &["--anchor", "top-left"]].concat());
        assert_eq!(default, held, "{name}");
        assert_ne!(default, top, "{name}");
    }
}
