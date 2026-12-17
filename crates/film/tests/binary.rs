//! The built `lambda-film` program, run as a process on storyboards the
//! tests write: stills drawn, mistakes refused, and the statuses it exits
//! with, which are the `lambda` command's.
//!
//! What a film draws is tested in the crate; these tests are about what
//! only the program has: its command line, its streams and its exit
//! status.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use lambda_cli::ExitStatus;

/// Runs the program Cargo built for this test run, with no directory of
/// models named by the environment.
fn run(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_lambda-film"))
        .args(arguments)
        .env_remove("LAMBDA_MODELS")
        .stdin(Stdio::null())
        .output()
        .expect("the program runs")
}

fn text(bytes: &[u8]) -> &str {
    std::str::from_utf8(bytes).expect("UTF-8")
}

/// The status `output` exited with, as the `lambda` command names it.
fn status(output: &Output) -> Option<ExitStatus> {
    let code = output.status.code()?;
    ExitStatus::ALL.into_iter().find(|status| i32::from(status.code()) == code)
}

/// A directory of its own for one test, empty when the test starts.
fn scratch(name: &str) -> PathBuf {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("binary").join(name);
    if directory.exists() {
        std::fs::remove_dir_all(&directory).expect("an old scratch directory can be removed");
    }
    std::fs::create_dir_all(&directory).expect("a scratch directory can be created");
    directory
}

fn path(path: &Path) -> &str {
    path.to_str().expect("a scratch path in UTF-8")
}

/// A film of two seconds at ten frames a second, of one term stepped
/// each second, its sizes in pixels all even.
const STORYBOARD: &str = "\
film 320x180 10fps
    font unscii-8 scale 2

shot only 2s

layer only/main
    source term \"(λx. x x) (λy. y)\"
    steps  each 1s
";

/// Writes `text` as the storyboard `film.film` of `directory`.
fn storyboard(directory: &Path, text: &str) -> PathBuf {
    let file = directory.join("film.film");
    std::fs::write(&file, text).expect("a storyboard can be written");
    file
}

/// The width and height a PNG file's header gives.
fn png_size(file: &Path) -> (u32, u32) {
    let bytes = std::fs::read(file).expect("the still was written");
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "{}", file.display());
    let number = |at: usize| u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap());
    (number(16), number(20))
}

#[test]
fn stills_are_drawn_at_the_size_asked_for_and_frames_past_the_end_are_left_out() {
    let directory = scratch("stills");
    let film = storyboard(&directory, STORYBOARD);
    let out = directory.join("stills");
    let drawn = run(&["render", path(&film), path(&out), "--stills", "19,0,40"]);
    assert_eq!(status(&drawn), Some(ExitStatus::Success), "{}", text(&drawn.stderr));
    let report = text(&drawn.stderr);
    assert!(report.starts_with("20 frames of 320x180 at 10fps"), "{report}");
    assert_eq!(png_size(&out.join("frame-000000.png")), (320, 180));
    assert_eq!(png_size(&out.join("frame-000019.png")), (320, 180));
    assert!(!out.join("frame-000040.png").exists());

    let smaller = directory.join("smaller");
    let drawn = run(&[
        "render",
        path(&film),
        path(&smaller),
        "--stills",
        "3",
        "--smaller",
        "2",
        "--rate",
        "5",
    ]);
    assert_eq!(status(&drawn), Some(ExitStatus::Success), "{}", text(&drawn.stderr));
    assert!(text(&drawn.stderr).starts_with("10 frames of 160x90 at 5fps"));
    assert_eq!(png_size(&smaller.join("frame-000003.png")), (160, 90));

    let larger = directory.join("larger");
    let drawn = run(&["render", path(&film), path(&larger), "--stills", "0", "--larger", "2"]);
    assert_eq!(status(&drawn), Some(ExitStatus::Success), "{}", text(&drawn.stderr));
    assert_eq!(png_size(&larger.join("frame-000000.png")), (640, 360));
}

#[test]
fn a_film_too_coarse_to_draw_smaller_is_refused() {
    let directory = scratch("coarse");
    let film = storyboard(&directory, STORYBOARD);
    let refused =
        run(&["render", path(&film), path(&directory), "--stills", "0", "--smaller", "4"]);
    assert_eq!(status(&refused), Some(ExitStatus::Refused));
    let message = text(&refused.stderr);
    assert!(message.contains("which 4 does not divide into whole pixels"), "{message}");
}

#[test]
fn a_malformed_storyboard_is_refused_where_its_mistake_is() {
    let directory = scratch("malformed");
    let film = storyboard(&directory, &STORYBOARD.replace("steps", "stpes"));
    let refused = run(&["render", path(&film), path(&directory), "--stills", "0"]);
    assert_eq!(status(&refused), Some(ExitStatus::Refused));
    let message = text(&refused.stderr);
    let first = format!("lambda-film: {}:8:5: a layer has no directive \"stpes\"", path(&film));
    assert_eq!(message.lines().next(), Some(first.as_str()), "{message}");
    assert!(message.contains("stpes  each 1s"), "the line is shown: {message}");
}

#[test]
fn a_missing_storyboard_or_model_exits_with_the_status_of_a_file() {
    let directory = scratch("missing");
    let absent = directory.join("absent.film");
    let missing = run(&["render", path(&absent), path(&directory), "--stills", "0"]);
    assert_eq!(status(&missing), Some(ExitStatus::InputOutput));
    assert!(text(&missing.stderr).contains("absent.film"), "{}", text(&missing.stderr));

    let film = storyboard(
        &directory,
        "film 64x36 10fps\nrun stories\n    model stories260K/stories260K.bin\n    \
         tokenizer stories260K/tok512.bin\nshot a 1s\nlayer a/run\n    source run stories\n",
    );
    let models = directory.join("models");
    for arguments in [
        vec!["render", path(&film), path(&directory), "--stills", "0", "--models", path(&models)],
        vec!["run", path(&film), "stories", "--models", path(&models)],
    ] {
        let missing = run(&arguments);
        assert_eq!(status(&missing), Some(ExitStatus::InputOutput), "{arguments:?}");
        let message = text(&missing.stderr);
        let looked_at = models.join("stories260K/stories260K.bin");
        assert!(message.contains(path(&looked_at)), "{message}");
        assert!(message.contains("--models DIRECTORY"), "{message}");
    }

    let defaulted = Command::new(env!("CARGO_BIN_EXE_lambda-film"))
        .args(["run", path(&film), "stories"])
        .env_remove("LAMBDA_MODELS")
        .current_dir(&directory)
        .output()
        .expect("the program runs");
    assert_eq!(status(&defaulted), Some(ExitStatus::InputOutput));
    let message = text(&defaulted.stderr);
    assert!(message.contains("not at models/stories260K/stories260K.bin"), "{message}");
}

#[test]
fn a_wrong_command_line_is_a_usage_error() {
    let directory = scratch("usage");
    let film = storyboard(&directory, STORYBOARD);
    let out = path(&directory);
    for arguments in [
        vec!["render", path(&film)],
        vec!["render", path(&film), out, "--smaller", "2", "--larger", "2"],
        vec!["render", path(&film), out, "--larger", "0"],
        vec!["render", path(&film), out, "--larger", "-1"],
        vec!["render", path(&film), out, "--rate", "0"],
        vec!["render", path(&film), out, "--frames", "10"],
        vec!["render", path(&film), out, "--frames", "0..10", "--stills", "0"],
        vec!["render", path(&film), out, "--stills", "first"],
        vec!["render", path(&film), out, "--colour", "red"],
        vec!["run", path(&film)],
        vec!["exhibits", "more"],
        vec!["draw"],
    ] {
        let refused = run(&arguments);
        assert_eq!(status(&refused), Some(ExitStatus::Usage), "{arguments:?}");
        assert!(text(&refused.stderr).starts_with("error: "), "{arguments:?}");
    }
}

#[test]
fn each_command_explains_itself_and_ends_with_an_example() {
    let help = run(&["--help"]);
    assert_eq!(status(&help), Some(ExitStatus::Success));
    let help = text(&help.stdout);
    for command in ["render", "run", "exhibits"] {
        assert!(help.contains(command), "{help}");
    }
    assert!(help.contains("Exit status:"), "{help}");
    for (command, needs) in [("render", true), ("run", true), ("exhibits", false)] {
        let help = run(&[command, "--help"]);
        assert_eq!(status(&help), Some(ExitStatus::Success));
        let help = text(&help.stdout);
        let last = help.trim_end().lines().last().unwrap_or_default();
        assert!(last.starts_with(&format!("Example: lambda-film {command}")), "{help}");
        assert_eq!(help.contains("\nNeeds: "), needs, "{help}");
        assert_eq!(help.contains("--models <DIRECTORY>"), needs, "{help}");
    }
}
