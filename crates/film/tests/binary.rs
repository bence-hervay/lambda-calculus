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
use lambda_emulate::llama2c::{Piece, Pieces, StoredRotary, write_checkpoint, write_tokenizer};
use lambda_emulate::model::{
    Classifier, Constants, FloatMatrix, FloatModel, FloatWeights, LayerWeights, Shape, Sizes,
};
use lambda_emulate::sampling::SplitMix64;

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

/// One layer of width eight, two heads sharing a key-value head, eight
/// positions, 265 tokens, its weights drawn from a fixed seed.
fn model() -> FloatModel {
    let vocabulary = 265;
    let sizes = Sizes {
        width: 8,
        hidden: 12,
        layers: 1,
        heads: 2,
        key_value_heads: 1,
        vocabulary,
        context: 8,
    };
    let shape = Shape::new(sizes).expect("sizes that fit");
    let mut generator = SplitMix64::new(7);
    let mut draw = |rows: usize, columns: usize| {
        let entries =
            (0..rows * columns).map(|_| (generator.next_unit() * 2.0 - 1.0) as f32 / 2.0).collect();
        FloatMatrix::new(rows, columns, entries).expect("rows × columns entries")
    };
    let layer = LayerWeights {
        attention_norm: vec![1.0; 8],
        query: draw(8, 8),
        key: draw(4, 8),
        value: draw(4, 8),
        output: draw(8, 8),
        feed_forward_norm: vec![1.0; 8],
        gate: draw(12, 8),
        up: draw(12, 8),
        down: draw(8, 12),
    };
    let weights = FloatWeights {
        embedding: draw(vocabulary, 8),
        layers: vec![layer],
        final_norm: vec![1.0; 8],
        classifier: Classifier::Tied,
    };
    FloatModel::new(shape, Constants::LLAMA, weights).expect("weights of the shape's sizes")
}

/// llama2.c's three specials, its 256 bytes, then a space, `a`, `b`,
/// ` a`, `ab` and ` ab` as tokens 259 to 264.
fn pieces() -> Pieces {
    let piece = |bytes: &[u8], score| Piece { bytes: bytes.to_vec(), score };
    let mut all = vec![piece(b"<unk>", 0.0), piece(b"\n<s>\n", 0.0), piece(b"\n</s>\n", 0.0)];
    all.extend((0..=u8::MAX).map(|byte| piece(format!("<0x{byte:02X}>").as_bytes(), 0.0)));
    let texts = [(" ", -1.0), ("a", -2.0), ("b", -3.0), (" a", -0.5), ("ab", -0.7), (" ab", -0.6)];
    all.extend(texts.iter().map(|&(text, score)| piece(text.as_bytes(), score)));
    Pieces::new(all, 8).expect("pieces of one to eight bytes")
}

/// The tiny model's checkpoint and tokenizer, in llama2.c's formats, as
/// `tiny/model.bin` and `tiny/tokenizer.bin` of `models`.
fn tiny_model(models: &Path) {
    let (pairs, positions) = (2, 8);
    let angle =
        |entry: usize| (entry / pairs) as f32 / 10_000_f32.powf((entry % pairs) as f32 / 2.0);
    let cosines = (0..pairs * positions).map(|entry| angle(entry).cos()).collect();
    let sines = (0..pairs * positions).map(|entry| angle(entry).sin()).collect();
    let rotary = StoredRotary::new(pairs, cosines, sines).expect("whole rows");
    let mut checkpoint = Vec::new();
    write_checkpoint(&model(), &rotary, &mut checkpoint).expect("a model the format holds");
    let mut tokenizer = Vec::new();
    write_tokenizer(&pieces(), &mut tokenizer).expect("pieces the format holds");
    let directory = models.join("tiny");
    std::fs::create_dir_all(&directory).expect("a directory of models can be created");
    std::fs::write(directory.join("model.bin"), checkpoint).expect("the checkpoint is written");
    std::fs::write(directory.join("tokenizer.bin"), tokenizer).expect("the tokenizer is written");
}

/// A storyboard whose one run is the tiny model's.
const TINY_RUN: &str = "\
film 64x36 10fps
run tiny
    model      tiny/model.bin
    tokenizer  tiny/tokenizer.bin
    prompt     \"ab\"
    tokens     2
    window     8,4
    page       8x2
shot a 1s
layer a/run
    source run tiny
";

/// The number before `words` on the line of `output` that ends so, after
/// `at`, if any.
fn number_before(output: &str, at: &str, words: &str) -> Option<u64> {
    output.lines().find_map(|line| line.strip_prefix(at)?.strip_suffix(words)?.parse().ok())
}

#[test]
fn a_run_says_its_beta_steps_and_the_bits_of_its_term_at_the_steps_asked_for() {
    let directory = scratch("run");
    tiny_model(&directory.join("models"));
    storyboard(&directory, TINY_RUN);
    let made = Command::new(env!("CARGO_BIN_EXE_lambda-film"))
        .args(["run", "film.film", "tiny"])
        .env_remove("LAMBDA_MODELS")
        .current_dir(&directory)
        .output()
        .expect("the program runs");
    assert_eq!(status(&made), Some(ExitStatus::Success), "{}", text(&made.stderr));
    let output = text(&made.stdout);
    let total = output
        .lines()
        .find_map(|line| line.split_once(" beta-steps in ")?.0.parse::<u64>().ok())
        .expect("the run's beta-steps");
    let first = number_before(output, "at 0: ", " bits in BLC").expect("the bits at the start");
    assert!(total > 0 && first > 0, "{output}");

    let models = directory.join("models");
    let steps = format!("0,{total}");
    let film = directory.join("film.film");
    let made = run(&["run", path(&film), "tiny", &steps, "--models", path(&models)]);
    assert_eq!(status(&made), Some(ExitStatus::Success), "{}", text(&made.stderr));
    let output = text(&made.stdout);
    assert_eq!(number_before(output, "at 0: ", " bits in BLC"), Some(first), "{output}");
    let last = number_before(output, &format!("at {total}: "), " bits in BLC");
    assert!(last.is_some_and(|bits| bits > 0), "{output}");
    let parted =
        |three: &[u8]| three[1] == b',' && three[0].is_ascii_digit() && three[2].is_ascii_digit();
    assert!(!output.as_bytes().windows(3).any(parted), "numbers without commas: {output}");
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
