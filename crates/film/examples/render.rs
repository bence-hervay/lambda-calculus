//! Renders a storyboard into a video, or some of its frames into PNG
//! files.
//!
//! ```sh
//! cargo run --release -p lambda-film --example render -- crates/film/storyboards/church-add.film add.mp4
//! cargo run --release -p lambda-film --example render -- STORYBOARD OUT.mp4 --frames 300..600
//! cargo run --release -p lambda-film --example render -- STORYBOARD --stills 0,90,180 DIRECTORY
//! cargo run --release -p lambda-film --example render -- STORYBOARD OUT.mp4 --smaller 2 --rate 20
//! cargo run --release -p lambda-film --example render -- STORYBOARD OUT.mp4 --larger 2
//! cargo run --release -p lambda-film --example render -- crates/film/storyboards/stories.film stories.mp4 --models ~/models
//! ```
//!
//! `--frames A..B` makes frames `A` to `B − 1` only, having sought frame
//! `A` past the frames before without drawing them, so that parts of a
//! film render in parallel and are joined after: the shots before `A`'s
//! and the cards of its own are only counted, and the rest gone through.
//! `--stills` writes the frames listed as `frame-NNNNNN.png` into a
//! directory, seeking each. `--smaller N` previews the film at a fraction
//! of its size, every size fixed in pixels divided by `N` exactly, and
//! `--larger N` renders it at a multiple of its size, every such size
//! multiplied by `N`, but not both; `--rate R` at `R` frames a second,
//! every time kept in seconds; frames are counted at the rate drawn.
//! `--saved-runs DIRECTORY` reads each run from its saved copy there, if
//! the same program saved it from the same files, and saves it there once
//! made. `--models DIRECTORY` is where the files a run names by relative
//! paths are, such as `stories260K/stories260K.bin`; without it,
//! `$LAMBDA_MODELS` if it is set, and the current directory if not.
//! Options come in any order after the storyboard, and any other word is
//! refused.
//! Every run states what each frame cost; its first line is the film's
//! frames, size and rate as drawn, and the time it took to set up.

use std::num::NonZeroU32;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use lambda_film::output::{VideoOptions, VideoWriter, write_png};
use lambda_film::source::SourceError;
use lambda_film::storyboard::{EnlargeOptions, FrameSize, PreviewOptions};
use lambda_film::time::{FrameIndex, FrameRate};
use lambda_film::{Director, DirectorOptions, FilmError, read};

const USAGE: &str = "usage: render STORYBOARD (OUT.mp4 [--frames A..B] | --stills N,N,… DIRECTORY) \
                     [--smaller N | --larger N] [--rate R] [--saved-runs DIRECTORY] \
                     [--models DIRECTORY]";

/// The variable that names the directory of models when `--models` does
/// not.
const MODELS_VARIABLE: &str = "LAMBDA_MODELS";

/// What the command line asks for.
struct Request<'a> {
    storyboard: &'a str,
    output: Output<'a>,
    frames: Option<(u32, u32)>,
    size: Size,
    rate: Option<FrameRate>,
    saved_runs: Option<&'a Path>,
    models: Option<&'a Path>,
}

/// What size the film is drawn at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Size {
    /// Its own.
    Own,
    /// Its own divided by so much.
    Smaller(NonZeroU32),
    /// Its own multiplied by so much.
    Larger(NonZeroU32),
}

/// Where the frames go.
#[derive(Debug)]
enum Output<'a> {
    Video(&'a str),
    Stills { list: &'a str, directory: &'a str },
}

fn parse(arguments: &[String]) -> Result<Request<'_>, String> {
    let mut words = arguments.iter().map(String::as_str);
    let storyboard = words.next().ok_or(USAGE)?;
    let (mut video, mut stills, mut frames, mut rate, mut saved_runs, mut models) =
        (None, None, None, None, None, None);
    let mut size = Size::Own;
    let count = |text: &str, what: &str| {
        text.parse::<u32>().map_err(|_| format!("not {what}: {text}\n{USAGE}"))
    };
    while let Some(word) = words.next() {
        let mut value = |what: &str| words.next().ok_or(format!("{word} needs {what}\n{USAGE}"));
        match word {
            "--frames" => {
                let range = value("a range of frames A..B")?;
                let (first, end) = range.split_once("..").ok_or(format!("not a range: {range}"))?;
                frames = Some((count(first, "a frame")?, count(end, "a frame")?));
            }
            "--stills" => {
                let list = value("a list of frames")?;
                let directory = value("a directory")?;
                stills = Some((list, directory));
            }
            "--smaller" | "--larger" => {
                let factor = count(value("a factor")?, "a factor")?;
                let factor =
                    NonZeroU32::new(factor).ok_or(format!("{word} 0 makes nothing\n{USAGE}"))?;
                size = match (size, word) {
                    (Size::Own, "--smaller") => Size::Smaller(factor),
                    (Size::Own, _) => Size::Larger(factor),
                    (Size::Smaller(_) | Size::Larger(_), _) => {
                        return Err(format!("one of --smaller and --larger, once\n{USAGE}"));
                    }
                };
            }
            "--rate" => {
                let frames = count(value("frames a second")?, "frames a second")?;
                let frames = NonZeroU32::new(frames).ok_or("--rate 0 makes nothing")?;
                rate = Some(FrameRate::new(frames));
            }
            "--saved-runs" => saved_runs = Some(Path::new(value("a directory")?)),
            "--models" => models = Some(Path::new(value("a directory")?)),
            option if option.starts_with("--") => {
                return Err(format!("unknown option {option}\n{USAGE}"));
            }
            out if video.is_none() && stills.is_none() => video = Some(out),
            extra => return Err(format!("unexpected {extra}\n{USAGE}")),
        }
    }
    let output = match (video, stills, frames) {
        (Some(out), None, _) => Output::Video(out),
        (None, Some((list, directory)), None) => Output::Stills { list, directory },
        (None, Some(_), Some(_)) => return Err(format!("--frames is for a video\n{USAGE}")),
        (Some(_), Some(_), _) | (None, None, _) => return Err(USAGE.into()),
    };
    Ok(Request { storyboard, output, frames, size, rate, saved_runs, models })
}

fn run(arguments: &[String]) -> Result<(), String> {
    let request = parse(arguments)?;
    let path = request.storyboard;
    let text = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
    let mut storyboard = read(&text).map_err(|error| format!("{path}:{}", error.render(&text)))?;
    if let Size::Larger(factor) = request.size {
        let options = EnlargeOptions { factor };
        storyboard = storyboard.enlarged(options).map_err(|error| error.to_string())?;
    }
    let divisor = match request.size {
        Size::Smaller(divisor) => Some(divisor),
        Size::Own | Size::Larger(_) => None,
    };
    if divisor.is_some() || request.rate.is_some() {
        let options = PreviewOptions {
            divisor: divisor.unwrap_or(NonZeroU32::MIN),
            rate: request.rate.unwrap_or(storyboard.film.rate),
        };
        storyboard = storyboard.previewed(options).map_err(|error| error.to_string())?;
    }
    let (size, rate) = (storyboard.film.size, storyboard.film.rate);
    let started = Instant::now();
    let variable = std::env::var_os(MODELS_VARIABLE).map(std::path::PathBuf::from);
    let models = request.models.or(variable.as_deref());
    let options = DirectorOptions { saved_runs: request.saved_runs, models };
    let mut director = Director::new_with(storyboard, options).map_err(|error| match error {
        FilmError::Source { error: SourceError::MissingFile { .. }, .. } => {
            format!("{error}\n(the directory of models: --models DIRECTORY or ${MODELS_VARIABLE})")
        }
        _ => error.to_string(),
    })?;
    let frames = director.frames();
    eprintln!(
        "{frames} frames of {}x{} at {}; set up in {:.2} s",
        size.width,
        size.height,
        rate,
        started.elapsed().as_secs_f64()
    );
    for run in director.runs() {
        eprintln!("a run: {}", run.saved());
    }
    let out = match request.output {
        Output::Stills { list, directory } => {
            return stills(&mut director, (list, directory), size);
        }
        Output::Video(out) => out,
    };
    let (first, end) = request.frames.map_or((0, frames), |(first, end)| (first, end.min(frames)));
    let mut video = VideoWriter::start(out.as_ref(), size, rate, VideoOptions::DEFAULT)
        .map_err(|error| error.to_string())?;
    let first = first.min(end);
    let begun = Instant::now();
    director.seek(FrameIndex::new(first)).map_err(|error| error.to_string())?;
    eprintln!("frame {first} sought in {:.3} s", begun.elapsed().as_secs_f64());
    let mut drawing = 0.0f64;
    for frame in first..end {
        let index = FrameIndex::new(frame);
        let begun = Instant::now();
        let pixels = director.draw(index).map_err(|error| error.to_string())?;
        drawing += begun.elapsed().as_secs_f64();
        video.write(pixels).map_err(|error| error.to_string())?;
    }
    video.finish().map_err(|error| error.to_string())?;
    let drawn = end.saturating_sub(first).max(1);
    eprintln!(
        "{out}: frames {first}..{end} in {:.1} s, {:.1} ms a frame drawn",
        started.elapsed().as_secs_f64(),
        1000.0 * drawing / f64::from(drawn)
    );
    Ok(())
}

/// Writes the frames `list` names into `directory`, seeking each.
fn stills(
    director: &mut Director,
    (list, directory): (&str, &str),
    size: FrameSize,
) -> Result<(), String> {
    std::fs::create_dir_all(directory).map_err(|error| format!("{directory}: {error}"))?;
    let mut wanted: Vec<u32> = list
        .split(',')
        .map(|frame| frame.parse().map_err(|_| format!("not a frame: {frame}")))
        .collect::<Result<_, _>>()?;
    wanted.sort_unstable();
    wanted.dedup();
    wanted.retain(|&frame| frame < director.frames());
    for frame in wanted {
        let index = FrameIndex::new(frame);
        let begun = Instant::now();
        director.seek(index).map_err(|error| error.to_string())?;
        let sought = begun.elapsed().as_secs_f64();
        let pixels = director.draw(index).map_err(|error| error.to_string())?;
        let file = format!("{directory}/frame-{frame:06}.png");
        write_png(file.as_ref(), size, pixels).map_err(|error| error.to_string())?;
        eprintln!(
            "{file}: sought in {sought:.3} s, drawn in {:.3} s",
            begun.elapsed().as_secs_f64() - sought
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(line: &str) -> Result<Size, String> {
        let arguments: Vec<String> = line.split(' ').map(str::to_owned).collect();
        parse(&arguments).map(|request| request.size)
    }

    #[test]
    fn a_film_is_drawn_smaller_or_larger_by_a_whole_factor_but_not_both() {
        let two = NonZeroU32::new(2).unwrap();
        assert_eq!(parsed("a.film out.mp4"), Ok(Size::Own));
        assert_eq!(parsed("a.film out.mp4 --smaller 2"), Ok(Size::Smaller(two)));
        assert_eq!(parsed("a.film out.mp4 --larger 2 --rate 30"), Ok(Size::Larger(two)));
        for refused in [
            "a.film out.mp4 --larger 0",
            "a.film out.mp4 --smaller 0",
            "a.film out.mp4 --larger -1",
            "a.film out.mp4 --larger",
            "a.film out.mp4 --smaller 2 --larger 2",
            "a.film out.mp4 --larger 2 --larger 3",
        ] {
            assert!(parsed(refused).is_err(), "{refused}");
        }
        assert!(parsed("a.film out.mp4 --larger 0").unwrap_err().starts_with("--larger 0 makes"));
    }
}
