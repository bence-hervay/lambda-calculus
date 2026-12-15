//! Renders a storyboard into a video, or some of its frames into PNG
//! files.
//!
//! ```sh
//! cargo run --release -p lambda-film --example render -- crates/film/storyboards/church-add.film add.mp4
//! cargo run --release -p lambda-film --example render -- STORYBOARD OUT.mp4 --frames 300..600
//! cargo run --release -p lambda-film --example render -- STORYBOARD --stills 0,90,180 DIRECTORY
//! ```
//!
//! `--frames A..B` makes frames `A` to `B − 1` only, having sought frame
//! `A` past the frames before without drawing them, so that parts of a
//! film render in parallel and are joined after: the shots before `A`'s
//! and the cards of its own are only counted, and the rest gone through.
//! `--stills` writes the frames listed as `frame-NNNNNN.png` into a
//! directory, seeking each.
//! Every run states what each frame cost.

use std::process::ExitCode;
use std::time::Instant;

use lambda_film::output::{VideoOptions, VideoWriter, write_png};
use lambda_film::time::FrameIndex;
use lambda_film::{Director, read};

fn run(arguments: &[String]) -> Result<(), String> {
    let usage = "usage: render STORYBOARD (OUT.mp4 [--frames A..B] | --stills N,N,… DIRECTORY)";
    let path = arguments.first().ok_or(usage)?;
    let text = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
    let storyboard = read(&text).map_err(|error| format!("{path}:{}", error.render(&text)))?;
    let (size, rate) = (storyboard.film.size, storyboard.film.rate);
    let started = Instant::now();
    let mut director = Director::new(storyboard).map_err(|error| error.to_string())?;
    let frames = director.frames();
    eprintln!(
        "{frames} frames of {}x{} at {}; set up in {:.2} s",
        size.width,
        size.height,
        rate,
        started.elapsed().as_secs_f64()
    );
    let rest = &arguments[1..];
    if rest.first().map(String::as_str) == Some("--stills") {
        let list = rest.get(1).ok_or(usage)?;
        let directory = rest.get(2).ok_or(usage)?;
        std::fs::create_dir_all(directory).map_err(|error| format!("{directory}: {error}"))?;
        let mut wanted: Vec<u32> = list
            .split(',')
            .map(|frame| frame.parse().map_err(|_| format!("not a frame: {frame}")))
            .collect::<Result<_, _>>()?;
        wanted.sort_unstable();
        wanted.dedup();
        wanted.retain(|&frame| frame < frames);
        for frame in wanted {
            let index = FrameIndex::new(frame);
            let begun = Instant::now();
            director.seek(index).map_err(|error| error.to_string())?;
            let sought = begun.elapsed().as_secs_f64();
            let pixels = director.draw(index).map_err(|error| error.to_string())?;
            let file = format!("{directory}/frame-{frame:06}.png");
            write_png(file.as_ref(), size, pixels).map_err(|error| error.to_string())?;
            eprintln!(
                "{file}: sought in {sought:.1} s, drawn in {:.1} s",
                begun.elapsed().as_secs_f64() - sought
            );
        }
        return Ok(());
    }
    let out = rest.first().ok_or(usage)?;
    let (first, end) = match rest.get(1).map(String::as_str) {
        Some("--frames") => {
            let range = rest.get(2).ok_or(usage)?;
            let (first, end) = range.split_once("..").ok_or(usage)?;
            let number =
                |text: &str| text.parse::<u32>().map_err(|_| format!("not a frame: {text}"));
            (number(first)?, number(end)?.min(frames))
        }
        Some(other) => return Err(format!("unknown option {other}\n{usage}")),
        None => (0, frames),
    };
    let mut video = VideoWriter::start(out.as_ref(), size, rate, VideoOptions::DEFAULT)
        .map_err(|error| error.to_string())?;
    let first = first.min(end);
    let begun = Instant::now();
    director.seek(FrameIndex::new(first)).map_err(|error| error.to_string())?;
    eprintln!("frame {first} sought in {:.1} s", begun.elapsed().as_secs_f64());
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
