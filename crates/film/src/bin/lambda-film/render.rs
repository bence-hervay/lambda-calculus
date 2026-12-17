//! `render`: a storyboard drawn into a video through ffmpeg, or some of
//! its frames into PNG files.

use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::Args;
use lambda_film::output::{VideoOptions, VideoWriter, write_png};
use lambda_film::storyboard::{EnlargeOptions, FrameSize, PreviewOptions, Storyboard};
use lambda_film::time::{FrameIndex, FrameRate};
use lambda_film::{Director, DirectorOptions, read};

use crate::failure::Failure;
use crate::models::Models;

/// Draw a storyboard into a video, or some of its frames into PNG files
///
/// The video goes through ffmpeg, which must be on the path. Every frame
/// states what it cost; the first line is the film's frames, size and
/// rate as drawn, and the time it took to set up. `--frames A..B` makes
/// frames A to B − 1 only, having sought frame A past the frames before
/// without drawing them, so that parts of a film render in parallel and
/// are joined after. `--stills` writes the frames listed into the
/// directory OUT as frame-NNNNNN.png, seeking each. `--smaller N` previews
/// the film at a fraction of its size, every size fixed in pixels divided
/// by N exactly, and `--larger N` renders it at a multiple, every such size
/// multiplied by N; `--rate R` draws R frames a second, every time kept in
/// seconds, and frames are counted at the rate drawn.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: for a storyboard with runs, the files they name under the directory of \
                  models: stories.film reads stories260K/stories260K.bin and \
                  stories260K/tok512.bin (docs/models.md).\n\
                  Example: lambda-film render crates/film/storyboards/church-add.film add.mp4"
)]
pub struct Render {
    /// The storyboard
    storyboard: PathBuf,
    /// The video to write, or with --stills the directory of the stills
    out: PathBuf,
    /// Write only these frames, as PNG files into OUT
    #[arg(long, value_name = "N,N,…", value_delimiter = ',', conflicts_with = "frames")]
    stills: Option<Vec<u32>>,
    /// Make only frames A to B − 1 of the video
    #[arg(long, value_name = "A..B", value_parser = frame_range)]
    frames: Option<(u32, u32)>,
    /// Draw the film at its size divided by N
    #[arg(long, value_name = "N", conflicts_with = "larger")]
    smaller: Option<NonZeroU32>,
    /// Draw the film at its size multiplied by N
    #[arg(long, value_name = "N")]
    larger: Option<NonZeroU32>,
    /// Draw R frames a second
    #[arg(long, value_name = "R")]
    rate: Option<NonZeroU32>,
    /// Read each run from its saved copy in DIRECTORY, if the same program
    /// saved it from the same files, and save it there once made
    #[arg(long, value_name = "DIRECTORY")]
    saved_runs: Option<PathBuf>,
    #[command(flatten)]
    models: Models,
}

/// The frames `A..B` written as such.
fn frame_range(text: &str) -> Result<(u32, u32), String> {
    let (first, end) = text.split_once("..").ok_or("not a range of frames A..B")?;
    let frame = |text: &str| text.parse::<u32>().map_err(|_| format!("not a frame: {text}"));
    Ok((frame(first)?, frame(end)?))
}

impl Render {
    /// Draws the frames asked for.
    pub fn run(&self) -> Result<(), Failure> {
        let storyboard = self.storyboard()?;
        let (size, rate) = (storyboard.film.size, storyboard.film.rate);
        let started = Instant::now();
        let models = self.models.directory();
        let options =
            DirectorOptions { saved_runs: self.saved_runs.as_deref(), models: Some(&models) };
        let mut director = Director::new_with(storyboard, options)?;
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
        match &self.stills {
            Some(wanted) => stills(&mut director, wanted, &self.out, size),
            None => self.video(&mut director, (size, rate), started),
        }
    }

    /// The storyboard read, at the size and rate asked for.
    fn storyboard(&self) -> Result<Storyboard, Failure> {
        let path = self.storyboard.display().to_string();
        let text = std::fs::read_to_string(&self.storyboard)
            .map_err(|error| Failure::file(format!("{path}: {error}")))?;
        let mut storyboard =
            read(&text).map_err(|error| Failure::storyboard(&path, &text, &error))?;
        if let Some(factor) = self.larger {
            let options = EnlargeOptions { factor };
            storyboard = storyboard
                .enlarged(options)
                .map_err(|error| Failure::refused(error.to_string()))?;
        }
        if self.smaller.is_some() || self.rate.is_some() {
            let options = PreviewOptions {
                divisor: self.smaller.unwrap_or(NonZeroU32::MIN),
                rate: self.rate.map_or(storyboard.film.rate, FrameRate::new),
            };
            storyboard = storyboard
                .previewed(options)
                .map_err(|error| Failure::refused(error.to_string()))?;
        }
        Ok(storyboard)
    }

    /// Writes the frames asked for, all of them unless `--frames` says
    /// otherwise, into the video.
    fn video(
        &self,
        director: &mut Director,
        (size, rate): (FrameSize, FrameRate),
        started: Instant,
    ) -> Result<(), Failure> {
        let frames = director.frames();
        let (first, end) = self.frames.map_or((0, frames), |(first, end)| (first, end.min(frames)));
        let mut video = VideoWriter::start(&self.out, size, rate, VideoOptions::DEFAULT)?;
        let first = first.min(end);
        let begun = Instant::now();
        director.seek(FrameIndex::new(first))?;
        eprintln!("frame {first} sought in {:.3} s", begun.elapsed().as_secs_f64());
        let mut drawing = 0.0f64;
        for frame in first..end {
            let begun = Instant::now();
            let pixels = director.draw(FrameIndex::new(frame))?;
            drawing += begun.elapsed().as_secs_f64();
            video.write(pixels)?;
        }
        video.finish()?;
        let drawn = end.saturating_sub(first).max(1);
        eprintln!(
            "{}: frames {first}..{end} in {:.1} s, {:.1} ms a frame drawn",
            self.out.display(),
            started.elapsed().as_secs_f64(),
            1000.0 * drawing / f64::from(drawn)
        );
        Ok(())
    }
}

/// Writes the frames `wanted` into `directory`, seeking each.
fn stills(
    director: &mut Director,
    wanted: &[u32],
    directory: &Path,
    size: FrameSize,
) -> Result<(), Failure> {
    std::fs::create_dir_all(directory)
        .map_err(|error| Failure::file(format!("{}: {error}", directory.display())))?;
    let mut wanted = wanted.to_vec();
    wanted.sort_unstable();
    wanted.dedup();
    wanted.retain(|&frame| frame < director.frames());
    for frame in wanted {
        let index = FrameIndex::new(frame);
        let begun = Instant::now();
        director.seek(index)?;
        let sought = begun.elapsed().as_secs_f64();
        let pixels = director.draw(index)?;
        let file = directory.join(format!("frame-{frame:06}.png"));
        write_png(&file, size, pixels)?;
        eprintln!(
            "{}: sought in {sought:.3} s, drawn in {:.3} s",
            file.display(),
            begun.elapsed().as_secs_f64() - sought
        );
    }
    Ok(())
}
