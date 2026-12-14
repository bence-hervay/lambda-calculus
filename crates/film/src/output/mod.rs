//! Where frames go: a video made by ffmpeg, or PNG files.

use std::fmt;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};

use crate::storyboard::FrameSize;
use crate::time::FrameRate;

/// Why frames could not be written.
#[derive(Debug)]
pub enum OutputError {
    /// ffmpeg could not be started.
    Start(io::Error),
    /// A frame could not be handed to ffmpeg.
    Write(io::Error),
    /// ffmpeg failed, with its exit status.
    Encoder(String),
    /// A file could not be written.
    File {
        /// The file.
        path: PathBuf,
        /// Why.
        error: String,
    },
}

impl fmt::Display for OutputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Start(error) => write!(formatter, "ffmpeg could not be started: {error}"),
            Self::Write(error) => {
                write!(formatter, "a frame could not be handed to ffmpeg: {error}")
            }
            Self::Encoder(status) => write!(formatter, "ffmpeg failed: {status}"),
            Self::File { path, error } => write!(formatter, "{}: {error}", path.display()),
        }
    }
}

impl std::error::Error for OutputError {}

/// How a video is encoded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VideoOptions {
    /// x264's constant rate factor: lower is better and larger; 18 is
    /// about what the eye tells from the original.
    pub quality: u8,
}

impl VideoOptions {
    /// H.264 at a rate factor of 16.
    pub const DEFAULT: Self = Self { quality: 16 };
}

impl Default for VideoOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A video being written by ffmpeg, a frame at a time.
#[derive(Debug)]
pub struct VideoWriter {
    child: Child,
    input: BufWriter<ChildStdin>,
    frame_bytes: usize,
}

impl VideoWriter {
    /// Starts ffmpeg writing an H.264 video of frames of `size` at `rate`
    /// to `path`.
    ///
    /// # Errors
    ///
    /// Fails if ffmpeg cannot be started.
    pub fn start(
        path: &Path,
        size: FrameSize,
        rate: FrameRate,
        options: VideoOptions,
    ) -> Result<Self, OutputError> {
        let mut child = Command::new("ffmpeg")
            .args(["-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s"])
            .arg(format!("{}x{}", size.width, size.height))
            .arg("-r")
            .arg(rate.get().to_string())
            .args(["-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf"])
            .arg(options.quality.to_string())
            .args(["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
            .arg(path)
            .stdin(Stdio::piped())
            .spawn()
            .map_err(OutputError::Start)?;
        let input = BufWriter::with_capacity(1 << 20, child.stdin.take().expect("piped"));
        Ok(Self { child, input, frame_bytes: size.pixels() * 3 })
    }

    /// Hands over a frame: its pixels in sRGB, three bytes each, row after
    /// row.
    ///
    /// # Errors
    ///
    /// Fails if ffmpeg does not take it.
    ///
    /// # Panics
    ///
    /// Panics if the frame is not of the video's size.
    pub fn write(&mut self, frame: &[u8]) -> Result<(), OutputError> {
        assert_eq!(frame.len(), self.frame_bytes, "a frame of the video's size");
        self.input.write_all(frame).map_err(OutputError::Write)
    }

    /// Ends the video and waits for ffmpeg to finish it.
    ///
    /// # Errors
    ///
    /// Fails if the last frames cannot be handed over or ffmpeg fails.
    pub fn finish(self) -> Result<(), OutputError> {
        let Self { mut child, input, .. } = self;
        let input = input.into_inner().map_err(|error| OutputError::Write(error.into_error()))?;
        drop(input);
        let status = child.wait().map_err(OutputError::Write)?;
        if status.success() { Ok(()) } else { Err(OutputError::Encoder(status.to_string())) }
    }
}

/// Writes a frame as a PNG file.
///
/// # Errors
///
/// Fails if the file cannot be written.
pub fn write_png(path: &Path, size: FrameSize, frame: &[u8]) -> Result<(), OutputError> {
    let failed = |error: String| OutputError::File { path: path.to_path_buf(), error };
    let file = std::fs::File::create(path).map_err(|error| failed(error.to_string()))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), size.width, size.height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|error| failed(error.to_string()))?;
    writer.write_image_data(frame).map_err(|error| failed(error.to_string()))?;
    writer.finish().map_err(|error| failed(error.to_string()))
}
