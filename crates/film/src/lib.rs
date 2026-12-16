//! Films of reductions.
//!
//! A [storyboard] says what a film shows: shots one after
//! another, each a few layers, each layer a term reduced as far as its
//! schedule says at every frame, looked at by a camera, with parts of it
//! marked in colour and captions written over it. The [`Director`] makes
//! the frames: every picture in them is the Tromp diagram of an actual
//! state of an actual reduction, or one state turning into the next. A
//! step slow enough to watch is a [motion]: one morph, a literal
//! substitution, in which every line moves from its place before the step
//! to its place after it, straight down or across all the way, a whole
//! copy of the argument travelling to each occurrence of its variable and
//! landing on its line, so that its first frame is the diagram before the
//! step and its last the diagram after.
//! Faster steps are mixed or cut. A card introduces a component: an
//! example in words whose parts turn into the parts of its term, kept in
//! their colours through the reduction, and the result in words. A run of
//! a model shows as the term of the whole run, its regions coloured, and
//! as the page it writes, whose screen can unfold from the display that
//! term holds. Colours, captions and the count of beta-steps are drawn on
//! top and change no pixel's place.
//!
//! | module         | holds                                                       |
//! |----------------|-------------------------------------------------------------|
//! | [`storyboard`] | the text a person writes, read and checked                  |
//! | [`time`]       | seconds, frames, easings                                    |
//! | [`colour`]     | sRGB values mixed as they are, hues at full saturation      |
//! | [`schedule`]   | how far a reduction has gone at each frame                  |
//! | [`camera`]     | which part of a picture a layer shows                       |
//! | [`source`]     | the reductions                                              |
//! | [`picture`]    | a term's diagram as labelled runs of pixels                 |
//! | [`motion`]     | a beta-step as one morph of its lines                       |
//! | [`raster`]     | exact areas, layers, text                                   |
//! | [`director`]   | frame after frame                                           |
//! | [`output`]     | ffmpeg and PNG                                              |
//!
//! # Exact averages
//!
//! A pixel of a picture is a unit square, and a frame shows a box of the
//! picture at any scale, a different one across and down. Each run of lit
//! pixels is mapped onto the layer and gives every pixel of the layer the
//! area of it that it covers, in its colour
//! ([`Accumulator::add_rectangle`](raster::Accumulator::add_rectangle)):
//! the box filter of the picture, computed by the film and not left to a
//! scaler, so that a line far thinner than a pixel is a faint line and not
//! a missing one. Lines that move are rectangles at fractional places,
//! added the same way ([`motion::paint`]); where two cross, the share they
//! have in common is taken away once, so a still picture is exactly the
//! union of its lines.
//!
//! # Example
//!
//! ```no_run
//! use lambda_film::director::Director;
//! use lambda_film::output::{VideoOptions, VideoWriter};
//! use lambda_film::storyboard::read;
//! use lambda_film::time::FrameIndex;
//!
//! let text = std::fs::read_to_string("church-add.film")?;
//! let storyboard = read(&text).map_err(|error| error.render(&text))?;
//! let (size, rate) = (storyboard.film.size, storyboard.film.rate);
//! let mut director = Director::new(storyboard)?;
//! let mut video = VideoWriter::start("add.mp4".as_ref(), size, rate, VideoOptions::DEFAULT)?;
//! for frame in 0..director.frames() {
//!     video.write(director.draw(FrameIndex::new(frame))?)?;
//! }
//! video.finish()?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod camera;
pub mod colour;
pub mod director;
pub mod motion;
pub mod output;
pub mod picture;
pub mod raster;
pub mod schedule;
pub mod source;
pub mod storyboard;
pub mod time;

pub use director::{Director, DirectorOptions, FilmError};
pub use storyboard::{Storyboard, StoryboardError, read};
