//! A storyboard made smaller and slower to preview a film: every size
//! fixed in pixels divided by one whole number, exactly, and another frame
//! rate, every time kept in seconds, so that each frame of the preview is
//! the frame of the film at its time, drawn at a fraction of its size.

use std::fmt;
use std::num::NonZeroU32;

use super::model::Storyboard;
use crate::time::FrameRate;

/// How a storyboard is made smaller to preview it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PreviewOptions {
    /// What every size fixed in pixels is divided by.
    pub divisor: NonZeroU32,
    /// The frames a second of the preview.
    pub rate: FrameRate,
}

/// A size of a storyboard fixed in pixels that its divisor does not divide.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PreviewError {
    /// What the size is.
    pub what: &'static str,
    /// Its pixels.
    pub pixels: u32,
    /// The divisor.
    pub divisor: u32,
}

impl fmt::Display for PreviewError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} is {} pixels, which {} does not divide into whole pixels",
            self.what, self.pixels, self.divisor
        )
    }
}

impl std::error::Error for PreviewError {}

impl Storyboard {
    /// The storyboard as `options` previews it: the frame's width and
    /// height, the font's scale and the counter's divided by the divisor,
    /// at the preview's rate. Every other size is a part of the frame or of
    /// a layer, and every time is in seconds, so both stay as they are.
    ///
    /// # Errors
    ///
    /// Fails, naming it, on the first size fixed in pixels that the divisor
    /// does not divide.
    pub fn previewed(mut self, options: PreviewOptions) -> Result<Self, PreviewError> {
        let divisor = options.divisor.get();
        let divided = |what: &'static str, pixels: u32| {
            if pixels % divisor == 0 {
                Ok(pixels / divisor)
            } else {
                Err(PreviewError { what, pixels, divisor })
            }
        };
        let film = &mut self.film;
        film.size.width = divided("the frame's width", film.size.width)?;
        film.size.height = divided("the frame's height", film.size.height)?;
        film.text_scale = divided("the font's scale", film.text_scale)?;
        if let Some(counter) = &mut film.counter {
            counter.scale = divided("the counter's scale", counter.scale)?;
        }
        film.rate = options.rate;
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storyboard::read;

    fn options(divisor: u32, rate: u32) -> PreviewOptions {
        PreviewOptions {
            divisor: NonZeroU32::new(divisor).unwrap(),
            rate: FrameRate::new(NonZeroU32::new(rate).unwrap()),
        }
    }

    #[test]
    fn a_preview_divides_every_size_fixed_in_pixels_and_keeps_every_time() {
        let board = read(
            "film 1920x1080 60fps\n    font unscii-8 scale 2\n    counter top-right scale 4\n\
             shot a 2.5s\nlayer a/b\n    source term \"x\"\n    appear at 0.5s fade 0.25s\n",
        )
        .unwrap();
        let preview = board.clone().previewed(options(2, 20)).unwrap();
        assert_eq!((preview.film.size.width, preview.film.size.height), (960, 540));
        assert_eq!(preview.film.text_scale, 1);
        assert_eq!(preview.film.counter.unwrap().scale, 2);
        assert_eq!(preview.film.rate.get(), 20);
        assert_eq!(preview.shots, board.shots);
        assert_eq!(preview.layers, board.layers);
        assert_eq!(preview.length(), board.length());
        // Every size must divide: the font's scale of 2 does not by 4.
        let error = board.clone().previewed(options(4, 20)).unwrap_err();
        assert_eq!(error, PreviewError { what: "the font's scale", pixels: 2, divisor: 4 });
        assert!(error.to_string().contains("the font's scale is 2 pixels"));
        let error = board.previewed(options(7, 20)).unwrap_err();
        assert_eq!(error.what, "the frame's width");
    }
}
