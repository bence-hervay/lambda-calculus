//! A storyboard made smaller and slower to preview a film: every size
//! fixed in pixels divided by one whole number, exactly, and another frame
//! rate, every time kept in seconds, so that each frame of the preview is
//! the frame of the film at its time, drawn at a fraction of its size; or
//! made larger, every such size multiplied by one, to render the film at
//! a multiple of its size, its pixel art the same pixel art in larger
//! pixels.

use std::fmt;
use std::num::NonZeroU32;

use super::model::Storyboard;
use super::values::{MOST_FRAME_SIDE, MOST_TEXT_SCALE};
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

/// How a storyboard is made larger to render its film at a multiple of
/// its size.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EnlargeOptions {
    /// What every size fixed in pixels is multiplied by.
    pub factor: NonZeroU32,
}

/// A size of a storyboard fixed in pixels that its factor makes larger
/// than a storyboard may have it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EnlargeError {
    /// What the size is.
    pub what: &'static str,
    /// Its pixels.
    pub pixels: u32,
    /// The factor.
    pub factor: u32,
    /// The most pixels it may have.
    pub most: u32,
}

impl fmt::Display for EnlargeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} is {} pixels, which {} times is more than its most, {}",
            self.what, self.pixels, self.factor, self.most
        )
    }
}

impl std::error::Error for EnlargeError {}

impl Storyboard {
    /// The storyboard as `options` previews it: the frame's width and
    /// height, the font's scale, the counter's and the width of a layer's
    /// frame divided by the divisor, at the preview's rate. Every other size is a part of the frame or of
    /// a layer, and every time is in seconds, so both stay as they are.
    ///
    /// # Errors
    ///
    /// Fails, naming it, on the first size fixed in pixels that the divisor
    /// does not divide.
    pub fn previewed(mut self, options: PreviewOptions) -> Result<Self, PreviewError> {
        let divisor = options.divisor.get();
        let divided = |what: &'static str, pixels: u32| {
            if pixels.is_multiple_of(divisor) {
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
        film.border_width = divided("the width of a layer's frame", film.border_width)?;
        film.rate = options.rate;
        Ok(self)
    }

    /// The storyboard as `options` enlarges it: the frame's width and
    /// height, the font's scale, the counter's and the width of a layer's
    /// frame multiplied by the factor, the same sizes [`previewed`](Self::previewed) divides, at the same
    /// rate. Every other size is a part of the frame or of a layer, and
    /// every time is in seconds, so both stay as they are.
    ///
    /// # Errors
    ///
    /// Fails, naming it, on the first size fixed in pixels that the factor
    /// makes larger than a storyboard may give it: a side of the frame past
    /// 16384 pixels, or a scale past 16.
    pub fn enlarged(mut self, options: EnlargeOptions) -> Result<Self, EnlargeError> {
        let factor = options.factor.get();
        let multiplied = |what: &'static str, pixels: u32, most: u32| {
            pixels.checked_mul(factor).filter(|&larger| larger <= most).ok_or(EnlargeError {
                what,
                pixels,
                factor,
                most,
            })
        };
        let film = &mut self.film;
        film.size.width = multiplied("the frame's width", film.size.width, MOST_FRAME_SIDE)?;
        film.size.height = multiplied("the frame's height", film.size.height, MOST_FRAME_SIDE)?;
        film.text_scale = multiplied("the font's scale", film.text_scale, MOST_TEXT_SCALE)?;
        if let Some(counter) = &mut film.counter {
            counter.scale = multiplied("the counter's scale", counter.scale, MOST_TEXT_SCALE)?;
        }
        film.border_width =
            multiplied("the width of a layer's frame", film.border_width, u32::MAX)?;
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
        assert_eq!(preview.film.border_width, 1);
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

    fn enlarge(factor: u32) -> EnlargeOptions {
        EnlargeOptions { factor: NonZeroU32::new(factor).unwrap() }
    }

    #[test]
    fn an_enlargement_multiplies_every_size_fixed_in_pixels_and_keeps_every_time() {
        let board = read(
            "film 1920x1080 60fps\n    font unscii-8 scale 2\n    counter top-right scale 4\n\
             shot a 2.5s\nlayer a/b\n    source term \"x\"\n    appear at 0.5s fade 0.25s\n",
        )
        .unwrap();
        let larger = board.clone().enlarged(enlarge(2)).unwrap();
        assert_eq!((larger.film.size.width, larger.film.size.height), (3840, 2160));
        assert_eq!(larger.film.text_scale, 4);
        assert_eq!(larger.film.counter.unwrap().scale, 8);
        assert_eq!(larger.film.border_width, 4);
        assert_eq!(larger.film.rate, board.film.rate);
        assert_eq!(larger.shots, board.shots);
        assert_eq!(larger.layers, board.layers);
        assert_eq!(larger.length(), board.length());
        // Made smaller again by the same factor, it is what it was.
        let back = larger.previewed(options(2, 60)).unwrap();
        assert_eq!(back, board);
        // At most as large as a storyboard may say: the counter's scale
        // of 4 is past 16 at 5 times, and the frame past 16384 pixels at 9.
        let error = board.clone().enlarged(enlarge(5)).unwrap_err();
        assert_eq!(
            error,
            EnlargeError { what: "the counter's scale", pixels: 4, factor: 5, most: 16 }
        );
        assert!(error.to_string().contains("the counter's scale is 4 pixels"));
        let error = board.clone().enlarged(enlarge(9)).unwrap_err();
        assert_eq!(error.what, "the frame's width");
        // And where the product would not fit in 32 bits.
        let error = board.enlarged(enlarge(u32::MAX)).unwrap_err();
        assert_eq!((error.what, error.factor), ("the frame's width", u32::MAX));
    }
}
