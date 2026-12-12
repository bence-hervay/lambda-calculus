//! A format with the options and the limit it takes.

use crate::bitmap::PixelLimit;
use crate::export::png::Compression;
use crate::export::{BitmapEncoding, ExportOptions, PictureFormat, Polarity};
use crate::geometry::Scale;
use crate::layout::SegmentLimit;

/// How the picture of a term is made and written: a [`PictureFormat`]
/// together with exactly the options and the limit that format takes.
///
/// The formats differ in what they can be told. A portable bitmap has
/// colours and a scale, PNG a compression besides, the forms made of
/// characters neither; a picture made from a bitmap is bounded in pixels
/// and one made from the segments in segments. A rendering holds what its
/// format takes and nothing else, so nothing in it is ever ignored.
///
/// [`of`](Self::of) starts from the defaults of a format. The `with_…`
/// methods replace one setting each, and answer `None` when the format has
/// no such setting: that is how a program that takes the settings from its
/// user finds out that one of them does not apply.
///
/// ```
/// use lambda_diagram::{PictureFormat, Polarity, Rendering, Scale, SegmentLimit};
///
/// let scale = Scale::new(8).expect("not zero");
/// let png = Rendering::of(PictureFormat::Png)
///     .with_scale(scale)
///     .and_then(|rendering| rendering.with_polarity(Polarity::DarkOnLight));
/// assert!(png.is_some());
///
/// // Characters cannot be enlarged, and pixels are not counted in segments.
/// assert_eq!(Rendering::of(PictureFormat::Blocks).with_scale(scale), None);
/// assert_eq!(Rendering::of(PictureFormat::Png).with_segment_limit(SegmentLimit::UNLIMITED), None);
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Rendering {
    /// The term is drawn as a bitmap, which is written in one of the
    /// formats that are made from a bitmap.
    Bitmap {
        /// The format and its options.
        encoding: BitmapEncoding,
        /// The largest bitmap that is built.
        limit: PixelLimit,
    },
    /// The term is laid out, and its segments are written as an SVG image.
    Svg {
        /// Colours, and the nominal scale of the image.
        export: ExportOptions,
        /// The largest diagram that is laid out.
        limit: SegmentLimit,
    },
}

impl Rendering {
    /// `format` with the defaults of its options, within the default of
    /// its limit.
    #[must_use]
    pub const fn of(format: PictureFormat) -> Self {
        match BitmapEncoding::of(format) {
            Some(encoding) => Self::Bitmap { encoding, limit: PixelLimit::DEFAULT },
            None => Self::Svg {
                export: ExportOptions { polarity: Polarity::LightOnDark, scale: Scale::ONE },
                limit: SegmentLimit::DEFAULT,
            },
        }
    }

    /// The format of the picture.
    #[must_use]
    pub const fn format(self) -> PictureFormat {
        match self {
            Self::Bitmap { encoding, .. } => encoding.format(),
            Self::Svg { .. } => PictureFormat::Svg,
        }
    }

    /// The same rendering with the lines in the colour `polarity` says, or
    /// `None` if the format has no colours.
    #[must_use]
    pub fn with_polarity(self, polarity: Polarity) -> Option<Self> {
        self.with_export(|export| ExportOptions { polarity, ..export })
    }

    /// The same rendering with the picture enlarged `scale` times, or
    /// `None` if the format cannot enlarge a picture. For SVG the scale is
    /// the nominal size of the image.
    #[must_use]
    pub fn with_scale(self, scale: Scale) -> Option<Self> {
        self.with_export(|export| ExportOptions { scale, ..export })
    }

    /// The same rendering compressed as `compression` says, or `None` if
    /// the format has no such choice, which is so for all but PNG.
    #[must_use]
    pub fn with_compression(self, compression: Compression) -> Option<Self> {
        match self {
            Self::Bitmap { encoding, limit } => {
                let encoding = encoding.with_compression(compression)?;
                Some(Self::Bitmap { encoding, limit })
            }
            Self::Svg { .. } => None,
        }
    }

    /// The same rendering with a bitmap of at most `limit` pixels, or
    /// `None` if the picture is not made from a bitmap.
    #[must_use]
    pub const fn with_pixel_limit(self, limit: PixelLimit) -> Option<Self> {
        match self {
            Self::Bitmap { encoding, .. } => Some(Self::Bitmap { encoding, limit }),
            Self::Svg { .. } => None,
        }
    }

    /// The same rendering with a diagram of at most `limit` segments, or
    /// `None` if the picture is not made from the segments.
    #[must_use]
    pub const fn with_segment_limit(self, limit: SegmentLimit) -> Option<Self> {
        match self {
            Self::Svg { export, .. } => Some(Self::Svg { export, limit }),
            Self::Bitmap { .. } => None,
        }
    }

    /// The same rendering with its colours and scale changed by `change`,
    /// or `None` if the format has neither.
    fn with_export(self, change: impl FnOnce(ExportOptions) -> ExportOptions) -> Option<Self> {
        match self {
            Self::Bitmap { encoding, limit } => {
                let encoding = encoding.with_export(change(encoding.export()?))?;
                Some(Self::Bitmap { encoding, limit })
            }
            Self::Svg { export, limit } => Some(Self::Svg { export: change(export), limit }),
        }
    }
}

/// The format with the defaults of its options: [`Rendering::of`].
impl From<PictureFormat> for Rendering {
    fn from(format: PictureFormat) -> Self {
        Self::of(format)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names of the formats for which `applies` holds.
    fn takers(applies: impl Fn(Rendering) -> bool) -> Vec<&'static str> {
        PictureFormat::ALL
            .into_iter()
            .filter(|&format| applies(Rendering::of(format)))
            .map(PictureFormat::name)
            .collect()
    }

    #[test]
    fn every_format_is_a_rendering_with_its_defaults() {
        for format in PictureFormat::ALL {
            let rendering = Rendering::of(format);
            assert_eq!(rendering.format(), format);
            assert_eq!(Rendering::from(format), rendering);
            match rendering {
                Rendering::Bitmap { encoding, limit } => {
                    assert_eq!(Some(encoding), BitmapEncoding::of(format));
                    assert_eq!(limit, PixelLimit::DEFAULT);
                }
                Rendering::Svg { export, limit } => {
                    assert_eq!(format, PictureFormat::Svg);
                    assert_eq!(export, ExportOptions::default());
                    assert_eq!(limit, SegmentLimit::DEFAULT);
                }
            }
        }
    }

    #[test]
    fn each_setting_applies_to_the_formats_that_have_it_and_to_no_others() {
        let scale = Scale::new(4).unwrap();
        let coloured = ["pbm", "plain-pbm", "bmp", "png", "svg"];
        assert_eq!(
            takers(|rendering| rendering.with_polarity(Polarity::DarkOnLight).is_some()),
            coloured
        );
        assert_eq!(takers(|rendering| rendering.with_scale(scale).is_some()), coloured);
        assert_eq!(
            takers(|rendering| rendering.with_compression(Compression::Fast).is_some()),
            ["png"]
        );
        assert_eq!(
            takers(|rendering| rendering.with_pixel_limit(PixelLimit::UNLIMITED).is_some()),
            ["pbm", "plain-pbm", "bmp", "png", "blocks", "ascii"]
        );
        assert_eq!(
            takers(|rendering| rendering.with_segment_limit(SegmentLimit::UNLIMITED).is_some()),
            ["svg"]
        );
    }

    #[test]
    fn a_setting_replaces_one_thing_and_keeps_the_rest() {
        let scale = Scale::new(4).unwrap();
        let png = Rendering::of(PictureFormat::Png)
            .with_polarity(Polarity::DarkOnLight)
            .and_then(|rendering| rendering.with_scale(scale))
            .and_then(|rendering| rendering.with_compression(Compression::Fast))
            .and_then(|rendering| rendering.with_pixel_limit(PixelLimit::pixels(99)))
            .unwrap();
        let export = ExportOptions { polarity: Polarity::DarkOnLight, scale };
        assert_eq!(
            png,
            Rendering::Bitmap {
                encoding: BitmapEncoding::Png { export, compression: Compression::Fast },
                limit: PixelLimit::pixels(99),
            }
        );
        let svg = Rendering::of(PictureFormat::Svg)
            .with_scale(scale)
            .and_then(|rendering| rendering.with_polarity(Polarity::DarkOnLight))
            .and_then(|rendering| rendering.with_segment_limit(SegmentLimit::segments(7)))
            .unwrap();
        assert_eq!(svg, Rendering::Svg { export, limit: SegmentLimit::segments(7) });
        // A setting never changes the format.
        assert_eq!(png.format(), PictureFormat::Png);
        assert_eq!(svg.format(), PictureFormat::Svg);
    }

    #[test]
    fn a_rendering_is_a_few_words() {
        // It is passed by value on every call.
        assert!(size_of::<Rendering>() <= 24, "{}", size_of::<Rendering>());
    }
}
