//! How hard the image data of a PNG file is compressed.

use lambda_term::option::named_option;

/// How hard a PNG image is compressed. Both settings store the same
/// pixels.
///
/// What the choice costs, measured on four diagrams at their own size:
///
/// | picture, pixels                |  [`Fast`], bytes | [`Small`], bytes | time of `Small` |
/// |--------------------------------|-----------------:|-----------------:|----------------:|
/// | tower, 3 × 2 000 001           |           21 150 |            3 963 |      2 × `Fast` |
/// | Church numeral, 16 003 × 8 005 |          140 061 |           55 841 |      6 × `Fast` |
/// | scrambled term, 30 351 × 887   |          113 162 |           76 694 |      7 × `Fast` |
/// | shared term, 4 194 303 × 43    |          162 006 |           88 668 |     10 × `Fast` |
///
/// `Fast` writes these in 3 to 6 milliseconds each on one core.
///
/// [`Fast`]: Self::Fast
/// [`Small`]: Self::Small
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Compression {
    /// zlib level 1. Up to ten times as fast as [`Small`](Self::Small) for
    /// files one and a half to five times the size: the setting for many
    /// frames, or for pictures that will not be kept.
    Fast,
    /// zlib level 6. Files 40 to 500 times smaller than the packed bits.
    /// Higher levels take up to twice as long and gain nothing on
    /// diagrams.
    #[default]
    Small,
}

named_option! {
    Compression: "compression" {
        Fast => "fast",
        Small => "small",
    }
}

impl Compression {
    /// The zlib level the setting stands for.
    pub(super) const fn level(self) -> u32 {
        match self {
            Self::Fast => 1,
            Self::Small => 6,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_settings_have_names() {
        assert_eq!(Compression::ALL, [Compression::Fast, Compression::Small]);
        assert_eq!(Compression::NAMES, ["fast", "small"]);
        assert_eq!("fast".parse(), Ok(Compression::Fast));
        assert_eq!("best".parse::<Compression>().unwrap_err().kind, "compression");
        assert_eq!(Compression::default(), Compression::Small);
    }

    #[test]
    fn small_asks_more_of_the_compressor_than_fast() {
        assert_eq!(Compression::Fast.level(), 1);
        assert_eq!(Compression::Small.level(), 6);
    }
}
