//! The values a word of a storyboard can stand for, and the cursor that
//! takes the words of a line one after another.

use std::num::NonZeroU32;
use std::str::FromStr;

use lambda_syntax::Span;
use lambda_term::option::UnknownName;

use super::error::{StoryboardError, StoryboardErrorKind};
use super::model::{FrameSize, Palette};
use super::words::Word;
use crate::colour::{Hue, Rgb};
use crate::time::{FrameRate, Seconds};

/// The words of a line not yet read.
pub(crate) struct Arguments<'words, 'source> {
    words: &'words [Word<'source>],
    next: usize,
    /// Where something missing at the end would stand.
    end: Span,
}

impl<'words, 'source> Arguments<'words, 'source> {
    pub(crate) fn new(words: &'words [Word<'source>], end: Span) -> Self {
        Self { words, next: 0, end }
    }

    /// The next word, which must be there: it is `what`.
    pub(crate) fn word(
        &mut self,
        what: &'static str,
    ) -> Result<&'words Word<'source>, StoryboardError> {
        let word = self
            .words
            .get(self.next)
            .ok_or_else(|| StoryboardError::new(StoryboardErrorKind::Missing(what), self.end))?;
        self.next += 1;
        Ok(word)
    }

    /// The next word, if there is one, without taking it.
    pub(crate) fn peek(&self) -> Option<&'words Word<'source>> {
        self.words.get(self.next)
    }

    /// Takes the next word if it is the bare word `keyword`.
    pub(crate) fn keyword(&mut self, keyword: &str) -> bool {
        let found = self.peek().is_some_and(|word| !word.quoted && word.text == keyword);
        if found {
            self.next += 1;
        }
        found
    }

    /// Takes the next word, which must be the bare word `keyword`: missing
    /// at the end of the line, or expected where another word stands.
    pub(crate) fn expect_keyword(&mut self, keyword: &'static str) -> Result<(), StoryboardError> {
        if self.keyword(keyword) {
            return Ok(());
        }
        Err(expected(keyword, self.word(keyword)?))
    }

    /// Takes the next word if it is one of the names of `T`.
    pub(crate) fn optional_name<T: FromStr<Err = UnknownName>>(&mut self) -> Option<T> {
        let word = self.peek()?;
        if word.quoted {
            return None;
        }
        let value = word.text.parse().ok()?;
        self.next += 1;
        Some(value)
    }

    /// Fails on a word left over.
    pub(crate) fn finish(&self) -> Result<(), StoryboardError> {
        match self.peek() {
            None => Ok(()),
            Some(word) => Err(StoryboardError::new(
                StoryboardErrorKind::Unexpected(word.text.to_string()),
                word.span,
            )),
        }
    }
}

fn expected(expected: &'static str, word: &Word<'_>) -> StoryboardError {
    StoryboardError::new(
        StoryboardErrorKind::Expected { expected, found: word.text.to_string() },
        word.span,
    )
}

fn out_of_range(what: &'static str, range: &'static str, word: &Word<'_>) -> StoryboardError {
    StoryboardError::new(
        StoryboardErrorKind::OutOfRange { what, range, found: word.text.to_string() },
        word.span,
    )
}

/// A bare word, for a keyword or a name.
pub(crate) fn bare<'word>(
    word: &'word Word<'_>,
    what: &'static str,
) -> Result<&'word str, StoryboardError> {
    if word.quoted { Err(expected(what, word)) } else { Ok(&word.text) }
}

/// A name: letters, digits, `-`, `_` and `.`, starting with a letter.
pub(crate) fn name<'word>(
    word: &'word Word<'_>,
    what: &'static str,
) -> Result<&'word str, StoryboardError> {
    let text = bare(word, what)?;
    let mut characters = text.chars();
    let good = characters.next().is_some_and(|first| first.is_ascii_alphabetic())
        && characters.all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
        });
    if good { Ok(text) } else { Err(expected(what, word)) }
}

/// A quoted text.
pub(crate) fn quoted<'word>(
    word: &'word Word<'_>,
    what: &'static str,
) -> Result<&'word str, StoryboardError> {
    if word.quoted { Ok(&word.text) } else { Err(expected(what, word)) }
}

/// One of the names of `T`.
pub(crate) fn named<T: FromStr<Err = UnknownName>>(word: &Word<'_>) -> Result<T, StoryboardError> {
    word.text
        .parse()
        .map_err(|error| StoryboardError::new(StoryboardErrorKind::UnknownName(error), word.span))
}

/// A decimal number, finite.
fn number(text: &str) -> Option<f64> {
    let starts_well =
        text.starts_with(|character: char| character.is_ascii_digit() || character == '.');
    let value: f64 = if starts_well { text.parse().ok()? } else { return None };
    value.is_finite().then_some(value)
}

/// A time: `1.5s`, `250ms`.
pub(crate) fn seconds(word: &Word<'_>) -> Result<Seconds, StoryboardError> {
    const WHAT: &str = "a time such as 1.5s or 250ms";
    let text = bare(word, WHAT)?;
    let value = if let Some(milliseconds) = text.strip_suffix("ms") {
        number(milliseconds).map(|value| value / 1000.0)
    } else {
        text.strip_suffix('s').and_then(number)
    };
    value.and_then(Seconds::new).ok_or_else(|| expected(WHAT, word))
}

/// Two times: `1s..2.5s`, the second not before the first.
pub(crate) fn time_range(word: &Word<'_>) -> Result<(Seconds, Seconds), StoryboardError> {
    const WHAT: &str = "two times such as 0.5s..3s";
    let text = bare(word, WHAT)?;
    let (from, to) = text.split_once("..").ok_or_else(|| expected(WHAT, word))?;
    let time = |part: &str| {
        let part = Word { text: part.into(), span: word.span, quoted: false };
        seconds(&part).map_err(|_| expected(WHAT, word))
    };
    let (from, to) = (time(from)?, time(to)?);
    if to < from {
        return Err(out_of_range("a range of times", "from the earlier to the later", word));
    }
    Ok((from, to))
}

/// A part: `30%`, from 0 to 100 per cent, as a fraction.
pub(crate) fn percent(word: &Word<'_>) -> Result<f64, StoryboardError> {
    const WHAT: &str = "a part such as 30%";
    let text = bare(word, WHAT)?;
    let value = text.strip_suffix('%').and_then(number).ok_or_else(|| expected(WHAT, word))?;
    if value > 100.0 {
        return Err(out_of_range("a part", "from 0% to 100%", word));
    }
    Ok(value / 100.0)
}

/// A factor: `4x`, at least 1.
pub(crate) fn factor(word: &Word<'_>) -> Result<f64, StoryboardError> {
    const WHAT: &str = "a factor such as 4x";
    let text = bare(word, WHAT)?;
    let value = text.strip_suffix('x').and_then(number).ok_or_else(|| expected(WHAT, word))?;
    if value < 1.0 {
        return Err(out_of_range("a factor", "at least 1x", word));
    }
    Ok(value)
}

/// A count, maybe with `k`, `M` or `G` for a thousand, a million, a
/// billion: `2k`, `1.5M`; a fraction is allowed where `fractional`.
fn amount(word: &Word<'_>, what: &'static str) -> Result<f64, StoryboardError> {
    let text = bare(word, what)?;
    let (digits, unit) = match text.as_bytes().last() {
        Some(b'k') => (&text[..text.len() - 1], 1e3),
        Some(b'M') => (&text[..text.len() - 1], 1e6),
        Some(b'G') => (&text[..text.len() - 1], 1e9),
        _ => (text, 1.0),
    };
    number(digits).map(|value| value * unit).ok_or_else(|| expected(what, word))
}

/// A whole count: `12`, `2k`, `3M`.
pub(crate) fn count(word: &Word<'_>) -> Result<u64, StoryboardError> {
    const WHAT: &str = "a count such as 12, 2k or 3M";
    let value = amount(word, WHAT)?;
    if value.fract() != 0.0 || value >= 2f64.powi(63) {
        return Err(out_of_range("a count", "a whole number below 2^63", word));
    }
    // Whole and in range, so the conversion is exact.
    Ok(value as u64)
}

/// A rate, which may have a fraction: `0.5`, `2k`.
pub(crate) fn rate(word: &Word<'_>) -> Result<f64, StoryboardError> {
    amount(word, "a number such as 0.5, 2k or 3M")
}

/// The longest side a frame may have, in pixels.
pub(crate) const MOST_FRAME_SIDE: u32 = 16_384;

/// The most pixels a side a pixel of the font may be drawn.
pub(crate) const MOST_TEXT_SCALE: u32 = 16;

/// The size of a frame: `1920x1080`, each side from 16 to
/// [`MOST_FRAME_SIDE`].
pub(crate) fn frame_size(word: &Word<'_>) -> Result<FrameSize, StoryboardError> {
    const WHAT: &str = "a size such as 1920x1080";
    let text = bare(word, WHAT)?;
    let (width, height) = text.split_once('x').ok_or_else(|| expected(WHAT, word))?;
    let side = |side: &str| side.parse::<u32>().map_err(|_| expected(WHAT, word));
    let (width, height) = (side(width)?, side(height)?);
    let sides = 16..=MOST_FRAME_SIDE;
    if !sides.contains(&width) || !sides.contains(&height) {
        return Err(out_of_range("each side of a frame", "from 16 to 16384 pixels", word));
    }
    if width % 2 != 0 || height % 2 != 0 {
        return Err(out_of_range("each side of a frame", "even, as video wants it", word));
    }
    Ok(FrameSize { width, height })
}

/// A frame rate: `60fps`, from 1 to 240.
pub(crate) fn frame_rate(word: &Word<'_>) -> Result<FrameRate, StoryboardError> {
    const WHAT: &str = "a rate such as 60fps";
    let text = bare(word, WHAT)?;
    let frames: u32 = text
        .strip_suffix("fps")
        .and_then(|digits| digits.parse().ok())
        .ok_or_else(|| expected(WHAT, word))?;
    if !(1..=240).contains(&frames) {
        return Err(out_of_range("a frame rate", "from 1fps to 240fps", word));
    }
    Ok(FrameRate::new(NonZeroU32::new(frames).expect("at least one")))
}

/// A colour: `#rrggbb`, in sRGB.
pub(crate) fn colour(word: &Word<'_>) -> Result<Rgb, StoryboardError> {
    const WHAT: &str = "a colour such as #0a0a10";
    let text = bare(word, WHAT)?;
    let digits = text.strip_prefix('#').filter(|digits| {
        digits.len() == 6 && digits.bytes().all(|digit| digit.is_ascii_hexdigit())
    });
    let digits = digits.ok_or_else(|| expected(WHAT, word))?;
    let channel = |at: usize| u8::from_str_radix(&digits[at..at + 2], 16).expect("hex digits");
    Ok(Rgb::from_srgb8(channel(0), channel(2), channel(4)))
}

/// A hue: degrees from 0 to below 360, or the name of one in `palette`.
pub(crate) fn hue(word: &Word<'_>, palette: &Palette) -> Result<Hue, StoryboardError> {
    const WHAT: &str = "a hue in degrees or the name of one in the palette";
    let text = bare(word, WHAT)?;
    if let Some(degrees) = number(text) {
        // Degrees are small; the narrowing only rounds.
        return Hue::new(degrees as f32)
            .ok_or_else(|| out_of_range("a hue", "from 0 to below 360 degrees", word));
    }
    palette.hue(text).ok_or_else(|| {
        StoryboardError::new(
            StoryboardErrorKind::Undefined { what: "hue", name: text.to_owned() },
            word.span,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str) -> Word<'_> {
        Word {
            text: text.into(),
            span: Span::new(3, 3 + u32::try_from(text.len()).unwrap()),
            quoted: false,
        }
    }

    #[test]
    fn times_are_seconds_or_milliseconds() {
        assert_eq!(seconds(&word("1.5s")).unwrap().get(), 1.5);
        assert_eq!(seconds(&word("250ms")).unwrap().get(), 0.25);
        assert_eq!(seconds(&word(".5s")).unwrap().get(), 0.5);
        for bad in ["1.5", "s", "-1s", "1.5m", "infs", "NaNs", "1e999s"] {
            let error = seconds(&word(bad)).unwrap_err();
            assert!(matches!(error.kind, StoryboardErrorKind::Expected { .. }), "{bad}");
            assert_eq!(error.span, word(bad).span);
        }
    }

    #[test]
    fn a_range_of_times_goes_forwards() {
        let (from, to) = time_range(&word("0.5s..3s")).unwrap();
        assert_eq!((from.get(), to.get()), (0.5, 3.0));
        assert!(matches!(
            time_range(&word("3s..1s")).unwrap_err().kind,
            StoryboardErrorKind::OutOfRange { .. }
        ));
        assert!(time_range(&word("3s")).is_err());
        assert!(time_range(&word("1s..x")).is_err());
    }

    #[test]
    fn counts_take_units_and_must_be_whole() {
        assert_eq!(count(&word("12")).unwrap(), 12);
        assert_eq!(count(&word("2k")).unwrap(), 2000);
        assert_eq!(count(&word("1.5M")).unwrap(), 1_500_000);
        assert!(count(&word("1.5")).is_err());
        assert!(count(&word("9G9")).is_err());
        assert!(count(&word("99999999999G")).is_err());
        assert_eq!(rate(&word("0.5")).unwrap(), 0.5);
    }

    #[test]
    fn sizes_rates_parts_and_factors_have_their_ranges() {
        assert_eq!(
            frame_size(&word("1920x1080")).unwrap(),
            FrameSize { width: 1920, height: 1080 }
        );
        assert!(frame_size(&word("1920x1081")).is_err());
        assert!(frame_size(&word("8x8")).is_err());
        assert!(frame_size(&word("1920")).is_err());
        assert_eq!(frame_rate(&word("60fps")).unwrap().get(), 60);
        assert!(frame_rate(&word("0fps")).is_err());
        assert!(frame_rate(&word("60")).is_err());
        assert_eq!(percent(&word("30%")).unwrap(), 0.3);
        assert!(percent(&word("130%")).is_err());
        assert_eq!(factor(&word("4x")).unwrap(), 4.0);
        assert!(factor(&word("0.5x")).is_err());
    }

    #[test]
    fn colours_and_hues() {
        assert_eq!(colour(&word("#ff0000")).unwrap().to_srgb8(), [255, 0, 0]);
        assert!(colour(&word("#ff00")).is_err());
        assert!(colour(&word("ff0000")).is_err());
        assert!(colour(&word("#gg0000")).is_err());
        let mut palette = Palette::default();
        assert!(palette.insert("softmax", Hue::new(190.0).unwrap()));
        assert_eq!(hue(&word("softmax"), &palette).unwrap().get(), 190.0);
        assert_eq!(hue(&word("30"), &palette).unwrap().get(), 30.0);
        assert!(matches!(
            hue(&word("360"), &palette).unwrap_err().kind,
            StoryboardErrorKind::OutOfRange { .. }
        ));
        assert!(matches!(
            hue(&word("attention"), &palette).unwrap_err().kind,
            StoryboardErrorKind::Undefined { .. }
        ));
    }

    #[test]
    fn names_start_with_a_letter() {
        assert_eq!(name(&word("add-two"), "a name").unwrap(), "add-two");
        assert!(name(&word("2add"), "a name").is_err());
        assert!(name(&word("a/b"), "a name").is_err());
        let quoted = Word { text: "x".into(), span: Span::new(0, 3), quoted: true };
        assert!(name(&quoted, "a name").is_err());
    }
}
