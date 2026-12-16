//! How the counts of a term on the film are written: the beta-steps
//! taken, and the bits of the term in binary lambda calculus; plain
//! digits, which a space would set too far apart in a font whose every
//! character is as wide, in white, and the words for what is counted
//! after them, in grey.

use lambda_syntax::blc::encoded_length;
use lambda_term::{TermId, TermStore, TermTable};

use crate::colour::Rgb;
use crate::storyboard::Corner;

/// A count as the film writes it: its number, in plain digits, and the
/// words for what it counts.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Count {
    /// The number.
    pub number: String,
    /// The words after it.
    pub words: &'static str,
}

impl Count {
    /// `steps` beta-steps: `β-reductions`, or `β-reduction` for one.
    #[must_use]
    pub fn steps(steps: u64) -> Self {
        let words = if steps == 1 { "β-reduction" } else { "β-reductions" };
        Self { number: steps.to_string(), words }
    }

    /// `bits` bits of binary lambda calculus: `bits in BLC`, or `bit in
    /// BLC` for one.
    #[must_use]
    pub fn bits(bits: u64) -> Self {
        let words = if bits == 1 { "bit in BLC" } else { "bits in BLC" };
        Self { number: bits.to_string(), words }
    }

    /// The whole line: the number, a space and the words.
    #[must_use]
    pub fn text(&self) -> String {
        format!("{} {}", self.number, self.words)
    }

    /// How many characters the whole line is.
    #[must_use]
    pub fn length(&self) -> usize {
        self.number.chars().count() + 1 + self.words.chars().count()
    }

    /// The line as parts in their colours: the number in white and the
    /// words, after a space, in `grey`.
    #[must_use]
    pub fn parts(&self, grey: Rgb) -> [(String, Rgb); 2] {
        [(self.number.clone(), Rgb::WHITE), (format!(" {}", self.words), grey)]
    }
}

/// The tops of the two lines of the film's counter, each `height` pixels
/// high, in `corner` of a frame `frame_height` pixels high, `margin` from
/// its edge: the count of bits above the count of steps, half a line
/// apart, the pair against the top edge in a top corner and against the
/// bottom edge in a bottom one. The count of steps first, then the bits.
pub(super) fn counter_tops(
    corner: Corner,
    frame_height: i64,
    height: i64,
    margin: i64,
) -> (i64, i64) {
    let apart = height + height / 2;
    let steps = match corner {
        Corner::TopLeft | Corner::TopRight => margin + apart,
        Corner::BottomLeft | Corner::BottomRight => frame_height - margin - height,
    };
    (steps, steps - apart)
}

/// The length in bits of the binary lambda calculus of terms of one store,
/// each measured on the graph once and kept.
#[derive(Clone, Default)]
pub(super) struct BitLengths {
    lengths: TermTable<u64>,
}

impl BitLengths {
    /// The bits of `term` in binary lambda calculus.
    pub(super) fn of(&mut self, store: &TermStore, term: TermId) -> u64 {
        self.lengths.attach(store);
        if let Some(&bits) = self.lengths.get(term) {
            return bits;
        }
        let bits = encoded_length(store, term);
        self.lengths.insert(term, bits);
        bits
    }
}

#[cfg(test)]
mod tests {
    use lambda_syntax::blc::encode;
    use lambda_syntax::named::parse;

    use super::*;

    #[test]
    fn a_count_says_beta_reductions_in_plain_digits_but_of_one() {
        let counted = |steps| Count::steps(steps).text();
        assert_eq!(counted(0), "0 β-reductions");
        assert_eq!(counted(1), "1 β-reduction");
        assert_eq!(counted(2), "2 β-reductions");
        assert_eq!(counted(999), "999 β-reductions");
        assert_eq!(counted(4926), "4926 β-reductions");
        assert_eq!(counted(32_927_808), "32927808 β-reductions");
        assert_eq!(counted(u64::MAX), "18446744073709551615 β-reductions");
    }

    #[test]
    fn a_count_of_bits_says_bits_in_blc_in_plain_digits_but_of_one() {
        let counted = |bits| Count::bits(bits).text();
        assert_eq!(counted(0), "0 bits in BLC");
        assert_eq!(counted(1), "1 bit in BLC");
        assert_eq!(counted(13), "13 bits in BLC");
        assert_eq!(counted(1737), "1737 bits in BLC");
        assert_eq!(counted(24_144_899), "24144899 bits in BLC");
    }

    #[test]
    fn a_count_is_its_number_in_white_and_its_words_in_grey() {
        let grey = Rgb::grey(0.5);
        let count = Count::bits(149_215_892);
        let parts = count.parts(grey);
        assert_eq!(parts[0], ("149215892".to_owned(), Rgb::WHITE));
        assert_eq!(parts[1], (" bits in BLC".to_owned(), grey));
        let whole: String = parts.iter().map(|(text, _)| text.as_str()).collect();
        assert_eq!(whole, count.text());
        assert_eq!(count.length(), whole.chars().count());
        assert_eq!(Count::steps(1).length(), "1 β-reduction".chars().count());
    }

    #[test]
    fn the_count_of_bits_stands_above_the_count_of_steps_inside_the_frame() {
        // On a frame 1080 high, lines 16 high, 36 from the edge: the steps
        // first, then the bits, above them, in every corner.
        assert_eq!(counter_tops(Corner::BottomRight, 1080, 16, 36), (1028, 1004));
        assert_eq!(counter_tops(Corner::BottomLeft, 1080, 16, 36), (1028, 1004));
        assert_eq!(counter_tops(Corner::TopLeft, 1080, 16, 36), (60, 36));
        assert_eq!(counter_tops(Corner::TopRight, 1080, 16, 36), (60, 36));
    }

    #[test]
    fn terms_are_as_many_bits_as_their_encoding_and_measured_once() {
        let mut store = TermStore::new();
        let mut lengths = BitLengths::default();
        // I is 0010, K 0000110, S 00000001011110100111010 and the Church
        // numeral 2 0000011100111010.
        for (text, bits) in
            [("λx. x", 4), ("λx y. x", 7), ("λx y z. x z (y z)", 23), ("λf x. f (f x)", 16)]
        {
            let term = parse(text, &mut store).unwrap();
            assert_eq!(lengths.of(&store, term), bits, "{text}");
            assert_eq!(encode(&store, term).len() as u64, bits, "{text}");
        }
        let two = parse("λf x. f (f x)", &mut store).unwrap();
        assert_eq!(lengths.lengths.len(), 4);
        assert_eq!(lengths.of(&store, two), 16);
        assert_eq!(lengths.lengths.len(), 4);
        // Measured again for another store.
        let mut other = TermStore::new();
        let identity = parse("λx. x", &mut other).unwrap();
        assert_eq!(lengths.of(&other, identity), 4);
        assert_eq!(lengths.lengths.len(), 1);
    }
}
