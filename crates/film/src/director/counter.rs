//! How the counts of a term on the film are written: the beta-steps
//! taken, and the bits of the term in binary lambda calculus; digits in
//! threes parted by commas, in white, and the words for what is counted
//! after them, in grey; one above the other, the numbers ending at one
//! column and the words starting at another.

use lambda_syntax::blc::encoded_length;
use lambda_term::{TermId, TermStore, TermTable};

use crate::colour::Rgb;
use crate::storyboard::Corner;

/// A count as the film writes it: its number, in digits parted by commas
/// in threes, and the words for what it counts.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Count {
    /// The number.
    pub number: String,
    /// The words after it.
    pub words: &'static str,
}

impl Count {
    /// `steps` beta-steps: `β-reductions`, of one as of any other number.
    #[must_use]
    pub fn steps(steps: u64) -> Self {
        Self { number: grouped(steps), words: "β-reductions" }
    }

    /// `bits` bits of binary lambda calculus: `bits in BLC`, or `bit in
    /// BLC` for one.
    #[must_use]
    pub fn bits(bits: u64) -> Self {
        let words = if bits == 1 { "bit in BLC" } else { "bits in BLC" };
        Self { number: grouped(bits), words }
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

/// `number` in digits, in threes from the right parted by commas.
fn grouped(number: u64) -> String {
    let digits = number.to_string();
    let mut written = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            written.push(',');
        }
        written.push(digit);
    }
    written
}

/// The columns counts written one above another are set in: every number
/// ending at one column, and its words starting one space after it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Columns {
    /// How many characters the widest number is.
    numbers: usize,
    /// How many characters the widest words are.
    words: usize,
}

impl Columns {
    /// The columns of `counts`.
    pub(super) fn of(counts: &[Count]) -> Self {
        let widest = |length: fn(&Count) -> usize| counts.iter().map(length).max().unwrap_or(0);
        Self {
            numbers: widest(|count| count.number.chars().count()),
            words: widest(|count| count.words.chars().count()),
        }
    }

    /// How many characters in from the left of the block `count` starts.
    pub(super) fn start(self, count: &Count) -> usize {
        self.numbers.saturating_sub(count.number.chars().count())
    }

    /// How many characters across the block is.
    pub(super) const fn across(self) -> usize {
        self.numbers + 1 + self.words
    }
}

/// The left edge of the film's counter, `across` pixels wide, in `corner`
/// of a frame `frame_width` pixels wide, `margin` from its edge.
pub(super) fn counter_left(corner: Corner, frame_width: i64, across: i64, margin: i64) -> i64 {
    match corner {
        Corner::TopLeft | Corner::BottomLeft => margin,
        Corner::TopRight | Corner::BottomRight => frame_width - margin - across,
    }
}

/// The tops of the two lines of the film's counter, each `height` pixels
/// high, in `corner` of a frame `frame_height` pixels high, `margin` from
/// its edge: the count of steps above the count of bits, half a line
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
        Corner::TopLeft | Corner::TopRight => margin,
        Corner::BottomLeft | Corner::BottomRight => frame_height - margin - height - apart,
    };
    (steps, steps + apart)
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
    fn a_count_says_beta_reductions_even_of_one_its_thousands_parted_by_commas() {
        let counted = |steps| Count::steps(steps).text();
        assert_eq!(counted(0), "0 β-reductions");
        assert_eq!(counted(1), "1 β-reductions");
        assert_eq!(counted(2), "2 β-reductions");
        assert_eq!(counted(999), "999 β-reductions");
        assert_eq!(counted(1000), "1,000 β-reductions");
        assert_eq!(counted(4926), "4,926 β-reductions");
        assert_eq!(counted(100_000), "100,000 β-reductions");
        assert_eq!(counted(32_927_808), "32,927,808 β-reductions");
        assert_eq!(counted(1_555_833_271), "1,555,833,271 β-reductions");
        assert_eq!(counted(u64::MAX), "18,446,744,073,709,551,615 β-reductions");
    }

    #[test]
    fn a_count_of_bits_says_bits_in_blc_its_thousands_parted_by_commas_but_of_one() {
        let counted = |bits| Count::bits(bits).text();
        assert_eq!(counted(0), "0 bits in BLC");
        assert_eq!(counted(1), "1 bit in BLC");
        assert_eq!(counted(13), "13 bits in BLC");
        assert_eq!(counted(1737), "1,737 bits in BLC");
        assert_eq!(counted(7161), "7,161 bits in BLC");
        assert_eq!(counted(24_144_899), "24,144,899 bits in BLC");
    }

    #[test]
    fn counts_one_above_another_end_their_numbers_at_one_column_and_start_their_words_at_one() {
        let (steps, bits) = (Count::steps(1_555_833_271), Count::bits(7161));
        let columns = Columns::of(&[steps.clone(), bits.clone()]);
        assert_eq!(columns.across(), "1,555,833,271 β-reductions".chars().count());
        let ends = |count: &Count| columns.start(count) + count.number.chars().count();
        assert_eq!((columns.start(&steps), columns.start(&bits)), (0, 8));
        assert_eq!(ends(&steps), ends(&bits));
        // The bits a character short of the steps' end, their words being
        // a character shorter.
        assert_eq!(columns.start(&bits) + bits.length() + 1, columns.across());
        // A count alone is set as it is written.
        let alone = Columns::of(std::slice::from_ref(&bits));
        assert_eq!((alone.start(&bits), alone.across()), (0, bits.length()));
        // A number wider than the other's moves the other's start, not the
        // words.
        let wider = Count::bits(1_417_394_000);
        let columns = Columns::of(&[Count::steps(4926), wider.clone()]);
        assert_eq!(columns.start(&Count::steps(4926)), 8);
        assert_eq!(columns.start(&wider), 0);
        assert_eq!(columns.across(), 13 + 1 + 12);
    }

    #[test]
    fn a_count_is_its_number_in_white_and_its_words_in_grey() {
        let grey = Rgb::grey(0.5);
        let count = Count::bits(149_215_892);
        let parts = count.parts(grey);
        assert_eq!(parts[0], ("149,215,892".to_owned(), Rgb::WHITE));
        assert_eq!(parts[1], (" bits in BLC".to_owned(), grey));
        let whole: String = parts.iter().map(|(text, _)| text.as_str()).collect();
        assert_eq!(whole, count.text());
        assert_eq!(count.length(), whole.chars().count());
        assert_eq!(Count::steps(1).length(), "1 β-reductions".chars().count());
    }

    #[test]
    fn the_count_of_steps_stands_above_the_count_of_bits_inside_the_frame() {
        // On a frame 1080 high, lines 16 high, 36 from the edge: the steps
        // first, then the bits, below them, in every corner.
        assert_eq!(counter_tops(Corner::BottomRight, 1080, 16, 36), (1004, 1028));
        assert_eq!(counter_tops(Corner::BottomLeft, 1080, 16, 36), (1004, 1028));
        assert_eq!(counter_tops(Corner::TopLeft, 1080, 16, 36), (36, 60));
        assert_eq!(counter_tops(Corner::TopRight, 1080, 16, 36), (36, 60));
    }

    #[test]
    fn the_counter_stands_its_margin_from_the_side_of_its_corner() {
        // On a frame 1920 wide, a counter 832 wide, 36 from the edge.
        assert_eq!(counter_left(Corner::TopRight, 1920, 832, 36), 1052);
        assert_eq!(counter_left(Corner::BottomRight, 1920, 832, 36), 1052);
        assert_eq!(counter_left(Corner::TopLeft, 1920, 832, 36), 36);
        assert_eq!(counter_left(Corner::BottomLeft, 1920, 832, 36), 36);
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
