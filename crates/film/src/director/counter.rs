//! How the counts of a term on the film are written: the beta-steps
//! taken, and the bits of the term in binary lambda calculus; the digits
//! in groups of three, apart by a plain space, and the words for what is
//! counted after them.

use lambda_syntax::blc::encoded_length;
use lambda_term::{TermId, TermStore, TermTable};

use crate::storyboard::Corner;

/// `number` with its digits in groups of three from the right, apart by a
/// plain space.
#[must_use]
pub fn grouped(number: u64) -> String {
    let digits = number.to_string();
    let mut text = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            text.push(' ');
        }
        text.push(digit);
    }
    text
}

/// How `steps` beta-steps are counted on the film: the number, grouped,
/// and `β-reduction`, or `β-reductions` for any number but one.
#[must_use]
pub fn counted(steps: u64) -> String {
    let word = if steps == 1 { "β-reduction" } else { "β-reductions" };
    format!("{} {word}", grouped(steps))
}

/// How `bits` bits of binary lambda calculus are counted on the film: the
/// number, grouped, and `BLC bits`, or `BLC bit` for one.
#[must_use]
pub fn bits_counted(bits: u64) -> String {
    let word = if bits == 1 { "BLC bit" } else { "BLC bits" };
    format!("{} {word}", grouped(bits))
}

/// The tops of the two lines of the film's counter, each `height` pixels
/// high, in `corner` of a frame `frame_height` pixels high, `margin` from
/// its edge: the count of steps against the edge, and the count of bits
/// beside it, further in, half a line apart; above it in a bottom corner.
pub(super) fn counter_tops(
    corner: Corner,
    frame_height: i64,
    height: i64,
    margin: i64,
) -> (i64, i64) {
    let apart = height + height / 2;
    match corner {
        Corner::TopLeft | Corner::TopRight => (margin, margin + apart),
        Corner::BottomLeft | Corner::BottomRight => {
            let steps = frame_height - margin - height;
            (steps, steps - apart)
        }
    }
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
    fn numbers_are_grouped_in_threes_apart_by_a_space() {
        assert_eq!(grouped(0), "0");
        assert_eq!(grouped(1), "1");
        assert_eq!(grouped(999), "999");
        assert_eq!(grouped(1000), "1 000");
        assert_eq!(grouped(4926), "4 926");
        assert_eq!(grouped(32_927_808), "32 927 808");
        assert_eq!(grouped(u64::MAX), "18 446 744 073 709 551 615");
    }

    #[test]
    fn a_count_says_beta_reductions_but_of_one() {
        assert_eq!(counted(0), "0 β-reductions");
        assert_eq!(counted(1), "1 β-reduction");
        assert_eq!(counted(2), "2 β-reductions");
        assert_eq!(counted(999), "999 β-reductions");
        assert_eq!(counted(1000), "1 000 β-reductions");
        assert_eq!(counted(32_927_808), "32 927 808 β-reductions");
    }

    #[test]
    fn a_count_of_bits_says_blc_bits_but_of_one() {
        assert_eq!(bits_counted(0), "0 BLC bits");
        assert_eq!(bits_counted(1), "1 BLC bit");
        assert_eq!(bits_counted(4), "4 BLC bits");
        assert_eq!(bits_counted(1737), "1 737 BLC bits");
        assert_eq!(bits_counted(24_144_899), "24 144 899 BLC bits");
    }

    #[test]
    fn the_count_of_bits_stands_beside_the_count_of_steps_inside_the_frame() {
        // On a frame 1080 high, lines 16 high, 36 from the edge.
        assert_eq!(counter_tops(Corner::BottomRight, 1080, 16, 36), (1028, 1004));
        assert_eq!(counter_tops(Corner::BottomLeft, 1080, 16, 36), (1028, 1004));
        assert_eq!(counter_tops(Corner::TopLeft, 1080, 16, 36), (36, 60));
        assert_eq!(counter_tops(Corner::TopRight, 1080, 16, 36), (36, 60));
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
