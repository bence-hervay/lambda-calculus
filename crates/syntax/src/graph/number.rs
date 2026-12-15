//! The numbers of an encoding: unsigned LEB128, seven bits a byte, the
//! lowest first, every byte but the last with its high bit set.

/// The most bytes a number takes: ten groups of seven bits hold 64.
pub(super) const MOST_BYTES: usize = 10;

/// The bytes of `number`, at the start of `buffer`.
pub(super) fn written(number: u64, buffer: &mut [u8; MOST_BYTES]) -> &[u8] {
    let mut rest = number;
    let mut length = 0;
    loop {
        // The low seven bits; the cast keeps exactly them.
        let low = (rest & 0x7f) as u8;
        rest >>= 7;
        if rest == 0 {
            buffer[length] = low;
            return &buffer[..=length];
        }
        buffer[length] = low | 0x80;
        length += 1;
    }
}

/// How many bytes `number` takes.
pub(super) const fn length(number: u64) -> u64 {
    // The bits it takes, one at least, in groups of seven.
    let bits = (u64::BITS - number.leading_zeros()) as u64;
    if bits == 0 { 1 } else { bits.div_ceil(7) }
}

/// What can stop a number from being read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum NumberProblem {
    /// The bytes end before its last byte.
    End,
    /// It is larger than 2⁶⁴ − 1.
    TooLarge,
}

/// The number at `offset` in `bytes`, and the offset after it.
pub(super) fn read(bytes: &[u8], offset: usize) -> Result<(u64, usize), NumberProblem> {
    let mut number: u64 = 0;
    let mut at = offset;
    for group in 0..MOST_BYTES {
        let &byte = bytes.get(at).ok_or(NumberProblem::End)?;
        at += 1;
        let low = u64::from(byte & 0x7f);
        // The tenth group holds the 64th bit alone.
        if group == MOST_BYTES - 1 && low > 1 {
            return Err(NumberProblem::TooLarge);
        }
        number |= low << (7 * group);
        if byte & 0x80 == 0 {
            return Ok((number, at));
        }
    }
    Err(NumberProblem::TooLarge)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn bytes_of(number: u64) -> Vec<u8> {
        written(number, &mut [0; MOST_BYTES]).to_vec()
    }

    #[test]
    fn a_number_takes_a_byte_for_every_seven_bits() {
        assert_eq!(bytes_of(0), [0]);
        assert_eq!(bytes_of(127), [0x7f]);
        assert_eq!(bytes_of(128), [0x80, 0x01]);
        assert_eq!(bytes_of(300), [0xac, 0x02]);
        let largest = bytes_of(u64::MAX);
        assert_eq!(largest.len(), MOST_BYTES);
        assert_eq!(largest[MOST_BYTES - 1], 1);
        for (number, bytes) in [(0, 1), (127, 1), (128, 2), (1 << 14, 3), (u64::MAX, 10)] {
            assert_eq!(length(number), bytes, "{number}");
        }
    }

    #[test]
    fn a_number_cut_short_or_past_64_bits_is_refused_where_it_starts() {
        assert_eq!(read(&[], 0), Err(NumberProblem::End));
        assert_eq!(read(&[0x80], 0), Err(NumberProblem::End));
        assert_eq!(read(&[0x05, 0x80, 0x80], 1), Err(NumberProblem::End));
        // 2⁶⁴: the tenth byte holds a bit too many.
        let mut past = vec![0x80; MOST_BYTES - 1];
        past.push(0x02);
        assert_eq!(read(&past, 0), Err(NumberProblem::TooLarge));
        // An eleventh byte.
        let mut eleven = vec![0xff; MOST_BYTES];
        eleven.push(0x00);
        assert_eq!(read(&eleven, 0), Err(NumberProblem::TooLarge));
        assert_eq!(read(&bytes_of(u64::MAX), 0), Ok((u64::MAX, MOST_BYTES)));
    }

    proptest! {
        #[test]
        fn a_number_reads_back_from_the_bytes_it_was_written_as(number: u64, before in 0..4_usize) {
            let mut bytes = vec![0xff; before];
            bytes.extend(bytes_of(number));
            prop_assert_eq!(bytes.len() - before, length(number) as usize);
            prop_assert_eq!(read(&bytes, before), Ok((number, bytes.len())));
        }
    }
}
