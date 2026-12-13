//! `SipHash` in its 128-bit output mode, over whole 64-bit words.
//!
//! Written from the paper of Aumasson and Bernstein that defines it (2012)
//! and from the description of the 128-bit mode that accompanies its
//! reference implementation, and checked in the tests against the
//! reference's published vectors.

/// The `SipHash` of `words`, read as their little-endian bytes one after
/// the other, under `key`, with `C` rounds for each word and `D` for each
/// half of the output. The first half of the output is the low 64 bits.
pub(super) fn sip_hash_128<const C: usize, const D: usize>(key: [u64; 2], words: &[u64]) -> u128 {
    let mut state = State::new(key);
    for &word in words {
        state.compress::<C>(word);
    }
    // The last block holds the length in bytes, modulo 256, in its top
    // byte, and below it the bytes after the last whole word: none here.
    let length = u64::try_from(words.len()).unwrap_or(u64::MAX).wrapping_mul(8);
    state.compress::<C>(length << 56);
    state.finish::<D>()
}

/// The four words of `SipHash`'s state.
struct State([u64; 4]);

impl State {
    /// The state before the first word: the key, each half twice, against
    /// four constants, with the second word marked for a 128-bit output.
    const fn new([first, second]: [u64; 2]) -> Self {
        Self([
            first ^ 0x736f_6d65_7073_6575,
            second ^ 0x646f_7261_6e64_6f6d ^ 0xee,
            first ^ 0x6c79_6765_6e65_7261,
            second ^ 0x7465_6462_7974_6573,
        ])
    }

    /// One word taken in.
    fn compress<const C: usize>(&mut self, word: u64) {
        self.0[3] ^= word;
        for _ in 0..C {
            self.round();
        }
        self.0[0] ^= word;
    }

    /// The two halves of the output, each after `D` rounds.
    fn finish<const D: usize>(mut self) -> u128 {
        self.0[2] ^= 0xee;
        for _ in 0..D {
            self.round();
        }
        let low = self.fold();
        self.0[1] ^= 0xdd;
        for _ in 0..D {
            self.round();
        }
        let high = self.fold();
        (u128::from(high) << 64) | u128::from(low)
    }

    /// The four words exclusive-ored together.
    const fn fold(&self) -> u64 {
        self.0[0] ^ self.0[1] ^ self.0[2] ^ self.0[3]
    }

    /// `SipRound`: additions, rotations and exclusive ors that carry every
    /// bit of the state into every other within a few rounds.
    fn round(&mut self) {
        let [mut v0, mut v1, mut v2, mut v3] = self.0;
        v0 = v0.wrapping_add(v1);
        v1 = v1.rotate_left(13) ^ v0;
        v0 = v0.rotate_left(32);
        v2 = v2.wrapping_add(v3);
        v3 = v3.rotate_left(16) ^ v2;
        v0 = v0.wrapping_add(v3);
        v3 = v3.rotate_left(21) ^ v0;
        v2 = v2.wrapping_add(v1);
        v1 = v1.rotate_left(17) ^ v2;
        v2 = v2.rotate_left(32);
        self.0 = [v0, v1, v2, v3];
    }
}
