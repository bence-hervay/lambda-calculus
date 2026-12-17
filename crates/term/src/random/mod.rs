//! Seeded generators of pseudo-random bits, for examples that must be the
//! same on every platform and every run: a test's data, a probe's terms,
//! a picture of noise.
//!
//! Neither is for anything that must not be guessed. They are written
//! here, once, so that a crate draws its examples without a dependency
//! and without a copy of its own.
//!
//! * [`Xorshift`] is Marsaglia's xorshift on 64 bits, three shifts and
//!   three exclusive-ors a draw. Its state must not be zero.
//! * [`SplitMix64`] is Steele, Lea and Flood's generator, which adds a
//!   constant to its state and mixes the sum into every draw, so that any
//!   seed, zero included, starts it well.
//!
//! ```
//! use lambda_term::random::{SplitMix64, Xorshift};
//!
//! let mut draws = Xorshift::new(88_172_645_463_325_252);
//! assert_eq!(draws.next_u64(), 8_748_534_153_485_358_512);
//! let mut draws = SplitMix64::new(0);
//! assert_eq!(draws.next_u64(), 0xE220_A839_7B1D_CDAF);
//! ```

mod split_mix;
#[cfg(test)]
mod tests;
mod xorshift;

pub use self::split_mix::SplitMix64;
pub use self::xorshift::Xorshift;

/// A number from 0 up to 1 made of the top 53 bits of `bits`: every
/// number it gives is a multiple of 2⁻⁵³, and each is as likely as the
/// next.
#[expect(clippy::cast_precision_loss, reason = "53 bits fit a binary64 exactly")]
fn unit_of(bits: u64) -> f64 {
    (bits >> 11) as f64 / (1_u64 << 53) as f64
}
