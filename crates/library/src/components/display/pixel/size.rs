//! The size of a pixel: one number, `k`, from which every measure follows.

use std::fmt;

/// A number of slots. A slot is four columns of a diagram: the three that
/// one variable occurrence takes and the gap after it, so that a diagram
/// of `v` occurrences is `4v − 1` columns wide.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Slots(pub u32);

/// The size of a pixel, `k`, from [`MIN`](Self::MIN) to [`MAX`](Self::MAX).
///
/// A pixel and the selector before it take a *pitch* of `P = k(k + 2)`
/// slots: the selector one, the pixel `P − 1`. The pixel is a square of
/// `4P − 5` pixels a side. Its lined blocks are [`block_depth`] binders
/// deep, and its keeper, which fixes its height, [`keeper_depth`].
///
/// [`block_depth`]: Self::block_depth
/// [`keeper_depth`]: Self::keeper_depth
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct PixelSize {
    k: u32,
}

/// A pixel size outside the range a [`PixelSize`] allows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PixelSizeOutOfRange {
    /// The size asked for.
    pub requested: u32,
}

impl fmt::Display for PixelSizeOutOfRange {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "a pixel of size {} was asked for; the size is from {} to {}",
            self.requested,
            PixelSize::MIN,
            PixelSize::MAX
        )
    }
}

impl std::error::Error for PixelSizeOutOfRange {}

impl PixelSize {
    /// The smallest size: a pitch of eight slots.
    pub const MIN: u32 = 2;
    /// The largest size: a pitch of 4224 slots, a pixel 16 891 pixels a side.
    pub const MAX: u32 = 64;

    /// The size `k`.
    ///
    /// # Errors
    ///
    /// Fails if `k` is below [`MIN`](Self::MIN) or above [`MAX`](Self::MAX).
    pub const fn new(k: u32) -> Result<Self, PixelSizeOutOfRange> {
        if k < Self::MIN || k > Self::MAX {
            return Err(PixelSizeOutOfRange { requested: k });
        }
        Ok(Self { k })
    }

    /// `k`.
    #[must_use]
    pub const fn k(self) -> u32 {
        self.k
    }

    /// `P = k(k + 2)`: the slots from one pixel's selector to the next.
    #[must_use]
    pub const fn pitch(self) -> Slots {
        Slots(self.k * (self.k + 2))
    }

    /// The pixel's own slots, `P − 1`: every one but the selector's.
    #[must_use]
    pub const fn slots(self) -> Slots {
        Slots(self.pitch().0 - 1)
    }

    /// The side of the pixel's square, in pixels of the diagram: `4P − 5`.
    #[must_use]
    pub const fn side(self) -> u32 {
        4 * self.pitch().0 - 5
    }

    /// `g = 2P − 9`: the binders of the keeper, the bar that ends the pixel
    /// and reaches deepest, so that every shade has one height.
    #[must_use]
    pub const fn keeper_depth(self) -> u32 {
        2 * self.pitch().0 - 9
    }

    /// `h`: the binders of every other lined block, as many fewer than
    /// [`keeper_depth`](Self::keeper_depth) as the links below the blocks
    /// can need ([`margin`](Self::margin)).
    #[must_use]
    pub fn block_depth(self) -> u32 {
        self.keeper_depth() - self.margin()
    }

    /// The bands below the blocks that the links of the other units can
    /// reach: the tree of the longest block's slots, and the tree of the
    /// units before the last, for every number of marks.
    #[must_use]
    pub fn margin(self) -> u32 {
        let pitch = self.pitch().0;
        let mut margin = 1;
        for marks in 2..=pitch / 3 {
            let longest = pitch.div_ceil(marks) - 3;
            margin = margin.max(ceiling_log2(longest) + ceiling_log2(marks - 1));
        }
        margin
    }

    /// The bands in which every shade of the size draws its texture, in a
    /// picture of the pixel alone, its root free above it and its own binder
    /// the second band: below the links of the heads' dark slots, down to
    /// the last line of the blocks.
    #[must_use]
    pub fn texture_bands(self) -> std::ops::RangeInclusive<u32> {
        3 + ceiling_log2(self.pitch().0)..=self.block_depth() + 1
    }

    /// Every size, from [`MIN`](Self::MIN) to [`MAX`](Self::MAX).
    pub fn all() -> impl Iterator<Item = Self> {
        (Self::MIN..=Self::MAX).map(|k| Self { k })
    }
}

impl fmt::Display for PixelSize {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "k = {}", self.k)
    }
}

/// The levels of a balanced tree of `leaves` leaves: `⌈log₂ leaves⌉`, and
/// none for one leaf or none.
pub(super) const fn ceiling_log2(leaves: u32) -> u32 {
    if leaves <= 1 { 0 } else { u32::BITS - (leaves - 1).leading_zeros() }
}
