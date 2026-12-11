//! Bounds on what the crate is willing to build.

/// The largest diagram and the largest bitmap the crate will build.
///
/// A diagram is as large as its term written out as a tree, and a store
/// keeps terms as graphs that can be exponentially smaller than their trees.
/// A bitmap grows with the *product* of the number of variables and the
/// nesting depth. Both sizes are therefore computed first and compared with
/// these limits before any memory is allocated for them; a request beyond a
/// limit is an error that states the size that was asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Limits {
    /// The most segments a diagram may consist of. A segment takes 24 bytes.
    pub maximum_segments: u64,
    /// The most pixels a bitmap may hold. A bitmap takes one bit per pixel,
    /// with every row rounded up to a whole byte.
    pub maximum_pixels: u64,
}

impl Limits {
    /// The default bound on segments: 2²² of them, about 100 MB.
    pub const DEFAULT_MAXIMUM_SEGMENTS: u64 = 1 << 22;

    /// The default bound on pixels: 2²⁸ of them, a square of 16384 pixels a
    /// side, which takes 32 MiB.
    pub const DEFAULT_MAXIMUM_PIXELS: u64 = 1 << 28;
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            maximum_segments: Self::DEFAULT_MAXIMUM_SEGMENTS,
            maximum_pixels: Self::DEFAULT_MAXIMUM_PIXELS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_are_the_documented_constants() {
        let limits = Limits::default();
        assert_eq!(limits.maximum_segments, 4_194_304);
        assert_eq!(limits.maximum_pixels, 16_384 * 16_384);
    }
}
