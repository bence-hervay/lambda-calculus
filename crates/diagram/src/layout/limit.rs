//! The bound on how many segments are built.

use std::fmt;

/// The most segments a diagram that is being built may consist of.
///
/// A diagram is as large as its term written out as a tree, and a store
/// keeps terms as graphs that can be exponentially smaller than their
/// trees. The number of segments is therefore worked out on the graph and
/// compared with this limit before the first segment exists. A segment
/// takes 20 bytes, so the [default](Self::DEFAULT) allows a list of 80 MiB.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SegmentLimit(u64);

impl SegmentLimit {
    /// 2²² segments, a little over four million.
    pub const DEFAULT: Self = Self(1 << 22);

    /// No bound but the memory of the machine: a list that cannot be
    /// allocated is an [error](crate::LayoutError::OutOfMemory), not a
    /// crash.
    pub const UNLIMITED: Self = Self(u64::MAX);

    /// A limit of exactly `segments` segments.
    #[must_use]
    pub const fn segments(segments: u64) -> Self {
        Self(segments)
    }

    /// The number of segments allowed.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// The [default](Self::DEFAULT) limit.
impl Default for SegmentLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl fmt::Display for SegmentLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_the_documented_constant() {
        assert_eq!(SegmentLimit::default(), SegmentLimit::DEFAULT);
        assert_eq!(SegmentLimit::DEFAULT.get(), 4_194_304);
        assert_eq!(SegmentLimit::segments(7).get(), 7);
        assert_eq!(SegmentLimit::segments(7).to_string(), "7");
        assert!(SegmentLimit::DEFAULT < SegmentLimit::UNLIMITED);
        assert_eq!(size_of::<SegmentLimit>(), size_of::<u64>());
    }
}
