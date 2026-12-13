//! Sets of code points.

use super::code_point::{CodePoint, CodePointRange};

/// A set of code points, kept as the fewest ranges that cover it: sorted,
/// disjoint, and with a gap between any two.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct CodePointSet {
    ranges: Vec<CodePointRange>,
}

impl CodePointSet {
    /// The empty set.
    #[must_use]
    pub const fn new() -> Self {
        Self { ranges: Vec::new() }
    }

    /// The ranges of the set, in order, none touching the next.
    #[must_use]
    pub fn ranges(&self) -> &[CodePointRange] {
        &self.ranges
    }

    /// How many code points the set holds.
    #[must_use]
    pub fn len(&self) -> u32 {
        // The ranges are disjoint, so their lengths add up to at most the
        // number of code points, which fits.
        self.ranges.iter().map(|range| range.count()).sum()
    }

    /// Whether the set holds no code point.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Whether `code_point` is in the set.
    #[must_use]
    pub fn contains(&self, code_point: CodePoint) -> bool {
        let after = self.ranges.partition_point(|range| range.first() <= code_point);
        after > 0 && self.ranges[after - 1].contains(code_point)
    }
}

impl FromIterator<CodePointRange> for CodePointSet {
    /// The union of the ranges, which may come in any order and may
    /// overlap.
    fn from_iter<Ranges: IntoIterator<Item = CodePointRange>>(ranges: Ranges) -> Self {
        let mut sorted: Vec<CodePointRange> = ranges.into_iter().collect();
        sorted.sort_unstable();
        let mut merged: Vec<CodePointRange> = Vec::with_capacity(sorted.len());
        for range in sorted {
            match merged.last_mut() {
                // The previous range reaches this one or the code point
                // before it: the two are one range.
                Some(previous)
                    if previous.last().get().saturating_add(1) >= range.first().get() =>
                {
                    let last = previous.last().max(range.last());
                    *previous = CodePointRange::new(previous.first(), last)
                        .expect("a range grown at its end still ends after it starts");
                }
                _ => merged.push(range),
            }
        }
        Self { ranges: merged }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn range(first: u32, last: u32) -> CodePointRange {
        CodePointRange::new(CodePoint::new(first), CodePoint::new(last)).unwrap()
    }

    #[test]
    fn touching_and_overlapping_ranges_become_one_and_gaps_stay() {
        let set: CodePointSet =
            [range(10, 12), range(0, 3), range(4, 5), range(11, 20), range(30, 30)]
                .into_iter()
                .collect();
        assert_eq!(set.ranges(), [range(0, 5), range(10, 20), range(30, 30)]);
        assert_eq!(set.len(), 6 + 11 + 1);
        assert!(set.contains(CodePoint::new(5)) && !set.contains(CodePoint::new(6)));
        assert!(set.contains(CodePoint::new(30)) && !set.contains(CodePoint::new(31)));
        assert!(CodePointSet::new().is_empty() && !set.is_empty());
        assert!(!CodePointSet::new().contains(CodePoint::MIN));
    }

    #[test]
    fn a_range_that_ends_at_the_last_code_point_merges_without_overflow() {
        let set: CodePointSet =
            [range(0x10_FFFF, 0x10_FFFF), range(0, 0x10_FFFE)].into_iter().collect();
        assert_eq!(set.ranges(), [range(0, 0x10_FFFF)]);
        assert_eq!(set.len(), 0x11_0000);
    }

    proptest! {
        #[test]
        fn the_set_holds_exactly_the_code_points_of_its_ranges(
            bounds in proptest::collection::vec((0_u32..200, 0_u32..8), 0..12),
            probe in 0_u32..220,
        ) {
            let ranges: Vec<CodePointRange> =
                bounds.iter().map(|&(first, length)| range(first, first + length)).collect();
            let set: CodePointSet = ranges.iter().copied().collect();
            let probe = CodePoint::new(probe);
            prop_assert_eq!(set.contains(probe), ranges.iter().any(|range| range.contains(probe)));
            for pair in set.ranges().windows(2) {
                prop_assert!(pair[0].last().get() + 1 < pair[1].first().get());
            }
            let members = (0..220).filter(|&code| set.contains(CodePoint::new(code))).count();
            prop_assert_eq!(set.len() as usize, members);
        }
    }
}
