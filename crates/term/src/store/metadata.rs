//! Facts about a node that are computed once, when the node is created.

use crate::binding::Depth;

/// Cached facts about a term, packed into one word next to its node.
///
/// Bit 0 records whether the term contains a beta-redex; the remaining bits
/// hold the term's free depth.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Metadata(u32);

impl Metadata {
    const REDEX_BIT: u32 = 1;

    pub(crate) const fn new(free_depth: Depth, has_redex: bool) -> Self {
        Self((free_depth.get() << 1) | has_redex as u32)
    }

    pub(crate) const fn free_depth(self) -> Depth {
        Depth::new(self.0 >> 1)
    }

    pub(crate) const fn has_redex(self) -> bool {
        self.0 & Self::REDEX_BIT != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_facts_survive_packing() {
        for depth in [Depth::ZERO, Depth::new(1), Depth::new(12_345), Depth::MAX] {
            for has_redex in [false, true] {
                let metadata = Metadata::new(depth, has_redex);
                assert_eq!(metadata.free_depth(), depth);
                assert_eq!(metadata.has_redex(), has_redex);
            }
        }
    }
}
