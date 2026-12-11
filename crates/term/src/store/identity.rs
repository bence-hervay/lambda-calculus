//! Telling stores apart.

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};

/// The identity of a [`TermStore`](super::TermStore).
///
/// A [`TermId`](super::TermId) is a position in the arena of one store and
/// means something else, or nothing, in any other. Whatever remembers facts
/// about terms by handle between calls therefore also remembers the identity
/// of the store the handles came from, and starts afresh when it is handed
/// another one.
///
/// Every store gets a new identity when it is created, and so does every
/// clone: a clone and its original agree on the handles they shared at the
/// time of cloning, but the next term built in either gets a handle that the
/// other may give to a different term.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct StoreId(NonZeroU64);

impl StoreId {
    /// An identity that no other store of this process has.
    pub(crate) fn fresh() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let raw = NEXT.fetch_add(1, Ordering::Relaxed);
        Self(NonZeroU64::new(raw).expect("fewer than 2^64 stores are created in one process"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_identities_are_all_different() {
        let identities: Vec<StoreId> = (0..100).map(|_| StoreId::fresh()).collect();
        for (position, left) in identities.iter().enumerate() {
            assert!(!identities[position + 1..].contains(left));
        }
    }

    #[test]
    fn an_optional_identity_is_one_word() {
        assert_eq!(size_of::<Option<StoreId>>(), size_of::<u64>());
    }
}
