//! The free occurrences of a term, by de Bruijn index.
//!
//! The stem of a free occurrence runs up out of the term to a binder that
//! only the place of the term decides, so a term whose picture is not
//! drawn pixel by pixel still has to say how many stems leave it for each
//! binder above it: so many for index 0, so many for index 1, and so on.
//!
//! The lists of all terms live in one arena. A list is a slice of it and
//! a shift: the entries are kept in increasing order of their index as it
//! was when they were written, and the index of an entry in the list is
//! that number less the shift. An abstraction binds index 0 and lowers the
//! rest by one, which is the slice of its body without its first entry, if
//! that is index 0, and the shift one more: so a chain of abstractions
//! shares the one list at its bottom, and an application whose part has no
//! free variable shares the list of the other part. Only an application
//! both of whose parts have free variables writes a list of its own.

use lambda_term::Index;

/// The free occurrences of one term: a slice of the arena and a shift.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct FreeList {
    start: u32,
    length: u32,
    shift: u32,
}

impl FreeList {
    /// The list of a closed term.
    #[cfg(test)]
    pub(super) const EMPTY: Self = Self { start: 0, length: 0, shift: 0 };

    /// The number of distinct indices in the list.
    #[cfg(test)]
    pub(super) const fn len(self) -> u32 {
        self.length
    }

    /// Whether the term has no free variable.
    pub(super) const fn is_empty(self) -> bool {
        self.length == 0
    }
}

/// The arena of every free list, and what writing them cost.
#[derive(Clone, Debug, Default)]
pub(super) struct FreeLists {
    /// The index of every entry as it was written.
    indices: Vec<u32>,
    /// How many occurrences each entry stands for, modulo 2⁶⁴.
    counts: Vec<u64>,
}

impl FreeLists {
    /// No lists yet.
    pub(super) const fn new() -> Self {
        Self { indices: Vec::new(), counts: Vec::new() }
    }

    /// The number of entries written, over all lists.
    pub(super) fn entries(&self) -> usize {
        self.indices.len()
    }

    /// The bytes the entries take.
    pub(super) fn bytes(&self) -> usize {
        self.indices.capacity() * size_of::<u32>() + self.counts.capacity() * size_of::<u64>()
    }

    /// Forgets every list and keeps the memory.
    pub(super) fn clear(&mut self) {
        self.indices.clear();
        self.counts.clear();
    }

    /// The position of the next entry.
    ///
    /// # Panics
    ///
    /// Panics once the arena holds 2³² entries, which is running out of
    /// memory in all but name: the lists of a graph take that many only
    /// when its applications each have many free variables.
    fn next_position(&self) -> u32 {
        u32::try_from(self.indices.len()).expect("fewer than 2^32 entries of free lists")
    }

    /// The list of a variable of `index`: one occurrence of it.
    pub(super) fn variable(&mut self, index: Index) -> FreeList {
        let start = self.next_position();
        self.indices.push(index.get());
        self.counts.push(1);
        FreeList { start, length: 1, shift: 0 }
    }

    /// The list of an abstraction over a body whose list is `body`, and
    /// the number of occurrences the abstraction binds, modulo 2⁶⁴.
    pub(super) fn abstraction(&self, body: FreeList) -> (FreeList, u64) {
        let FreeList { start, length, shift } = body;
        let binds_first = length > 0 && self.indices[start as usize] == shift;
        if binds_first {
            let bound = self.counts[start as usize];
            (FreeList { start: start + 1, length: length - 1, shift: shift + 1 }, bound)
        } else {
            (FreeList { start, length, shift: shift + 1 }, 0)
        }
    }

    /// The list of an application of a function whose list is `function`
    /// to an argument whose list is `argument`.
    pub(super) fn application(&mut self, function: FreeList, argument: FreeList) -> FreeList {
        if argument.is_empty() {
            return function;
        }
        if function.is_empty() {
            return argument;
        }
        let start = self.next_position();
        let (mut left, mut right) = (0, 0);
        while left < function.length || right < argument.length {
            let next_left = (left < function.length).then(|| self.entry(function, left));
            let next_right = (right < argument.length).then(|| self.entry(argument, right));
            let (index, count) = match (next_left, next_right) {
                (Some((a, x)), Some((b, y))) if a == b => {
                    left += 1;
                    right += 1;
                    (a, x.wrapping_add(y))
                }
                (Some((a, x)), Some((b, _))) if a < b => {
                    left += 1;
                    (a, x)
                }
                (Some(_), Some((b, y))) | (None, Some((b, y))) => {
                    right += 1;
                    (b, y)
                }
                (Some((a, x)), None) => {
                    left += 1;
                    (a, x)
                }
                (None, None) => unreachable!("one of the lists has entries left"),
            };
            self.indices.push(index);
            self.counts.push(count);
        }
        let length = self.next_position() - start;
        FreeList { start, length, shift: 0 }
    }

    /// The index and the count of entry `position` of `list`.
    fn entry(&self, list: FreeList, position: u32) -> (u32, u64) {
        let at = (list.start + position) as usize;
        (self.indices[at] - list.shift, self.counts[at])
    }

    /// The entries of `list`: every index with a free occurrence, in
    /// increasing order, and its number of occurrences modulo 2⁶⁴.
    pub(super) fn iter(&self, list: FreeList) -> impl Iterator<Item = (Index, u64)> + '_ {
        (0..list.length).map(move |position| {
            let (index, count) = self.entry(list, position);
            (Index::new(index), count)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries(lists: &FreeLists, list: FreeList) -> Vec<(u32, u64)> {
        lists.iter(list).map(|(index, count)| (index.get(), count)).collect()
    }

    #[test]
    fn an_abstraction_binds_index_zero_and_lowers_the_rest_without_writing() {
        let mut lists = FreeLists::new();
        let zero = lists.variable(Index::new(0));
        let two = lists.variable(Index::new(2));
        let both = lists.application(zero, two);
        assert_eq!(entries(&lists, both), [(0, 1), (2, 1)]);
        let written = lists.entries();
        let (inner, bound) = lists.abstraction(both);
        assert_eq!((entries(&lists, inner), bound), (vec![(1, 1)], 1));
        let (outer, bound) = lists.abstraction(inner);
        assert_eq!((entries(&lists, outer), bound), (vec![(0, 1)], 0));
        let (closed, bound) = lists.abstraction(outer);
        assert_eq!((entries(&lists, closed), bound), (vec![], 1));
        assert!(closed.is_empty());
        assert_eq!(lists.entries(), written, "abstractions write nothing");
    }

    #[test]
    fn an_application_adds_the_counts_of_equal_indices_and_shares_a_closed_part() {
        let mut lists = FreeLists::new();
        let one = lists.variable(Index::new(1));
        let three = lists.variable(Index::new(3));
        let left = lists.application(one, three);
        let right = lists.application(three, one);
        let both = lists.application(left, right);
        assert_eq!(entries(&lists, both), [(1, 2), (3, 2)]);
        assert_eq!(both.len(), 2);
        let written = lists.entries();
        assert_eq!(lists.application(both, FreeList::EMPTY), both);
        assert_eq!(lists.application(FreeList::EMPTY, both), both);
        assert_eq!(lists.entries(), written);
    }

    #[test]
    fn lists_with_different_shifts_merge_by_their_indices() {
        let mut lists = FreeLists::new();
        let zero = lists.variable(Index::new(0));
        let four = lists.variable(Index::new(4));
        let body = lists.application(zero, four);
        // λ. 0 4 has index 3 free, with a shift of one.
        let (lowered, _) = lists.abstraction(body);
        let two = lists.variable(Index::new(2));
        let three = lists.variable(Index::new(3));
        let merged = lists.application(lowered, two);
        assert_eq!(entries(&lists, merged), [(2, 1), (3, 1)]);
        let merged = lists.application(three, lowered);
        assert_eq!(entries(&lists, merged), [(3, 2)]);
    }
}
