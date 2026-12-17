//! Tables by position that take memory only where they are written.

/// A value for every position, `vacant` until it is written.
///
/// Memory is taken [`CHUNK`](Self::CHUNK) positions at a time, and only for
/// a chunk with a position that has been written: writing one position far
/// out costs one chunk, not a table as long as the position. A chunk no
/// longer used is kept, made vacant again, for the next one needed.
pub(crate) struct ChunkedTable<T> {
    vacant: T,
    /// For each run of [`CHUNK`](Self::CHUNK) positions, its values if one
    /// of them has been written.
    chunks: Vec<Option<Box<[T; CHUNK]>>>,
    /// Chunks made vacant again, to be used before any is allocated.
    spare: Vec<Box<[T; CHUNK]>>,
}

/// The number of positions whose values are allocated together.
const CHUNK: usize = 1 << 10;

impl<T: Copy> ChunkedTable<T> {
    /// The number of positions whose values are allocated together.
    #[cfg(test)]
    pub(crate) const CHUNK: usize = CHUNK;

    /// A table in which every position holds `vacant`.
    pub(crate) const fn new(vacant: T) -> Self {
        Self { vacant, chunks: Vec::new(), spare: Vec::new() }
    }

    /// The value at `position`.
    #[inline(always)]
    pub(crate) fn get(&self, position: usize) -> T {
        match self.chunks.get(position / CHUNK) {
            Some(Some(chunk)) => chunk[position % CHUNK],
            Some(None) | None => self.vacant,
        }
    }

    /// Writes `value` at `position`.
    #[inline]
    pub(crate) fn set(&mut self, position: usize, value: T) {
        match self.chunks.get_mut(position / CHUNK) {
            Some(Some(chunk)) => chunk[position % CHUNK] = value,
            Some(None) | None => self.set_in_new_chunk(position, value),
        }
    }

    /// Writes `value` at `position`, whose chunk has not been allocated.
    #[cold]
    #[inline(never)]
    fn set_in_new_chunk(&mut self, position: usize, value: T) {
        let index = position / CHUNK;
        if self.chunks.len() <= index {
            self.chunks.resize_with(index + 1, || None);
        }
        let Self { vacant, chunks, spare } = self;
        let chunk = chunks[index]
            .get_or_insert_with(|| spare.pop().unwrap_or_else(|| Box::new([*vacant; CHUNK])));
        chunk[position % CHUNK] = value;
    }

    /// Makes every position from `length` on vacant again.
    pub(crate) fn truncate(&mut self, length: usize) {
        let kept = length.div_ceil(CHUNK);
        if let Some(Some(last)) =
            self.chunks.get_mut(length / CHUNK).filter(|_| !length.is_multiple_of(CHUNK))
        {
            last[length % CHUNK..].fill(self.vacant);
        }
        for mut chunk in self.chunks.drain(kept.min(self.chunks.len())..).flatten() {
            chunk.fill(self.vacant);
            self.spare.push(chunk);
        }
    }

    /// Makes every position vacant again.
    pub(crate) fn clear(&mut self) {
        self.truncate(0);
    }

    /// The number of chunks allocated for positions that have been written.
    #[cfg(test)]
    pub(crate) fn chunks_in_use(&self) -> usize {
        self.chunks.iter().flatten().count()
    }

    /// The number of positions the chunks in use span, up to the last.
    #[cfg(test)]
    pub(crate) fn span(&self) -> usize {
        self.chunks.len() * CHUNK
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LATE: usize = 100 * CHUNK + 7;

    #[test]
    fn every_position_is_vacant_until_written() {
        let mut table = ChunkedTable::new(0_u32);
        assert_eq!(table.get(0), 0);
        assert_eq!(table.get(LATE), 0);
        table.set(LATE, 5);
        table.set(3, 6);
        assert_eq!((table.get(LATE), table.get(3)), (5, 6));
        for position in [0, 2, 4, CHUNK, LATE - 1, LATE + 1, LATE * 2] {
            assert_eq!(table.get(position), 0, "position {position}");
        }
        table.set(LATE, 8);
        assert_eq!(table.get(LATE), 8);
    }

    #[test]
    fn a_position_far_out_takes_one_chunk() {
        let mut table = ChunkedTable::new(0_u64);
        table.set(LATE, 1);
        assert_eq!(table.chunks_in_use(), 1);
        table.set(LATE + 1, 1);
        table.set(LATE - 7, 1);
        assert_eq!(table.chunks_in_use(), 1);
        table.set(LATE + CHUNK, 1);
        assert_eq!(table.chunks_in_use(), 2);
    }

    #[test]
    fn truncating_makes_the_later_positions_vacant_and_keeps_the_earlier() {
        let mut table = ChunkedTable::new(0_u32);
        let written = [0, 5, CHUNK - 1, CHUNK, CHUNK + 5, 3 * CHUNK + 1];
        for (value, &position) in (1..).zip(&written) {
            table.set(position, value);
        }
        // In the middle of a chunk, at the start of one, and past the end.
        for length in [CHUNK + 3, CHUNK, 10 * CHUNK] {
            let mut truncated = ChunkedTable::new(0_u32);
            for (value, &position) in (1..).zip(&written) {
                truncated.set(position, value);
            }
            truncated.truncate(length);
            for (value, &position) in (1..).zip(&written) {
                let expected = if position < length { value } else { 0 };
                assert_eq!(truncated.get(position), expected, "{position} after {length}");
            }
            assert!(truncated.span() <= length.div_ceil(CHUNK) * CHUNK, "after {length}");
        }
        table.clear();
        assert!(written.iter().all(|&position| table.get(position) == 0));
        assert_eq!(table.chunks_in_use(), 0);
    }

    #[test]
    fn a_chunk_given_up_is_used_again_and_vacant() {
        let mut table = ChunkedTable::new(0_u32);
        table.set(LATE, 9);
        table.set(2, 9);
        table.clear();
        assert_eq!(table.spare.len(), 2);
        table.set(CHUNK + 1, 4);
        assert_eq!(table.spare.len(), 1, "a spare chunk was taken");
        let chunk = table.chunks[1].as_ref().expect("in use");
        assert!(chunk.iter().enumerate().all(|(at, &value)| value == u32::from(at == 1) * 4));
    }
}
