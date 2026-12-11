//! Where the entry of a term is: from arena positions to slots.

/// The number of bits of a position that one level of the tree consumes.
const BITS_PER_LEVEL: u32 = 8;

/// The number of cells in a block: one for each value of a byte.
pub(super) const BLOCK_CELLS: usize = 1 << BITS_PER_LEVEL;

/// How far a position is shifted to select its cell on each of the three
/// inner levels, from the root down. The lowest byte selects the cell of the
/// leaf.
const INNER_SHIFTS: [u32; 3] = [24, 16, 8];

/// The most blocks an index needs for one entry: the root, and one block on
/// each of the three levels below it.
#[cfg(test)]
pub(super) const BLOCKS_PER_ENTRY: usize = INNER_SHIFTS.len() + 1;

/// A map from 32-bit positions to 32-bit slots, as a tree with a fan-out of
/// 256: four levels, one for each byte of a position.
///
/// All blocks live in one vector. Block 0 is the root. A cell of the root or
/// of a block on the two levels below it holds the number of a child block; a
/// cell of a leaf holds a slot plus one. Zero means that nothing is there, in
/// both. A block is created when the first position in its range is
/// inserted, so the tree only has the blocks its entries need.
#[derive(Clone, Default)]
pub(super) struct SlotIndex {
    cells: Vec<u32>,
}

impl SlotIndex {
    /// An index without positions. It owns no memory yet.
    pub(super) const fn new() -> Self {
        Self { cells: Vec::new() }
    }

    /// The cell of `block` that `position` selects when shifted by `shift`.
    const fn cell(block: u32, position: u32, shift: u32) -> usize {
        ((block as usize) << BITS_PER_LEVEL) | ((position >> shift) as usize & (BLOCK_CELLS - 1))
    }

    /// The slot recorded for `position`, if there is one.
    pub(super) fn get(&self, position: u32) -> Option<u32> {
        // Only the root can be missing: every block number in a cell is that
        // of a block that exists.
        let mut block = *self.cells.get(Self::cell(0, position, INNER_SHIFTS[0]))?;
        for shift in &INNER_SHIFTS[1..] {
            if block == 0 {
                return None;
            }
            block = self.cells[Self::cell(block, position, *shift)];
        }
        if block == 0 {
            return None;
        }
        self.cells[Self::cell(block, position, 0)].checked_sub(1)
    }

    /// Records `slot` for `position`, unless a slot is recorded for it
    /// already: that one is kept and returned.
    ///
    /// # Panics
    ///
    /// Panics if `slot` is `u32::MAX`.
    pub(super) fn claim(&mut self, position: u32, slot: u32) -> Option<u32> {
        let stored = slot.checked_add(1).expect("a table holds fewer than 2^32 - 1 entries");
        if self.cells.is_empty() {
            self.cells.resize(BLOCK_CELLS, 0);
        }
        let mut block = 0;
        for shift in INNER_SHIFTS {
            let cell = Self::cell(block, position, shift);
            block = self.cells[cell];
            if block == 0 {
                block = self.new_block();
                self.cells[cell] = block;
            }
        }
        let cell = &mut self.cells[Self::cell(block, position, 0)];
        match cell.checked_sub(1) {
            Some(existing) => Some(existing),
            None => {
                *cell = stored;
                None
            }
        }
    }

    /// Appends an empty block and returns its number.
    fn new_block(&mut self) -> u32 {
        // With 2^32 positions there are at most 2^24 leaves and fewer inner
        // blocks than that, so block numbers fit.
        let number = u32::try_from(self.cells.len() >> BITS_PER_LEVEL).expect("few blocks");
        self.cells.resize(self.cells.len() + BLOCK_CELLS, 0);
        number
    }

    /// Forgets every position. The memory is kept for the blocks to come.
    pub(super) fn clear(&mut self) {
        self.cells.clear();
    }

    /// The number of cells in all blocks.
    pub(super) fn cells(&self) -> usize {
        self.cells.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_index_has_no_cells_and_finds_nothing() {
        let index = SlotIndex::default();
        assert_eq!(index.cells(), 0);
        assert_eq!(index.get(0), None);
        assert_eq!(index.get(u32::MAX), None);
    }

    #[test]
    fn positions_read_back_what_was_recorded_for_them() {
        let mut index = SlotIndex::default();
        let positions = [0, 1, 255, 256, 65_535, 65_536, 16_777_215, 16_777_216, u32::MAX - 1];
        for (slot, position) in (0..).zip(positions) {
            assert_eq!(index.claim(position, slot), None);
        }
        for (slot, position) in (0..).zip(positions) {
            assert_eq!(index.get(position), Some(slot), "position {position}");
        }
        for absent in [2, 254, 257, 65_534, 65_537, 16_777_217, u32::MAX] {
            assert_eq!(index.get(absent), None, "position {absent}");
        }
    }

    #[test]
    fn a_position_keeps_the_slot_it_claimed_first() {
        let mut index = SlotIndex::default();
        assert_eq!(index.claim(77, 0), None);
        let cells = index.cells();
        assert_eq!(index.claim(77, 5), Some(0));
        assert_eq!(index.get(77), Some(0));
        assert_eq!(index.cells(), cells);
    }

    #[test]
    fn neighbours_share_their_blocks() {
        let mut index = SlotIndex::default();
        index.claim(1_000_000, 0);
        assert_eq!(index.cells(), BLOCKS_PER_ENTRY * BLOCK_CELLS);
        // The rest of the same leaf costs nothing more.
        let first_of_leaf = 1_000_000 & !0xFF;
        for (slot, position) in (1..).zip(first_of_leaf..first_of_leaf + 256) {
            index.claim(position, slot);
        }
        assert_eq!(index.cells(), BLOCKS_PER_ENTRY * BLOCK_CELLS);
        // The next leaf is one more block, under the same parents.
        index.claim(first_of_leaf + 256, 999);
        assert_eq!(index.cells(), (BLOCKS_PER_ENTRY + 1) * BLOCK_CELLS);
    }

    #[test]
    fn an_entry_never_costs_more_than_a_block_per_level() {
        // Positions that differ in their top byte share nothing but the root.
        let mut index = SlotIndex::default();
        for (slot, top) in (0..).zip([0_u32, 3, 200, 255]) {
            index.claim(top << 24 | 0x12_3456, slot);
        }
        assert_eq!(index.cells(), (1 + 4 * 3) * BLOCK_CELLS);
    }

    #[test]
    fn clearing_forgets_everything_and_keeps_the_memory() {
        let mut index = SlotIndex::default();
        for position in 0..10_000 {
            index.claim(position * 7, position);
        }
        let capacity = index.cells.capacity();
        index.clear();
        assert_eq!(index.cells(), 0);
        assert_eq!(index.get(7), None);
        assert_eq!(index.cells.capacity(), capacity);
        // Recycled blocks start out empty.
        index.claim(70_000, 3);
        assert_eq!(index.get(70_000), Some(3));
        assert_eq!(index.get(7), None);
        assert_eq!(index.get(69_993), None);
    }

    #[test]
    #[should_panic(expected = "fewer than 2^32 - 1 entries")]
    fn the_last_slot_number_is_refused() {
        SlotIndex::default().claim(0, u32::MAX);
    }
}
