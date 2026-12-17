//! The library's tables of the powers of the softmax, the gate function
//! and the rotary angles, read in `i64` by the native pass. They are made
//! by the library, the one definition of each, and converted once, when
//! the model is made.

use lambda_library::{GateTable, PowerTable, RotaryTable};

/// A [`PowerTable`]'s entries in `i64`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct Powers(Vec<i64>);

impl Powers {
    /// The entries of `table`, each below 2⁶² as its widths allow.
    pub(super) fn new(table: &PowerTable) -> Self {
        let entries = table.entries().iter().map(|entry| {
            u64::try_from(entry)
                .ok()
                .and_then(|power| i64::try_from(power).ok())
                .expect("a power below 2⁶²")
        });
        Self(entries.collect())
    }

    /// `2^−distance` at the table's fractions: zero past the table.
    pub(super) fn get(&self, distance: u64) -> i64 {
        usize::try_from(distance).ok().and_then(|index| self.0.get(index)).copied().unwrap_or(0)
    }
}

/// A [`GateTable`]'s entries in `i64`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct Gates {
    /// The first gate above the table; the table starts at its negation.
    limit: i64,
    entries: Vec<i64>,
}

impl Gates {
    /// The entries of `table`, each as small as its gate.
    pub(super) fn new(table: &GateTable) -> Self {
        let entries = table
            .entries()
            .iter()
            .map(|entry| i64::try_from(entry).expect("a gate within the table"));
        Self { limit: table.limit(), entries: entries.collect() }
    }

    /// The gate function of `gate`: zero below the table and `gate` itself
    /// above it.
    pub(super) fn get(&self, gate: i64) -> i64 {
        if gate < -self.limit {
            0
        } else if gate >= self.limit {
            gate
        } else {
            self.entries
                [usize::try_from(gate + self.limit).unwrap_or_else(|_| unreachable!("in range"))]
        }
    }
}

/// A [`RotaryTable`]'s cosines and sines in `i64`, a row a position.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct Rotary {
    pairs: usize,
    entries: Vec<(i64, i64)>,
}

impl Rotary {
    /// The rows of `table`, every one of `pairs` pairs.
    pub(super) fn new(table: &RotaryTable, pairs: usize) -> Self {
        let entries = (0..table.positions())
            .flat_map(|position| table.row(position))
            .map(|(cosine, sine)| {
                let small =
                    |entry| i64::try_from(entry).expect("an angle's cosine or sine below 2⁶²");
                (small(cosine), small(sine))
            })
            .collect();
        Self { pairs, entries }
    }

    /// The cosine and sine of every pair at `position`.
    ///
    /// # Panics
    ///
    /// Panics if `position` is past the table.
    pub(super) fn row(&self, position: usize) -> &[(i64, i64)] {
        &self.entries[position * self.pairs..(position + 1) * self.pairs]
    }
}
