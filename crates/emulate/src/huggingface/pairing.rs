//! The two ways of pairing a head's entries for rotary positions, and the
//! reordering of rows that turns one into the other.
//!
//! The forward pass of this crate turns adjacent entries, `(2i, 2i + 1)`,
//! of each head by the angle of pair `i`, as llama2.c does. A Hugging Face
//! Llama checkpoint is trained to turn entry `i` with entry `i + d/2` of a
//! head of width `d` instead, by the same angle. The two agree once the
//! rows of the query and key weights are reordered within each head, so
//! that row `2i` of a head is the file's row `i` and row `2i + 1` the
//! file's row `i + d/2`: the pass then turns the very pairs the checkpoint
//! was trained to turn.
//!
//! Queries and keys move together, so every score, the sum over a head of
//! a query's entries times a key's, adds the same products. In exact
//! arithmetic it is the same number. In floats the products are added in
//! another order than they would be in the file's order, so a score may
//! differ in its last bits from one computed in the file's order. That is
//! accepted: the reference implementation fixes no order of addition
//! either. Values and the output weights are not reordered.

/// The file's row that row `row` of a reordered query or key matrix is,
/// for heads of width `head_width`.
///
/// # Panics
///
/// Panics unless `head_width` is even and not zero.
#[must_use]
pub const fn file_row(row: usize, head_width: usize) -> usize {
    assert!(head_width > 0 && head_width.is_multiple_of(2), "heads of pairs");
    let (head, within) = (row / head_width, row % head_width);
    let half = head_width / 2;
    let file_within = if within % 2 == 0 { within / 2 } else { half + within / 2 };
    head * head_width + file_within
}

/// The row of a reordered query or key matrix that the file's row `row`
/// becomes, for heads of width `head_width`: the inverse of [`file_row`].
///
/// # Panics
///
/// Panics unless `head_width` is even and not zero.
#[must_use]
pub const fn model_row(row: usize, head_width: usize) -> usize {
    assert!(head_width > 0 && head_width.is_multiple_of(2), "heads of pairs");
    let (head, within) = (row / head_width, row % head_width);
    let half = head_width / 2;
    let model_within = if within < half { 2 * within } else { 2 * (within - half) + 1 };
    head * head_width + model_within
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::float::Mathematics;
    use crate::float::operations::{rotary_angle, rotate};

    #[test]
    fn the_reordering_and_its_inverse_undo_each_other() {
        for head_width in [2, 4, 8, 64] {
            for row in 0..3 * head_width {
                assert_eq!(model_row(file_row(row, head_width), head_width), row);
                assert_eq!(file_row(model_row(row, head_width), head_width), row);
            }
        }
        let rows: Vec<usize> = (0..8).map(|row| file_row(row, 4)).collect();
        assert_eq!(rows, [0, 2, 1, 3, 4, 6, 5, 7]);
        let rows: Vec<usize> = (0..6).map(|row| file_row(row, 6)).collect();
        assert_eq!(rows, [0, 3, 1, 4, 2, 5]);
    }

    /// Turns each head of `vector` the way a Hugging Face Llama does:
    /// entry `i` with entry `i + d/2`, by the angle of pair `i`, written
    /// directly from that definition.
    fn rotate_halves(vector: &mut [f32], head_width: usize, position: u32, base: f32) {
        let half = head_width / 2;
        for head in vector.chunks_exact_mut(head_width) {
            for i in 0..half {
                let angle = rotary_angle(Mathematics::Host, position, i, head_width, base);
                let (cosine, sine) = (angle.cos(), angle.sin());
                let (a, b) = (head[i], head[i + half]);
                head[i] = a * cosine - b * sine;
                head[i + half] = a * sine + b * cosine;
            }
        }
    }

    /// A query or key in the file's order, reordered as the rows are.
    fn reordered(vector: &[f32], head_width: usize) -> Vec<f32> {
        (0..vector.len()).map(|row| vector[file_row(row, head_width)]).collect()
    }

    #[test]
    fn turning_reordered_pairs_is_turning_halves_reordered() {
        let head_width = 8;
        let base = 100_000.0;
        let query: Vec<f32> =
            (0..2 * head_width).map(|entry| (entry as f32 * 0.37).sin()).collect();
        for position in [0, 1, 7, 300] {
            let mut halves = query.clone();
            rotate_halves(&mut halves, head_width, position, base);
            let mut pairs = reordered(&query, head_width);
            rotate(Mathematics::Host, &mut pairs, head_width, position, base);
            assert_eq!(pairs, reordered(&halves, head_width), "position {position}");
        }
    }

    #[test]
    fn scores_of_reordered_queries_and_keys_are_the_same_sums() {
        let head_width = 8;
        let base = 10_000.0;
        let query: Vec<f32> = (0..head_width).map(|entry| (entry as f32 * 0.61).cos()).collect();
        let key: Vec<f32> = (0..head_width).map(|entry| (entry as f32 * 0.23).sin()).collect();
        let (mut query_halves, mut key_halves) = (query.clone(), key.clone());
        rotate_halves(&mut query_halves, head_width, 5, base);
        rotate_halves(&mut key_halves, head_width, 2, base);
        let mut query_pairs = reordered(&query, head_width);
        let mut key_pairs = reordered(&key, head_width);
        rotate(Mathematics::Host, &mut query_pairs, head_width, 5, base);
        rotate(Mathematics::Host, &mut key_pairs, head_width, 2, base);
        let score = |left: &[f32], right: &[f32]| -> f64 {
            left.iter().zip(right).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum()
        };
        let in_file_order = score(&query_halves, &key_halves);
        let reordered_score = score(&query_pairs, &key_pairs);
        // The products are the same; summed in f64 the two orders agree
        // far below the precision of an f32.
        assert!((in_file_order - reordered_score).abs() < 1e-12);
    }
}
