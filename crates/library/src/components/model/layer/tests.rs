//! Tests of the layer group.

use proptest::prelude::*;

use crate::StandardLibrary;
use crate::number::{Integer, Natural};
use crate::reference::Specified;
use crate::testing::{agrees, assert_agrees};
use crate::typed::{Fixed, Matrix};

/// Integers for machine numbers, row by row.
pub(in crate::components::model) fn integers<const D: usize, const T: usize>(
    rows: [[i64; D]; T],
) -> [[Integer; D]; T] {
    rows.map(|row| row.map(Integer::from))
}

/// Binary numerals for machine numbers.
pub(in crate::components::model) fn tokens<const T: usize>(numbers: [u64; T]) -> [Natural; T] {
    numbers.map(Natural::from)
}

#[test]
fn a_token_is_its_row_of_the_table_plus_its_position_and_past_the_table_its_position_alone() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let embedded = components
        .model
        .layer
        .embed::<4, 3, 3, 2>()
        .apply_to(integers([[1, 2], [10, 20], [100, 200]]), store)
        .apply_to(integers([[0, -1], [5, 5], [7, 7]]), store)
        .apply_to(tokens([2, 0, 3]), store);
    assert_eq!(embedded.reference(), Ok(&integers([[100, 199], [6, 7], [7, 7]])));
    assert_agrees(&mut library, &embedded);
}

#[test]
fn a_linear_map_rounds_every_dot_product_once_and_adds_the_bias_after() {
    // At scale 2: a quarter times a quarter, twice, is an eighth, which
    // rounds to a quarter; each product alone rounds to nothing.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let mapped = components
        .model
        .layer
        .linear::<2, 1, 2, 1>()
        .apply_to(2, store)
        .apply_to(integers([[1, 1]]), store)
        .apply_to([Integer::from(3)], store)
        .apply_to(integers([[1, 1]]), store);
    assert_eq!(mapped.reference(), Ok(&integers([[4]])));
    assert_agrees(&mut library, &mapped);
}

#[test]
fn the_rectifier_and_the_residual_sum_work_entry_by_entry() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let layers = components.model.layer;
    let store = library.store_mut();
    let sequence =
        Specified::<Matrix<Fixed<4>, 2, 3>>::value(integers([[-5, 0, 7], [3, -1, 2]]), store);
    let rectified = layers.positive_part::<4, 2, 3>().apply(&sequence, store);
    assert_eq!(rectified.reference(), Ok(&integers([[0, 0, 7], [3, 0, 2]])));
    let summed = layers.residual::<4, 2, 3>().apply(&sequence, store).apply(&rectified, store);
    assert_eq!(summed.reference(), Ok(&integers([[-5, 0, 14], [6, -1, 4]])));
    assert_agrees(&mut library, &rectified);
    assert_agrees(&mut library, &summed);
}

#[test]
fn the_unembedding_compares_exact_logits_and_takes_the_first_of_equal_ones() {
    // The logits of the first position are 4 and 5 units of 2^-4: rounded
    // to scale 2 both would be one unit, and the first token would win.
    // Those of the second are equal.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let chosen = components
        .model
        .layer
        .unembed::<2, 2, 2, 2>()
        .apply_to(integers([[2, 0], [1, 1]]), store)
        .apply_to(integers([[2, 3], [1, 1]]), store);
    assert_eq!(chosen.reference(), Ok(&tokens([1, 0])));
    assert_agrees(&mut library, &chosen);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn a_feed_forward_layer_between_embedding_and_unembedding_agrees_with_its_reference(
        table in proptest::array::uniform4(proptest::array::uniform3(-40_i64..40)),
        positions in proptest::array::uniform3(proptest::array::uniform3(-40_i64..40)),
        hidden in proptest::array::uniform2(proptest::array::uniform3(-40_i64..40)),
        hidden_bias in proptest::array::uniform2(-40_i64..40),
        output in proptest::array::uniform3(proptest::array::uniform2(-40_i64..40)),
        output_bias in proptest::array::uniform3(-40_i64..40),
        unembedding in proptest::array::uniform4(proptest::array::uniform3(-40_i64..40)),
        input in proptest::array::uniform3(0_u64..6),
    ) {
        // Width 3, a hidden layer of 2, four tokens and three positions at
        // scale 4: x + W₂ relu(W₁ x + b₁) + b₂, then the token.
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let layers = components.model.layer;
        let store = library.store_mut();
        let embedded = layers
            .embed::<4, 4, 3, 3>()
            .apply_to(integers(table), store)
            .apply_to(integers(positions), store)
            .apply_to(tokens(input), store);
        let widened = layers
            .linear::<4, 2, 3, 3>()
            .apply_to(4, store)
            .apply_to(integers(hidden), store)
            .apply_to(hidden_bias.map(Integer::from), store)
            .apply(&embedded, store);
        let rectified = layers.positive_part::<4, 3, 2>().apply(&widened, store);
        let narrowed = layers
            .linear::<4, 3, 2, 3>()
            .apply_to(4, store)
            .apply_to(integers(output), store)
            .apply_to(output_bias.map(Integer::from), store)
            .apply(&rectified, store);
        let summed = layers.residual::<4, 3, 3>().apply(&embedded, store).apply(&narrowed, store);
        let chosen =
            layers.unembed::<4, 4, 3, 3>().apply_to(integers(unembedding), store).apply(&summed, store);
        agrees(&mut library, &summed)?;
        agrees(&mut library, &chosen)?;
    }
}
