use lambda_term::analysis::measure;

use super::*;

#[test]
fn a_church_numeral_is_as_large_as_its_number_and_a_binary_one_as_its_logarithm() {
    let mut store = TermStore::new();
    for (number, bits) in [(0_u64, 0), (1, 1), (255, 8), (256, 9), (u64::MAX, 64)] {
        let binary = Binary::encode(&natural(number), &mut store).term();
        // Four nodes for the end, and five for every bit.
        assert_eq!(measure(&store, binary).tree_nodes, 4 + 5 * bits, "{number}");
    }
    for number in [0_u64, 1, 255, 256] {
        let church = Church::encode(&number, &mut store).term();
        // Two abstractions, the final x, and an application of f per unit.
        assert_eq!(measure(&store, church).tree_nodes, 3 + 2 * number, "{number}");
    }
}

#[test]
fn a_church_numeral_for_a_million_is_built_and_read_without_recursion() {
    let mut store = TermStore::new();
    let million = Church::encode(&1_000_000, &mut store);
    assert!(store.len() <= 1_000_010);
    assert_eq!(million.decode(&store), Ok(1_000_000));
}

#[test]
fn a_long_list_is_built_and_read_without_recursion() {
    let mut store = TermStore::new();
    let numbers: Vec<Natural> = (0..200_000).map(natural).collect();
    let list = <List<Binary>>::encode(&numbers, &mut store);
    assert_eq!(list.decode(&store), Ok(numbers));
}

#[test]
fn a_binary_numeral_has_as_many_bits_as_its_number_needs() {
    let mut store = TermStore::new();
    for number in [natural(u64::MAX), natural(1 << 63), Natural::one() << 64] {
        let numeral = Binary::encode(&number, &mut store);
        assert_eq!(numeral.decode(&store), Ok(number));
    }
    // A number of ten thousand bits, a hundred and fifty machine words.
    let huge = (Natural::one() << 10_000).predecessor();
    let numeral = Binary::encode(&huge, &mut store);
    assert_eq!(measure(&store, numeral.term()).tree_nodes, 4 + 5 * 10_000);
    assert_eq!(numeral.decode(&store), Ok(huge));
}

#[test]
fn a_numeral_of_a_million_bits_is_built_and_read_without_recursion() {
    let mut store = TermStore::new();
    let number = Natural::one() << 1_000_000;
    let numeral = Binary::encode(&number, &mut store);
    assert_eq!(numeral.decode(&store).map(|decoded| decoded.bit_length()), Ok(1_000_001));
}
