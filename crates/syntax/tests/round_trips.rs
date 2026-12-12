//! Every format must reproduce exactly the term it was given.

use lambda_syntax::de_bruijn::{self, IndexBase};
use lambda_syntax::{blc, named};
use lambda_term::testing::{closed_trees, trees};
use lambda_term::{Depth, TermStore};
use proptest::prelude::*;

const FREE_NAMES: [&str; 3] = ["free_outer", "b", "free_inner"];

proptest! {
    #[test]
    fn named_text_round_trips(tree in closed_trees(160)) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let text = named::print(&store, term);
        prop_assert_eq!(named::parse(&text, &mut store), Ok(term), "text: {}", text);
    }

    #[test]
    fn named_text_round_trips_with_free_variables(tree in trees(160, 3)) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let print_options =
            named::PrintOptions { free_variables: &FREE_NAMES, ..Default::default() };
        let text = named::print_with(&store, term, &print_options);
        let parse_options =
            named::ParseOptions { free_variables: &FREE_NAMES, ..Default::default() };
        prop_assert_eq!(named::parse_with(&text, &mut store, &parse_options), Ok(term), "text: {}", text);
    }

    #[test]
    fn de_bruijn_text_round_trips_in_both_bases(tree in trees(160, 2)) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        for base in [IndexBase::Zero, IndexBase::One] {
            let text = de_bruijn::print(&store, term, base);
            let options = de_bruijn::ParseOptions { base, free_depth: Depth::new(2) };
            prop_assert_eq!(de_bruijn::parse_with(&text, &mut store, &options), Ok(term), "text: {}", text);
        }
    }

    #[test]
    fn binary_round_trips_through_bits_text_and_bytes(tree in closed_trees(160)) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let bits = blc::encode(&store, term);
        prop_assert_eq!(bits.len() as u64, blc::encoded_length(&store, term));
        prop_assert_eq!(blc::decode(&bits, &mut store), Ok(term));

        let from_text = blc::Bits::from_text(&bits.to_text()).unwrap();
        prop_assert_eq!(&from_text, &bits);

        // Bytes pad the last byte with zeros, so only a prefix decode applies.
        let from_bytes = blc::Bits::from_bytes(bits.as_bytes());
        let decoded = blc::decode_prefix(&from_bytes, &mut store);
        prop_assert_eq!(decoded, Ok((term, bits.end())));
        let mut padding = from_bytes.after(bits.end());
        prop_assert!(padding.len() < 8);
        prop_assert!(padding.all(|bit| !bit));
    }

    #[test]
    fn whatever_decodes_encodes_back_to_the_bits_it_came_from(
        raw in proptest::collection::vec(any::<bool>(), 0..96),
    ) {
        let bits: blc::Bits = raw.iter().copied().collect();
        let mut store = TermStore::new();
        if let Ok((term, end)) = blc::decode_prefix(&bits, &mut store) {
            let reencoded = blc::encode(&store, term);
            prop_assert_eq!(reencoded.end(), end);
            prop_assert!(reencoded.iter().eq(bits.iter().take(reencoded.len())));
        }
    }
}
