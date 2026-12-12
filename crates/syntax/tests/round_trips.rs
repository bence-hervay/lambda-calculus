//! Every format must reproduce exactly the term it was given.

use lambda_syntax::de_bruijn::{self, IndexBase};
use lambda_syntax::{blc, named};
use lambda_term::testing::{closed_trees, trees};
use lambda_term::{Depth, Index, TermId, TermStore};
use proptest::prelude::*;

const FREE_NAMES: [&str; 3] = ["free_outer", "b", "free_inner"];

/// The names in scope around `term` when it is printed with `given` names
/// for its innermost free variables, outermost first: generated names that
/// are not among `given` for the free variables beyond them, then `given`.
/// What it takes to read the text back.
fn names_in_scope(store: &TermStore, term: TermId, given: &[&str]) -> Vec<String> {
    let free_depth = store.free_depth(term).get() as usize;
    let generated = (0..)
        .map(named::default_name)
        .filter(|name| !given.contains(&name.as_str()))
        .take(free_depth.saturating_sub(given.len()));
    generated.chain(given.iter().map(|&name| name.to_owned())).collect()
}

/// Prints `term` with `given` names for its innermost free variables and
/// reads the text back with every name in scope.
fn printed_and_read_back(store: &mut TermStore, term: TermId, given: &[&str]) -> (String, TermId) {
    let print_options = named::PrintOptions { free_variables: given, ..Default::default() };
    let text = named::print_with(store, term, &print_options);
    let names = names_in_scope(store, term, given);
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let parse_options = named::ParseOptions { free_variables: &names, ..Default::default() };
    let read = named::parse_with(&text, store, &parse_options)
        .unwrap_or_else(|error| panic!("{}", error.render(&text)));
    (text, read)
}

#[test]
fn binders_named_past_many_free_variables_read_back() {
    // λ λ λ. 1002 0 (2 500), with a thousand free variables of which two
    // occur: the outermost, and the one at level 502. The binders are
    // named after all thousand.
    let mut store = TermStore::new();
    let outermost = store.var(Index::new(1_002));
    let innermost_binder = store.var(Index::ZERO);
    let outermost_binder = store.var(Index::new(2));
    let middle = store.var(Index::new(500));
    let left = store.app(outermost, innermost_binder);
    let right = store.app(outermost_binder, middle);
    let body = store.app(left, right);
    let term = store.abs_many(3, body);
    assert_eq!(store.free_depth(term), Depth::new(1_000));

    let (text, read) = printed_and_read_back(&mut store, term, &[]);
    assert_eq!(text, "λm38 n38 o38. a o38 (m38 i19)");
    assert_eq!(read, term);

    // Given names for the innermost two that are generated names too: the
    // free variables beyond them are named around them, and the binders
    // after all thousand, as before.
    let (text, read) = printed_and_read_back(&mut store, term, &["a", "i19"]);
    assert_eq!(text, "λm38 n38 o38. b o38 (m38 k19)");
    assert_eq!(read, term);
}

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
    fn named_text_round_trips_with_generated_names_for_free_variables(tree in trees(160, 3)) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let (text, read) = printed_and_read_back(&mut store, term, &[]);
        prop_assert_eq!(read, term, "text: {}", text);
        // A name given to the innermost free variable that is also a
        // generated name.
        let (text, read) = printed_and_read_back(&mut store, term, &["b"]);
        prop_assert_eq!(read, term, "text: {}", text);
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
