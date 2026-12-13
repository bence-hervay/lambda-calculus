use proptest::prelude::*;

use super::sip_hash::sip_hash_128;
use super::*;
use crate::analysis::measure;
use crate::binding::Index;
use crate::store::{TermId, TermStore};
use crate::testing::{
    abs, app, church_numeral, doubled, small_trees, trees, var, with_small_stack,
};
use crate::tree::TermTree;

#[test]
fn sip_hash_gives_the_published_vectors() {
    // The reference's vectors for SipHash-2-4 with a 128-bit output: the
    // key is the bytes 0 to 15 and the message of length n the bytes 0 to
    // n − 1. Each pair is the output's first eight bytes and its last
    // eight, read as little-endian words; only whole words are hashed here.
    let published: [(usize, [u64; 2]); 6] = [
        (0, [0xe6a8_25ba_047f_81a3, 0x9302_55c7_1472_f66d]),
        (8, [0x61f5_5862_baa9_623b, 0xb497_14f3_64e2_830f]),
        (16, [0xbb54_b067_caa4_e26e, 0x7705_2385_bf15_33fd]),
        (24, [0xd850_bd78_ae79_b42d, 0xad32_618a_178a_2a88]),
        (32, [0x3efc_ea5e_ca56_397c, 0x68eb_4665_559d_3e36]),
        (40, [0xad5d_c995_1e30_6adf, 0xd83b_91c6_c80c_ae97]),
    ];
    let bytes: Vec<u8> = (0..=u8::MAX).collect();
    let word = |start: usize| u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap());
    let key = [word(0), word(8)];
    for (length, [low, high]) in published {
        let words: Vec<u64> = (0..length / 8).map(|position| word(8 * position)).collect();
        let expected = (u128::from(high) << 64) | u128::from(low);
        assert_eq!(sip_hash_128::<2, 4>(key, &words), expected, "{length} bytes");
    }
}

/// The digests of a few small terms, pinned: every identity recorded with
/// a digest changes if one of these does. They were checked when written
/// against a separate, recursive program of the definition in the module.
#[test]
fn the_digests_of_small_terms_are_pinned() {
    let omega_half = abs(app(var(0), var(0)));
    let pinned = [
        // 0 and 1
        (var(0), "d69781e17894e9f94dd0ff47a2e74bd0"),
        (var(1), "ae4d6b815e143572e0aa1cf7c3d622ea"),
        // λ.0, the identity
        (abs(var(0)), "23e530cfbe6580b37562e55e82cf3414"),
        // λλ.1, true and K
        (abs(abs(var(1))), "1f0b732d7de1054fdc330162e4e20ad9"),
        // λλ.0, false and zero
        (abs(abs(var(0))), "07029dd9da1aa4269b6b5608568cbcf5"),
        // λλλ.2 0 (1 0), S
        (
            abs(abs(abs(app(app(var(2), var(0)), app(var(1), var(0)))))),
            "57f392bef19c7597f8d97577da687832",
        ),
        // λλ.1 (1 0), two
        (abs(abs(app(var(1), app(var(1), var(0))))), "7311da13392f7cedd723197511ac82b3"),
        // (λ.0 0) (λ.0 0), Ω
        (app(omega_half.clone(), omega_half), "88984bf084e8178998d789d78d0bff68"),
    ];
    let mut store = TermStore::new();
    let terms: Vec<TermId> = pinned.iter().map(|(tree, _)| store.insert_tree(tree)).collect();
    let found: Vec<String> =
        terms.iter().map(|&term| term_digest(&store, term).to_string()).collect();
    let expected: Vec<&str> = pinned.iter().map(|&(_, digest)| digest).collect();
    assert_eq!(found, expected);
}

#[test]
fn a_digest_shows_as_thirty_two_hexadecimal_digits_and_reads_back() {
    let digest = TermDigest::new(0x0123_4567_89ab_cdef_0011_2233_4455_6677);
    assert_eq!(digest.to_string(), "0123456789abcdef0011223344556677");
    assert_eq!(TermDigest::new(1).to_string(), "00000000000000000000000000000001");
    assert_eq!(TermDigest::new(digest.get()), digest);
    let mut store = TermStore::new();
    let x = store.var(Index::ZERO);
    let found = term_digest(&store, x);
    assert_eq!(found.to_string().len(), 32);
    assert_eq!(TermDigest::new(found.get()), found);
}

#[test]
fn every_small_term_has_a_digest_of_its_own() {
    let trees = small_trees(7, 2);
    let mut store = TermStore::new();
    let terms: Vec<TermId> = trees.iter().map(|tree| store.insert_tree(tree)).collect();
    let mut digester = Digester::new();
    let mut digests: Vec<TermDigest> =
        terms.iter().map(|&term| digester.digest(&store, term)).collect();
    digests.sort_unstable();
    digests.dedup();
    assert_eq!(digests.len(), trees.len());
}

/// The tree with the node at `position`, counted in prefix order, changed
/// into another node, as `choice` picks: a variable gets another index, an
/// abstraction becomes an application of its body to itself, and an
/// application an abstraction around one side, or the application of its
/// sides the other way round when they differ.
fn changed(tree: &TermTree, position: usize, choice: u8) -> TermTree {
    fn walk(tree: &TermTree, position: &mut usize, choice: u8) -> TermTree {
        let here = *position == 0;
        *position = position.wrapping_sub(1);
        match tree {
            TermTree::Var(index) if here => var(index.get() + 1 + u32::from(choice % 3)),
            TermTree::Abs(body) if here => app((**body).clone(), (**body).clone()),
            TermTree::App(function, argument) if here => match choice % 3 {
                0 if function != argument => app((**argument).clone(), (**function).clone()),
                1 => abs((**argument).clone()),
                _ => abs((**function).clone()),
            },
            TermTree::Var(_) => tree.clone(),
            TermTree::Abs(body) => abs(walk(body, position, choice)),
            TermTree::App(function, argument) => {
                let function = walk(function, position, choice);
                app(function, walk(argument, position, choice))
            }
        }
    }
    walk(tree, &mut { position }, choice)
}

proptest! {
    #[test]
    fn changing_any_one_node_changes_the_digest(tree in trees(48, 3), choice in any::<u8>()) {
        let mut store = TermStore::new();
        let mut digester = Digester::new();
        let term = store.insert_tree(&tree);
        let digest = digester.digest(&store, term);
        for position in 0..tree.size() {
            let other = changed(&tree, position, choice);
            prop_assert_ne!(&other, &tree);
            let other = store.insert_tree(&other);
            prop_assert_ne!(digester.digest(&store, other), digest, "node {}", position);
        }
    }

    #[test]
    fn equal_terms_in_two_stores_have_equal_digests(
        tree in trees(64, 3),
        unrelated in trees(64, 3),
    ) {
        // The second store holds other terms first, so the same term has
        // other handles there.
        let mut first = TermStore::new();
        let mut second = TermStore::new();
        second.insert_tree(&unrelated);
        let here = first.insert_tree(&tree);
        let there = second.insert_tree(&tree);
        let mut digester = Digester::new();
        let digest = digester.digest(&first, here);
        prop_assert_eq!(digester.digest(&second, there), digest);
        prop_assert_eq!(term_digest(&second, there), digest);
    }
}

#[test]
fn a_term_a_million_deep_is_digested_on_the_heap() {
    with_small_stack(|| {
        let mut store = TermStore::new();
        let numeral = church_numeral(&mut store, 1_000_000);
        let shorter = church_numeral(&mut store, 999_999);
        let mut digester = Digester::new();
        let digest = digester.digest(&store, numeral);
        assert_eq!(digester.subterms(), 1_000_000 + 4);
        assert_ne!(digester.digest(&store, shorter), digest);

        let mut other = TermStore::new();
        let x = other.var(Index::ZERO);
        other.abs(x);
        let again = church_numeral(&mut other, 1_000_000);
        assert_eq!(term_digest(&other, again), digest);
    });
}

#[test]
fn a_tree_of_two_to_the_forty_nodes_costs_its_graph() {
    // λx. x doubled 39 times: 2³⁹ variables and 2³⁹ − 1 applications under
    // one abstraction, in 41 nodes.
    let mut store = TermStore::new();
    let term = doubled(&mut store, 39);
    let measured = measure(&store, term);
    assert_eq!(measured.tree_nodes, 1 << 40);
    assert_eq!(measured.distinct_nodes, 41);

    let mut digester = Digester::new();
    let digest = digester.digest(&store, term);
    assert_eq!(digester.subterms(), 41, "one visit a node of the graph");
    assert_eq!(digester.digest(&store, term), digest);
    assert_eq!(digester.subterms(), 41, "a second time costs no visit");

    let mut other = TermStore::new();
    let smaller = doubled(&mut other, 38);
    let same = doubled(&mut other, 39);
    assert_eq!(term_digest(&other, same), digest);
    assert_ne!(term_digest(&other, smaller), digest);
}

#[test]
fn a_kept_digester_visits_only_the_subterms_it_has_not_met() {
    let mut store = TermStore::new();
    let ten = church_numeral(&mut store, 10);
    let eleven = church_numeral(&mut store, 11);
    let mut digester = Digester::new();
    digester.digest(&store, ten);
    assert_eq!(digester.subterms(), 14);
    // One more application and the two abstractions around it.
    let digest = digester.digest(&store, eleven);
    assert_eq!(digester.subterms(), 17);
    assert_eq!(digest, term_digest(&store, eleven));
}

#[test]
fn a_digester_handed_another_store_forgets_the_first() {
    // The same handles name different terms in the two stores.
    let build = |index: u32| {
        let mut store = TermStore::new();
        let variable = store.var(Index::new(index));
        let term = store.abs(variable);
        (store, term)
    };
    let (first, in_first) = build(0);
    let (second, in_second) = build(1);
    assert_eq!(in_first, in_second);

    let mut digester = Digester::new();
    let digest = digester.digest(&first, in_first);
    let other = digester.digest(&second, in_second);
    assert_ne!(other, digest);
    assert_eq!(other, term_digest(&second, in_second));
    assert_eq!(digester.subterms(), 2);

    // A clone is another store too, since it may give the next handle to
    // another term.
    let mut clone = first.clone();
    assert_eq!(digester.digest(&clone, in_first), digest);
    let variable = clone.var(Index::new(5));
    assert_eq!(digester.digest(&clone, variable), term_digest(&clone, variable));
}
