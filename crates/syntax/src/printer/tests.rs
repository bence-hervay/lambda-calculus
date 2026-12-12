//! The printers against the specification, and the measured lengths against
//! the printed texts.

use lambda_term::analysis::measure as measure_term;
use lambda_term::testing::trees;
use lambda_term::{Index, TermId, TermStore, TermTree};
use proptest::prelude::*;

use super::{TextLength, TextLimit, TextTooLong, measure, specification};
use crate::LambdaSymbol;
use crate::de_bruijn::{self, IndexBase};
use crate::named::{self, default_name};

const SYMBOLS: [LambdaSymbol; 2] = LambdaSymbol::ALL;
const BASES: [IndexBase; 2] = IndexBase::ALL;

/// Lists of names for free variables that between them exercise every part
/// of a scope: none, fewer than the term has free variables, more, names
/// that generated names must avoid, and names of other lengths than one.
fn name_lists() -> Vec<Vec<String>> {
    let letters = |count: usize| (0..count).map(default_name).collect::<Vec<String>>();
    let owned = |names: &[&str]| names.iter().map(|&name| name.to_owned()).collect();
    vec![
        vec![],
        owned(&["x"]),
        owned(&["f", "x"]),
        owned(&["b", "a"]),
        owned(&["größe", "", "y'"]),
        owned(&["a1", "c", "a", "c", "b1"]),
        // All letters but `z`: the first binder is `z` and the next `a1`,
        // so that names grow longer inside the smallest terms.
        letters(25),
        // All letters: every generated name has a digit.
        letters(26),
        // Nearly all names of two bytes as well: `y9`, `z9`, `a10`, …
        letters(258),
    ]
}

/// Every tree of exactly `nodes` nodes that is well-scoped under `binders`
/// binders.
fn trees_of_size(nodes: usize, binders: u32) -> Vec<TermTree> {
    if nodes == 1 {
        return (0..binders).map(TermTree::var).collect();
    }
    let mut found: Vec<TermTree> =
        trees_of_size(nodes - 1, binders + 1).into_iter().map(TermTree::abs).collect();
    for function_nodes in 1..nodes - 1 {
        let arguments = trees_of_size(nodes - 1 - function_nodes, binders);
        for function in trees_of_size(function_nodes, binders) {
            for argument in &arguments {
                found.push(TermTree::app(function.clone(), argument.clone()));
            }
        }
    }
    found
}

/// Every tree of at most `nodes` nodes with at most `free_variables` free
/// variables.
fn small_trees(nodes: usize, free_variables: u32) -> Vec<TermTree> {
    (1..=nodes).flat_map(|size| trees_of_size(size, free_variables)).collect()
}

/// The refusal of a text of exactly `length` bytes.
fn too_long(length: u64, limit: TextLimit) -> TextTooLong {
    TextTooLong { length: TextLength::Exactly(length), limit }
}

/// What `write` hands to its writer.
fn written(write: impl FnOnce(&mut Vec<u8>) -> std::io::Result<()>) -> String {
    let mut bytes = Vec::new();
    write(&mut bytes).expect("writing to a vector cannot fail");
    String::from_utf8(bytes).expect("the text of a term is UTF-8")
}

/// The limit of exactly the length of `text`, and the one a byte short,
/// which there is none of for an empty text (a free variable may be given
/// the empty name).
fn limits_around(text: &str) -> (TextLimit, Option<TextLimit>) {
    let length = text.len() as u64;
    (TextLimit::bytes(length), length.checked_sub(1).map(TextLimit::bytes))
}

/// Checks every way of printing `term` in the named notation against the
/// text it must produce.
#[track_caller]
fn assert_named_agrees(
    store: &TermStore,
    term: TermId,
    options: &named::PrintOptions<'_>,
    expected: &str,
) {
    let length = expected.len() as u64;
    assert_eq!(named::print_with(store, term, options), expected);
    // The length is exact with no limit, at the limit and one byte past it.
    let measured = |limit| named::printed_length_with(store, term, options, limit);
    let exactly = TextLength::Exactly(length);
    assert_eq!(measured(TextLimit::UNLIMITED), exactly, "length of {expected:?}");
    assert_eq!(written(|writer| named::write_with(store, term, options, writer)), expected);
    let (exact, short) = limits_around(expected);
    assert_eq!(measured(exact), exactly, "length of {expected:?} at the limit");
    assert_eq!(named::print_within_with(store, term, options, exact).as_deref(), Ok(expected));
    let shown = named::bounded_with(store, term, options, exact);
    assert!(shown.is_printed());
    assert_eq!(shown.to_string(), expected);
    let Some(short) = short else {
        return;
    };
    assert_eq!(measured(short), exactly, "length of {expected:?} past the limit");
    assert_eq!(named::print_within_with(store, term, options, short), Err(too_long(length, short)));
    let hidden = named::bounded_with(store, term, options, short);
    assert!(!hidden.is_printed());
    assert_eq!((hidden.limit(), hidden.term()), (short, term));
    let nodes = measure_term(store, term).tree_nodes;
    assert_eq!(hidden.to_string(), format!("a term of {nodes} nodes"));
}

/// Checks every way of printing `term` in the de Bruijn notation against
/// the text it must produce.
#[track_caller]
fn assert_de_bruijn_agrees(
    store: &TermStore,
    term: TermId,
    options: &de_bruijn::PrintOptions,
    expected: &str,
) {
    let length = expected.len() as u64;
    assert_eq!(de_bruijn::print_with(store, term, options), expected);
    assert_eq!(de_bruijn::printed_length_with(store, term, options), length, "of {expected:?}");
    assert_eq!(written(|writer| de_bruijn::write_with(store, term, options, writer)), expected);
    let (exact, short) = limits_around(expected);
    assert_eq!(de_bruijn::print_within_with(store, term, options, exact).as_deref(), Ok(expected));
    let short = short.expect("a term in the de Bruijn notation is never empty");
    assert_eq!(
        de_bruijn::print_within_with(store, term, options, short),
        Err(too_long(length, short))
    );
}

/// Checks `term` in both notations and with every option against what its
/// text is printed as, which must be as long as it was measured.
fn assert_lengths_are_those_of_the_texts(store: &TermStore, term: TermId, names: &[&str]) {
    for lambda in SYMBOLS {
        let options = named::PrintOptions { free_variables: names, lambda };
        let text = named::print_with(store, term, &options);
        assert_named_agrees(store, term, &options, &text);
        for base in BASES {
            let options = de_bruijn::PrintOptions { base, lambda };
            let text = de_bruijn::print_with(store, term, &options);
            assert_de_bruijn_agrees(store, term, &options, &text);
        }
    }
}

mod small_terms {
    use super::*;

    #[test]
    fn the_enumeration_is_complete_for_the_sizes_that_can_be_counted_by_hand() {
        // Closed: λ. 0, then λ λ. 0 and λ λ. 1, then seven of four nodes.
        let closed: Vec<usize> = (1..=4).map(|nodes| trees_of_size(nodes, 0).len()).collect();
        assert_eq!(closed, [0, 1, 2, 4]);
        let open: Vec<usize> = (1..=3).map(|nodes| trees_of_size(nodes, 2).len()).collect();
        assert_eq!(open, [2, 3, 8]);
        let all = small_trees(6, 2);
        assert!(all.iter().all(|tree| tree.size() <= 6 && tree.free_depth().get() <= 2));
        let distinct: std::collections::HashSet<&TermTree> = all.iter().collect();
        assert_eq!(distinct.len(), all.len());
    }

    #[test]
    fn every_small_term_prints_as_specified_in_the_named_notation() {
        let name_lists = name_lists();
        let trees = small_trees(8, 2);
        assert!(trees.len() > 5_000, "only {} trees", trees.len());
        for tree in &trees {
            let mut store = TermStore::new();
            let term = store.insert_tree(tree);
            for names in &name_lists {
                // The specification tries every name in turn for every
                // binder, so the longest list is kept to the smaller trees.
                if names.len() > 26 && tree.size() > 6 {
                    continue;
                }
                let names: Vec<&str> = names.iter().map(String::as_str).collect();
                for lambda in SYMBOLS {
                    let options = named::PrintOptions { free_variables: &names, lambda };
                    let expected = specification::named(tree, &names, lambda);
                    assert_named_agrees(&store, term, &options, &expected);
                }
            }
        }
    }

    #[test]
    fn every_small_term_prints_as_specified_in_the_de_bruijn_notation() {
        for tree in small_trees(8, 2) {
            let mut store = TermStore::new();
            let term = store.insert_tree(&tree);
            for (base, lambda) in BASES.into_iter().flat_map(|base| SYMBOLS.map(|l| (base, l))) {
                let options = de_bruijn::PrintOptions { base, lambda };
                let expected = specification::de_bruijn(&tree, base, lambda);
                assert_de_bruijn_agrees(&store, term, &options, &expected);
            }
        }
    }

    #[test]
    fn the_short_entry_points_are_the_default_options() {
        let mut store = TermStore::new();
        let tree = TermTree::abs(TermTree::app(TermTree::var(0), TermTree::var(1)));
        let term = store.insert_tree(&tree);
        assert_eq!(named::print(&store, term), "λb. b a");
        let length = named::printed_length(&store, term, TextLimit::DEFAULT);
        assert_eq!(length, TextLength::Exactly(8));
        assert_eq!(written(|writer| named::write(&store, term, writer)), "λb. b a");
        assert_eq!(
            named::print_within(&store, term, TextLimit::bytes(8)).as_deref(),
            Ok("λb. b a")
        );
        let limit = TextLimit::bytes(7);
        assert_eq!(named::print_within(&store, term, limit), Err(too_long(8, limit)));
        assert_eq!(named::bounded(&store, term, TextLimit::DEFAULT).to_string(), "λb. b a");
        assert_eq!(named::bounded(&store, term, limit).to_string(), "a term of 4 nodes");

        let base = IndexBase::One;
        assert_eq!(de_bruijn::print(&store, term, base), "λ 1 2");
        assert_eq!(de_bruijn::printed_length(&store, term, base), 6);
        assert_eq!(written(|writer| de_bruijn::write(&store, term, base, writer)), "λ 1 2");
        let fits = de_bruijn::print_within(&store, term, base, TextLimit::bytes(6));
        assert_eq!(fits.as_deref(), Ok("λ 1 2"));
        let limit = TextLimit::bytes(5);
        assert_eq!(de_bruijn::print_within(&store, term, base, limit), Err(too_long(6, limit)));
    }

    #[test]
    fn a_bounded_term_describes_itself_when_debugged() {
        let mut store = TermStore::new();
        let term = store.insert_tree(&TermTree::abs(TermTree::var(0)));
        let shown = format!("{:?}", named::bounded(&store, term, TextLimit::bytes(3)));
        // The store by its size, the handle, the options, the limit and the
        // verdict.
        assert!(shown.starts_with("Bounded { store: TermStore { nodes: 2 }, term: "), "{shown}");
        let rest = "options: PrintOptions { free_variables: [], lambda: Greek }, \
                    limit: TextLimit(3), is_printed: false }";
        assert!(shown.ends_with(rest), "{shown}");
    }
}

mod large_terms {
    use super::*;

    /// `λ … λ. body` with `binders` lambdas.
    fn tower(store: &mut TermStore, binders: u32, body: TermId) -> TermId {
        store.abs_many(binders, body)
    }

    /// A variable applied to itself, the result applied to itself, and so
    /// on: a graph of `doublings + 1` nodes and a tree of `2^doublings`
    /// leaves.
    fn doubled(store: &mut TermStore, variable: TermId, doublings: u32) -> TermId {
        (0..doublings).fold(variable, |term, _| store.app(term, term))
    }

    #[test]
    fn names_of_every_length_are_measured_as_they_are_printed() {
        // Towers just below, at and above each step at which names gain a
        // digit, over a body that mentions the outermost, the innermost and
        // a middle binder.
        for binders in [1, 2, 25, 26, 27, 28, 259, 260, 261, 262, 2_599, 2_600, 2_601, 2_602] {
            let mut store = TermStore::new();
            let innermost = store.var(Index::ZERO);
            let outermost = store.var(Index::new(binders - 1));
            let middle = store.var(Index::new(binders / 2));
            let body = store.app_many(outermost, [middle, innermost]);
            let term = tower(&mut store, binders, body);
            assert_lengths_are_those_of_the_texts(&store, term, &[]);
        }
    }

    #[test]
    fn free_variables_far_outside_are_measured_as_they_are_printed() {
        for (index, binders) in [(0, 30), (29, 30), (30, 30), (300, 2), (2_700, 300)] {
            let mut store = TermStore::new();
            let variable = store.var(Index::new(index));
            let term = tower(&mut store, binders, variable);
            for names in [&[][..], &["x", "longer"], &["a", "b", "c1"]] {
                assert_lengths_are_those_of_the_texts(&store, term, names);
            }
        }
    }

    #[test]
    fn a_subterm_shared_between_depths_is_measured_at_each() {
        // t₀ = λ. 0 and tₙ₊₁ = (λ. tₙ) tₙ: every tₙ occurs at each depth
        // from zero to the number of steps above it. Under 20 more binders
        // the names of the deeper occurrences are a byte longer than those
        // of the shallower ones.
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let mut term = store.abs(variable);
        for _ in 0..11 {
            let deeper = store.abs(term);
            term = store.app(deeper, term);
        }
        assert_lengths_are_those_of_the_texts(&store, term, &[]);
        let under_binders = tower(&mut store, 20, term);
        assert_lengths_are_those_of_the_texts(&store, under_binders, &[]);
        let names: Vec<String> = (3..25).map(default_name).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        assert_lengths_are_those_of_the_texts(&store, term, &names);
    }

    #[test]
    fn a_text_far_too_long_to_print_is_measured_exactly() {
        // Forty doublings: 3 · 2⁴⁰ − 3 bytes, one for each of the 2⁴⁰
        // variables, one for each of the 2⁴⁰ − 1 spaces between them, and two
        // for each of the 2³⁹ − 1 arguments that are applications.
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let term = doubled(&mut store, variable, 40);
        let length = 3 * (1 << 40) - 3;
        let limit = TextLimit::DEFAULT;
        assert_eq!(named::printed_length(&store, term, limit), TextLength::Exactly(length));
        assert_eq!(de_bruijn::printed_length(&store, term, IndexBase::Zero), length);
        assert_eq!(named::print_within(&store, term, limit), Err(too_long(length, limit)));
        assert_eq!(
            de_bruijn::print_within(&store, term, IndexBase::One, limit),
            Err(too_long(length, limit))
        );
        // A name of five bytes for the variable: four more bytes for each.
        let options = named::PrintOptions { free_variables: &["value"], ..Default::default() };
        assert_eq!(
            named::printed_length_with(&store, term, &options, limit),
            TextLength::Exactly(length + 4 * (1 << 40))
        );
        // An index of two digits.
        let ten = store.var(Index::new(10));
        let term = doubled(&mut store, ten, 40);
        assert_eq!(de_bruijn::printed_length(&store, term, IndexBase::Zero), length + (1 << 40));
        assert_eq!(de_bruijn::printed_length(&store, term, IndexBase::One), length + (1 << 40));
        let nine = store.var(Index::new(9));
        let term = doubled(&mut store, nine, 40);
        assert_eq!(de_bruijn::printed_length(&store, term, IndexBase::Zero), length);
        assert_eq!(de_bruijn::printed_length(&store, term, IndexBase::One), length + (1 << 40));
    }

    #[test]
    fn a_length_that_does_not_fit_64_bits_saturates() {
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let identity = store.abs(variable);
        for leaf in [variable, identity] {
            let term = doubled(&mut store, leaf, 80);
            let under_binders = tower(&mut store, 30, term);
            for term in [term, under_binders] {
                for limit in [TextLimit::UNLIMITED, TextLimit::DEFAULT] {
                    let length = named::printed_length(&store, term, limit);
                    assert_eq!(length, TextLength::AtLeast(u64::MAX));
                }
                assert_eq!(de_bruijn::printed_length(&store, term, IndexBase::Zero), u64::MAX);
                let limit = TextLimit::bytes(u64::MAX - 1);
                let refusal = TextTooLong { length: TextLength::AtLeast(u64::MAX), limit };
                assert_eq!(named::print_within(&store, term, limit), Err(refusal));
                assert_eq!(
                    named::bounded(&store, term, limit).to_string(),
                    "a term of at least 18446744073709551615 nodes"
                );
            }
        }
    }

    #[test]
    fn the_last_length_before_saturation_is_exact() {
        // 61 doublings: 3 · 2⁶¹ − 3 bytes, which fits; 63 do not.
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let term = doubled(&mut store, variable, 61);
        let twice = store.app(term, term);
        let four_times = store.app(twice, twice);
        let measured = |term| named::printed_length(&store, term, TextLimit::UNLIMITED);
        assert_eq!(measured(term), TextLength::Exactly(3 * (1 << 61) - 3));
        assert_eq!(measured(twice), TextLength::Exactly(3 * (1 << 62) - 3));
        assert_eq!(measured(four_times), TextLength::AtLeast(u64::MAX));
    }

    #[test]
    fn a_term_whose_names_are_of_one_length_is_visited_once_per_distinct_subterm() {
        // A Church numeral: two binders, a thousand applications.
        let mut store = TermStore::new();
        let function = store.var(Index::new(1));
        let mut body = store.var(Index::ZERO);
        for _ in 0..1_000 {
            body = store.app(function, body);
        }
        let numeral = store.abs_many(2, body);
        let options = named::PrintOptions::default();
        let notation = named::NamedNotation::new(&store, numeral, &options);
        let measured = measure(&store, numeral, &notation, TextLimit::UNLIMITED);
        assert_eq!(measured.distinct_subterms, 2 + 1_000 + 2);
        assert_eq!(measured.revisited_for_names, 0);
        assert_eq!(measured.length.bytes(), named::print(&store, numeral).len() as u64);

        // The doubled variable, and the same under binders of two bytes.
        let variable = store.var(Index::ZERO);
        let term = doubled(&mut store, variable, 40);
        let notation = named::NamedNotation::new(&store, term, &options);
        let measured = measure(&store, term, &notation, TextLimit::UNLIMITED);
        assert_eq!((measured.distinct_subterms, measured.revisited_for_names), (41, 0));
        let deep = tower(&mut store, 40, term);
        let notation = named::NamedNotation::new(&store, deep, &options);
        let measured = measure(&store, deep, &notation, TextLimit::UNLIMITED);
        assert_eq!(measured.distinct_subterms, 41 + 40);
        // Only the binders above the step from `z` to `a1` are entered.
        assert_eq!(measured.revisited_for_names, 26);
        // The variable is now `n1`, a byte longer, and in front of it all
        // stand the lambda, 26 names of one byte and 14 of two, the 39
        // spaces between them, and the dot and space.
        let binders = 2 + 26 + 14 * 2 + 39 + 2;
        assert_eq!(measured.length, TextLength::Exactly(3 * (1 << 40) - 3 + (1 << 40) + binders));
    }

    #[test]
    fn the_de_bruijn_notation_never_visits_a_subterm_twice() {
        let mut store = TermStore::new();
        let variable = store.var(Index::new(12));
        let mut term = store.abs(variable);
        for _ in 0..30 {
            let deeper = store.abs(term);
            term = store.app(deeper, term);
        }
        let term = store.abs_many(300, term);
        let options = de_bruijn::PrintOptions::default();
        let notation = de_bruijn::NamelessNotation::new(&store, term, &options);
        let measured = measure(&store, term, &notation, TextLimit::UNLIMITED);
        assert_eq!(measured.revisited_for_names, 0);
        assert_eq!(measured.distinct_subterms, measure_term(&store, term).distinct_nodes);
    }

    #[test]
    fn a_writer_that_fails_stops_the_writing() {
        struct Full;
        impl std::io::Write for Full {
            fn write(&mut self, _bytes: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::new(std::io::ErrorKind::StorageFull, "no space"))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let small = store.abs(variable);
        // Larger than one chunk of the writer, and small.
        let large = doubled(&mut store, small, 14);
        for term in [small, large] {
            let error = named::write(&store, term, Full).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::StorageFull);
            let error = de_bruijn::write(&store, term, IndexBase::Zero, Full).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::StorageFull);
        }
    }
}

/// One step of building a store in which terms share subterms.
#[derive(Clone, Debug)]
enum Build {
    Var(u32),
    Abs(usize),
    AbsMany(usize, u32),
    App(usize, usize),
}

fn builds() -> impl Strategy<Value = Vec<Build>> {
    let step = prop_oneof![
        (0_u32..4).prop_map(Build::Var),
        any::<usize>().prop_map(Build::Abs),
        (any::<usize>(), 1_u32..40).prop_map(|(body, binders)| Build::AbsMany(body, binders)),
        (any::<usize>(), any::<usize>())
            .prop_map(|(function, argument)| Build::App(function, argument)),
        (any::<usize>(), any::<usize>())
            .prop_map(|(function, argument)| Build::App(function, argument)),
    ];
    proptest::collection::vec(step, 1..28)
}

/// Builds terms out of one another, so that the last one is a graph with
/// subterms shared between positions of different depths.
fn build(steps: &[Build]) -> (TermStore, TermId) {
    let mut store = TermStore::new();
    let mut built = vec![store.var(Index::ZERO)];
    for step in steps {
        let pick = |position: &usize| built[position % built.len()];
        let term = match step {
            Build::Var(index) => store.var(Index::new(*index)),
            Build::Abs(body) => store.abs(pick(body)),
            Build::AbsMany(body, binders) => store.abs_many(*binders, pick(body)),
            Build::App(function, argument) => store.app(pick(function), pick(argument)),
        };
        built.push(term);
    }
    (store, *built.last().expect("the first term is always there"))
}

proptest! {
    #[test]
    fn generated_trees_print_as_specified(tree in trees(120, 3), list in 0_usize..9) {
        let names = &name_lists()[list];
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        for lambda in SYMBOLS {
            let options = named::PrintOptions { free_variables: &names, lambda };
            assert_named_agrees(&store, term, &options, &specification::named(&tree, &names, lambda));
            for base in BASES {
                let options = de_bruijn::PrintOptions { base, lambda };
                let expected = specification::de_bruijn(&tree, base, lambda);
                assert_de_bruijn_agrees(&store, term, &options, &expected);
            }
        }
    }

    #[test]
    fn generated_graphs_are_as_long_as_they_print(steps in builds(), list in 0_usize..9) {
        let (store, term) = build(&steps);
        // The text is as large as the tree: skip what would take too long.
        prop_assume!(measure_term(&store, term).tree_nodes <= 60_000);
        let names = &name_lists()[list];
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        assert_lengths_are_those_of_the_texts(&store, term, &names);
        if measure_term(&store, term).tree_nodes <= 400 {
            let tree = store.extract_tree(term);
            let expected = specification::named(&tree, &names, LambdaSymbol::Greek);
            let options = named::PrintOptions { free_variables: &names, ..Default::default() };
            prop_assert_eq!(named::print_with(&store, term, &options), expected);
        }
    }

    #[test]
    fn generated_graphs_are_measured_however_large(steps in builds(), doublings in 1_u32..70) {
        // Nothing is printed here, so nothing is too large: a term applied
        // to itself again and again must come to the length its one copy
        // says it does.
        let (mut store, term) = build(&steps);
        let large = (0..doublings).fold(term, |term, _| store.app(term, term));
        // The first doubling parenthesises the copies as their shape asks
        // for; every later one is of an application, which is parenthesised
        // as an argument only.
        let parentheses_of_the_first = match store.node(term) {
            lambda_term::Node::Var(_) => 0,
            lambda_term::Node::App(_, _) => 2,
            lambda_term::Node::Abs(_) => 4,
        };
        let doubled = |one_copy: u64| {
            let first = one_copy.saturating_mul(2).saturating_add(1 + parentheses_of_the_first);
            (1..doublings).fold(first, |length, _| length.saturating_mul(2).saturating_add(3))
        };
        let base = IndexBase::One;
        prop_assert_eq!(
            de_bruijn::printed_length(&store, large, base),
            doubled(de_bruijn::printed_length(&store, term, base))
        );
        let options = named::PrintOptions { free_variables: &["free", "b"], ..Default::default() };
        let named_length = |term| {
            named::printed_length_with(&store, term, &options, TextLimit::UNLIMITED).bytes()
        };
        prop_assert_eq!(named_length(large), doubled(named_length(term)));
    }
}
