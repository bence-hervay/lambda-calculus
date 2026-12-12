use lambda_reduce::Fuel;
use lambda_syntax::{blc, named};
use lambda_term::analysis::measure;
use lambda_term::{Depth, Index, Node, TermId};

use super::*;
use crate::StandardLibrary;
use crate::library::DefinitionFile;
use crate::testing::unlink;

const FUEL: Fuel = Fuel::steps(100_000);

/// A library with two small definitions, one built on the other.
fn library() -> Library {
    let mut library = Library::new();
    library.define("twice", "λf x. f (f x)").unwrap();
    library.define("thrice", "λf x. f (f (f x))").unwrap();
    library.define("six_times", "λf. twice (thrice f)").unwrap();
    library
}

fn tree_nodes(library: &Library, term: TermId) -> u64 {
    measure(library.store(), term).tree_nodes
}

fn printed(library: &Library, term: TermId) -> String {
    named::print(library.store(), term)
}

#[test]
fn a_term_that_mentions_no_definition_is_returned_as_it_is() {
    let mut library = library();
    let term = library.parse("λf x. f (f (f (f x)))").unwrap();
    assert_eq!(library.link(term), Linked { term, bindings: 0 });
}

#[test]
fn a_definition_that_is_used_once_stays_spliced_in() {
    let mut library = library();
    let term = library.parse("λf. thrice f").unwrap();
    assert_eq!(library.link(term), Linked { term, bindings: 0 });
}

#[test]
fn a_definition_that_is_used_often_is_bound_once() {
    let mut library = library();
    let term = library.parse("thrice thrice thrice").unwrap();
    let linked = library.link(term);
    assert_eq!(linked.bindings, 1);
    assert_eq!(printed(&library, linked.term), "(λa. a a a) (λa b. a (a (a b)))");
    assert_eq!(unlink(&mut library, linked), term);
}

#[test]
fn binding_pays_only_if_the_tree_gets_smaller() {
    // Binding writes the definition once, a variable per use, an
    // abstraction and an application: a saving of
    // (uses - 1) × (size - 1) - 2 nodes, which has to be positive by more
    // than the one node a variable may cost in bits.
    let mut library = Library::new();
    library.define("identity", "λx. x").unwrap();
    library.define("first", "λa b. a").unwrap();
    library.define("apply", "λf x. f x").unwrap();
    for (source, bindings) in [
        // Two nodes each: (uses - 1) × 1 has to exceed 3.
        ("identity identity identity identity", 0),
        ("identity identity identity identity identity", 1),
        // Three nodes each: (uses - 1) × 2.
        ("first first", 0),
        ("first first first", 1),
        // Five nodes each: (uses - 1) × 4.
        ("apply apply", 1),
    ] {
        let term = library.parse(source).unwrap();
        let linked = library.link(term);
        assert_eq!(linked.bindings, bindings, "{source}");
        assert!(tree_nodes(&library, linked.term) <= tree_nodes(&library, term), "{source}");
        assert_eq!(unlink(&mut library, linked), term, "{source}");
    }
}

#[test]
fn a_bound_definition_refers_to_the_definitions_bound_before_it() {
    let mut library = library();
    // six_times mentions twice and thrice; all three are used again.
    let term = library.parse("six_times (six_times twice) (thrice (twice thrice))").unwrap();
    let linked = library.link(term);
    assert_eq!(linked.bindings, 3);
    // thrice is bound first, then twice, then six_times, which uses both.
    assert_eq!(
        printed(&library, linked.term),
        "(λa. (λb. (λc. c (c b) (a (b a))) (λc. b (a c))) (λb c. b (b c))) (λa b. a (a (a b)))"
    );
    assert_eq!(unlink(&mut library, linked), term);
}

#[test]
fn a_use_inside_a_bound_definition_counts_once_however_often_that_is_used() {
    let mut library = Library::new();
    library.define("first", "λa b. a").unwrap();
    // `wrapped` mentions `first` twice and is itself used three times.
    library.define("wrapped", "λx. first (first x x) x").unwrap();
    let term = library.parse("wrapped wrapped wrapped").unwrap();
    let linked = library.link(term);
    // Bound, `wrapped` is written once, so `first` is written twice, which
    // is not worth a binding of its own; spliced into three places it
    // would have been written six times.
    assert_eq!(linked.bindings, 1);
    assert_eq!(printed(&library, linked.term), "(λa. a a a) (λa. (λb c. b) ((λb c. b) a a) a)");
    assert_eq!(unlink(&mut library, linked), term);
}

#[test]
fn the_linked_term_has_the_normal_form_of_the_term() {
    let mut library = library();
    // Nineteen applications of f, put together from all three definitions.
    let term =
        library.parse("λf x. six_times f (twice f (thrice f (six_times f (twice f x))))").unwrap();
    let linked = library.link(term);
    assert_eq!(linked.bindings, 3, "each of the three is used at least twice");
    let spliced = library.normalize(term, FUEL).unwrap();
    let bound = library.normalize(linked.term, FUEL).unwrap();
    assert_eq!(spliced.term, bound.term);
    assert_eq!(tree_nodes(&library, bound.term), 2 * 19 + 3);
    // The bindings are beta-steps of their own, at most one each.
    assert!(bound.metrics.beta_steps <= spliced.metrics.beta_steps + u64::from(linked.bindings));
}

#[test]
fn a_definition_under_binders_is_reached_past_them() {
    let mut library = library();
    let term = library.parse("λa. a (λb. thrice (thrice b) (λc. thrice c a))").unwrap();
    let linked = library.link(term);
    assert_eq!(linked.bindings, 1);
    assert_eq!(
        printed(&library, linked.term),
        "(λa b. b (λc. a (a c) (λd. a d b))) (λa b. a (a (a b)))"
    );
    assert_eq!(unlink(&mut library, linked), term);
}

#[test]
fn internal_and_local_definitions_are_bound_like_any_other() {
    let mut library = Library::new();
    library
        .load(&DefinitionFile {
            name: "wide.lam",
            text: "_local = λa b c d. a\n_shared = λa b c d. d\nboth = _local _local _shared _shared _shared",
            family: Some("letters"),
        })
        .unwrap();
    assert_eq!(library.lookup("_local"), None);
    let both = library.lookup("both").unwrap();
    let linked = library.link(both);
    assert_eq!(linked.bindings, 2);
    assert_eq!(printed(&library, linked.term), "(λa. (λb. b b a a a) (λb c d e. b)) (λa b c d. d)");
    assert_eq!(unlink(&mut library, linked), both);
}

#[test]
#[should_panic(expected = "only a closed term can be linked, and this one needs 1 more binder(s)")]
fn linking_a_term_that_is_not_closed_is_a_broken_contract() {
    let mut library = library();
    let term = library.parse("λa b. thrice a (thrice b)").unwrap();
    let Node::Abs(open) = library.store().node(term) else { panic!("an abstraction") };
    let _ = library.link(open);
}

#[test]
fn the_terms_of_a_library_are_closed_and_so_link() {
    // What a library builds is closed: its definitions, what it parses and
    // what is applied to them. A term taken apart by hand need not be.
    let mut library = library();
    let term = library.parse("λa b. thrice a (thrice b)").unwrap();
    let thrice = library.lookup("thrice").unwrap();
    let applied = library.store_mut().app(thrice, term);
    for closed in [term, thrice, applied] {
        assert!(library.store().is_closed(closed));
        let linked = library.link(closed);
        assert_eq!(unlink(&mut library, linked), closed);
    }
    let Node::Abs(open) = library.store().node(term) else { panic!("an abstraction") };
    assert_eq!(library.store().free_depth(open), Depth::new(1));
}

#[test]
fn linking_a_definition_itself_binds_what_it_mentions_not_itself() {
    let mut library = library();
    library.define("many", "λf. thrice (thrice (thrice f))").unwrap();
    let many = library.lookup("many").unwrap();
    let linked = library.link(many);
    assert_eq!(linked.bindings, 1);
    assert_eq!(printed(&library, linked.term), "(λa b. a (a (a b))) (λa b. a (a (a b)))");
    assert_eq!(unlink(&mut library, linked), many);
}

#[test]
fn a_term_far_larger_as_a_tree_than_as_a_graph_is_linked_on_the_graph() {
    let mut library = library();
    let thrice = library.lookup("thrice").unwrap();
    // thrice applied to itself in a full binary tree of depth 200: 2²⁰⁰
    // mentions, 200 nodes in the store.
    let mut term = thrice;
    for _ in 0..200 {
        term = library.store_mut().app(term, term);
    }
    assert_eq!(tree_nodes(&library, term), u64::MAX, "saturated");
    let nodes = library.store().len();
    let linked = library.link(term);
    assert_eq!(linked.bindings, 1);
    assert!(library.store().len() - nodes <= 210, "the linked term shares as the term did");
    assert_eq!(unlink(&mut library, linked), term);
}

#[test]
fn a_term_a_hundred_thousand_binders_deep_is_linked_without_host_recursion() {
    const DEPTH: u32 = 100_000;
    let mut library = library();
    let mut term = library.parse("thrice thrice thrice").unwrap();
    for _ in 0..DEPTH {
        term = library.store_mut().abs(term);
    }
    let linked = library.link(term);
    assert_eq!(linked.bindings, 1);
    // Under all those binders the definition is the variable of the
    // outermost one.
    let Node::App(binder, _) = library.store().node(linked.term) else { panic!("a binding") };
    let Node::Abs(mut body) = library.store().node(binder) else { panic!("a binder") };
    for _ in 0..DEPTH {
        let Node::Abs(inner) = library.store().node(body) else { panic!("a binder") };
        body = inner;
    }
    let Node::App(_, argument) = library.store().node(body) else { panic!("an application") };
    assert_eq!(library.store().node(argument), Node::Var(Index::new(DEPTH)));
    assert_eq!(unlink(&mut library, linked), term);
}

#[test]
fn linking_shrinks_what_a_large_component_takes_to_write_down() {
    // The dot product of binary numerals mentions addition and
    // multiplication, which mention the constructors, and so on.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let product = components.composite.numeric.binary_dot_product().term().term();
    let linked = library.link(product);
    assert!(linked.bindings >= 5, "{} bindings", linked.bindings);
    let (spliced_nodes, linked_nodes) =
        (tree_nodes(&library, product), tree_nodes(&library, linked.term));
    assert!(linked_nodes * 2 < spliced_nodes, "{linked_nodes} nodes linked, {spliced_nodes}");
    let spliced_bits = blc::encoded_length(library.store(), product);
    let linked_bits = blc::encoded_length(library.store(), linked.term);
    assert!(
        linked_bits * 3 < spliced_bits * 2,
        "{linked_bits} bits linked, {spliced_bits} spliced"
    );
    assert_eq!(unlink(&mut library, linked), product);
}

#[test]
fn linking_never_makes_the_tree_of_a_component_larger_though_it_can_take_more_bits() {
    // The rule counts nodes. In binary lambda calculus a variable costs a
    // bit for every binder between it and its own, and a bound definition
    // is reached past all the binders of the place that uses it, so a
    // component with few and distant uses can come out a few bits longer.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let mut longer = Vec::new();
    for group in components.listing() {
        for component in group.components {
            let linked = library.link(component.term);
            assert!(
                tree_nodes(&library, linked.term) <= tree_nodes(&library, component.term),
                "{}",
                component.name
            );
            let spliced_bits = blc::encoded_length(library.store(), component.term);
            let linked_bits = blc::encoded_length(library.store(), linked.term);
            if linked_bits > spliced_bits {
                // Never by much: here, by less than a quarter. The most is
                // binary_minimum, a short term around a long comparison.
                assert!(linked_bits * 4 < spliced_bits * 5, "{}", component.name);
                longer.push(component.name);
            }
        }
    }
    assert!(longer.contains(&"binary_compare".into()), "{longer:?}");
}
