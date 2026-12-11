use lambda_reduce::Fuel;
use lambda_term::Node;

use super::*;
use crate::library::{LoadErrorKind, OutOfFuel};
use crate::testing::FUEL;
use crate::typed::{Binary, Typed};

#[test]
fn every_component_agrees_with_its_reference_on_the_samples() {
    let (mut library, components) = Library::standard();
    let checked = components.check(&mut library, FUEL).unwrap_or_else(|disagreement| {
        panic!("{}", disagreement.render(&library));
    });
    let listed: usize = components.listing().iter().map(|group| group.components.len()).sum();
    assert_eq!(checked.len(), listed, "every listed component is checked");
    for checked in &checked {
        assert!(checked.evaluations > 0, "{} was not evaluated", checked.name);
    }
    let evaluations: usize = checked.iter().map(|checked| checked.evaluations).sum();
    assert!(evaluations > 1_000, "only {evaluations} evaluations");
}

/// Checks that the table of a group and its definition file agree: the same
/// names in the same order, so that no definition lacks a type and a
/// reference.
fn assert_table_matches_file<Group: ComponentGroup>(group: &Group) {
    let entries = Group::DEFINITIONS.entries().expect("the built-in file is well-formed");
    let defined: Vec<&str> =
        entries.iter().filter(|entry| !entry.is_local()).map(|entry| entry.name).collect();
    let listed: Vec<&str> = group.listing().iter().map(|listed| listed.name).collect();
    assert_eq!(listed, defined, "group `{}`", Group::NAME);
    assert_eq!(Group::DEFINITIONS.name, format!("components/{}/definitions.lam", Group::NAME));
}

#[test]
fn every_definition_has_a_line_in_the_table_of_its_group() {
    let (_, components) = Library::standard();
    assert_table_matches_file(&components.booleans);
    assert_table_matches_file(&components.comparisons);
    assert_table_matches_file(&components.pairs);
    assert_table_matches_file(&components.optionals);
    assert_table_matches_file(&components.recursion);
    assert_table_matches_file(&components.church);
    assert_table_matches_file(&components.binary);
    assert_table_matches_file(&components.lists);
    assert_table_matches_file(&components.composites);
}

#[test]
fn the_listing_covers_the_whole_standard_library() {
    let (library, components) = Library::standard();
    let listing = components.listing();
    let groups: Vec<&str> = listing.iter().map(|group| group.group).collect();
    assert_eq!(
        groups,
        [
            "boolean",
            "comparison",
            "pair",
            "optional",
            "recursion",
            "church",
            "binary",
            "list",
            "composite"
        ]
    );
    let listed: Vec<&str> = listing
        .iter()
        .flat_map(|group| group.components.iter().map(|component| component.name))
        .collect();
    let defined: Vec<&str> =
        library.definitions().iter().map(|definition| definition.name.as_str()).collect();
    assert_eq!(listed, defined);
    for definition in library.definitions() {
        assert!(library.store().is_closed(definition.term), "{}", definition.name);
    }
}

#[test]
fn a_component_points_at_the_nodes_of_the_components_it_mentions() {
    let (library, components) = Library::standard();
    let add = components.binary.add().term().term();
    let add_with_carry = components.binary.add_with_carry().term().term();
    let falsity = components.booleans.falsity().term().term();
    assert_eq!(library.store().node(add), Node::App(add_with_carry, falsity));
    // The whole library, each component containing all it mentions, fits in
    // a few hundred nodes.
    assert!(library.store().len() < 1_000, "{} nodes", library.store().len());
}

#[test]
fn a_group_needs_the_groups_it_builds_on() {
    let mut library = Library::new();
    let error = Comparisons::load(&mut library).unwrap_err();
    assert_eq!(error.kind, LoadErrorKind::UnknownName("true".into()));
    assert_eq!(error.file, "components/comparison/definitions.lam");
    assert!(library.definitions().is_empty());
    Booleans::load(&mut library).unwrap();
    assert!(Comparisons::load(&mut library).is_ok());
}

#[test]
fn the_standard_components_cannot_be_loaded_into_a_library_that_has_them() {
    let (mut library, _) = Library::standard();
    let before = library.definitions().len();
    let error = Components::load(&mut library).unwrap_err();
    assert!(matches!(error.kind, LoadErrorKind::AlreadyDefined { .. }));
    assert_eq!(library.definitions().len(), before);
}

#[test]
fn a_recursive_component_has_no_normal_form_but_its_applications_do() {
    let (mut library, components) = Library::standard();
    let successor = components.binary.successor();
    // Normalising the bare function unfolds the recursion without end …
    let fuel = Fuel::steps(20_000);
    assert_eq!(library.normalize(successor.term().term(), fuel), Err(OutOfFuel { fuel }));
    // … while an application stops at the base case.
    let seven: Typed<Binary> = library.encode(&7);
    let eight = library.apply(successor.term(), seven);
    assert_eq!(library.evaluate(eight, fuel), Ok(8));
}

#[test]
fn the_handles_are_plain_data() {
    fn assert_copy<T: Copy>() {}
    assert_copy::<Components>();
    let (_, components) = Library::standard();
    let copy = components;
    assert_eq!(copy, components);
    // One term id per component.
    let listed: usize = components.listing().iter().map(|group| group.components.len()).sum();
    assert_eq!(size_of::<Components>(), listed * size_of::<lambda_term::TermId>());
}
