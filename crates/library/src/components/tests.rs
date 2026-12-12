use std::collections::HashSet;

use lambda_reduce::Fuel;
use lambda_term::Node;

use super::*;
use crate::library::{LoadErrorKind, OutOfFuel};
use crate::number::Natural;
use crate::reference::{CheckOptions, TermForm};
use crate::testing::{FUEL, unlink};
use crate::typed::Typed;
use crate::typed::number::Binary;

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

/// The linked form of a term has the normal form of the term: checked for
/// every component on every sample, by comparing the linked form with the
/// same reference the spliced form agrees with. The decoders accept one
/// term per value, so agreeing with the reference is having that normal
/// form.
#[test]
fn every_component_agrees_with_its_reference_when_it_is_linked() {
    let (mut library, components) = Library::standard();
    let spliced = components.check(&mut library, FUEL).unwrap();
    let options = CheckOptions { form: TermForm::Linked };
    let linked =
        components.check_with(&mut library, FUEL, options).unwrap_or_else(|disagreement| {
            panic!("{}", disagreement.render(&library));
        });
    assert_eq!(linked, spliced, "the same components on the same samples");
}

#[test]
fn contracting_the_bindings_of_a_linked_component_gives_back_the_component() {
    let (mut library, components) = Library::standard();
    let mut bindings = 0;
    for group in components.listing() {
        for component in group.components {
            let linked = library.link(component.term).unwrap();
            assert!(library.store().is_closed(linked.term), "{}", component.name);
            bindings += linked.bindings;
            assert_eq!(unlink(&mut library, linked), component.term, "{}", component.name);
        }
    }
    assert!(bindings >= 40, "only {bindings} bindings in the whole library");
}

/// Checks that the table of a group and its definitions agree: the same
/// names in the same order, so that no definition lacks a type and a
/// reference, and every name formed as the group says its names are.
fn assert_table_matches_definitions(group: &ListedGroup) {
    let file = group.source.file(group.family);
    let entries = file.entries().expect("the built-in definitions are well-formed");
    let defined: Vec<&str> =
        entries.iter().filter(|entry| !entry.is_internal()).map(|entry| entry.name).collect();
    let listed: Vec<&str> = group.components.iter().map(|listed| listed.name.as_ref()).collect();
    assert_eq!(listed, defined, "group `{}`", group.group);
    for name in &listed {
        assert!(
            group.naming.admits(name),
            "`{name}` is not a name of the group `{}`, whose names are {:?}",
            group.group,
            group.naming
        );
    }
    assert_eq!(group.source.label, format!("{}/{}/definitions.lam", group.family, group.group));
}

#[test]
fn every_definition_has_a_line_in_the_table_of_its_group_and_a_name_of_its_group() {
    let (_, components) = Library::standard();
    let listing = components.listing();
    for group in &listing {
        assert_table_matches_definitions(group);
    }
    // Each family hands out the same listing as its groups do.
    let by_family: Vec<ListedGroup> = [
        components.logic.listing(),
        components.recursion.listing(),
        components.natural.listing(),
        components.data.listing(),
        components.composite.listing(),
    ]
    .concat();
    assert_eq!(by_family, listing);
    assert_eq!(listing[0], components.logic.boolean.listed());
}

#[test]
fn only_the_prelude_uses_bare_names() {
    let (_, components) = Library::standard();
    let listing = components.listing();
    let prelude: HashSet<(&str, &str)> = HashSet::from([
        ("logic", "boolean"),
        ("logic", "comparison"),
        ("data", "pair"),
        ("data", "optional"),
        ("recursion", "fix"),
        ("data", "list"),
    ]);
    for group in &listing {
        let prefixed = group
            .components
            .iter()
            .filter(|component| {
                ["church", "binary"].iter().any(|prefix| {
                    component.name.strip_prefix(prefix).is_some_and(|rest| rest.starts_with('_'))
                })
            })
            .count();
        if prelude.contains(&(group.family, group.group)) {
            // The sums of the two kinds of numeral live with the lists
            // they add up, and say which numerals they are for.
            let expected = if group.group == "list" { 2 } else { 0 };
            assert_eq!(prefixed, expected, "{}", group.group);
        } else {
            assert_eq!(prefixed, group.components.len(), "{}", group.group);
        }
    }
}

#[test]
fn the_listing_covers_the_whole_standard_library() {
    let (library, components) = Library::standard();
    let listing = components.listing();
    let groups: Vec<(&str, &str)> =
        listing.iter().map(|group| (group.family, group.group)).collect();
    assert_eq!(
        groups,
        [
            ("logic", "boolean"),
            ("logic", "comparison"),
            ("recursion", "fix"),
            ("natural", "church"),
            ("natural", "binary"),
            ("natural", "binary_arithmetic"),
            ("natural", "binary_bits"),
            ("data", "pair"),
            ("data", "optional"),
            ("data", "list"),
            ("composite", "numeric"),
        ]
    );
    let listed: Vec<&str> = listing
        .iter()
        .flat_map(|group| group.components.iter().map(|component| component.name.as_ref()))
        .collect();
    let mut defined: Vec<&str> =
        library.definitions().iter().map(|definition| definition.name.as_str()).collect();
    // The listing goes family by family; the definitions came in the order
    // in which they build on each other, which crosses families.
    let mut sorted = listed.clone();
    sorted.sort_unstable();
    defined.sort_unstable();
    assert_eq!(sorted, defined);
    for definition in library.definitions() {
        assert!(library.store().is_closed(definition.term), "{}", definition.name);
    }
}

#[test]
fn a_component_points_at_the_nodes_of_the_components_it_mentions() {
    let (library, components) = Library::standard();
    let add = components.natural.binary.add().term().term();
    let add_with_carry = components.natural.binary.add_with_carry().term().term();
    let falsity = components.logic.boolean.falsity().term().term();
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
    assert_eq!(error.file, "logic/comparison/definitions.lam");
    assert!(library.definitions().is_empty());
    Booleans::load(&mut library).unwrap();
    assert!(Comparisons::load(&mut library).is_ok());
}

#[test]
fn a_family_loads_its_groups_once_the_groups_it_builds_on_are_there() {
    let mut library = Library::new();
    let error = NaturalFamily::load(&mut library).unwrap_err();
    assert_eq!(error.file, "natural/church/definitions.lam");
    assert_eq!(error.kind, LoadErrorKind::UnknownName("false".into()));
    assert!(library.definitions().is_empty(), "nothing of the family is left");

    // The families build on each other group by group: the natural
    // numbers need the pairs and the optional values of the data family,
    // whose lists need the natural numbers. So the groups the family needs
    // are loaded first, one by one.
    let mut library = Library::new();
    let logic = LogicFamily::load(&mut library).unwrap();
    RecursionFamily::load(&mut library).unwrap();
    Pairs::load(&mut library).unwrap();
    Optionals::load(&mut library).unwrap();
    let natural = NaturalFamily::load(&mut library).unwrap();
    assert_eq!(natural.listing().len(), 4);
    assert!(natural.check(&mut library, FUEL).is_ok());
    // The handles are the terms the standard library has: the same terms,
    // though at other places, as the groups came in another order.
    let (mut standard, components) = Library::standard();
    let later = [components.data.list.listed(), components.composite.numeric.listed()];
    let later: usize = later.iter().map(|group| group.components.len()).sum();
    assert_eq!(library.definitions().len() + later, standard.definitions().len());
    let mut same = |term: lambda_term::TermId| standard.store_mut().import(library.store(), term);
    assert_eq!(
        same(logic.boolean.truth().term().term()),
        components.logic.boolean.truth().term().term()
    );
    let divide = natural.binary_arithmetic.divide().term().term();
    assert_eq!(same(divide), components.natural.binary_arithmetic.divide().term().term());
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
fn loading_the_components_adds_all_of_them_or_none() {
    // A library that already has a name of the fifth group to load: the
    // four before it load, and are taken back when the fifth fails.
    let mut library = Library::new();
    library.define("binary_halve", "λx. x").unwrap();
    let error = Components::load(&mut library).unwrap_err();
    assert_eq!(error.file, "natural/binary/definitions.lam");
    assert_eq!(error.definition.as_deref(), Some("binary_halve"));
    assert!(matches!(error.kind, LoadErrorKind::AlreadyDefined { .. }));
    let names: Vec<&str> =
        library.definitions().iter().map(|definition| definition.name.as_str()).collect();
    assert_eq!(names, ["binary_halve"], "nothing of the groups that loaded is left");
    assert_eq!(library.lookup("true"), None);
    assert_eq!(library.lookup_internal("natural", "_zero_bit"), None);
    assert!(library.parse("church_add").is_err());

    // Without the clash everything loads, into the same library.
    let mut library = Library::new();
    library.define("unrelated", "λx. x").unwrap();
    let components = Components::load(&mut library).unwrap();
    assert!(components.check(&mut library, Fuel::steps(100_000)).is_ok());
}

#[test]
fn a_recursive_component_has_no_normal_form_but_its_applications_do() {
    let (mut library, components) = Library::standard();
    let successor = components.natural.binary.successor();
    // Normalising the bare function unfolds the recursion without end …
    let fuel = Fuel::steps(20_000);
    assert_eq!(library.normalize(successor.term().term(), fuel), Err(OutOfFuel { fuel }));
    // … while an application stops at the base case.
    let seven: Typed<Binary> = library.encode(&Natural::from(7));
    let eight = library.apply(successor.term(), seven);
    assert_eq!(library.evaluate(eight, fuel), Ok(Natural::from(8)));
}

#[test]
fn the_handles_are_plain_data() {
    fn assert_copy<T: Copy>() {}
    assert_copy::<Components>();
    let (_, components) = Library::standard();
    let copy = components;
    assert_eq!(copy, components);
    // One term id per component, and the identity of their store.
    let listed: usize = components.listing().iter().map(|group| group.components.len()).sum();
    let terms = listed * size_of::<lambda_term::TermId>();
    assert_eq!(
        size_of::<Components>(),
        terms.next_multiple_of(align_of::<lambda_term::StoreId>())
            + size_of::<lambda_term::StoreId>()
    );
}

#[test]
fn a_standard_library_is_copied_together_with_its_handles() {
    let original = StandardLibrary::new();
    let mut copy = original.clone();
    assert_eq!(copy.components.store(), copy.library.store().identity());
    assert_ne!(copy.components.store(), original.components.store());
    // The copy is a library of its own: what is defined in it is not
    // defined in the original.
    copy.library.define("only_in_the_copy", "not true").unwrap();
    assert_eq!(original.library.lookup("only_in_the_copy"), None);
    // Its handles are the same positions, and work in it.
    assert_eq!(
        copy.components.natural.binary.add().term(),
        original.components.natural.binary.add().term()
    );
    assert!(copy.components.check(&mut copy.library, Fuel::steps(100_000)).is_ok());
    assert_eq!(StandardLibrary::default().components.listing().len(), 11);
}

#[test]
#[should_panic(expected = "the components were loaded into another library")]
fn components_are_not_checked_against_another_library() {
    let (_, components) = Library::standard();
    let (mut other, _) = Library::standard();
    let _ = components.check(&mut other, FUEL);
}

#[test]
#[should_panic(expected = "the components were loaded into another library")]
fn components_are_not_used_with_a_bare_copy_of_their_library() {
    // The copy has a store of its own. Its terms happen to stand at the
    // same positions today; nothing but the identity of the store says so.
    let (library, components) = Library::standard();
    let mut copy = library.clone();
    let _ = components.check(&mut copy, FUEL);
}
