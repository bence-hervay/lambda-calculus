use std::collections::HashSet;

use lambda_reduce::Fuel;
use lambda_term::Node;

use super::*;
use crate::library::{LoadErrorKind, NormalizeError, OutOfFuel};
use crate::number::Natural;
use crate::reference::{CheckOptions, TermForm};
use crate::testing::{FUEL, unlink};
use crate::typed::Typed;
use crate::typed::number::Binary;

#[test]
fn every_component_agrees_with_its_reference_on_the_samples() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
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
    let StandardLibrary { mut library, components } = StandardLibrary::new();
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
    let StandardLibrary { mut library, components } = StandardLibrary::new();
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
    let StandardLibrary { components, .. } = StandardLibrary::new();
    for group in &components.listing() {
        assert_table_matches_definitions(group);
    }
}

#[test]
fn the_families_list_their_groups_in_the_order_of_the_list_of_families() {
    let StandardLibrary { components, .. } = StandardLibrary::new();
    let listing = components.listing();
    // The families of the groups, one after the other: each family once,
    // with at least one group, and in the order the families are listed.
    let mut families: Vec<&str> = listing.iter().map(|group| group.family).collect();
    families.dedup();
    assert_eq!(families, Components::FAMILIES);
    // A family lists the groups that name it, as the listing of all does.
    assert_eq!(components.logic.listing(), listing[..components.logic.listing().len()]);
    // Every group once.
    let groups: HashSet<(&str, &str)> =
        listing.iter().map(|group| (group.family, group.group)).collect();
    assert_eq!(groups.len(), listing.len());
}

#[test]
fn a_group_outside_the_prelude_prefixes_every_name_it_defines() {
    let StandardLibrary { components, .. } = StandardLibrary::new();
    let listing = components.listing();
    let mut prefixes = HashSet::new();
    for group in &listing {
        match group.naming {
            Naming::Prelude => {}
            Naming::Prefixed(own) => {
                assert!(!own.is_empty(), "group `{}` names no prefix", group.group);
                prefixes.extend(own.iter().copied());
                for component in &group.components {
                    let name = component.name.as_ref();
                    assert!(
                        own.iter().any(|prefix| name.starts_with(prefix)),
                        "`{name}` does not start with a prefix of `{}`",
                        group.group
                    );
                }
            }
        }
    }
    // A bare word of the prelude is never one of the prefixes, which would
    // make it read as the start of a name that says what it works on.
    for group in listing.iter().filter(|group| group.naming == Naming::Prelude) {
        for component in &group.components {
            assert!(!prefixes.contains(component.name.as_ref()), "{}", component.name);
        }
    }
}

#[test]
fn the_listing_covers_the_whole_standard_library_and_names_each_definition_once() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let listing = components.listing();
    let listed: Vec<&str> = listing
        .iter()
        .flat_map(|group| group.components.iter().map(|component| component.name.as_ref()))
        .collect();
    let defined: Vec<&str> =
        library.definitions().iter().map(|definition| definition.name.as_str()).collect();
    // The families are listed one after another, but they build on each
    // other group by group, so the definitions come in another order.
    let distinct: HashSet<&str> = listed.iter().copied().collect();
    assert_eq!(distinct.len(), listed.len(), "a name is defined once in the whole library");
    assert_eq!(listed.len(), defined.len());
    assert_eq!(distinct, defined.iter().copied().collect());
    for definition in library.definitions() {
        assert!(library.store().is_closed(definition.term), "{}", definition.name);
    }
}

#[test]
fn a_component_points_at_the_nodes_of_the_components_it_mentions() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let add = components.natural.binary.add().term().term();
    let add_with_carry = components.natural.binary.add_with_carry().term().term();
    let falsity = components.logic.boolean.falsity().term().term();
    assert_eq!(library.store().node(add), Node::App(add_with_carry, falsity));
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
    let pairs = Pairs::load(&mut library).unwrap();
    let optionals = Optionals::load(&mut library).unwrap();
    let natural = NaturalFamily::load(&mut library).unwrap();
    assert!(natural.check(&mut library, FUEL).is_ok());
    // The same groups with the same components as in the standard library …
    let StandardLibrary { library: mut standard, components } = StandardLibrary::new();
    let described = |listing: Vec<ListedGroup>| -> Vec<(&str, Vec<(String, String)>)> {
        listing
            .into_iter()
            .map(|group| {
                let components = group
                    .components
                    .iter()
                    .map(|component| (component.name.to_string(), component.signature.to_string()));
                (group.group, components.collect())
            })
            .collect()
    };
    assert_eq!(described(natural.listing()), described(components.natural.listing()));
    // … which has every other group besides.
    let families = [LogicFamily::NAME, RecursionFamily::NAME, NaturalFamily::NAME];
    let groups = [pairs.listed().group, optionals.listed().group];
    let later: usize = components
        .listing()
        .iter()
        .filter(|group| !families.contains(&group.family) && !groups.contains(&group.group))
        .map(|group| group.components.len())
        .sum();
    assert_eq!(library.definitions().len() + later, standard.definitions().len());
    // The handles are the terms the standard library has: the same terms,
    // though at other places, as the groups came in another order.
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
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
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
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let successor = components.natural.binary.successor();
    // Normalising the bare function unfolds the recursion without end …
    let fuel = Fuel::steps(20_000);
    assert_eq!(
        library.normalize(successor.term().term(), fuel),
        Err(NormalizeError::OutOfFuel(OutOfFuel { fuel }))
    );
    // … while an application stops at the base case.
    let seven: Typed<Binary> = library.encode(&Natural::from(7));
    let eight = library.apply(successor.term(), seven);
    assert_eq!(library.evaluate(eight, fuel), Ok(Natural::from(8)));
}

#[test]
fn the_handles_are_plain_data() {
    fn assert_copy<T: Copy>() {}
    assert_copy::<Components>();
    let StandardLibrary { components, .. } = StandardLibrary::new();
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
    assert_eq!(copy.components.listing(), original.components.listing());
}

#[test]
#[should_panic(expected = "the components were loaded into another library")]
fn components_are_not_checked_against_another_library() {
    let StandardLibrary { components, .. } = StandardLibrary::new();
    let StandardLibrary { library: mut other, .. } = StandardLibrary::new();
    let _ = components.check(&mut other, FUEL);
}

#[test]
#[should_panic(expected = "the components were loaded into another library")]
fn components_are_not_used_with_a_bare_copy_of_their_library() {
    // The copy has a store of its own. Its terms happen to stand at the
    // same positions today; nothing but the identity of the store says so.
    let StandardLibrary { library, components } = StandardLibrary::new();
    let mut copy = library.clone();
    let _ = components.check(&mut copy, FUEL);
}
