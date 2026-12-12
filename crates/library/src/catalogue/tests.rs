use lambda_reduce::Fuel;
use lambda_syntax::LineNumber;

use super::*;
use crate::StandardLibrary;
use crate::components::{ComponentGroup, Components, Tuples};
use crate::encoding::Encoding;
use crate::number::Natural;
use crate::reference::Specified;
use crate::testing::unlink;
use crate::typed::number::Binary;

fn standard() -> (Library, Components, Catalogue) {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let catalogue = Catalogue::new(&mut library, &components.listing());
    (library, components, catalogue)
}

#[test]
fn every_component_is_listed_once_with_its_family_and_group() {
    let (library, components, catalogue) = standard();
    let listing = components.listing();
    let listed: usize = listing.iter().map(|group| group.components.len()).sum();
    assert_eq!(catalogue.entries().len(), listed);
    assert_eq!(catalogue.entries().len(), library.definitions().len());
    let mut position = 0;
    for group in &listing {
        for component in &group.components {
            let entry = &catalogue.entries()[position];
            assert_eq!(
                (entry.family, entry.group, entry.name.as_str(), entry.term),
                (group.family, group.group, component.name.as_ref(), component.term)
            );
            assert_eq!(entry.signature, component.signature);
            assert_eq!(catalogue.entry(&component.name), Some(entry));
            position += 1;
        }
    }
    assert_eq!(catalogue.entry("no_such_component"), None);
    let fix = catalogue.entry("fix").unwrap();
    assert_eq!((fix.family, fix.group), ("recursion", "fix"));
}

#[test]
fn both_forms_of_a_component_are_measured() {
    let (mut library, _, catalogue) = standard();
    for entry in catalogue.entries() {
        assert_eq!(entry.spliced, TermSize::of(library.store(), entry.term), "{}", entry.name);
        assert_eq!(
            entry.linked_size,
            TermSize::of(library.store(), entry.linked),
            "{}",
            entry.name
        );
        assert!(entry.linked_size.tree_nodes <= entry.spliced.tree_nodes, "{}", entry.name);
        assert_eq!(entry.bindings == 0, entry.linked == entry.term, "{}", entry.name);
        let linked = crate::library::Linked { term: entry.linked, bindings: entry.bindings };
        assert_eq!(unlink(&mut library, linked), entry.term, "{}", entry.name);
    }
    // Small components bind nothing; large ones do, and shrink.
    let truth = catalogue.entry("true").unwrap();
    assert_eq!((truth.bindings, truth.spliced), (0, truth.linked_size));
    assert_eq!(truth.spliced, TermSize { tree_nodes: 3, graph_nodes: 3, blc_bits: 7 });
    let product = catalogue.entry("binary_dot_product").unwrap();
    assert!(product.bindings >= 5, "{} bindings", product.bindings);
    assert!(product.linked_size.tree_nodes * 2 < product.spliced.tree_nodes);
    assert!(product.linked_size.blc_bits < product.spliced.blc_bits);
    // As a graph the spliced term was small all along: the store shares.
    assert!(product.spliced.graph_nodes < product.linked_size.tree_nodes as usize);
}

#[test]
fn an_entry_has_the_size_its_text_writes_and_the_names_it_mentions() {
    let (library, _, catalogue) = standard();
    let own = |name: &str| {
        let entry = catalogue.entry(name).unwrap();
        (entry.own_nodes, entry.mentions.clone())
    };
    // `λp q. p (not q) q`: nine nodes, `not` one of them.
    assert_eq!(own("xor"), (9, vec!["not".to_owned()]));
    assert_eq!(own("true"), (3, vec![]));
    assert_eq!(own("and"), (7, vec!["false".to_owned()]));
    for entry in catalogue.entries() {
        let definition = library.definition(&entry.name).unwrap();
        let names: Vec<&str> =
            definition.mentions.iter().map(|mention| mention.name.as_str()).collect();
        assert_eq!(entry.mentions, names, "{}", entry.name);
        assert!(entry.own_nodes <= entry.spliced.tree_nodes, "{}", entry.name);
        assert_eq!(
            entry.mentions.is_empty(),
            entry.own_nodes == entry.spliced.tree_nodes,
            "{}: a definition is smaller than what it splices in exactly when it mentions \
             something",
            entry.name
        );
    }
    // A large component is a short text over large parts.
    let product = catalogue.entry("binary_dot_product").unwrap();
    assert!(product.own_nodes * 20 < product.spliced.tree_nodes, "{}", product.own_nodes);
}

#[test]
fn a_component_contains_what_it_mentions() {
    let (_, _, catalogue) = standard();
    let size = |name: &str| catalogue.entry(name).unwrap().spliced.tree_nodes;
    assert!(size("binary_add") > size("binary_add_with_carry"));
    assert!(size("binary_multiply") > size("binary_add") + size("fix"));
    assert!(size("binary_dot_product") > size("binary_multiply") + size("zip_with"));
    // Sharing keeps the store far smaller than the trees.
    let dot_product = catalogue.entry("binary_dot_product").unwrap();
    assert!(dot_product.spliced.graph_nodes as u64 * 2 < dot_product.spliced.tree_nodes);
}

#[test]
fn signatures_are_listed_with_their_type_parameters() {
    let (_, _, catalogue) = standard();
    let signature = |name: &str| catalogue.entry(name).unwrap().signature.to_string();
    assert_eq!(signature("and"), "Boolean → Boolean → Boolean");
    assert_eq!(signature("if"), "Boolean → A → A → A");
    assert_eq!(signature("fix"), "((A → B) → A → B) → A → B");
    assert_eq!(signature("swap"), "Pair A B → Pair B A");
    assert_eq!(signature("map"), "(A → B) → List A → List B");
    assert_eq!(signature("fold"), "(A → B → B) → B → List A → B");
    assert_eq!(signature("zip_with"), "(A → B → C) → List A → List B → List C");
    assert_eq!(signature("head"), "List A → Optional A");
    assert_eq!(signature("binary_add_with_carry"), "Boolean → Binary → Binary → Binary");
    assert_eq!(signature("binary_dot_product"), "List Binary → List Binary → Binary");
    assert_eq!(signature("church_compare"), "Church → Church → Comparison");
    assert_eq!(catalogue.entry("no_such_component"), None);
}

#[test]
fn the_linked_form_of_a_component_computes_what_the_component_does() {
    let (mut library, components, catalogue) = standard();
    let add = catalogue.entry("binary_add").unwrap();
    assert!(add.bindings > 0);
    assert_eq!(add.term, components.natural.binary.add().term().term());
    let store = library.store_mut();
    let arguments =
        [41_u64, 59].map(|number| Specified::<Binary>::value(number.into(), store).term().term());
    let spliced = store.app_many(add.term, arguments);
    let linked = store.app_many(add.linked, arguments);
    let fuel = Fuel::steps(10_000);
    let sum = library.normalize(spliced, fuel).unwrap().term;
    assert_eq!(library.normalize(linked, fuel).unwrap().term, sum);
    assert_eq!(Binary::decode(library.store(), sum), Ok(Natural::from(100)));
}

#[test]
fn every_entry_says_where_its_definition_stands_in_the_text_of_its_group() {
    let (_, _, catalogue) = standard();
    for entry in catalogue.entries() {
        let source = catalogue.source(entry.family, entry.group).expect("the group is listed");
        let Some(Origin::File { file, line }) = &entry.origin else {
            panic!("{} has no place in a file", entry.name);
        };
        assert_eq!(*file, source.label, "{}", entry.name);
        let text = source.text.lines().nth(line.get() as usize - 1).expect("the line exists");
        let (name, _) = text.split_once('=').expect("a definition");
        assert_eq!(name.trim_end(), entry.name, "{text}");
    }
    let conditional = catalogue.entry("if").unwrap();
    assert_eq!(
        conditional.origin,
        Some(Origin::File {
            file: "logic/boolean/definitions.lam".into(),
            line: LineNumber::new(8)
        })
    );
    assert_eq!(catalogue.source("logic", "no_such_group"), None);
    assert_eq!(catalogue.source("boolean", "logic"), None);
}

#[test]
fn a_generated_group_is_listed_with_its_generated_text() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let pairs = Tuples::<2>::load(&mut library).unwrap();
    let quadruples = Tuples::<4>::load(&mut library).unwrap();
    let mut groups = components.listing();
    groups.extend([pairs.listed(), quadruples.listed()]);
    let catalogue = Catalogue::new(&mut library, &groups);
    assert_eq!(catalogue.entries().len(), library.definitions().len());
    let setter = catalogue.entry("tuple4_set_2").unwrap();
    assert_eq!((setter.family, setter.group), ("data", "tuple"));
    assert_eq!(setter.signature.to_string(), "A → Tuple A 4 → Tuple A 4");
    assert_eq!(setter.origin.as_ref().unwrap().to_string(), "data/tuple/definitions(4).lam:12");
    assert_eq!(
        Tuples::<4>::definitions().text.lines().nth(11),
        Some("tuple4_set_2 = λv t. t (λx0 x1 x2 x3. tuple4 x0 x1 v x3)")
    );
    // Two groups of one name: the text that is found is the first one's.
    // Each entry still names its own file.
    let text = &catalogue.source("data", "tuple").unwrap().text;
    assert_eq!(*text, Tuples::<2>::definitions().text);
}

#[test]
fn the_catalogue_prints_one_aligned_line_per_component() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let groups = [components.logic.boolean.listed()];
    let catalogue = Catalogue::new(&mut library, &groups);
    assert_eq!(
        catalogue.to_string(),
        "\
family  group    name   type                         own nodes  tree nodes  graph nodes  BLC bits  bindings  linked nodes  linked bits
logic   boolean  true   Boolean                              3           3            3         7         0             3            7
logic   boolean  false  Boolean                              3           3            3         6         0             3            6
logic   boolean  if     Boolean → A → A → A                  8           8            8        19         0             8           19
logic   boolean  not    Boolean → Boolean                    6          10            9        21         0            10           21
logic   boolean  and    Boolean → Boolean → Boolean          7           9            8        19         0             9           19
logic   boolean  or     Boolean → Boolean → Boolean          7           9            8        20         0             9           20
logic   boolean  xor    Boolean → Boolean → Boolean          9          18           14        38         0            18           38
"
    );
    let empty = Catalogue::new(&mut library, &[]);
    assert_eq!(empty.to_string().lines().count(), 1, "the headings");
    assert!(empty.entries().is_empty());
}

#[test]
#[should_panic(expected = "a component is a closed term of the library it was loaded into")]
fn groups_of_another_library_are_not_listed() {
    // In a new library the handles of another one point at nothing, or at
    // whatever happens to stand there; here, at a term that is not closed.
    let StandardLibrary { components, .. } = StandardLibrary::new();
    let mut other = Library::new();
    let mut groups = components.listing();
    groups[0].components[0].term = other.store_mut().var(lambda_term::Index::ZERO);
    let _ = Catalogue::new(&mut other, &groups);
}
