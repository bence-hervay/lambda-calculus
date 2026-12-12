use lambda_syntax::LineNumber;

use super::{ComponentGroup, component_group};
use crate::library::{Library, LoadErrorKind, Origin};
use crate::reference::DisagreementKind;
use crate::reference::native::unary;
use crate::testing::FUEL;
use crate::typed::{Boolean, Church, Function};

component_group! {
    /// A group with one correct component and one whose term does not do
    /// what its reference says.
    pub struct Broken: "group" from "broken.lam";

    /// The identity, at every type.
    identity<A> = "identity": Function<A, A> => unary(|value: A::Value| value);

    /// Claims to be negation.
    negation = "negation": Function<Boolean, Boolean> => unary(|p: bool| !p);
}

component_group! {
    /// A group whose table names a definition that its file lacks.
    pub struct Incomplete: "group" from "broken.lam";

    /// Not in the file.
    missing = "conjunction": Function<Boolean, Boolean> => unary(|p: bool| p);
}

#[test]
fn the_table_generates_the_group_and_its_accessors() {
    assert_eq!(Broken::NAME, "group");
    assert_eq!(Broken::DEFINITIONS.name, "components/group/broken.lam");
    assert!(Broken::DEFINITIONS.text.contains("negation  = λp. p"));

    let mut library = Library::new();
    let group = Broken::load(&mut library).unwrap();
    let identity = group.identity::<Church>();
    assert_eq!(Some(identity.term().term()), library.lookup("identity"));
    assert_eq!((identity.reference())(7), 7);
    assert_eq!(
        library.definition("negation").unwrap().origin,
        Origin::File { file: "components/group/broken.lam".into(), line: LineNumber::new(6) }
    );
    assert_eq!(library.lookup("_identity"), None, "local definitions stay in the file");
}

#[test]
fn the_listing_gives_every_component_its_signature() {
    let mut library = Library::new();
    let group = Broken::load(&mut library).unwrap();
    let listing = group.listing();
    let described: Vec<(&str, String)> =
        listing.iter().map(|listed| (listed.name, listed.signature.to_string())).collect();
    assert_eq!(
        described,
        [("identity", "A → A".to_owned()), ("negation", "Boolean → Boolean".to_owned())]
    );
    assert_eq!(Some(listing[1].term), library.lookup("negation"));
}

#[test]
fn checking_names_the_component_that_disagrees_with_its_reference() {
    let mut library = Library::new();
    let group = Broken::load(&mut library).unwrap();
    let disagreement = group.check(&mut library, FUEL).unwrap_err();
    assert_eq!(disagreement.component, Some("negation"));
    assert_eq!(
        disagreement.kind,
        DisagreementKind::Different { computed: "false".into(), reference: "true".into() }
    );
    assert_eq!(
        disagreement.to_string(),
        "`negation`: the term reduces to false, the reference says true"
    );
}

#[test]
fn a_group_cannot_be_loaded_twice() {
    let mut library = Library::new();
    Broken::load(&mut library).unwrap();
    let error = Broken::load(&mut library).unwrap_err();
    assert_eq!(error.definition.as_deref(), Some("identity"));
    assert_eq!(
        error.kind,
        LoadErrorKind::AlreadyDefined {
            previous: Origin::File {
                file: "components/group/broken.lam".into(),
                line: LineNumber::new(5)
            }
        }
    );
    assert_eq!(library.definitions().len(), 2);
}

#[test]
#[should_panic(expected = "components/group/broken.lam does not define `conjunction`")]
fn a_table_that_names_a_missing_definition_is_a_programming_error() {
    let _ = Incomplete::load(&mut Library::new());
}
