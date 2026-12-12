use lambda_syntax::{LineNumber, Span};

use super::{ComponentGroup, GroupSource, Naming, bind_named};
use crate::component_group;
use crate::components::BinaryNumerals;
use crate::library::LoadError;
use crate::library::{Library, LoadErrorKind, Origin};
use crate::number::{Integer, Natural};
use crate::reference::Checkable;
use crate::reference::native::{binary, curried, unary};
use crate::reference::{CheckOptions, DisagreementKind, Specified, TermForm, projections};
use crate::testing::FUEL;
use crate::typed::number::Binary;
use crate::typed::{
    Boolean, Church, Fixed, Function, Function2, Function3, NativeFunction, Optional,
    ParameterName, Signature, SignatureArgument, TermType, Vector, Word,
};

component_group! {
    /// A group with one correct component and one whose term does not do
    /// what its reference says.
    pub struct Broken {
        family: "testing",
        group: "broken",
        names: Naming::Prelude,
        definitions: include_str!("broken.lam"),
    }

    /// The identity, at every type.
    identity<A> = "identity": Function<A, A> => unary(|value: A::Value| value);

    /// Claims to be negation.
    negation = "negation": Function<Boolean, Boolean> => unary(|p: bool| !p);
}

component_group! {
    /// A group whose table names a definition that its file lacks.
    pub struct Incomplete {
        family: "testing",
        group: "incomplete",
        names: Naming::Prelude,
        definitions: include_str!("broken.lam"),
    }

    /// In the file.
    identity = "identity": Function<Boolean, Boolean> => unary(|p: bool| p);

    /// Not in the file.
    missing = "conjunction": Function<Boolean, Boolean> => unary(|p: bool| p);
}

component_group! {
    /// A group whose components have parameters of both kinds.
    pub struct Sized {
        family: "testing",
        group: "sized",
        names: Naming::Prefixed(&["sized"]),
        definitions: include_str!("sized.lam"),
    }

    /// The first element of a vector, if it has one. Checked on vectors of
    /// booleans, of two lengths.
    first<A = Boolean>[N = 2] = "sized_first": Function<Vector<A, N>, Optional<A>>
        => unary(|vector: [A::Value; N]| vector.first().cloned());

    /// A vector of three elements backwards.
    reversed<A> = "sized_reversed": Function<Vector<A, 3>, Vector<A, 3>> => unary(
        |mut vector: [A::Value; 3]| {
            vector.reverse();
            vector
        },
    );

    /// The first of two values of different types.
    constant<A, B = Optional<Boolean>> = "sized_constant": Function2<A, B, A>
        => binary(|kept: A::Value, _dropped: B::Value| kept);

    /// Whether the lowest bit of a word is set: false for a word without
    /// bits. Checked on words of no bits at all.
    is_odd[N = 0] = "sized_is_odd": Function<Word<N>, Boolean>
        => unary(|word: Natural| word.is_odd());

    /// The negative of a fixed-point number, whatever its point.
    negate[S = 4] = "sized_negate": Function<Fixed<S>, Fixed<S>>
        => unary(|number: Integer| -number);
}

/// An operation on two values of a type.
type Operation<A> = Function2<A, A, A>;

/// What a function that supplies arguments returns.
type Supply<S> = Result<Vec<S>, LoadError>;

/// The projections at `A`, each supplied alone.
fn projected<A: TermType>(library: &mut Library) -> Supply<(Specified<Operation<A>>,)> {
    let projections = projections::<A>(library.store_mut());
    Ok(projections.into_iter().map(|projection| (projection,)).collect())
}

/// The additions of two numbers that a library has, each supplied alone.
fn additions(library: &mut Library) -> Supply<(Specified<Operation<Binary>>,)> {
    Ok(vec![(BinaryNumerals::bind(library)?.add(),)])
}

component_group! {
    /// A group whose components take an operation, and are checked with
    /// operations supplied to them.
    pub struct Operated {
        family: "testing",
        group: "operated",
        names: Naming::Prelude,
        definitions: "combine = λf a b. f a b\nadded = λf a b. f a b\nswapped = λf a b. f a b\n",
    }

    /// An operation applied to two values, the first first.
    combine<A> = "combine": Function3<Function2<A, A, A>, A, A, A>
        => curried(|f: NativeFunction<A, Function<A, A>>, a, b| f(a)?(b)),
        checked with projected::<A>;

    /// Checked with the additions of a library, which may lack them.
    added = "added": Function3<Function2<Binary, Binary, Binary>, Binary, Binary, Binary>
        => curried(|f: NativeFunction<Binary, Function<Binary, Binary>>, a, b| f(a)?(b)),
        checked with additions;

    /// Claims to apply the operation the other way round, and does not.
    swapped<A> = "swapped": Function3<Function2<A, A, A>, A, A, A>
        => curried(|f: NativeFunction<A, Function<A, A>>, a, b| f(b)?(a)),
        checked with projected::<A>;
}

fn parameter(letter: char) -> ParameterName {
    ParameterName::new(letter).expect("a capital letter")
}

#[test]
fn the_table_generates_the_group_and_its_accessors() {
    assert_eq!((Broken::FAMILY, Broken::NAME), ("testing", "broken"));
    assert_eq!(Broken::NAMING, Naming::Prelude);
    assert_eq!(Broken::NAMES, ["identity", "negation"]);
    let source = Broken::definitions();
    assert_eq!(source.label, "testing/broken/definitions.lam");
    assert!(source.text.contains("negation  = λp. p"));

    let mut library = Library::new();
    let group = Broken::load(&mut library).unwrap();
    let identity = group.identity::<Church>();
    assert_eq!(Some(identity.term().term()), library.lookup("identity"));
    assert_eq!((identity.reference().unwrap())(7), Ok(7));
    assert_eq!(
        library.definition("negation").unwrap().origin,
        Origin::File { file: "testing/broken/definitions.lam".into(), line: LineNumber::new(6) }
    );
    assert_eq!(library.lookup("_identity"), None, "internal definitions stay in the family");
    assert_eq!(library.lookup_internal("testing", "_identity"), library.lookup("identity"));
    assert_eq!(library.lookup_internal("other", "_identity"), None);
}

#[test]
fn the_listing_gives_every_component_its_signature() {
    let mut library = Library::new();
    let group = Broken::load(&mut library).unwrap();
    let listing = group.listing();
    let described: Vec<(&str, String)> =
        listing.iter().map(|listed| (listed.name.as_ref(), listed.signature.to_string())).collect();
    assert_eq!(
        described,
        [("identity", "A → A".to_owned()), ("negation", "Boolean → Boolean".to_owned())]
    );
    assert_eq!(Some(listing[1].term), library.lookup("negation"));

    let listed = group.listed();
    assert_eq!((listed.family, listed.group), ("testing", "broken"));
    assert_eq!(listed.source, Broken::definitions());
    assert_eq!(listed.components, listing);
}

#[test]
fn a_listing_shows_size_parameters_by_their_names() {
    let mut library = Library::new();
    let group = Sized::load(&mut library).unwrap();
    let signatures: Vec<String> =
        group.listing().iter().map(|listed| listed.signature.to_string()).collect();
    assert_eq!(
        signatures,
        [
            "Vector A N → Optional A",
            "Vector A 3 → Vector A 3",
            "A → B → A",
            "Word N → Boolean",
            "Fixed S → Fixed S"
        ]
    );
    // The signature of an instance has the size itself.
    assert_eq!(
        <Function<Vector<Church, 2>, Optional<Church>>>::signature().to_string(),
        "Vector Church 2 → Optional Church"
    );
    assert_eq!(
        group.listing()[0].signature,
        Signature::function(
            Signature::data(
                "Vector",
                [
                    Signature::Parameter(parameter('A')).into(),
                    SignatureArgument::SizeParameter(parameter('N'))
                ]
            ),
            Signature::data("Optional", [Signature::Parameter(parameter('A')).into()]),
        )
    );
}

#[test]
fn a_component_is_checked_at_the_instance_its_row_names() {
    let mut library = Library::new();
    let group = Sized::load(&mut library).unwrap();
    let checked = group.check(&mut library, FUEL).unwrap();
    let instantiations: Vec<(&str, String)> = checked
        .iter()
        .map(|checked| {
            let instantiation: Vec<String> = checked
                .instantiation
                .iter()
                .map(|(name, argument)| format!("{name} = {argument}"))
                .collect();
            (checked.name.as_str(), instantiation.join(", "))
        })
        .collect();
    assert_eq!(
        instantiations,
        [
            ("sized_first", "A = Boolean, N = 2".to_owned()),
            // Without an instance a type parameter stands for the Church
            // numerals.
            ("sized_reversed", "A = Church".to_owned()),
            ("sized_constant", "A = Church, B = Optional Boolean".to_owned()),
            ("sized_is_odd", "N = 0".to_owned()),
            ("sized_negate", "S = 4".to_owned()),
        ]
    );
    for checked in &checked {
        assert!(checked.evaluations > 0, "{}", checked.name);
    }
    // The accessors work at any other instance.
    let first = group.first::<Church, 3>().apply_to([7, 8, 9], library.store_mut());
    assert_eq!(first.reference(), Ok(&Some(7)));
    assert_eq!(library.evaluate(first.term(), FUEL), Ok(Some(7)));
    let nothing = group.first::<Church, 0>().apply_to([], library.store_mut());
    assert_eq!(library.evaluate(nothing.term(), FUEL), Ok(None));
    let odd = group.is_odd::<16>().apply_to(0x8001, library.store_mut());
    assert_eq!(library.evaluate(odd.term(), FUEL), Ok(true));
    let negated = group.negate::<8>().apply_to(-384, library.store_mut());
    assert_eq!(negated.reference(), Ok(&Integer::from(384)));
    assert_eq!(library.evaluate(negated.term(), FUEL), Ok(Integer::from(384)));
    let negate = group.negate::<8>();
    assert_eq!(Checkable::check(&negate, &mut library, FUEL), Ok(7), "on the seven samples");
}

#[test]
fn a_group_is_checked_in_its_linked_form_too() {
    let mut library = Library::new();
    let group = Sized::load(&mut library).unwrap();
    let spliced = group.check(&mut library, FUEL).unwrap();
    let linked =
        group.check_with(&mut library, FUEL, CheckOptions { form: TermForm::Linked }).unwrap();
    assert_eq!(spliced, linked);
}

#[test]
fn checking_names_the_component_that_disagrees_with_its_reference() {
    let mut library = Library::new();
    let group = Broken::load(&mut library).unwrap();
    for form in TermForm::ALL {
        let disagreement = group.check_with(&mut library, FUEL, CheckOptions { form }).unwrap_err();
        assert_eq!(disagreement.component.as_deref(), Some("negation"));
        assert_eq!(
            disagreement.kind,
            DisagreementKind::Different { computed: "false".into(), reference: "true".into() }
        );
        assert_eq!(
            disagreement.to_string(),
            "`negation`: the term reduces to false, the reference says true"
        );
    }
}

#[test]
fn a_row_that_says_so_is_checked_with_the_arguments_it_is_supplied() {
    let (mut library, _) = Library::standard();
    let group = Operated::load(&mut library).unwrap();
    // Wrong only in the order of the arguments, which no constant function
    // that a sample of a function type is can tell …
    let swapped = group.swapped::<Church>();
    let sampled = <Function3<Function2<Church, Church, Church>, Church, Church, Church>>::check(
        &swapped,
        &mut library,
        FUEL,
    );
    assert_eq!(sampled, Ok(2 * 5 * 5));
    // … but the projections it is checked with do.
    for form in TermForm::ALL {
        let disagreement = group.check_with(&mut library, FUEL, CheckOptions { form }).unwrap_err();
        assert_eq!(disagreement.component.as_deref(), Some("swapped"));
        assert_eq!(
            disagreement.kind,
            DisagreementKind::Different { computed: "0".into(), reference: "1".into() }
        );
    }
}

#[test]
fn a_row_whose_supplied_arguments_are_missing_names_itself() {
    // The group needs nothing to load, but its second row is checked with
    // what the binary numerals of a library supply.
    let mut library = Library::new();
    let group = Operated::load(&mut library).unwrap();
    let disagreement = group.check(&mut library, FUEL).unwrap_err();
    assert_eq!(disagreement.component.as_deref(), Some("added"));
    assert!(matches!(disagreement.kind, DisagreementKind::Unsupplied(_)), "{disagreement}");
    assert!(disagreement.to_string().starts_with(
        "`added`: the arguments it is checked with are not in the library: natural/binary/"
    ));
}

#[test]
fn a_group_cannot_be_loaded_twice() {
    let mut library = Library::new();
    Broken::load(&mut library).unwrap();
    let error = Broken::load(&mut library).unwrap_err();
    assert_eq!(error.definition.as_deref(), Some("_identity"));
    assert_eq!(
        error.kind,
        LoadErrorKind::AlreadyDefined {
            previous: Origin::File {
                file: "testing/broken/definitions.lam".into(),
                line: LineNumber::new(4)
            }
        }
    );
    assert_eq!(library.definitions().len(), 2);
}

#[test]
fn a_table_that_names_a_missing_definition_does_not_load_and_leaves_nothing() {
    let mut library = Library::new();
    let error = Incomplete::load(&mut library).unwrap_err();
    assert_eq!(error.kind, LoadErrorKind::NotDefined { name: "conjunction".into() });
    assert_eq!(error.file, "testing/incomplete/definitions.lam");
    assert_eq!(error.definition, None);
    let end = u32::try_from(Incomplete::definitions().text.len()).unwrap();
    assert_eq!(error.span, Span::new(end, end));
    assert_eq!(
        error.to_string(),
        format!(
            "testing/incomplete/definitions.lam: the file does not define `conjunction`, which \
             its group declares at bytes {end}..{end}"
        )
    );
    // Rendered against the text, it points at the end of the file.
    let rendered = error.render(&Incomplete::definitions().text);
    assert!(rendered.starts_with("testing/incomplete/definitions.lam:"), "{rendered}");
    // Neither the definitions the file does have nor its internal ones.
    assert!(library.definitions().is_empty());
    assert_eq!(library.lookup_internal("testing", "_identity"), None);
    // So the same text loads afterwards under a table that fits it.
    assert!(Broken::load(&mut library).is_ok());
}

#[test]
fn a_generated_text_is_bound_by_name_once_it_is_loaded() {
    let source = GroupSource {
        label: "testing/generated(2).lam".into(),
        text: "made_0 = λa. a\nmade_1 = λa b. a\n".into(),
    };
    let mut library = Library::new();
    let error = bind_named(&library, &source, ["made_0"]).unwrap_err();
    assert_eq!(error.kind, LoadErrorKind::NotDefined { name: "made_0".into() });
    library.load(&source.file("testing")).unwrap();
    let terms = bind_named(&library, &source, ["made_1", "made_0"]).unwrap();
    assert_eq!(terms, [library.lookup("made_1").unwrap(), library.lookup("made_0").unwrap()]);
    let error = bind_named(&library, &source, ["made_0", "made_2", "made_1"]).unwrap_err();
    assert_eq!(error.kind, LoadErrorKind::NotDefined { name: "made_2".into() });
    assert_eq!(error.file, "testing/generated(2).lam");
}

#[test]
fn a_name_is_bound_only_to_the_definition_its_own_text_makes() {
    // The table names `conjunction`, which its text lacks; that someone
    // else defines the name does not make it the group's component.
    let mut library = Library::new();
    library.define("conjunction", "λp q. p q p").unwrap();
    let error = Incomplete::load(&mut library).unwrap_err();
    assert_eq!(error.kind, LoadErrorKind::NotDefined { name: "conjunction".into() });
    assert_eq!(library.definitions().len(), 1, "the group is taken back");
    let elsewhere = GroupSource { label: "testing/elsewhere.lam".into(), text: "".into() };
    assert!(bind_named(&library, &elsewhere, ["conjunction"]).is_err());
}

#[test]
fn a_naming_rule_admits_its_prefixes_followed_by_a_word_or_a_number() {
    let prefixed = Naming::Prefixed(&["binary", "tuple"]);
    for name in ["binary", "binary_add", "tuple3", "tuple3_get_0", "tuple_map"] {
        assert!(prefixed.admits(name), "{name}");
    }
    for name in ["add", "binaryadd", "church_add", "add_binary", "tuples", ""] {
        assert!(!prefixed.admits(name), "{name}");
    }
    assert!(Naming::Prelude.admits("anything"));
    assert!(!Naming::Prefixed(&[]).admits("anything"));
}
