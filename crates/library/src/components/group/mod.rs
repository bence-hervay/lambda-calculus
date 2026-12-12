//! What every group of components has in common, and the table notation
//! that declares one.

#[cfg(test)]
mod tests;

use std::borrow::Cow;

use lambda_reduce::Fuel;
use lambda_syntax::Span;
use lambda_term::TermId;

use crate::library::{DefinitionFile, Library, LoadError, LoadErrorKind};
use crate::reference::{CheckOptions, Disagreement};
use crate::typed::{ParameterName, Signature, SignatureArgument};

/// A group of components: definitions as text, and for each of them a type
/// and a reference.
///
/// Most groups are declared as a table with
/// [`component_group!`](crate::component_group), which writes this
/// implementation. A group whose definitions depend on a parameter (tuples
/// of `N` fields, say) generates its text and implements the trait by hand;
/// [`tuple`](super::data::tuple) is the example.
pub trait ComponentGroup: Sized {
    /// The family the group belongs to. The groups of a family share their
    /// internal definitions (names that start with an underscore).
    const FAMILY: &'static str;

    /// The name of the group.
    const NAME: &'static str;

    /// How the names of the group's definitions are formed.
    const NAMING: Naming;

    /// The definitions of the group's components, as the text of a
    /// [definition file](crate::library::file): the contents of a file, or
    /// what a generator writes.
    fn definitions() -> GroupSource;

    /// Adds the group's definitions to `library` and returns the handles of
    /// its components.
    ///
    /// The groups build on each other; [`Components::load`] loads those of
    /// this crate in the right order.
    ///
    /// # Errors
    ///
    /// Fails if the library already defines one of the group's names, for
    /// example because the group was loaded before, if it lacks a
    /// definition the group builds on, and if the group declares a
    /// component that its text does not define
    /// ([`LoadErrorKind::NotDefined`]). Nothing of the group is added then.
    ///
    /// [`Components::load`]: super::Components::load
    fn load(library: &mut Library) -> Result<Self, LoadError>;

    /// Every component of the group with its type, in the order of the
    /// definitions.
    fn listing(&self) -> Vec<Listed>;

    /// Compares every component with its reference on the sample values of
    /// its argument types ([`Checkable`](crate::reference::Checkable)).
    ///
    /// # Errors
    ///
    /// Fails with the first disagreement. Each evaluation may take up to
    /// `fuel` beta-steps.
    fn check(&self, library: &mut Library, fuel: Fuel) -> Result<Vec<Checked>, Disagreement> {
        self.check_with(library, fuel, CheckOptions::default())
    }

    /// [`check`](Self::check) with a choice of how the terms are evaluated.
    ///
    /// # Errors
    ///
    /// Fails with the first disagreement. Each evaluation may take up to
    /// `fuel` beta-steps.
    fn check_with(
        &self,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<Vec<Checked>, Disagreement>;

    /// The group as a catalogue lists it: its names, its text and its
    /// components.
    fn listed(&self) -> ListedGroup {
        ListedGroup {
            family: Self::FAMILY,
            group: Self::NAME,
            source: Self::definitions(),
            components: self.listing(),
        }
    }
}

/// How the names of a group's definitions are formed. See the
/// [rules for names](crate::library#names).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Naming {
    /// Bare words: the group is part of the small vocabulary that
    /// everything else is written with (`true`, `pair`, `map`, `fix`).
    Prelude,
    /// Every name starts with one of these prefixes, which say what the
    /// component works on: `binary` for `binary_add`. After the prefix the
    /// name ends, or goes on with an underscore or a digit (`tuple3_get_0`
    /// carries the prefix `tuple`).
    Prefixed(&'static [&'static str]),
}

impl Naming {
    /// Whether a definition of the group may be called `name`.
    #[must_use]
    pub fn admits(&self, name: &str) -> bool {
        match self {
            Self::Prelude => true,
            Self::Prefixed(prefixes) => prefixes.iter().any(|prefix| {
                name.strip_prefix(prefix).is_some_and(|rest| {
                    rest.chars().next().is_none_or(|next| next == '_' || next.is_ascii_digit())
                })
            }),
        }
    }
}

/// The definitions of a group as text, and what to call the text in
/// messages.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GroupSource {
    /// The name the text goes by in errors and origins: by convention
    /// `family/group/definitions.lam`, or the same with the parameters of a
    /// generated text in the name of the file.
    pub label: Cow<'static, str>,
    /// The text, in the notation of
    /// [definition files](crate::library::file).
    pub text: Cow<'static, str>,
}

impl GroupSource {
    /// The text as a definition file of `family`.
    #[must_use]
    pub fn file<'source>(&'source self, family: &'source str) -> DefinitionFile<'source> {
        DefinitionFile { name: &self.label, text: &self.text, family: Some(family) }
    }
}

/// A component as a catalogue sees it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Listed {
    /// The name of the definition.
    pub name: String,
    /// The type of the component. A component that works at every type has
    /// [`Signature::Parameter`]s in it.
    pub signature: Signature,
    /// The component's term.
    pub term: TermId,
}

/// The components of one group, as [`ComponentGroup::listed`] reports them.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ListedGroup {
    /// The family of the group.
    pub family: &'static str,
    /// The name of the group.
    pub group: &'static str,
    /// The text of its definitions.
    pub source: GroupSource,
    /// Its components, in the order of the definitions.
    pub components: Vec<Listed>,
}

/// The outcome of checking one component against its reference.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Checked {
    /// The name of the definition.
    pub name: String,
    /// What the type parameters and sizes of the component stood for while
    /// it was checked: a component that works at every type is checked at
    /// one. Empty for a component without parameters.
    pub instantiation: Vec<(ParameterName, SignatureArgument)>,
    /// The number of evaluations that were compared with the reference.
    pub evaluations: usize,
}

/// Loads `source` as a file of `family` and returns the terms of the
/// definitions called `names`, in that order. This is the `load` of a group
/// that is declared as a table.
///
/// # Errors
///
/// Fails if the text does not load, and with
/// [`LoadErrorKind::NotDefined`] if it loads but lacks one of the names.
/// The library is left as it was in both cases.
pub fn load_definitions<const COUNT: usize>(
    library: &mut Library,
    source: &GroupSource,
    family: &str,
    names: [&str; COUNT],
) -> Result<[TermId; COUNT], LoadError> {
    let terms = load_named(library, source, family, names)?;
    Ok(terms.try_into().unwrap_or_else(|_| unreachable!("one term is returned for every name")))
}

/// [`load_definitions`] for a number of names that is only known when the
/// program runs: the `load` of a generated group.
///
/// # Errors
///
/// Fails as [`load_definitions`] does.
pub fn load_named<'name>(
    library: &mut Library,
    source: &GroupSource,
    family: &str,
    names: impl IntoIterator<Item = &'name str>,
) -> Result<Vec<TermId>, LoadError> {
    let mark = library.mark();
    library.load(&source.file(family))?;
    let mut terms = Vec::new();
    for name in names {
        let Some(term) = library.lookup(name) else {
            library.rollback(mark);
            let end = u32::try_from(source.text.len()).unwrap_or(u32::MAX);
            return Err(LoadError {
                file: source.label.clone().into_owned(),
                definition: None,
                kind: LoadErrorKind::NotDefined { name: name.to_owned() },
                span: Span::new(end, end),
            });
        };
        terms.push(term);
    }
    Ok(terms)
}

/// What the table notation needs of a parameter's name, for the
/// expansions of [`component_group!`](crate::component_group). Not part of
/// the interface of this crate.
#[doc(hidden)]
pub mod expansion {
    pub use lambda_reduce::Fuel;
    pub use lambda_term::TermId;

    use crate::typed::{ParameterName, Signature, SignatureArgument};

    /// The letter of a parameter that is written as `identifier`.
    ///
    /// # Panics
    ///
    /// Panics, which in the expansion is an error at compile time, if the
    /// identifier is not a single capital letter.
    #[must_use]
    pub const fn parameter_letter(identifier: &str) -> char {
        match ParameterName::from_identifier(identifier) {
            Some(name) => name.letter(),
            None => panic!(
                "a parameter of a component is named by a single capital letter, such as `A`"
            ),
        }
    }

    /// The name of a parameter that is written as `identifier`.
    #[must_use]
    pub const fn parameter_name(identifier: &str) -> ParameterName {
        match ParameterName::new(parameter_letter(identifier)) {
            Some(name) => name,
            None => unreachable!(),
        }
    }

    /// A size that stands for the size parameter written as `identifier`
    /// while a signature is computed: one of the 26 largest numbers a size
    /// can be, which no vector that exists has.
    #[must_use]
    pub const fn size_placeholder(identifier: &str) -> usize {
        usize::MAX - (parameter_letter(identifier) as usize - 'A' as usize)
    }

    /// The signature with every placeholder size replaced by the parameter
    /// it stands for.
    #[must_use]
    pub fn with_size_parameters(signature: Signature) -> Signature {
        match signature {
            Signature::Parameter(_) => signature,
            Signature::Function { from, to } => {
                Signature::function(with_size_parameters(*from), with_size_parameters(*to))
            }
            Signature::Data { name, arguments } => Signature::data(
                name,
                arguments.into_iter().map(|argument| match argument {
                    SignatureArgument::Type(signature) => {
                        SignatureArgument::Type(with_size_parameters(signature))
                    }
                    SignatureArgument::Size(size) => match placeholder_name(size) {
                        Some(name) => SignatureArgument::SizeParameter(name),
                        None => SignatureArgument::Size(size),
                    },
                    SignatureArgument::SizeParameter(_) => argument,
                }),
            ),
        }
    }

    /// The parameter that the size `size` is the placeholder of, if any.
    fn placeholder_name(size: u64) -> Option<ParameterName> {
        let offset = (usize::MAX as u64).checked_sub(size)?;
        let letter = u8::try_from(offset).ok().filter(|offset| *offset < 26)? + b'A';
        ParameterName::new(letter as char)
    }
}

/// Declares a group of components as a table: for each one the name of the
/// accessor, the name of the definition, its type and its reference.
///
/// ```
/// use lambda_library::components::{ComponentGroup, Naming};
/// use lambda_library::reference::native::{binary, unary};
/// use lambda_library::typed::{Boolean, Church, Function, Function2, Optional, Vector};
/// use lambda_library::{Library, component_group};
/// use lambda_reduce::Fuel;
///
/// component_group! {
///     /// Choosing between two values.
///     pub struct Choices {
///         family: "example",
///         group: "choice",
///         names: Naming::Prefixed(&["choice"]),
///         definitions: "\
/// choice_left  = λa b. a
/// choice_right = λa b. b
/// choice_flip  = λc a b. c b a
/// choice_second = λv. v (λn s. n) (λh t. t (λn s. n) (λh' t' n s. s h'))
/// ",
///     }
///
///     /// The first of two values. `A` is a type parameter: the component
///     /// works at every type.
///     left<A> = "choice_left": Function2<A, A, A> => binary(|first: A::Value, _: A::Value| first);
///
///     /// The second of two values. When the component is checked, `A`
///     /// stands for `Boolean`; without the `= Boolean` it would stand for
///     /// `Church`.
///     right<A = Boolean> = "choice_right": Function2<A, A, A>
///         => binary(|_: A::Value, second: A::Value| second);
///
///     /// A choice with its outcomes exchanged.
///     flip = "choice_flip": Function<Boolean, Boolean> => unary(|choice: bool| !choice);
///
///     /// The second element of a vector that has at least two. `N` is a
///     /// size, and is checked at 3.
///     second<A>[N = 3] = "choice_second": Function<Vector<A, N>, Optional<A>>
///         => unary(|vector: [A::Value; N]| vector.into_iter().nth(1));
/// }
///
/// let mut library = Library::new();
/// let choices = Choices::load(&mut library)?;
///
/// // An accessor per row, which returns the term with its reference.
/// let flip = choices.flip();
/// let flipped = flip.apply_to(true, library.store_mut());
/// assert_eq!(flipped.reference(), Ok(&false));
/// assert_eq!(library.evaluate(flipped.term(), Fuel::steps(100)), Ok(false));
/// let left = choices.left::<Church>();
///
/// // The listing, in which a parameter stands for itself.
/// let listing = choices.listing();
/// assert_eq!(listing[0].name, "choice_left");
/// assert_eq!(listing[0].signature.to_string(), "A → A → A");
/// assert_eq!(listing[3].signature.to_string(), "Vector A N → Optional A");
/// assert_eq!(Choices::NAMES, ["choice_left", "choice_right", "choice_flip", "choice_second"]);
///
/// // The check of every row against its reference, on sample arguments.
/// let checked = choices.check(&mut library, Fuel::steps(1_000))?;
/// assert_eq!(checked[0].evaluations, 25, "five Church samples for each argument");
/// assert_eq!(checked[1].evaluations, 4, "two Boolean samples for each argument");
/// assert_eq!(checked[1].instantiation[0].1.to_string(), "Boolean");
/// assert_eq!(checked[3].instantiation.len(), 2, "A = Church and N = 3");
/// # let _ = left;
/// # Ok::<(), lambda_library::Error>(())
/// ```
///
/// # Grammar
///
/// ```text
/// component_group! {
///     #[attributes and documentation of the group]
///     VISIBILITY struct NAME {
///         family: "family",                 the group's family
///         group: "group",                   the group's name
///         names: EXPRESSION,                a `Naming`
///         definitions: EXPRESSION,          a `&'static str`, typically `include_str!("definitions.lam")`
///     }
///
///     ROW+
/// }
///
/// ROW := #[attributes and documentation of the component]
///        ACCESSOR PARAMETERS? SIZES? = "definition": TYPE => REFERENCE;
/// PARAMETERS := < PARAMETER, … >            PARAMETER := LETTER | LETTER = TYPE
/// SIZES      := [ SIZE, … ]                 SIZE      := LETTER = EXPRESSION
/// ```
///
/// A `PARAMETER` is a type parameter of the component, bounded by
/// [`TermType`](crate::typed::TermType); a `SIZE` is a `const` parameter of
/// type `usize`. Both are named by a single capital letter, which the
/// compiler holds the table to. What follows the `=` is what the parameter
/// stands for when the component is checked: a type parameter without one
/// stands for [`Church`](crate::typed::Church), and a size always has one.
/// The `TYPE` and the `REFERENCE` may mention the parameters. The
/// `REFERENCE` is an expression for the native value of the `TYPE`
/// (`<TYPE as TermType>::Value`), for a function typically built with the
/// helpers of [`reference::native`](crate::reference::native).
///
/// # What is generated
///
/// For the table above:
///
/// ```text
/// /// Choosing between two values.
/// #[derive(Clone, Copy, PartialEq, Eq, Debug)]
/// pub struct Choices { left: TermId, right: TermId, flip: TermId, second: TermId }
///
/// impl Choices {
///     /// The names of the definitions the table declares, in its order.
///     pub const NAMES: [&'static str; 4];
///
///     /// The first of two values. …
///     pub fn left<A: TermType>(&self) -> Specified<Function2<A, A, A>>;
///     pub fn right<A: TermType>(&self) -> Specified<Function2<A, A, A>>;
///     pub fn flip(&self) -> Specified<Function<Boolean, Boolean>>;
///     pub fn second<A: TermType, const N: usize>(&self)
///         -> Specified<Function<Vector<A, N>, Optional<A>>>;
/// }
///
/// impl ComponentGroup for Choices {
///     const FAMILY: &'static str = "example";
///     const NAME: &'static str = "choice";
///     const NAMING: Naming = Naming::Prefixed(&["choice"]);
///
///     /// The text, labelled `example/choice/definitions.lam`.
///     fn definitions() -> GroupSource;
///     /// Loads the text and looks up the four names.
///     fn load(library: &mut Library) -> Result<Self, LoadError>;
///     /// A `Listed` per row; `A` is `Parameter<'A'>` and `N` a size parameter.
///     fn listing(&self) -> Vec<Listed>;
///     /// `Checkable::check_with` per row; `A` is its `= TYPE` or `Church`.
///     fn check_with(&self, library: &mut Library, fuel: Fuel, options: CheckOptions)
///         -> Result<Vec<Checked>, Disagreement>;
/// }
/// ```
///
/// There is no way to declare a component without a type and a reference.
/// A row whose definition the text lacks makes `load` fail
/// ([`LoadErrorKind::NotDefined`](crate::library::LoadErrorKind::NotDefined)),
/// and a definition without a row is found by comparing
/// `NAMES` with the names the text defines, as the tests of this crate do
/// for its own groups.
///
/// # What the compiler says about a wrong table
///
/// A parameter that is not a single capital letter:
///
/// ```compile_fail
/// # use lambda_library::components::Naming;
/// # use lambda_library::reference::native::unary;
/// # use lambda_library::typed::Function;
/// lambda_library::component_group! {
///     pub struct Wrong {
///         family: "example", group: "wrong", names: Naming::Prelude,
///         definitions: "identity = λx. x\n",
///     }
///
///     /// Fails: "a parameter of a component is named by a single capital
///     /// letter, such as `A`".
///     identity<Value> = "identity": Function<Value, Value>
///         => unary(|value: Value::Value| value);
/// }
/// ```
///
/// A reference of the wrong type is an ordinary type error at the row:
///
/// ```compile_fail,E0308
/// # use lambda_library::components::Naming;
/// # use lambda_library::typed::Boolean;
/// lambda_library::component_group! {
///     pub struct Wrong {
///         family: "example", group: "wrong", names: Naming::Prelude,
///         definitions: "truth = λa b. a\n",
///     }
///
///     /// Fails: expected `bool`, found integer.
///     truth = "truth": Boolean => 1;
/// }
/// ```
#[macro_export]
macro_rules! component_group {
    // What a type parameter stands for when its component is checked.
    (@instance) => { $crate::typed::Church };
    (@instance $instance:ty) => { $instance };

    (
        $(#[$group_attribute:meta])*
        $visibility:vis struct $Group:ident {
            family: $family:literal,
            group: $group:literal,
            names: $naming:expr,
            definitions: $text:expr $(,)?
        }

        $(
            $(#[$attribute:meta])*
            $accessor:ident
                $(<$($parameter:ident $(= $instance:ty)?),+ $(,)?>)?
                $([$($size:ident = $size_instance:expr),+ $(,)?])?
                = $definition:literal: $signature:ty => $reference:expr;
        )+
    ) => {
        $(#[$group_attribute])*
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        $visibility struct $Group {
            $($accessor: $crate::components::expansion::TermId,)+
        }

        impl $Group {
            /// The names of the definitions the group declares, in the
            /// order of its table.
            pub const NAMES: [&'static str; [$($definition),+].len()] = [$($definition),+];

            $(
                $(#[$attribute])*
                #[must_use]
                pub fn $accessor<
                    $($($parameter: $crate::typed::TermType,)+)?
                    $($(const $size: usize,)+)?
                >(
                    &self,
                ) -> $crate::reference::Specified<$signature> {
                    $crate::reference::Specified::new(
                        $crate::typed::Typed::assume(self.$accessor),
                        $reference,
                    )
                }
            )+
        }

        // Checked when the crate is compiled: every parameter is named by a
        // single capital letter.
        const _: () = {
            $(
                $($(let _ = $crate::components::expansion::parameter_letter(
                    stringify!($parameter),
                );)+)?
                $($(let _ = $crate::components::expansion::parameter_letter(
                    stringify!($size),
                );)+)?
            )+
        };

        impl $crate::components::ComponentGroup for $Group {
            const FAMILY: &'static str = $family;

            const NAME: &'static str = $group;

            const NAMING: $crate::components::Naming = $naming;

            fn definitions() -> $crate::components::GroupSource {
                $crate::components::GroupSource {
                    label: ::std::borrow::Cow::Borrowed(
                        concat!($family, "/", $group, "/definitions.lam"),
                    ),
                    text: ::std::borrow::Cow::Borrowed($text),
                }
            }

            fn load(
                library: &mut $crate::library::Library,
            ) -> ::std::result::Result<Self, $crate::library::LoadError> {
                let [$($accessor),+] = $crate::components::load_definitions(
                    library,
                    &<Self as $crate::components::ComponentGroup>::definitions(),
                    $family,
                    Self::NAMES,
                )?;
                ::std::result::Result::Ok(Self { $($accessor),+ })
            }

            fn listing(&self) -> ::std::vec::Vec<$crate::components::Listed> {
                ::std::vec![$({
                    // In the listing a parameter stands for itself.
                    $($(
                        type $parameter = $crate::typed::Parameter<
                            { $crate::components::expansion::parameter_letter(
                                stringify!($parameter),
                            ) },
                        >;
                    )+)?
                    $($(
                        const $size: usize =
                            $crate::components::expansion::size_placeholder(stringify!($size));
                    )+)?
                    $crate::components::Listed {
                        name: ::std::string::String::from($definition),
                        signature: $crate::components::expansion::with_size_parameters(
                            <$signature as $crate::typed::TermType>::signature(),
                        ),
                        term: self.$accessor,
                    }
                }),+]
            }

            fn check_with(
                &self,
                library: &mut $crate::library::Library,
                fuel: $crate::components::expansion::Fuel,
                options: $crate::reference::CheckOptions,
            ) -> ::std::result::Result<
                ::std::vec::Vec<$crate::components::Checked>,
                $crate::reference::Disagreement,
            > {
                let mut checked = ::std::vec::Vec::new();
                $({
                    // A component that works at every type is checked at one.
                    $($(type $parameter = $crate::component_group!(@instance $($instance)?);)+)?
                    $($(const $size: usize = $size_instance;)+)?
                    let specified: $crate::reference::Specified<$signature> = self.$accessor();
                    let evaluations = <$signature as $crate::reference::Checkable>::check_with(
                        &specified, library, fuel, options,
                    )
                    .map_err(|disagreement| disagreement.in_component($definition))?;
                    checked.push($crate::components::Checked {
                        name: ::std::string::String::from($definition),
                        instantiation: ::std::vec![
                            $($((
                                $crate::components::expansion::parameter_name(
                                    stringify!($parameter),
                                ),
                                $crate::typed::SignatureArgument::Type(
                                    <$parameter as $crate::typed::TermType>::signature(),
                                ),
                            ),)+)?
                            $($((
                                $crate::components::expansion::parameter_name(stringify!($size)),
                                $crate::typed::SignatureArgument::Size($size as u64),
                            ),)+)?
                        ],
                        evaluations,
                    });
                })+
                ::std::result::Result::Ok(checked)
            }
        }
    };
}
