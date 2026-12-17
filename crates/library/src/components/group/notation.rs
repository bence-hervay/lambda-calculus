//! The table notation of a group: [`component_group!`](crate::component_group).

/// Declares a group of components as a table: for each one the name of the
/// accessor, the name of the definition, its type and its reference.
///
/// ```
/// use lambda_library::components::{ComponentGroup, Naming};
/// use lambda_library::reference::native::{binary, curried, unary};
/// use lambda_library::reference::projections;
/// use lambda_library::typed::{
///     Boolean, Church, Function, Function2, Function3, NativeFunction, Optional, Vector,
/// };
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
/// choice_apply = λf a b. f a b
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
///
///     /// An operation applied to two values, the first first. Checked with
///     /// the two projections, which tell the order of the arguments apart
///     /// where the constant functions that a function type's samples are
///     /// could not.
///     apply<A> = "choice_apply": Function3<Function2<A, A, A>, A, A, A>
///         => curried(|operation: NativeFunction<A, Function<A, A>>, first, second| {
///             operation(first)?(second)
///         }),
///         checked with |library: &mut Library| {
///             let projections = projections::<A>(library.store_mut());
///             Ok(projections.into_iter().map(|projection| (projection,)).collect())
///         };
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
/// assert_eq!(Choices::NAMES[..3], ["choice_left", "choice_right", "choice_flip"]);
///
/// // The check of every row against its reference, on sample arguments.
/// let checked = choices.check(&mut library, Fuel::steps(1_000))?;
/// assert_eq!(checked[0].evaluations, 25, "five Church samples for each argument");
/// assert_eq!(checked[1].evaluations, 4, "two Boolean samples for each argument");
/// assert_eq!(checked[1].instantiation[0].1.to_string(), "Boolean");
/// assert_eq!(checked[3].instantiation.len(), 2, "A = Church and N = 3");
/// assert_eq!(checked[4].evaluations, 2 * 25, "two projections, five Church samples each");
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
///         laws: EXPRESSION,                 optional: a function from `&NAME` to a `Vec` of laws
///     }
///
///     ROW+
/// }
///
/// ROW := #[attributes and documentation of the component]
///        ACCESSOR PARAMETERS? SIZES? = "definition": TYPE => REFERENCE CHECK? ;
/// PARAMETERS := < PARAMETER, … >            PARAMETER := LETTER | LETTER = TYPE
/// SIZES      := [ SIZE, … ]                 SIZE      := LETTER = EXPRESSION
/// CHECK      := , checked with EXPRESSION   a function that supplies arguments
/// ```
///
/// The `laws`, if given, are the group's [laws](crate::cost::law), made
/// from its handles: a `Vec` of [`Growth`](crate::cost::law::Growth),
/// [`SharingPair`](crate::cost::law::SharingPair) or
/// [`Law`](crate::cost::law::Law). The generated `ComponentGroup::laws`
/// returns them, and without them none.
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
/// A row is checked on the [samples](crate::reference::Sampled) of its
/// argument types, unless it says `checked with SUPPLY`. Then `SUPPLY`, a
/// function from `&mut Library` to a [`Supply`](crate::reference::Supply),
/// hands out tuples of leading arguments
/// ([`Supplied`](crate::reference::Supplied)), and the component is
/// checked after it is applied to each tuple, on the
/// samples of the arguments that remain
/// ([`check_supplied`](crate::reference::check_supplied)). That is how a
/// component that takes operations is checked with real ones instead of the
/// constant functions that are the samples of a function type. The
/// expression may mention the parameters, which stand for what they are
/// checked at.
///
/// # What is generated
///
/// For the table above:
///
/// ```text
/// /// Choosing between two values.
/// #[derive(Clone, Copy, PartialEq, Eq, Debug)]
/// pub struct Choices { left: TermId, right: TermId, flip: TermId, second: TermId, apply: TermId }
///
/// impl Choices {
///     /// The names of the definitions the table declares, in its order.
///     pub const NAMES: [&'static str; 5];
///
///     /// The first of two values. …
///     pub fn left<A: TermType>(&self) -> Specified<Function2<A, A, A>>;
///     pub fn right<A: TermType>(&self) -> Specified<Function2<A, A, A>>;
///     pub fn flip(&self) -> Specified<Function<Boolean, Boolean>>;
///     pub fn second<A: TermType, const N: usize>(&self)
///         -> Specified<Function<Vector<A, N>, Optional<A>>>;
///     pub fn apply<A: TermType>(&self) -> Specified<Function3<Function2<A, A, A>, A, A, A>>;
/// }
///
/// impl ComponentGroup for Choices {
///     const FAMILY: &'static str = "example";
///     const NAME: &'static str = "choice";
///     const NAMING: Naming = Naming::Prefixed(&["choice"]);
///
///     /// The text, labelled `example/choice/definitions.lam`.
///     fn definitions() -> GroupSource;
///     /// Looks up the five names in a library that has loaded the text.
///     fn bind(library: &Library) -> Result<Self, LoadError>;
///     /// A `Listed` per row; `A` is `Parameter<'A'>` and `N` a size parameter.
///     fn listing(&self) -> Vec<Listed>;
///     /// `Checkable::check_with` per row, `check_supplied` for one that says
///     /// `checked with`; `A` is its `= TYPE` or `Church`.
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

    // How a component is checked: on the samples of its argument types, or
    // after it is supplied with the arguments a row names.
    (@check $signature:ty, $specified:expr, $library:expr, $fuel:expr, $options:expr) => {
        <$signature as $crate::reference::Checkable>::check_with(
            $specified, $library, $fuel, $options,
        )
    };
    (@check $signature:ty, $specified:expr, $library:expr, $fuel:expr, $options:expr,
        $supply:expr) => {
        $crate::reference::check_supplied($specified, $supply, $library, $fuel, $options)
    };

    (
        $(#[$group_attribute:meta])*
        $visibility:vis struct $Group:ident {
            family: $family:literal,
            group: $group:literal,
            names: $naming:expr,
            definitions: $text:expr
            $(, laws: $laws:expr)? $(,)?
        }

        $(
            $(#[$attribute:meta])*
            $accessor:ident
                $(<$($parameter:ident $(= $instance:ty)?),+ $(,)?>)?
                $([$($size:ident = $size_instance:expr),+ $(,)?])?
                = $definition:literal: $signature:ty => $reference:expr
                $(, checked with $supply:expr)?;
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

            fn bind(
                library: &$crate::library::Library,
            ) -> ::std::result::Result<Self, $crate::library::LoadError> {
                let [$($accessor),+] = $crate::components::bind_definitions(
                    library,
                    &<Self as $crate::components::ComponentGroup>::definitions(),
                    Self::NAMES,
                )?;
                ::std::result::Result::Ok(Self { $($accessor),+ })
            }

            $(
                fn laws(&self) -> ::std::vec::Vec<$crate::cost::law::Law> {
                    ($laws)(self).into_iter().map($crate::cost::law::Law::from).collect()
                }
            )?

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
                        name: ::std::borrow::Cow::Borrowed($definition),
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
                    let evaluations = $crate::component_group!(
                        @check $signature, &specified, library, fuel, options $(, $supply)?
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
