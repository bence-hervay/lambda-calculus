//! Checking a function on arguments that are supplied rather than sampled.
//!
//! [`Checkable`] tries a function on the [samples](super::Sampled) of its
//! argument types, and the samples of a function type are constant
//! functions: the only functions that exist at every type. A component
//! that takes operations as arguments (`vector_dot_with add multiply zero`)
//! learns little from them. A constant addition makes every sum the same,
//! and a component that hands its operations their arguments the wrong
//! way round, or folds from the wrong end, agrees with its reference on
//! every constant function there is.
//!
//! Such a component is checked with operations that are supplied to it:
//! the library's own components with their native meanings (`binary_add`
//! beside the addition of [`Natural`](crate::number::Natural)s), and the
//! [`projections`], which exist at every type and make a result tell
//! exactly which argument went where. [`check_supplied`] applies the
//! component to each tuple of supplied arguments ([`Supplied`]) and checks
//! what is left on the samples of its remaining arguments. A row of
//! [`component_group!`](crate::component_group) says
//! `checked with SUPPLY` to be checked this way.

use lambda_reduce::Fuel;
use lambda_term::{Index, TermStore};

use super::agreement::{CheckOptions, Checkable, Disagreement, DisagreementKind};
use super::native::binary;
use super::specified::Specified;
use crate::library::{Library, LoadError};
use crate::typed::{Function, Function2, TermType, Typed};

/// The most arguments that can be [`Supplied`] to a function ahead of the
/// sampled ones.
pub const MAXIMUM_SUPPLIED: usize = 8;

/// What a function that supplies arguments returns: the tuples of
/// arguments, or the reason the library cannot supply them (it lacks a
/// component they are made of).
pub type Supply<S> = Result<Vec<S>, LoadError>;

/// Arguments supplied to a function of type `F` ahead of those that are
/// sampled: a tuple of one to [`MAXIMUM_SUPPLIED`] specified values whose
/// types are the first parameters of `F`.
///
/// ```
/// use lambda_library::reference::Supplied;
/// use lambda_library::{Church, Function2, Specified, StandardLibrary};
///
/// let StandardLibrary { mut library, components } = StandardLibrary::new();
/// let add: Specified<Function2<Church, Church, Church>> = components.natural.church.add();
/// let store = library.store_mut();
/// let arguments = (Specified::<Church>::value(2, store),);
/// let add_two = arguments.apply_to(&add, store);
/// assert_eq!(add_two.apply_to(3, store).reference(), Ok(&5));
/// ```
pub trait Supplied<F: TermType> {
    /// What is left of the function once it has these arguments.
    type Rest: TermType;

    /// The function applied to the arguments, one after the other, as a
    /// term and natively.
    fn apply_to(&self, function: &Specified<F>, store: &mut TermStore) -> Specified<Self::Rest>;
}

/// `Function<A, Function<B, … R>>` for the arguments `A, B, …`.
macro_rules! function_type {
    ($result:ty; $last:ident) => { Function<$last, $result> };
    ($result:ty; $first:ident, $($rest:ident),+) => {
        Function<$first, function_type!($result; $($rest),+)>
    };
}

/// [`Supplied`] for a tuple of the given arity.
macro_rules! supplied_arguments {
    ($($Argument:ident $position:tt),+) => {
        impl<$($Argument: TermType,)+ R: TermType> Supplied<function_type!(R; $($Argument),+)>
            for ($(Specified<$Argument>,)+)
        {
            type Rest = R;

            fn apply_to(
                &self,
                function: &Specified<function_type!(R; $($Argument),+)>,
                store: &mut TermStore,
            ) -> Specified<R> {
                let applied = function.clone();
                $(let applied = applied.apply(&self.$position, store);)+
                applied
            }
        }
    };
}

supplied_arguments!(A 0);
supplied_arguments!(A 0, B 1);
supplied_arguments!(A 0, B 1, C 2);
supplied_arguments!(A 0, B 1, C 2, D 3);
supplied_arguments!(A 0, B 1, C 2, D 3, E 4);
supplied_arguments!(A 0, B 1, C 2, D 3, E 4, G 5);
supplied_arguments!(A 0, B 1, C 2, D 3, E 4, G 5, H 6);
supplied_arguments!(A 0, B 1, C 2, D 3, E 4, G 5, H 6, I 7);

/// Compares a function with its reference after supplying it with each
/// tuple of arguments that `supply` takes from the library, on every
/// combination of the samples of the arguments that remain, and returns
/// the number of evaluations that were compared.
///
/// `supply` typically binds the groups whose components it hands out
/// (`BinaryNumerals::bind(library)?.add()`), and fails as binding does
/// where the library lacks them.
///
/// ```
/// use lambda_library::reference::native::curried;
/// use lambda_library::reference::{check_supplied, projections};
/// use lambda_library::{
///     Binary, BinaryNumerals, CheckOptions, ComponentGroup, Function, Function2, Function3,
///     Library, NativeFunction, Specified, StandardLibrary, Typed,
/// };
/// use lambda_reduce::Fuel;
///
/// type Operation = Function2<Binary, Binary, Binary>;
///
/// let StandardLibrary { mut library, .. } = StandardLibrary::new();
/// // Combines two numbers, the first first.
/// let term = library.define("combine", "λf a b. f a b")?;
/// let combine: Specified<Function3<Operation, Binary, Binary, Binary>> = Specified::new(
///     Typed::assume(term),
///     curried(|f: NativeFunction<Binary, Function<Binary, Binary>>, a, b| f(a)?(b)),
/// );
/// let supply = |library: &mut Library| {
///     let binary = BinaryNumerals::bind(library)?;
///     let [left, right] = projections(library.store_mut());
///     Ok(vec![(binary.add(),), (binary.multiply(),), (left,), (right,)])
/// };
/// let evaluations = check_supplied(&combine, supply, &mut library, Fuel::steps(10_000),
///     CheckOptions::default())?;
/// assert_eq!(evaluations, 4 * 8 * 8, "four operations, eight samples of each number");
/// # Ok::<(), lambda_library::Error>(())
/// ```
///
/// # Errors
///
/// Fails with [`DisagreementKind::Unsupplied`] if `supply` fails, and
/// otherwise with the first evaluation that does not agree. Each
/// evaluation may take up to `fuel` beta-steps.
pub fn check_supplied<F, S>(
    specified: &Specified<F>,
    supply: impl FnOnce(&mut Library) -> Supply<S>,
    library: &mut Library,
    fuel: Fuel,
    options: CheckOptions,
) -> Result<usize, Disagreement>
where
    F: TermType,
    S: Supplied<F>,
    S::Rest: Checkable,
{
    let supplied = supply(library).map_err(|error| Disagreement {
        component: None,
        term: specified.term().term(),
        kind: DisagreementKind::Unsupplied(Box::new(error)),
    })?;
    let mut evaluations = 0;
    for arguments in &supplied {
        let applied = arguments.apply_to(specified, library.store_mut());
        evaluations += <S::Rest as Checkable>::check_with(&applied, library, fuel, options)?;
    }
    Ok(evaluations)
}

/// The two projections at the type `A`: `λa b. a`, which means the first
/// of its arguments, and `λa b. b`, which means the second.
///
/// They exist at every type, and a component that is handed one as an
/// operation computes a result that names the one argument it kept: a
/// product that multiplies its operands the wrong way round, or a fold
/// that starts at the wrong end, gives itself away where every constant
/// function would agree with it.
pub fn projections<A: TermType>(store: &mut TermStore) -> [Specified<Function2<A, A, A>>; 2] {
    let mut projection = |kept: Index| {
        let variable = store.var(kept);
        let inner = store.abs(variable);
        Typed::assume(store.abs(inner))
    };
    let first = projection(Index::new(1));
    let second = projection(Index::ZERO);
    [
        Specified::new(first, binary(|first: A::Value, _: A::Value| first)),
        Specified::new(second, binary(|_: A::Value, second: A::Value| second)),
    ]
}
