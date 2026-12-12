//! Tuples: a fixed number of fields behind one constructor.
//!
//! A [`Tuple<A, N>`](Tuple) is `λs. s field₀ … field₍ₙ₋₁₎`. Reading a
//! field hands the tuple a selector that takes all `N` fields and returns
//! one: that is a beta-step per field, the same number at every position,
//! where a list is walked from the front and costs more the further back
//! the element is. Replacing a field builds the tuple again, which is
//! about twice as much. (A tuple is therefore the right shape for a handful
//! of fields that are read in no particular order, and not a way to index
//! a long row cheaply.) The components that do so are different terms
//! for every `N` and every position, so no file can hold them: this is a
//! **generated group**. [`definitions`] writes the text for a given `N`,
//! in the notation of every other definition file, and [`Tuples<N>`] loads
//! it through the same loader, lists it and checks it like a group that is
//! declared as a table.
//!
//! ```
//! use lambda_library::components::{ComponentGroup, Tuples};
//! use lambda_library::typed::Church;
//! use lambda_library::{Library, Specified};
//! use lambda_reduce::Fuel;
//!
//! let mut library = Library::new();
//! let triples = Tuples::<3>::load(&mut library)?;
//! let fields = [4, 5, 6].map(|number| Specified::<Church>::value(number, library.store_mut()));
//! let triple = triples.construct(&fields, library.store_mut());
//! let replaced = triples.set::<Church>(1)?.apply_to(9, library.store_mut());
//! let replaced = replaced.apply(&triple, library.store_mut());
//! assert_eq!(replaced.reference(), Ok(&[4, 9, 6]));
//! assert_eq!(library.evaluate(replaced.term(), Fuel::steps(100)), Ok([4, 9, 6]));
//! // There is no fourth field to ask for.
//! assert!(triples.get::<Church>(3).is_err());
//! # Ok::<(), lambda_library::Error>(())
//! ```

mod generate;
#[cfg(test)]
mod tests;

use std::fmt;

use lambda_reduce::Fuel;
use lambda_term::{TermId, TermStore};

pub use self::generate::{constructor_name, definitions, getter_name, map_name, setter_name};
use crate::components::{Checked, ComponentGroup, GroupSource, Listed, Naming, load_named};
use crate::library::{Library, LoadError};
use crate::reference::native::{binary, unary};
use crate::reference::{
    CheckOptions, Checkable, Disagreement, ReferenceOverflow, Sampled, Specified,
};
use crate::typed::{
    Church, Function, Function2, NativeFunction, Parameter, ParameterName, Signature,
    SignatureArgument, TermType, Tuple, Typed,
};

/// The components for tuples of `N` fields: the generated group `tuple` of
/// the family `data`.
///
/// More than [`MAXIMUM_FIELDS`](Self::MAXIMUM_FIELDS) fields do not
/// compile:
///
/// ```compile_fail
/// use lambda_library::components::{ComponentGroup, Tuples};
///
/// let _ = Tuples::<257>::definitions();
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Tuples<const N: usize> {
    constructor: TermId,
    getters: [TermId; N],
    setters: [TermId; N],
    map: TermId,
}

/// The type of the component that replaces a field of a tuple: it takes
/// the new value and the tuple, and gives the tuple with the value in
/// place.
pub type FieldSetter<A, const N: usize> = Function2<A, Tuple<A, N>, Tuple<A, N>>;

/// The type of the component that applies a function to every field of a
/// tuple.
pub type FieldMap<A, B, const N: usize> = Function2<Function<A, B>, Tuple<A, N>, Tuple<B, N>>;

/// A tuple was asked for a field it does not have.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct NoSuchField {
    /// The position that was asked for, counted from zero.
    pub position: usize,
    /// The number of fields the tuple has.
    pub fields: usize,
}

impl fmt::Display for NoSuchField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "a tuple of {} field(s) has no field {} (positions count from zero)",
            self.fields, self.position
        )
    }
}

impl std::error::Error for NoSuchField {}

impl<const N: usize> Tuples<N> {
    /// The largest number of fields a generated tuple may have. The text of
    /// the definitions grows with the square of the number.
    pub const MAXIMUM_FIELDS: usize = 256;

    /// The number of fields, checked against the limit when the type is
    /// used.
    const FIELDS: usize = {
        assert!(N <= Self::MAXIMUM_FIELDS, "a generated tuple has at most 256 fields");
        N
    };

    /// The bare constructor `λx0 … s. s x0 …`, a function of `N`
    /// arguments, which no single Rust type describes for every `N`. Typed
    /// tuples are built with [`construct`](Self::construct).
    #[must_use]
    pub const fn constructor(&self) -> TermId {
        self.constructor
    }

    /// The tuple of the given fields: the constructor applied to them, and
    /// natively the array of their values.
    #[must_use]
    pub fn construct<A: TermType>(
        &self,
        fields: &[Specified<A>; N],
        store: &mut TermStore,
    ) -> Specified<Tuple<A, N>> {
        let terms = fields.iter().map(|field| field.term().term());
        let term = store.app_many(self.constructor, terms);
        let values: Result<Vec<A::Value>, ReferenceOverflow> =
            fields.iter().map(|field| field.reference().cloned()).collect();
        let values = values.map(|values| {
            values.try_into().unwrap_or_else(|_| unreachable!("one value per field"))
        });
        Specified::from_parts(Typed::assume(term), values)
    }

    /// The component that reads the field at `position`.
    ///
    /// # Errors
    ///
    /// Fails if the tuple has no such field.
    pub fn get<A: TermType>(
        &self,
        position: usize,
    ) -> Result<Specified<Function<Tuple<A, N>, A>>, NoSuchField> {
        let getter = *self.getters.get(position).ok_or(NoSuchField { position, fields: N })?;
        let reference = unary(move |tuple: [A::Value; N]| tuple[position].clone());
        Ok(Specified::new(Typed::assume(getter), reference))
    }

    /// The component that replaces the field at `position` by a new value.
    ///
    /// # Errors
    ///
    /// Fails if the tuple has no such field.
    pub fn set<A: TermType>(
        &self,
        position: usize,
    ) -> Result<Specified<FieldSetter<A, N>>, NoSuchField> {
        let setter = *self.setters.get(position).ok_or(NoSuchField { position, fields: N })?;
        let reference = binary(move |value: A::Value, mut tuple: [A::Value; N]| {
            tuple[position] = value;
            tuple
        });
        Ok(Specified::new(Typed::assume(setter), reference))
    }

    /// The component that applies a function to every field.
    #[must_use]
    pub fn map<A: TermType, B: TermType>(&self) -> Specified<FieldMap<A, B, N>> {
        let reference = binary(|function: NativeFunction<A, B>, tuple: [A::Value; N]| {
            let mapped: Result<Vec<B::Value>, ReferenceOverflow> =
                tuple.into_iter().map(|field| function(field)).collect();
            mapped.map(|mapped| -> [B::Value; N] {
                mapped.try_into().unwrap_or_else(|_| unreachable!("one result per field"))
            })
        });
        Specified::new(Typed::assume(self.map), reference)
    }

    /// The names of the definitions, in the order of the text.
    fn names() -> Vec<String> {
        let fields = Self::FIELDS;
        std::iter::once(constructor_name(fields))
            .chain((0..fields).map(|position| getter_name(fields, position)))
            .chain((0..fields).map(|position| setter_name(fields, position)))
            .chain([map_name(fields)])
            .collect()
    }
}

/// The type parameters of the listing.
type A = Parameter<'A'>;
type B = Parameter<'B'>;

impl<const N: usize> ComponentGroup for Tuples<N> {
    const FAMILY: &'static str = "data";

    const NAME: &'static str = "tuple";

    const NAMING: Naming = Naming::Prefixed(&["tuple"]);

    fn definitions() -> GroupSource {
        GroupSource {
            label: format!("data/tuple/definitions({}).lam", Self::FIELDS).into(),
            text: definitions(Self::FIELDS).into(),
        }
    }

    fn load(library: &mut Library) -> Result<Self, LoadError> {
        let names = Self::names();
        let terms = load_named(
            library,
            &Self::definitions(),
            Self::FAMILY,
            names.iter().map(String::as_str),
        )?;
        let array = |terms: &[TermId]| -> [TermId; N] {
            terms.try_into().unwrap_or_else(|_| unreachable!("one term per position"))
        };
        Ok(Self {
            constructor: terms[0],
            getters: array(&terms[1..=N]),
            setters: array(&terms[N + 1..=2 * N]),
            map: terms[2 * N + 1],
        })
    }

    fn listing(&self) -> Vec<Listed> {
        let tuple = <Tuple<A, N>>::signature;
        let constructor =
            (0..N).fold(tuple(), |signature, _| Signature::function(A::signature(), signature));
        let signatures = std::iter::once(constructor)
            .chain((0..N).map(|_| <Function<Tuple<A, N>, A>>::signature()))
            .chain((0..N).map(|_| <Function2<A, Tuple<A, N>, Tuple<A, N>>>::signature()))
            .chain([<Function2<Function<A, B>, Tuple<A, N>, Tuple<B, N>>>::signature()]);
        let terms = std::iter::once(self.constructor)
            .chain(self.getters)
            .chain(self.setters)
            .chain([self.map]);
        Self::names()
            .into_iter()
            .zip(signatures)
            .zip(terms)
            .map(|((name, signature), term)| Listed { name, signature, term })
            .collect()
    }

    /// Every component is checked with its fields at [`Church`]: the
    /// constructor on the sample tuples' worth of fields, the others on
    /// the samples of their argument types.
    fn check_with(
        &self,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<Vec<Checked>, Disagreement> {
        let parameter = |letter| ParameterName::new(letter).expect("a capital letter");
        let church = || SignatureArgument::Type(Church::signature());
        let at_church = vec![(parameter('A'), church())];
        let names = Self::names();
        let mut checked = Vec::new();
        let mut record = |position: usize, instantiation: &[_], evaluations| {
            checked.push(Checked {
                name: names[position].clone(),
                instantiation: instantiation.to_vec(),
                evaluations,
            });
        };

        // The constructor: assembled from the fields of every sample tuple.
        let samples = Church::samples(library.store_mut());
        let variants = if N == 0 { 1 } else { samples.len().min(3) };
        let mut evaluations = 0;
        for start in 0..variants {
            let fields: Vec<Specified<Church>> =
                samples.iter().cycle().skip(start).take(N).cloned().collect();
            let fields: [Specified<Church>; N] =
                fields.try_into().unwrap_or_else(|_| unreachable!("N fields were taken"));
            let tuple = self.construct(&fields, library.store_mut());
            evaluations += Checkable::check_with(&tuple, library, fuel, options)
                .map_err(|disagreement| disagreement.in_component(&names[0]))?;
        }
        record(0, &at_church, evaluations);

        for position in 0..N {
            let getter = self.get::<Church>(position).expect("the position is below N");
            let evaluations = Checkable::check_with(&getter, library, fuel, options)
                .map_err(|disagreement| disagreement.in_component(&names[1 + position]))?;
            record(1 + position, &at_church, evaluations);
        }
        for position in 0..N {
            let setter = self.set::<Church>(position).expect("the position is below N");
            let evaluations = Checkable::check_with(&setter, library, fuel, options)
                .map_err(|disagreement| disagreement.in_component(&names[1 + N + position]))?;
            record(1 + N + position, &at_church, evaluations);
        }
        let map = self.map::<Church, Church>();
        let evaluations = Checkable::check_with(&map, library, fuel, options)
            .map_err(|disagreement| disagreement.in_component(&names[1 + 2 * N]))?;
        record(1 + 2 * N, &[(parameter('A'), church()), (parameter('B'), church())], evaluations);
        Ok(checked)
    }
}
