//! The families of the standard library: the one list of them.
//!
//! A new family is one line in the list below, and a module of its own
//! next to this file. A new group of an existing family is a line in that
//! family's `mod.rs` and touches nothing here. The order of the list is
//! the order of the listing; the order of loading follows from what the
//! definitions mention.

use lambda_reduce::Fuel;
use lambda_term::StoreId;

use crate::components::{Checked, ComponentFamily, ListedGroup};
use crate::cost::law::ListedLaw;
use crate::library::{DefinitionFile, Library, LoadError};
use crate::reference::{CheckOptions, Disagreement};

/// Writes [`Components`] for a list of families.
macro_rules! standard_families {
    ($($(#[$attribute:meta])* $family:ident: $Family:ty),+ $(,)?) => {
        /// The handles of every component that [`Components::load`] loads,
        /// family by family: `components.natural.binary.add()`.
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub struct Components {
            $($(#[$attribute])* pub $family: $Family,)+
            /// The store the components were loaded into.
            store: StoreId,
        }

        const _: () = {
            $(
                assert!(
                    $crate::components::expansion::same_name(
                        <$Family as ComponentFamily>::NAME,
                        stringify!($family),
                    ),
                    "the field of a family has the name of the family",
                );
            )+
        };

        impl Components {
            /// The names of the families, in the order of the list in
            /// `standard.rs`: the order of [`listing`](Self::listing).
            pub const FAMILIES: [&'static str; [$(stringify!($family)),+].len()] =
                [$(<$Family as ComponentFamily>::NAME),+];

            /// The definitions of every group, with the family each
            /// belongs to, family by family.
            fn definitions() -> Vec<(&'static str, $crate::components::GroupSource)> {
                let mut sources = Vec::new();
                $(
                    let family = <$Family as ComponentFamily>::NAME;
                    sources.extend(
                        <$Family>::definitions().into_iter().map(|source| (family, source)),
                    );
                )+
                sources
            }

            /// The handles in a library that has loaded every definition.
            fn bind(library: &Library) -> Result<Self, LoadError> {
                Ok(Self {
                    $($family: <$Family>::bind(library)?,)+
                    store: library.store().identity(),
                })
            }

            /// Every component with its type, group by group and family
            /// by family.
            #[must_use]
            pub fn listing(&self) -> Vec<ListedGroup> {
                let mut listing = Vec::new();
                $(listing.extend(self.$family.listing());)+
                listing
            }

            /// The [laws](crate::cost::law) of every group, group by group
            /// and family by family, each with its group and a key that
            /// tells it from the other laws of the group. Their workloads
            /// build terms in the library the components were loaded into.
            #[must_use]
            pub fn laws(&self) -> Vec<ListedLaw> {
                let mut laws = Vec::new();
                $(laws.extend(self.$family.laws());)+
                laws
            }

            /// [`check`](Self::check) with a choice of how the terms are
            /// evaluated.
            ///
            /// # Errors
            ///
            /// Fails with the first disagreement. Each evaluation may take
            /// up to `fuel` beta-steps.
            ///
            /// # Panics
            ///
            /// Panics if the components were loaded into another library.
            pub fn check_with(
                &self,
                library: &mut Library,
                fuel: Fuel,
                options: CheckOptions,
            ) -> Result<Vec<Checked>, Disagreement> {
                self.assert_loaded_into(library);
                let mut checked = Vec::new();
                $(checked.extend(self.$family.check_with(library, fuel, options)?);)+
                Ok(checked)
            }
        }
    };
}

standard_families! {
    /// Truth values and the outcomes of comparisons.
    logic: super::logic::LogicFamily,
    /// The fixed-point combinator.
    recursion: super::recursion::RecursionFamily,
    /// Natural numbers, in unary and in binary.
    natural: super::natural::NaturalFamily,
    /// Pairs, optional values and lists.
    data: super::data::DataFamily,
    /// Programs that use several families at once.
    composite: super::composite::CompositeFamily,
    /// Integers, in sign and magnitude.
    integer: super::integer::IntegerFamily,
    /// Fixed-point numbers.
    fraction: super::fraction::FractionFamily,
    /// Floating-point numbers.
    float: super::float::FloatFamily,
    /// Loops and the forces that keep their memory flat.
    control: super::control::ControlFamily,
    /// A transformer, made of layers and heads of attention.
    model: super::model::ModelFamily,
    /// Tokens, and the bytes they stand for.
    text: super::text::TextFamily,
    /// Automata, which make the next state of every cell from its
    /// neighbours: the Game of Life.
    automaton: super::automaton::AutomatonFamily,
    /// Displays: pictures that are terms, seen through their diagrams, and
    /// written a pixel at a time.
    display: super::display::DisplayFamily,
}

impl Components {
    /// Adds the definitions of every group of every family to `library`,
    /// in the order in which they build on each other, and returns the
    /// handles.
    ///
    /// # Errors
    ///
    /// Fails if the library already defines one of the names. Nothing is
    /// added then: the groups that loaded before the one that failed are
    /// taken back.
    pub fn load(library: &mut Library) -> Result<Self, LoadError> {
        let sources = Self::definitions();
        let files: Vec<DefinitionFile<'_>> =
            sources.iter().map(|(family, source)| source.file(family)).collect();
        let mark = library.mark();
        library.load_all(&files)?;
        Self::bind(library).inspect_err(|_| library.rollback(mark))
    }

    /// The store that holds the components' terms. The handles mean
    /// something in that store only.
    #[must_use]
    pub const fn store(&self) -> StoreId {
        self.store
    }

    /// Checks that the components were loaded into `library`.
    ///
    /// # Panics
    ///
    /// Panics if they were loaded into another one, a copy of the same
    /// included: a handle is a position in one store.
    #[track_caller]
    pub fn assert_loaded_into(&self, library: &Library) {
        assert!(
            self.store == library.store().identity(),
            "the components were loaded into another library; a copy of a library needs its own \
             (clone a `StandardLibrary` as a whole)"
        );
    }

    /// Compares every component with its reference on sample inputs.
    ///
    /// # Errors
    ///
    /// Fails with the first disagreement. Each evaluation may take up to
    /// `fuel` beta-steps.
    ///
    /// # Panics
    ///
    /// Panics if the components were loaded into another library.
    pub fn check(&self, library: &mut Library, fuel: Fuel) -> Result<Vec<Checked>, Disagreement> {
        self.check_with(library, fuel, CheckOptions::default())
    }

    /// The same handles for the store `store`, which must hold the same
    /// terms at the same positions: a copy of the store they were loaded
    /// into.
    pub(super) fn in_copy(self, store: StoreId) -> Self {
        Self { store, ..self }
    }
}
