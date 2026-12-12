//! Families: the modules that own groups, and the macro that declares one.

use lambda_reduce::Fuel;

use crate::components::{Checked, GroupSource, ListedGroup};
use crate::cost::law::ListedLaw;
use crate::library::{DefinitionFile, Library, LoadError};
use crate::reference::{CheckOptions, Disagreement};

/// A family of component groups: the handles of every group it has, under
/// the group's name.
///
/// A family is one module (`components/natural`, say) with a directory for
/// each group, and it is declared with
/// [`component_family!`](crate::component_family), which writes this
/// implementation. The family decides which of its groups it has; the
/// list of families in [`Components`](super::Components) says nothing
/// about groups. A group that is loaded on request only, such as
/// [`Tuples<N>`](super::Tuples), lives in the family's module without
/// being one of the family's fields.
pub trait ComponentFamily: Sized {
    /// The name of the family, which each of its groups gives as its
    /// [`FAMILY`](super::ComponentGroup::FAMILY).
    const NAME: &'static str;

    /// The definitions of every group of the family, in the order of its
    /// declaration.
    fn definitions() -> Vec<GroupSource>;

    /// The handles of every group in a library that has loaded the
    /// family's definitions.
    ///
    /// # Errors
    ///
    /// Fails as [`ComponentGroup::bind`](super::ComponentGroup::bind) does,
    /// at the first group that lacks a definition.
    fn bind(library: &Library) -> Result<Self, LoadError>;

    /// Adds the definitions of every group to `library`, each group after
    /// those of the family it builds on, and returns the handles.
    ///
    /// The definitions of other families that the groups mention must be
    /// there already; [`Components::load`](super::Components::load) loads
    /// all families at once, in the order their mentions demand.
    ///
    /// # Errors
    ///
    /// Fails as [`Library::load_all`] does, and if a group lacks a
    /// definition. Nothing of the family is added then.
    fn load(library: &mut Library) -> Result<Self, LoadError> {
        let sources = Self::definitions();
        let files: Vec<DefinitionFile<'_>> =
            sources.iter().map(|source| source.file(Self::NAME)).collect();
        let mark = library.mark();
        library.load_all(&files)?;
        Self::bind(library).inspect_err(|_| library.rollback(mark))
    }

    /// Every component of every group, with its type, group by group.
    fn listing(&self) -> Vec<ListedGroup>;

    /// The [laws](crate::cost::law) of every group, group by group, each
    /// with its group and its key.
    fn laws(&self) -> Vec<ListedLaw>;

    /// Compares every component with its reference, group by group.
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
}

/// Declares a family: a struct with one field for each of its groups,
/// named as the group is, and its [`ComponentFamily`] implementation.
///
/// Adding a group to a family is one line here, in the family's own
/// `mod.rs`; no other file names the group. The compiler checks that each
/// group says it belongs to the family and that its field has the group's
/// name.
///
/// ```
/// use lambda_library::component_family;
/// use lambda_library::components::{ComponentFamily, Naming};
/// use lambda_library::library::Library;
/// use lambda_library::reference::native::unary;
/// use lambda_library::typed::{Boolean, Function};
/// use lambda_reduce::Fuel;
///
/// lambda_library::component_group! {
///     /// Truth values.
///     pub struct Truths {
///         family: "example", group: "truth", names: Naming::Prelude,
///         definitions: "yes = λa b. a\nno = λa b. b\n",
///     }
///     /// True.
///     yes = "yes": Boolean => true;
///     /// False.
///     no = "no": Boolean => false;
/// }
///
/// lambda_library::component_group! {
///     /// What is done with truth values.
///     pub struct Negations {
///         family: "example", group: "negation", names: Naming::Prelude,
///         definitions: "flip = λp. p no yes\n",
///     }
///     /// Negation.
///     flip = "flip": Function<Boolean, Boolean> => unary(|p: bool| !p);
/// }
///
/// component_family! {
///     /// The family of the example.
///     pub struct Example in "example" {
///         // In any order: the groups load in the order their mentions
///         // demand.
///         /// Negation.
///         negation: Negations,
///         /// The truth values.
///         truth: Truths,
///     }
/// }
///
/// let mut library = Library::new();
/// let example = Example::load(&mut library)?;
/// assert_eq!(example.listing().len(), 2);
/// assert!(example.check(&mut library, Fuel::steps(100)).is_ok());
/// let names: Vec<&str> =
///     library.definitions().iter().map(|definition| definition.name.as_str()).collect();
/// assert_eq!(names, ["yes", "no", "flip"]);
/// # Ok::<(), lambda_library::library::LoadError>(())
/// ```
///
/// A group of another family, or a field that is not named after its
/// group, does not compile:
///
/// ```compile_fail
/// # use lambda_library::components::Booleans;
/// lambda_library::component_family! {
///     /// Fails: "a group of the family `numbers` names it as its family".
///     pub struct Numbers in "numbers" {
///         /// Booleans belong to `logic`.
///         boolean: Booleans,
///     }
/// }
/// ```
///
/// ```compile_fail
/// # use lambda_library::components::Booleans;
/// lambda_library::component_family! {
///     /// Fails: "the field of a group has the name of the group".
///     pub struct Logic in "logic" {
///         /// The group is called `boolean`.
///         booleans: Booleans,
///     }
/// }
/// ```
#[macro_export]
macro_rules! component_family {
    (
        $(#[$family_attribute:meta])*
        $visibility:vis struct $Family:ident in $family:literal {
            $(
                $(#[$attribute:meta])*
                $group:ident: $Group:ty
            ),+ $(,)?
        }
    ) => {
        $(#[$family_attribute])*
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        $visibility struct $Family {
            $(
                $(#[$attribute])*
                pub $group: $Group,
            )+
        }

        const _: () = {
            $(
                assert!(
                    $crate::components::expansion::same_name(
                        <$Group as $crate::components::ComponentGroup>::FAMILY,
                        $family,
                    ),
                    concat!("a group of the family `", $family, "` names it as its family"),
                );
                assert!(
                    $crate::components::expansion::same_name(
                        <$Group as $crate::components::ComponentGroup>::NAME,
                        stringify!($group),
                    ),
                    concat!(
                        "the field of a group has the name of the group, and `",
                        stringify!($group),
                        "` is not it"
                    ),
                );
            )+
        };

        impl $crate::components::ComponentFamily for $Family {
            const NAME: &'static str = $family;

            fn definitions() -> ::std::vec::Vec<$crate::components::GroupSource> {
                ::std::vec![
                    $(<$Group as $crate::components::ComponentGroup>::definitions()),+
                ]
            }

            fn bind(
                library: &$crate::library::Library,
            ) -> ::std::result::Result<Self, $crate::library::LoadError> {
                ::std::result::Result::Ok(Self {
                    $($group: <$Group as $crate::components::ComponentGroup>::bind(library)?,)+
                })
            }

            fn listing(&self) -> ::std::vec::Vec<$crate::components::ListedGroup> {
                ::std::vec![
                    $($crate::components::ComponentGroup::listed(&self.$group)),+
                ]
            }

            fn laws(&self) -> ::std::vec::Vec<$crate::cost::law::ListedLaw> {
                let mut laws = ::std::vec::Vec::new();
                $(
                    laws.extend($crate::cost::law::ListedLaw::list(
                        <$Group as $crate::components::ComponentGroup>::FAMILY,
                        <$Group as $crate::components::ComponentGroup>::NAME,
                        $crate::components::ComponentGroup::laws(&self.$group),
                    ));
                )+
                laws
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
                $(
                    checked.extend($crate::components::ComponentGroup::check_with(
                        &self.$group,
                        library,
                        fuel,
                        options,
                    )?);
                )+
                ::std::result::Result::Ok(checked)
            }
        }
    };
}
