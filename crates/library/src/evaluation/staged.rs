//! An evaluator that decides, component by component, how an application
//! is computed.

use std::collections::HashMap;
use std::fmt;

use lambda_reduce::{Fuel, MachineMetrics, MachineOptions, Normalizer, Outcome, ReadBackLimit};
use lambda_term::option::named_option;
use lambda_term::{TermId, term_digest};

use super::argument::Arguments;
use super::component::{Component, ComponentIdentity, Output, Passed};
use super::evaluator::{Evaluator, native};
use crate::encoding::{DecodeError, Encoding};
use crate::library::{Library, NormalizeError, OutOfFuel};

/// How a staged evaluator computes one application of a component.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Stage {
    /// By its native definition, every child natively too.
    Native,
    /// By reducing its term applied to the arguments' terms.
    Reduce,
    /// Both, the reduced result kept and the two compared.
    Compare,
    /// By its native definition, every child staged by its own policy.
    Descend,
}

named_option! {
    Stage: "stage" {
        Native => "native",
        Reduce => "reduce",
        Compare => "compare",
        Descend => "descend",
    }
}

/// Chooses the stage of every application from the component's identity.
pub trait Policy {
    /// The stage of the next application of `component`.
    fn stage(&mut self, component: &ComponentIdentity) -> Stage;
}

impl<F: FnMut(&ComponentIdentity) -> Stage> Policy for F {
    fn stage(&mut self, component: &ComponentIdentity) -> Stage {
        self(component)
    }
}

/// How many descents enclose an application: none for one the caller
/// asked for, one for a child applied by the native definition of a
/// component descended into, and so on.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Descents(u32);

impl Descents {
    /// No descent: an application the caller asked for.
    pub const NONE: Self = Self(0);

    /// The number of descents.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// One descent further in.
    const fn deeper(self) -> Self {
        Self(self.0 + 1)
    }
}

impl fmt::Display for Descents {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// One application a staged evaluator has finished.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Application {
    /// The component applied.
    pub component: ComponentIdentity,
    /// How it was computed.
    pub stage: Stage,
    /// How many descents enclose it.
    pub descents: Descents,
    /// What reducing it cost, if it was reduced.
    pub reduction: Option<MachineMetrics>,
}

/// Is told of every application a staged evaluator makes: a journal.
pub trait Observer {
    /// An application of `C` to `arguments` is about to be computed.
    fn entered<C: Component>(&mut self, application: &Application, arguments: &Passed<'_, C>);

    /// It is finished, with `output`.
    fn finished<C: Component>(&mut self, application: &Application, output: &Output<C>);
}

/// No journal.
impl Observer for () {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, _: &Application, _: &Output<C>) {}
}

/// Why a staged evaluator could not evaluate an application.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum StagedError {
    /// The library has no definition of the component's name.
    Undefined {
        /// The name.
        name: &'static str,
    },
    /// Reducing the application did not finish.
    Reduction {
        /// The component.
        component: ComponentIdentity,
        /// Why.
        error: Box<NormalizeError>,
    },
    /// The normal form was not the canonical term of a result.
    Decode {
        /// The component.
        component: ComponentIdentity,
        /// Why.
        error: Box<DecodeError>,
    },
    /// The reduced and the native results differ.
    Disagreement {
        /// The component.
        component: ComponentIdentity,
        /// The reduced result, shown.
        reduced: String,
        /// The native result, shown.
        native: String,
    },
}

impl fmt::Display for StagedError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Undefined { name } => write!(formatter, "the library does not define `{name}`"),
            Self::Reduction { component, error } => {
                write!(formatter, "reducing an application of {component}: {error}")
            }
            Self::Decode { component, error } => {
                write!(formatter, "reading the result of {component}: {error}")
            }
            Self::Disagreement { component, reduced, native } => write!(
                formatter,
                "{component} reduces to {reduced} where its native definition gives {native}"
            ),
        }
    }
}

impl std::error::Error for StagedError {}

/// An evaluator that computes every application as its [`Policy`] says,
/// tells an [`Observer`] of each, and reduces with a fixed limit of fuel
/// for each reduction. It keeps the term and the identity of every
/// component it has met.
///
/// It reduces every application with one [`Normalizer`] for its life, on
/// the library's store, so that an application compiles only the
/// subterms no application before it had: a matrix or a vocabulary held
/// by name is compiled at its first application and found at every later
/// one. Each reduction still starts from an empty heap and gives the
/// normal form and the metrics a fresh machine gives. The normalizer keeps
/// alive, until the evaluator is dropped, the program of every term it has
/// reduced in that store, at most two instructions a node of the store,
/// and as much memory as its largest reduction needed.
pub struct Staged<'l, P, O = ()> {
    library: &'l mut Library,
    policy: P,
    observer: O,
    fuel: Fuel,
    normalizer: Normalizer,
    components: HashMap<&'static str, (TermId, ComponentIdentity)>,
    descents: Descents,
}

impl<'l, P: Policy> Staged<'l, P> {
    /// A staged evaluator on `library` with no journal.
    pub fn new(library: &'l mut Library, policy: P, fuel: Fuel) -> Self {
        Self::with_observer(library, policy, (), fuel)
    }
}

impl<'l, P: Policy, O: Observer> Staged<'l, P, O> {
    /// A staged evaluator on `library` that tells `observer` of every
    /// application.
    pub fn with_observer(library: &'l mut Library, policy: P, observer: O, fuel: Fuel) -> Self {
        Self {
            library,
            policy,
            observer,
            fuel,
            normalizer: Normalizer::new(MachineOptions::DEFAULT),
            components: HashMap::new(),
            descents: Descents::NONE,
        }
    }

    /// The observer.
    pub const fn observer(&self) -> &O {
        &self.observer
    }

    /// The observer, the evaluator done with.
    pub fn into_observer(self) -> O {
        self.observer
    }

    /// The term and the identity of `C`.
    fn component<C: Component>(&mut self) -> Result<(TermId, ComponentIdentity), StagedError> {
        if let Some(&found) = self.components.get(C::NAME) {
            return Ok(found);
        }
        let term = self.library.lookup(C::NAME).ok_or(StagedError::Undefined { name: C::NAME })?;
        let identity =
            ComponentIdentity { name: C::NAME, digest: term_digest(self.library.store(), term) };
        self.components.insert(C::NAME, (term, identity));
        Ok((term, identity))
    }

    /// `C` applied to `arguments` by reducing its term.
    fn reduce<C: Component>(
        &mut self,
        term: TermId,
        component: ComponentIdentity,
        arguments: &Passed<'_, C>,
    ) -> Result<(Output<C>, MachineMetrics), StagedError> {
        let store = self.library.store_mut();
        let terms = C::Arguments::encode(arguments, store);
        let applied = store.app_many(term, terms);
        let failed = |error| StagedError::Reduction { component, error: Box::new(error) };
        let reduction = self
            .normalizer
            .normalize(store, applied, self.fuel, ReadBackLimit::UNLIMITED)
            .map_err(|error| failed(NormalizeError::Machine(error)))?;
        let normal = match reduction.outcome {
            Outcome::Finished(normal) => normal,
            Outcome::OutOfFuel(_) => {
                return Err(failed(NormalizeError::OutOfFuel(OutOfFuel { fuel: self.fuel })));
            }
            Outcome::OutOfReadBack(_) => unreachable!("reading back is not limited"),
        };
        let output = C::Result::decode(self.library.store(), normal)
            .map_err(|error| StagedError::Decode { component, error: Box::new(error) })?;
        Ok((output, reduction.metrics))
    }
}

impl<P: Policy, O: Observer> Evaluator for Staged<'_, P, O> {
    type Error = StagedError;

    fn apply<C: Component>(&mut self, arguments: Passed<'_, C>) -> Result<Output<C>, StagedError> {
        let (term, component) = self.component::<C>()?;
        let stage = self.policy.stage(&component);
        let mut application =
            Application { component, stage, descents: self.descents, reduction: None };
        self.observer.entered::<C>(&application, &arguments);
        let output = match stage {
            Stage::Native => native::<C>(arguments),
            Stage::Reduce => {
                let (output, metrics) = self.reduce::<C>(term, component, &arguments)?;
                application.reduction = Some(metrics);
                output
            }
            Stage::Compare => {
                let (reduced, metrics) = self.reduce::<C>(term, component, &arguments)?;
                application.reduction = Some(metrics);
                let computed = native::<C>(arguments);
                if reduced != computed {
                    return Err(StagedError::Disagreement {
                        component,
                        reduced: format!("{reduced:?}"),
                        native: format!("{computed:?}"),
                    });
                }
                reduced
            }
            Stage::Descend => {
                let outside = self.descents;
                self.descents = outside.deeper();
                let output = C::native(self, arguments);
                self.descents = outside;
                output?
            }
        };
        self.observer.finished::<C>(&application, &output);
        Ok(output)
    }
}
