//! How the applications of components are evaluated.

use std::convert::Infallible;

use super::component::{Component, Output, Passed};
use super::shared::TermCell;

/// Evaluates applications of components. A native definition applies its
/// children through one, so that the evaluator, not the definition,
/// decides how each child is computed.
pub trait Evaluator: Sized {
    /// Why an application could not be evaluated.
    type Error;

    /// `C` applied to `arguments`.
    ///
    /// # Errors
    ///
    /// Fails as the evaluator may: a reduction that runs out of fuel, a
    /// comparison that disagrees.
    fn apply<C: Component>(&mut self, arguments: Passed<'_, C>) -> Result<Output<C>, Self::Error>;

    /// `C` applied to `arguments`, its result to be carried with `cell` to
    /// a later application as a [`Carried`](super::Carried) argument: an
    /// evaluator may keep in the cell what stands for the application,
    /// such as its root in a session, for as long as the cell lives. As
    /// [`apply`](Self::apply), unless the evaluator keeps something.
    ///
    /// # Errors
    ///
    /// Fails where [`apply`](Self::apply) does.
    fn apply_carried<C: Component>(
        &mut self,
        arguments: Passed<'_, C>,
        cell: &TermCell,
    ) -> Result<Output<C>, Self::Error> {
        let _ = cell;
        self.apply::<C>(arguments)
    }

    /// Says that a step of a run is over: what the evaluator held for the
    /// step alone it may let go. Nothing, unless the evaluator holds
    /// something.
    fn finish_step(&mut self) {}
}

/// The plain evaluator: every application computed by its native
/// definition, every child too, dispatched statically, so that a
/// hierarchy of components runs as fast as the same code written out.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Native;

impl Evaluator for Native {
    type Error = Infallible;

    #[inline]
    fn apply<C: Component>(&mut self, arguments: Passed<'_, C>) -> Result<Output<C>, Infallible> {
        C::native(self, arguments)
    }
}

/// `C` applied to `arguments` by the plain evaluator: what the component
/// computes.
#[inline]
pub fn native<C: Component>(arguments: Passed<'_, C>) -> Output<C> {
    match Native.apply::<C>(arguments) {
        Ok(output) => output,
        Err(never) => match never {},
    }
}
