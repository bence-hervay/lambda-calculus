//! What a law measures: a term for every input.

use std::fmt;
use std::rc::Rc;

use lambda_term::TermId;

use super::Input;
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::reference::Specified;
use crate::typed::{Function, Function2, TermType};

/// Builds the term a law measures for one input.
///
/// The term is built in the library the law is checked with, and may use
/// any of its definitions; a workload made from the handles of components
/// belongs to the library those were loaded into.
#[derive(Clone)]
pub struct Workload(Rc<Build>);

/// What builds the terms of a [`Workload`].
type Build = dyn Fn(&mut Library, Input) -> TermId;

impl Workload {
    /// A workload that builds its terms with `build`.
    pub fn new(build: impl Fn(&mut Library, Input) -> TermId + 'static) -> Self {
        Self(Rc::new(build))
    }

    /// `function x`, where `x` is the input as a number.
    #[must_use]
    pub fn unary<A, B>(function: Specified<Function<A, B>>) -> Self
    where
        A: Encoding<Value = Natural>,
        B: TermType,
    {
        Self::new(move |library, input| {
            function.apply_to(input.natural(), library.store_mut()).term().term()
        })
    }

    /// `function x x`, where `x` is the input as a number: an operation on
    /// two numbers of the same size and the same pattern.
    #[must_use]
    pub fn diagonal<A, B>(function: Specified<Function2<A, A, B>>) -> Self
    where
        A: Encoding<Value = Natural>,
        B: TermType,
    {
        Self::new(move |library, input| {
            let number = input.natural();
            let store = library.store_mut();
            function.apply_to(number.clone(), store).apply_to(number, store).term().term()
        })
    }

    /// The same terms on inputs of twice as many bits: for the size `k`,
    /// the term this workload builds on [`2k` bits](Input::in_pairs). A
    /// law of an operation that takes two bits a step, whose cost on an
    /// odd number of bits is not the polynomial of the even ones, counts
    /// its size in pairs of bits with it.
    ///
    /// ```
    /// use lambda_library::StandardLibrary;
    /// use lambda_library::cost::law::{Input, Pattern, Workload};
    ///
    /// let StandardLibrary { mut library, components } = StandardLibrary::new();
    /// let add = Workload::diagonal(components.natural.binary.add());
    /// let input = Input { size: 3, pattern: Pattern::Ones };
    /// let on_pairs = add.clone().in_pairs().term(&mut library, input);
    /// assert_eq!(on_pairs, add.term(&mut library, input.in_pairs()));
    /// ```
    #[must_use]
    pub fn in_pairs(self) -> Self {
        Self::new(move |library, input| self.term(library, input.in_pairs()))
    }

    /// The term for `input`, built in `library`.
    pub fn term(&self, library: &mut Library, input: Input) -> TermId {
        (self.0)(library, input)
    }
}

impl fmt::Debug for Workload {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Workload(..)")
    }
}
