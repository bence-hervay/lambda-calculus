//! Values made of other values.

use std::marker::PhantomData;

use super::marker::{Represented, TermType};
use super::signature::{Signature, SignatureArgument};

/// Two values side by side: `λs. s first second`.
pub struct Pair<A, B>(PhantomData<fn() -> (A, B)>);

/// A list, Scott-encoded: `λn c. n` is empty, `λn c. c head tail` is not.
pub struct List<A>(PhantomData<fn() -> A>);

/// A value that may be missing: `λn s. n` is nothing, `λn s. s value`
/// something.
pub struct Optional<A>(PhantomData<fn() -> A>);

/// A list of exactly `N` elements.
///
/// The term is the [`List`], and so every component for lists works on a
/// vector ([`Represented`]). The length is part of the type, so that an
/// operation on two vectors can demand that they are equally long and a
/// matrix can demand that its rows are.
pub struct Vector<A, const N: usize>(PhantomData<fn() -> A>);

/// A tuple of exactly `N` fields of one type, all in one constructor:
/// `λs. s field₀ field₁ … field₍ₙ₋₁₎`.
///
/// Where a [`Vector`] is a list that is walked to reach an element, a tuple
/// hands all its fields to whoever asks at once. Reading or replacing a
/// field costs the same at every position; it is not free, because the
/// reader takes all `N` fields as arguments, a beta-step each. The price is
/// that its components exist for one `N` at a time: they are
/// [generated](crate::components::data::tuple).
pub struct Tuple<A, const N: usize>(PhantomData<fn() -> A>);

/// A matrix: a vector of `ROWS` rows, each a vector of `COLUMNS` elements.
pub type Matrix<A, const ROWS: usize, const COLUMNS: usize> = Vector<Vector<A, COLUMNS>, ROWS>;

impl<A: TermType, B: TermType> TermType for Pair<A, B> {
    type Value = (A::Value, B::Value);

    fn signature() -> Signature {
        Signature::data("Pair", [A::signature().into(), B::signature().into()])
    }
}

impl<A: TermType> TermType for List<A> {
    type Value = Vec<A::Value>;

    fn signature() -> Signature {
        Signature::data("List", [A::signature().into()])
    }
}

impl<A: TermType> TermType for Optional<A> {
    type Value = Option<A::Value>;

    fn signature() -> Signature {
        Signature::data("Optional", [A::signature().into()])
    }
}

impl<A: TermType, const N: usize> TermType for Vector<A, N> {
    type Value = [A::Value; N];

    fn signature() -> Signature {
        Signature::data("Vector", [A::signature().into(), SignatureArgument::Size(N as u64)])
    }
}

impl<A: TermType, const N: usize> TermType for Tuple<A, N> {
    type Value = [A::Value; N];

    fn signature() -> Signature {
        Signature::data("Tuple", [A::signature().into(), SignatureArgument::Size(N as u64)])
    }
}

/// A vector is the list of its elements.
impl<A: TermType, const N: usize> Represented for Vector<A, N> {
    type Representation = List<A>;

    fn represent(value: [A::Value; N]) -> Vec<A::Value> {
        value.into()
    }
}
