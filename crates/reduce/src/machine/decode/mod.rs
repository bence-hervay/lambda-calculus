//! Decoding the machine's state into a term, in two forms.
//!
//! The machine shares: a thunk is one computation however many places use
//! it, and a normal form it has built is one term however many binders it
//! is wanted under. A term has to show that sharing somehow, and the two
//! forms show it differently.
//!
//! * The [`Reduct`] writes the state out by substitution: what the machine
//!   shares appears once for every place that uses it. It is a term the
//!   start reduces to, an intermediate term of the beta-reduction in the
//!   strict sense, and it reduces to the normal form. Written as a tree it
//!   can be far larger than the state, and even in the store, where equal
//!   subterms are one node, a piece used under many numbers of binders is
//!   a different term under each.
//! * The [`SharedForm`] keeps the sharing as redexes: a thunk used twice is
//!   a binding `(λ. body) definition`, written once, and a normal form the
//!   machine built out of the normal forms of thunks is written as those
//!   thunks. It is beta-equal to the start and reduces to the reduct, by
//!   contracting exactly its bindings ([`SharedForm::contract`]), but no
//!   reduction of the start makes it. It is in proportion to the state, so
//!   it is what a timelapse draws. As a tree it is too, but for the normal
//!   form of an abstraction, which the machine read back under a binder of
//!   its own from thunks that may be gone, and which is written as the
//!   graph the machine built: a Tromp diagram draws the tree.
//!
//! Two shared forms of one run, at steps `s` and `s + k`, are beta-equal and
//! in general not reducts of one another. What relates them is the
//! machine's work in between. A binding of the earlier form whose thunk
//! the later still uses twice is a binding of the later one too, and its
//! definition, contracted, has reduced: a computation that has started or
//! finished, a value read back. The later form also has a binding for
//! every thunk created or come to be used twice in between, and lacks one
//! for every thunk that has since been used up: no longer used at all, or
//! by one place only, where it is now written in place. The reducts of the
//! two forms are a reduct of one another: the later reduct is reached from
//! the earlier one by contracting, for each beta-step in between, every
//! copy the earlier reduct has of the redex the machine contracted.

mod reduct;
mod shared;

pub(crate) use self::reduct::Decoder;
pub use self::reduct::Reduct;
pub(crate) use self::shared::Sharing;
pub use self::shared::{
    BindingKind, Bindings, Contractor, CopiedValues, DecodingMemory, SharedForm, SharedFormOptions,
};
