//! Digests: 128 bits that name a term by its structure, the same in every
//! store, run and machine.
//!
//! A component's identity is its name and the digest of its term, and a
//! journal names the values it records by their digests, so evidence
//! gathered in one run can be found again in another, and a changed
//! definition anywhere inside a term is a changed digest.
//!
//! # What it promises
//!
//! Equal terms have equal digests, whatever store holds them and wherever
//! in it. Two different terms have the same digest only by accident, with
//! the chance that two random 128-bit numbers are equal: among `n`
//! different terms, the chance that any two share a digest is about
//! `n²/2¹²⁹`, so about `2⁻⁶⁵` for as many terms as a store can hold.
//!
//! It guards against accident, not against an adversary. Its key is a
//! published constant, so someone who sets out to make two terms with one
//! digest can work at it with nothing hidden from them. A digest names
//! terms that our own runs made; it does not vouch for a term that someone
//! else hands over.
//!
//! # How it is computed
//!
//! The digest of a node is `SipHash-2-4`, in its 128-bit output mode and
//! under a fixed key, of the node's de Bruijn index (8 bytes), of its
//! body's digest (16 bytes), or of its function's digest followed by its
//! argument's (32 bytes). The three lengths differ and `SipHash` takes the
//! length in, so no two different nodes are the same message, and a
//! digest is a function of the term alone. A digest is `SipHash`'s sixteen
//! bytes of output read as one little-endian number, and a child's digest
//! enters its parent's message as those same sixteen bytes.
//!
//! Because a node's digest is made from its children's, a term is digested
//! on its graph: every distinct subterm once, on an explicit stack, so a
//! term a million deep costs heap and not host stack, and a term whose
//! tree is exponentially larger than its graph costs its graph.
//! [`term_digest`] digests one term; a [`Digester`] keeps the digests of
//! the subterms it has met for the next term, and forgets them when it is
//! handed another store.
//!
//! # Why `SipHash`
//!
//! A digest is recorded and compared across runs, so the function cannot
//! change without changing every identity that was ever recorded, and its
//! quality has to be known rather than judged by eye. `SipHash` is a
//! published function with published test vectors, which the tests check
//! this implementation against; its state of four words carries every bit
//! of every child into both halves of the digest. Of its parameters, two
//! rounds a word and four to finish are the ones its authors recommend and
//! its vectors are given for. A node costs two, three or five words of
//! hashing, for a variable, an abstraction or an application.
//!
//! The tests pin the digests of a few small terms as constants: a change
//! to this module that moves them changes every identity recorded with
//! the old ones, and has to say so.

mod digester;
mod node;
mod sip_hash;
mod term_digest;

#[cfg(test)]
mod tests;

pub use self::digester::{Digester, term_digest};
pub use self::term_digest::TermDigest;
