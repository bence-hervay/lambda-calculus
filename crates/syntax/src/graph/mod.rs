//! Terms written as the graphs they are stored as: every distinct subterm
//! once, in bytes.
//!
//! A store keeps a term as a graph in which equal subterms are one node,
//! and the [other formats](crate) write the term out as a tree, which can
//! be exponentially larger: a page of an interleaved display is thirteen
//! thousand nodes and nearly seven hundred million bits of binary lambda
//! calculus. This format lists the nodes instead, each once, so that an
//! encoding grows with the graph, and a term is read back as the same
//! graph.
//!
//! An encoding is a sequence of numbers, each written in as few bytes of
//! seven bits as it takes, the lowest first, every byte but the last with
//! its high bit set (unsigned LEB128):
//!
//! | numbers                     | meaning                                               |
//! |-----------------------------|-------------------------------------------------------|
//! | *n*                         | the count of nodes that follow, at least one          |
//! | 3*i*                        | the variable of index *i*                             |
//! | 3(*b* − 1) + 1              | an abstraction whose body is *b* nodes before it      |
//! | 3(*f* − 1) + 2, *a* − 1     | an application of the node *f* before it to the node *a* before it |
//!
//! A node refers only to nodes before it, and the last node is the term.
//! The nodes are the distinct subterms of the term in the order a walk
//! down from the term finishes them: a subterm after the subterms inside
//! it, the function of an application before its argument, and a subterm
//! met again not listed again. A term has exactly one encoding, then,
//! whatever store it is in, and equal terms have equal encodings; the
//! decoder reads that encoding and no other, so that whatever it reads
//! encodes back to the bytes it came from.
//!
//! The encoding is self-delimiting: [`decode`] reads a term that takes up
//! all of the bytes, and [`decode_prefix`] one that is followed by
//! something else and says where it ends. Both read closed terms, and
//! their `_with` forms take [`DecodeOptions`] that allow free variables. A
//! [`DecodeError`] says at which byte a problem lies.
//!
//! # How long an encoding is
//!
//! A node takes a byte or two when the nodes it refers to are near it, and
//! a term's encoding is as long as its graph, not its tree:
//! [`encoded_length`] is exact and costs one visit to every distinct
//! subterm, and a decoder makes a node in the store for at most every
//! byte it reads. [`encode_within`] builds an encoding only up to a
//! [`ByteLimit`], and [`write()`] writes one without holding it in memory.

mod decode;
mod encode;
mod limit;
mod number;
mod position;

pub use self::decode::{
    DecodeError, DecodeErrorKind, DecodeOptions, decode, decode_prefix, decode_prefix_with,
    decode_with,
};
pub use self::encode::{encode, encode_within, encoded_length, write};
pub use self::limit::{ByteLimit, EncodingTooLong};
pub use self::position::BytePosition;

#[cfg(test)]
mod tests;
