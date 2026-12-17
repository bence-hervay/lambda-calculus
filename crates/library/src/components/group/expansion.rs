//! What the table notation needs of a parameter's name, for the
//! expansions of [`component_group!`](crate::component_group). Not part of
//! the interface of this crate.

pub use lambda_reduce::Fuel;
pub use lambda_term::TermId;

use crate::typed::{ParameterName, Signature, SignatureArgument};

/// The letter of a parameter that is written as `identifier`.
///
/// # Panics
///
/// Panics, which in the expansion is an error at compile time, if the
/// identifier is not a single capital letter.
#[must_use]
pub const fn parameter_letter(identifier: &str) -> char {
    match ParameterName::from_identifier(identifier) {
        Some(name) => name.letter(),
        None => {
            panic!("a parameter of a component is named by a single capital letter, such as `A`")
        }
    }
}

/// Whether two names are the same, at compile time: what
/// [`component_family!`](crate::component_family) checks the family and
/// the name of each of its groups with.
#[must_use]
pub const fn same_name(first: &str, second: &str) -> bool {
    let (first, second) = (first.as_bytes(), second.as_bytes());
    if first.len() != second.len() {
        return false;
    }
    let mut position = 0;
    while position < first.len() {
        if first[position] != second[position] {
            return false;
        }
        position += 1;
    }
    true
}

/// The name of a parameter that is written as `identifier`.
#[must_use]
pub const fn parameter_name(identifier: &str) -> ParameterName {
    match ParameterName::new(parameter_letter(identifier)) {
        Some(name) => name,
        None => unreachable!(),
    }
}

/// A size that stands for the size parameter written as `identifier`
/// while a signature is computed: one of the 26 largest numbers a size
/// can be, which no vector that exists has.
#[must_use]
pub const fn size_placeholder(identifier: &str) -> usize {
    usize::MAX - (parameter_letter(identifier) as usize - 'A' as usize)
}

/// The signature with every placeholder size replaced by the parameter
/// it stands for.
#[must_use]
pub fn with_size_parameters(signature: Signature) -> Signature {
    match signature {
        Signature::Parameter(_) => signature,
        Signature::Function { from, to } => {
            Signature::function(with_size_parameters(*from), with_size_parameters(*to))
        }
        Signature::Data { name, arguments } => Signature::data(
            name,
            arguments.into_iter().map(|argument| match argument {
                SignatureArgument::Type(signature) => {
                    SignatureArgument::Type(with_size_parameters(signature))
                }
                SignatureArgument::Size(size) => match placeholder_name(size) {
                    Some(name) => SignatureArgument::SizeParameter(name),
                    None => SignatureArgument::Size(size),
                },
                SignatureArgument::SizeParameter(_) => argument,
            }),
        ),
    }
}

/// The parameter that the size `size` is the placeholder of, if any.
fn placeholder_name(size: u64) -> Option<ParameterName> {
    let offset = (usize::MAX as u64).checked_sub(size)?;
    let letter = u8::try_from(offset).ok().filter(|offset| *offset < 26)? + b'A';
    ParameterName::new(letter as char)
}
