//! How large a term is in each format, without writing it.

use lambda_syntax::blc;
use lambda_syntax::{TextLength, TextLimit, de_bruijn, named};
use lambda_term::{TermId, TermStore};

use super::format::{Shape, TermFormat};
use super::free::FreeVariables;
use crate::limit::Limit;
use crate::report::Value;

/// The size of `term` in every format, each under a key made of the
/// format's name and its unit: `named_bytes`, `de_bruijn_0_bytes`,
/// `blc_bits`, `blc_bytes`.
///
/// The sizes are worked out on the term as it is stored and cost no more
/// than reading it as a graph, except that the length of named text is
/// only followed as far as `limit` (see
/// [`named::printed_length`]): beyond it the length may be a lower bound.
#[must_use]
pub fn format_sizes(
    store: &TermStore,
    term: TermId,
    free: &FreeVariables,
    limit: Limit,
) -> Vec<(String, Value)> {
    let limit = TextLimit::bytes(limit.get());
    TermFormat::ALL
        .into_iter()
        .map(|format| {
            let name = format.name().replace('-', "_");
            match format.shape() {
                Shape::Named => {
                    let names = free.names();
                    let options =
                        named::PrintOptions { free_variables: &names, ..Default::default() };
                    let length = named::printed_length_with(store, term, &options, limit);
                    (format!("{name}_bytes"), text_length_value(length))
                }
                Shape::DeBruijn(base) => {
                    let length = de_bruijn::printed_length(store, term, base);
                    (format!("{name}_bytes"), Value::saturating(length))
                }
                Shape::BitText => {
                    (format!("{name}_bits"), Value::saturating(blc::encoded_length(store, term)))
                }
                // The name of this format ends in its unit already.
                Shape::BitBytes => match blc::encoded_length(store, term) {
                    u64::MAX => (name, Value::AtLeast(u64::MAX.div_ceil(8))),
                    bits => (name, Value::Count(bits.div_ceil(8))),
                },
            }
        })
        .collect()
}

/// A length of text as a report shows it: exact, or a lower bound.
#[must_use]
pub const fn text_length_value(length: TextLength) -> Value {
    match length {
        TextLength::Exactly(bytes) => Value::Count(bytes),
        TextLength::AtLeast(bytes) => Value::AtLeast(bytes),
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::Index;

    use super::*;

    #[test]
    fn every_format_reports_its_size_under_a_key_with_its_unit() {
        let mut store = TermStore::new();
        // λf x. f (f x)
        let term = named::parse("λf x. f (f x)", &mut store).unwrap();
        let sizes = format_sizes(&store, term, &FreeVariables::default(), Limit::AtMost(1 << 20));
        let expected = [
            ("named_bytes", "λa b. a (a b)".len() as u64),
            ("de_bruijn_0_bytes", "λ λ 1 (1 0)".len() as u64),
            ("de_bruijn_1_bytes", "λ λ 2 (2 1)".len() as u64),
            ("blc_bits", 16),
            ("blc_bytes", 2),
        ];
        assert_eq!(sizes.len(), TermFormat::ALL.len());
        for ((key, value), (expected_key, expected_value)) in sizes.iter().zip(expected) {
            assert_eq!(key, expected_key);
            assert_eq!(*value, Value::Count(expected_value), "{key}");
        }
    }

    #[test]
    fn sizes_past_what_can_be_counted_are_lower_bounds() {
        // A variable applied to itself, doubled seventy times: 2^70 variables.
        let mut store = TermStore::new();
        let mut term = store.var(Index::ZERO);
        for _ in 0..70 {
            term = store.app(term, term);
        }
        let free = FreeVariables::declared(&[], Some(1)).unwrap();
        let sizes = format_sizes(&store, term, &free, Limit::AtMost(1 << 20));
        for (key, value) in sizes {
            assert!(matches!(value, Value::AtLeast(_)), "{key}: {value:?}");
        }
        assert_eq!(text_length_value(TextLength::Exactly(7)), Value::Count(7));
        assert_eq!(text_length_value(TextLength::AtLeast(7)), Value::AtLeast(7));
    }
}
