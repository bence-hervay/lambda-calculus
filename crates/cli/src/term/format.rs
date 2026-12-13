//! The formats a term is read and written in.

use lambda_library::LinkMeasure;
use lambda_syntax::de_bruijn::IndexBase;
use lambda_term::option::named_option;

/// A format of `lambda-syntax`, as the command line names it.
///
/// The two conventions of the de Bruijn notation are two formats here, as
/// they are in `lambda-syntax`: which number stands for the innermost
/// binder is part of what a text means, so the user says it and nothing
/// assumes it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TermFormat {
    /// The usual notation with variable names: `λf x. f (f x)`.
    Named,
    /// De Bruijn indices with the innermost binder written `0`: `λ λ 1 (1 0)`.
    DeBruijnZero,
    /// De Bruijn indices with the innermost binder written `1`: `λ λ 2 (2 1)`.
    DeBruijnOne,
    /// Binary lambda calculus as the characters `0` and `1`.
    Blc,
    /// Binary lambda calculus packed eight bits to a byte, the last byte
    /// padded with zero bits.
    BlcBytes,
}

named_option! {
    TermFormat: "format" {
        Named => "named",
        DeBruijnZero => "de-bruijn-0",
        DeBruijnOne => "de-bruijn-1",
        Blc => "blc",
        BlcBytes => "blc-bytes",
    }
}

/// What a format is made of.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shape {
    /// Text with variable names.
    Named,
    /// Text with indices in the given base.
    DeBruijn(IndexBase),
    /// Bits, written as text.
    BitText,
    /// Bits, packed into bytes.
    BitBytes,
}

impl TermFormat {
    /// What the format is made of.
    #[must_use]
    pub const fn shape(self) -> Shape {
        match self {
            Self::Named => Shape::Named,
            Self::DeBruijnZero => Shape::DeBruijn(IndexBase::Zero),
            Self::DeBruijnOne => Shape::DeBruijn(IndexBase::One),
            Self::Blc => Shape::BitText,
            Self::BlcBytes => Shape::BitBytes,
        }
    }

    /// Whether a term in this format is text, which can stand on a line of
    /// its own among other lines, and not raw bytes.
    #[must_use]
    pub const fn is_text(self) -> bool {
        match self.shape() {
            Shape::Named | Shape::DeBruijn(_) | Shape::BitText => true,
            Shape::BitBytes => false,
        }
    }

    /// The measure in which a term linked to be written in this format is
    /// made short: its nodes for text, and its bits for binary lambda
    /// calculus, whose linked encoding is then never longer than the
    /// spliced one.
    #[must_use]
    pub const fn link_measure(self) -> LinkMeasure {
        match self.shape() {
            Shape::Named | Shape::DeBruijn(_) => LinkMeasure::Nodes,
            Shape::BitText | Shape::BitBytes => LinkMeasure::Bits,
        }
    }

    /// Whether the format writes a lambda symbol.
    #[must_use]
    pub const fn has_lambda(self) -> bool {
        match self.shape() {
            Shape::Named | Shape::DeBruijn(_) => true,
            Shape::BitText | Shape::BitBytes => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn there_is_one_de_bruijn_format_for_every_index_base_named_after_it() {
        let bases: Vec<IndexBase> = TermFormat::ALL
            .into_iter()
            .filter_map(|format| match format.shape() {
                Shape::DeBruijn(base) => {
                    assert_eq!(format.name(), format!("de-bruijn-{base}"));
                    Some(base)
                }
                Shape::Named | Shape::BitText | Shape::BitBytes => None,
            })
            .collect();
        assert_eq!(bases, IndexBase::ALL);
    }

    #[test]
    fn text_is_linked_by_nodes_and_binary_lambda_calculus_by_bits() {
        for format in TermFormat::ALL {
            let expected = match format.has_lambda() {
                true => LinkMeasure::Nodes,
                false => LinkMeasure::Bits,
            };
            assert_eq!(format.link_measure(), expected, "{format}");
        }
    }

    #[test]
    fn only_packed_bits_are_not_text() {
        for format in TermFormat::ALL {
            assert_eq!(format.is_text(), format != TermFormat::BlcBytes, "{format}");
        }
    }

    #[test]
    fn the_formats_have_the_names_the_command_line_takes() {
        assert_eq!(TermFormat::NAMES, ["named", "de-bruijn-0", "de-bruijn-1", "blc", "blc-bytes"]);
        assert_eq!("de-bruijn-1".parse(), Ok(TermFormat::DeBruijnOne));
        assert_eq!(
            "debruijn".parse::<TermFormat>().unwrap_err().to_string(),
            "unknown format \"debruijn\": expected named, de-bruijn-0, de-bruijn-1, blc or blc-bytes"
        );
    }
}
