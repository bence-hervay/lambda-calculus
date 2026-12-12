//! The lambda symbol the two text notations are written with.

/// How printers write the lambda symbol. Parsers accept both forms.
///
/// Each form has a [name](Self::name), `greek` or `backslash`, which is what
/// `Display` writes and `FromStr` reads. The symbol itself is
/// [`as_str`](Self::as_str).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LambdaSymbol {
    /// The Greek letter `λ`.
    #[default]
    Greek,
    /// The ASCII stand-in `\`.
    Backslash,
}

lambda_term::option::named_option! {
    LambdaSymbol: "lambda symbol" {
        Greek => "greek",
        Backslash => "backslash",
    }
}

impl LambdaSymbol {
    /// The symbol as text: `λ` or `\`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Greek => "λ",
            Self::Backslash => "\\",
        }
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::option::UnknownName;

    use super::*;

    #[test]
    fn the_lambda_symbols_have_names_a_command_line_can_take() {
        assert_eq!(LambdaSymbol::ALL, [LambdaSymbol::Greek, LambdaSymbol::Backslash]);
        assert_eq!(LambdaSymbol::NAMES, ["greek", "backslash"]);
        assert_eq!(LambdaSymbol::ALL[0], LambdaSymbol::default());
        for symbol in LambdaSymbol::ALL {
            assert_eq!(symbol.to_string(), symbol.name());
            assert_eq!(symbol.name().parse(), Ok(symbol));
        }
        // The name is not the symbol.
        assert_eq!(LambdaSymbol::Greek.name(), "greek");
        assert_eq!(LambdaSymbol::Greek.as_str(), "λ");
        assert_eq!(LambdaSymbol::Backslash.as_str(), "\\");
    }

    #[test]
    fn a_symbol_is_not_read_as_the_name_of_a_lambda_symbol() {
        for given in ["λ", "\\", "Greek", "lambda", ""] {
            let error: UnknownName = given.parse::<LambdaSymbol>().unwrap_err();
            assert_eq!(error.kind, "lambda symbol");
            assert_eq!(error.given, given);
            assert_eq!(error.expected, LambdaSymbol::NAMES);
        }
        assert_eq!(
            "λ".parse::<LambdaSymbol>().unwrap_err().to_string(),
            "unknown lambda symbol \"λ\": expected greek or backslash"
        );
    }
}
