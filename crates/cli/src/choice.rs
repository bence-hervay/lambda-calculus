//! Named options as values of command-line arguments.

use std::str::FromStr;

use clap::builder::{PossibleValuesParser, TypedValueParser};
use lambda_term::option::UnknownName;

/// A parser for an argument whose value is one of the `names` of `Choice`.
///
/// The enums a user chooses between carry their names themselves
/// ([`lambda_term::option`]); this hands those names to clap, so that the
/// help lists them and a wrong value is answered with the accepted ones,
/// and nothing here keeps a list of its own:
///
/// ```text
/// error: invalid value 'cubist' for '--style <STYLE>'
///   [possible values: standard, alternative]
/// ```
pub fn choice<Choice>(
    names: impl IntoIterator<Item = &'static str>,
) -> impl TypedValueParser<Value = Choice>
where
    Choice: FromStr<Err = UnknownName> + Clone + Send + Sync + 'static,
{
    PossibleValuesParser::new(names.into_iter().collect::<Vec<_>>())
        .try_map(|name| name.parse::<Choice>())
}
