//! The samples of a token, which the checks of a component that takes one
//! apply it to.

use lambda_term::TermStore;

use super::TokenId;
use crate::reference::{Sampled, Specified};
use crate::typed::Token;

impl Sampled for Token {
    /// The first three tokens, a power of two, and numbers of mixed bits:
    /// what tells a component that compares tokens, or reckons with them,
    /// from one that does not.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        [0, 1, 2, 5, 8, 11].map(|number| Specified::value(TokenId::new(number), store)).into()
    }
}
