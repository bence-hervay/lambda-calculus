//! Encoding and decoding as components: natively, and in a staged run
//! that reduces their terms and compares them with the native definitions.

use std::rc::Rc;

use lambda_reduce::Fuel;

use super::super::checks::{
    byte_strings, bytes_vocabulary, characters_vocabulary, known_bytes_vocabulary,
};
use super::super::{Decode, Encode, TokenId, hold, specification};
use crate::StandardLibrary;
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::evaluation::{ComponentIdentity, Evaluator, HeldName, Stage, Staged, native};

/// Enough for every byte string of the checks.
const FUEL: Fuel = Fuel::steps(5_000_000);

#[test]
fn the_components_reduce_to_what_their_native_definitions_compute() {
    for vocabulary in [bytes_vocabulary(), characters_vocabulary(), known_bytes_vocabulary()] {
        let vocabulary = Rc::new(vocabulary);
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let name = HeldName::new("the vocabulary");
        let held =
            hold(name, Rc::clone(&vocabulary), library.store_mut(), DEFAULT_NODE_LIMIT).unwrap();
        let compare = |_: &ComponentIdentity| Stage::Compare;
        let mut staged = Staged::new(&mut library, compare, FUEL);
        let count = u32::try_from(vocabulary.token_count()).unwrap();
        for bytes in byte_strings() {
            let tokens = specification::encode(&vocabulary, &bytes);
            assert_eq!(native::<Encode>((&held, &bytes)), tokens);
            assert_eq!(staged.apply::<Encode>((&held, &bytes)), Ok(tokens.clone()));
            // The tokens back, and a number that is no token, which has no
            // bytes.
            let mut numbers = tokens.clone();
            numbers.push(TokenId::new(count));
            assert_eq!(native::<Decode>((&held, &numbers)), bytes_of(&vocabulary, &tokens));
            assert_eq!(
                staged.apply::<Decode>((&held, &numbers)),
                Ok(bytes_of(&vocabulary, &tokens))
            );
        }
    }
}

/// The bytes of `tokens`, every one a token of `vocabulary`.
fn bytes_of(vocabulary: &super::super::Vocabulary, tokens: &[TokenId]) -> Vec<u8> {
    specification::decode(vocabulary, tokens).expect("tokens of the vocabulary")
}
