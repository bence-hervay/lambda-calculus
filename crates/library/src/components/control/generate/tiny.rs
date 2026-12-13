//! A tiny made-up model, written for the tests and the tables of the
//! family: four tokens, a state that is the token before, scores of the
//! next token that a table holds for the token before and this one, and
//! the next token the first of the greatest score, as
//! `model_llama_choose` picks it.

use lambda_term::TermId;

use crate::components::text::token::TokenId;
use crate::library::Library;
use crate::number::Integer;
use crate::typed::List;
use crate::typed::number::Signed;

/// The tokens of the model.
pub(in crate::components::control) const TOKENS: u32 = 4;

/// The model's table: the scores of every token after every two tokens,
/// the earlier first.
pub(in crate::components::control) type Table = List<List<List<Signed>>>;

/// The step of the model, given the table: `pair later scores`, the
/// scores the table holds for `earlier` and `later`, or no scores past the
/// table.
const STEP: &str = "(λat table earlier later. pair later (at (at table earlier) later)) \
                    (λl n. binary_to_church n tail l nil (λh t. h))";

/// A table of small made-up scores, whose greatest moves about: from any
/// two tokens a run goes round a cycle through every token.
pub(in crate::components::control) fn table() -> Vec<Vec<Vec<Integer>>> {
    let tokens = i64::from(TOKENS);
    (0..tokens)
        .map(|earlier| {
            (0..tokens)
                .map(|later| {
                    (0..tokens)
                        .map(|next| Integer::from((7 * earlier + 3 * later + 5 * next) % 11 - 5))
                        .collect()
                })
                .collect()
        })
        .collect()
}

/// The term of the step, `λtable earlier later. pair later scores`.
///
/// # Panics
///
/// Panics if the library lacks `pair`, `binary_to_church`, `tail` or
/// `nil`, as a standard library never does.
pub(in crate::components::control) fn step(library: &mut Library) -> TermId {
    library.parse(STEP).unwrap_or_else(|error| panic!("the tiny model's step: {error}"))
}

/// The scores the table holds after `earlier` and `later`: none past it.
pub(in crate::components::control) fn scores(
    table: &[Vec<Vec<Integer>>],
    earlier: TokenId,
    later: TokenId,
) -> Vec<Integer> {
    let row = table.get(earlier.index()).and_then(|row| row.get(later.index()));
    row.cloned().unwrap_or_default()
}

/// The tokens the model generates natively after `earlier` and `later`:
/// `count` of them, or fewer if the last is `end`.
///
/// # Panics
///
/// Panics if a token is past the table, which has scores for its tokens
/// alone.
pub(in crate::components::control) fn generated(
    table: &[Vec<Vec<Integer>>],
    count: u64,
    end: Option<TokenId>,
    (earlier, later): (TokenId, TokenId),
) -> Vec<TokenId> {
    let (mut earlier, mut later) = (earlier, later);
    let mut tokens = Vec::new();
    for _ in 0..count {
        let scores = scores(table, earlier, later);
        assert!(!scores.is_empty(), "the tokens {earlier:?} and {later:?} are in the table");
        let first_greatest = (0..scores.len())
            .fold(0, |best, next| if scores[next] > scores[best] { next } else { best });
        let chosen = TokenId::from_index(first_greatest).expect("a token of the table");
        tokens.push(chosen);
        if end == Some(chosen) {
            break;
        }
        (earlier, later) = (later, chosen);
    }
    tokens
}
