//! The models `generate_tokens` is checked with: steps whose scores tell
//! which state and which token made them, and the choice that takes the
//! scores for the token, under the force of a binary numeral and the force
//! that forces nothing, for a few counts. The end, the state and the token
//! are the samples of their types, so that some runs stop at their end and
//! some go on to their count.

use std::rc::Rc;

use lambda_term::TermId;

use crate::components::ComponentGroup;
use crate::components::control::force::Forces;
use crate::components::text::token::TokenId;
use crate::library::Library;
use crate::number::Natural;
use crate::reference::native::unary;
use crate::reference::{Specified, Supply};
use crate::typed::number::Binary;
use crate::typed::{Force, Function, Function2, NativeFunction, Pair, Token, Typed};

/// A step on binary numerals whose scores are a binary numeral.
type Step = Specified<Function2<Binary, Token, Pair<Binary, Binary>>>;

/// The choice that takes the scores for the token.
type Choice = Specified<Function<Binary, Token>>;

/// A model under a force, and a count: the arguments supplied ahead of the
/// sampled ones.
type Run = (Specified<Force<Binary>>, Step, Choice, Specified<Binary>);

/// The term of `source`, which is written for these checks and parses.
fn parsed(library: &mut Library, source: &str) -> TermId {
    library.parse(source).unwrap_or_else(|error| panic!("{source}: {error}"))
}

/// A step written as `source`, whose native meaning is `next` and
/// `scores` of the state and the token.
fn step(
    library: &mut Library,
    source: &str,
    next: fn(&Natural) -> Natural,
    scores: fn(&Natural, TokenId) -> Natural,
) -> Step {
    let term = parsed(library, source);
    let meaning: NativeFunction<Binary, Function<Token, Pair<Binary, Binary>>> =
        Rc::new(move |state: Natural| {
            let after: NativeFunction<Token, Pair<Binary, Binary>> =
                Rc::new(move |token: TokenId| Ok((next(&state), scores(&state, token))));
            Ok(after)
        });
    Specified::new(Typed::assume(term), meaning)
}

/// The steps: one that counts the rounds in its state and scores the state
/// plus the token, and one that doubles its state and scores the token
/// again, so that the run keeps choosing it.
fn steps(library: &mut Library) -> [Step; 2] {
    let counting = step(
        library,
        "λstate token. pair (binary_successor state) (binary_add state token)",
        |state| state + &Natural::from(1_u64),
        |state, token| state + &Natural::from(u64::from(token.get())),
    );
    let repeating = step(
        library,
        "λstate token. pair (binary_double state) token",
        |state| state * &Natural::from(2_u64),
        |_, token| Natural::from(u64::from(token.get())),
    );
    [counting, repeating]
}

/// `λscores. scores`: a token is a binary numeral.
fn choice(library: &mut Library) -> Choice {
    let term = parsed(library, "λscores. scores");
    let meaning = unary(|scores: Natural| u32::try_from(&scores).ok().map(TokenId::new));
    Specified::new(Typed::assume(term), meaning)
}

/// The counts: none, one, and more than the end is reached in by some
/// runs and fewer than by others.
const COUNTS: [u64; 4] = [0, 1, 4, 7];

/// Every step with the choice and every count, under the force of a binary
/// numeral and, for the counting step, under the force that forces nothing
/// as well.
pub(super) fn runs(library: &mut Library) -> Supply<Run> {
    let forces = Forces::bind(library)?;
    let [counting, repeating] = steps(library);
    let choice = choice(library);
    let models = [
        (forces.binary(), counting.clone()),
        (forces.nothing::<Binary>(), counting),
        (forces.binary(), repeating),
    ];
    let store = library.store_mut();
    let mut supply = Vec::new();
    for (force, step) in models {
        for count in COUNTS {
            let count = Specified::value(Natural::from(count), store);
            supply.push((force.clone(), step.clone(), choice.clone(), count));
        }
    }
    Ok(supply)
}
