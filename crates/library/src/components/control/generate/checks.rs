//! The models `generate_tokens` is checked with: steps whose scores tell
//! which state and which token made them, and the choice that takes the
//! scores for the token, under the force of a binary numeral and the force
//! that forces nothing, for a few counts. The end, the state and the token
//! are the samples of their types, so that some runs stop at their end and
//! some go on to their count.
//!
//! `generate_window` is checked with steps of a log: one whose entry is
//! the length of the log and whose scores are that plus the token, and one
//! whose entry is the token and whose scores are the sum of the log and
//! the token, so that a log in the wrong order, not emptied at a roll or
//! not added to gives itself away, on the samples of the count, the end,
//! the size and the prompt, among which some sizes keep more than their
//! width. `generate_window_drawn` is checked with the same steps, a draw
//! that adds the generator to the scores and counts the draws in it, and
//! two seeds; and `generate_window_place` on windows that are full and
//! windows that are not, for sizes that keep none, some and more than
//! they hold.

use std::rc::Rc;

use lambda_term::TermId;

use crate::components::ComponentGroup;
use crate::components::control::force::Forces;
use crate::components::text::token::TokenId;
use crate::library::Library;
use crate::number::Natural;
use crate::reference::native::{binary, unary};
use crate::reference::{Specified, Supply};
use crate::typed::number::Binary;
use crate::typed::{Force, Function, Function2, List, NativeFunction, Pair, Token, Typed};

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

/// A step of a log of binary numerals whose scores are a binary numeral.
type LogStep = Specified<Function2<List<Binary>, Token, Pair<Binary, Binary>>>;

/// A step of a log written as `source`, whose native meaning is `entry`
/// and `scores` of the log and the token.
fn log_step(
    library: &mut Library,
    source: &str,
    entry: fn(&[Natural], TokenId) -> Natural,
    scores: fn(&[Natural], TokenId) -> Natural,
) -> LogStep {
    let term = parsed(library, source);
    let meaning: NativeFunction<List<Binary>, Function<Token, Pair<Binary, Binary>>> =
        Rc::new(move |log: Vec<Natural>| {
            let after: NativeFunction<Token, Pair<Binary, Binary>> =
                Rc::new(move |token: TokenId| Ok((entry(&log, token), scores(&log, token))));
            Ok(after)
        });
    Specified::new(Typed::assume(term), meaning)
}

/// The steps of a log: one whose entry is the log's length and whose
/// scores are that plus the token, and one whose entry is the token and
/// whose scores are the sum of the log and the token.
fn log_steps(library: &mut Library) -> [LogStep; 2] {
    let counting = log_step(
        library,
        "λlog token. (λlength. pair length (binary_add length token)) (binary_length log)",
        |log, _| Natural::from(log.len() as u64),
        |log, token| Natural::from(log.len() as u64 + u64::from(token.get())),
    );
    let summing = log_step(
        library,
        "λlog token. pair token (fold binary_add token log)",
        |_, token| Natural::from(u64::from(token.get())),
        |log, token| {
            log.iter().fold(Natural::from(u64::from(token.get())), |sum, entry| &sum + entry)
        },
    );
    [counting, summing]
}

/// The steps of a log under a force: the arguments supplied to
/// `generate_window` ahead of the sampled ones.
type Windowed = (Specified<Force<Binary>>, LogStep, Choice);

/// Both steps of a log under the force of a binary numeral, and the
/// counting one under the force that forces nothing as well.
pub(super) fn windows(library: &mut Library) -> Supply<Windowed> {
    let forces = Forces::bind(library)?;
    let [counting, summing] = log_steps(library);
    let choice = choice(library);
    Ok(vec![
        (forces.binary(), counting.clone(), choice.clone()),
        (forces.nothing::<Binary>(), counting, choice.clone()),
        (forces.binary(), summing, choice),
    ])
}

/// A draw from scores that are a binary numeral.
type Draw = Specified<Function2<Binary, Binary, Pair<Token, Binary>>>;

/// The steps of a log under a force, a draw and a seed: the arguments
/// supplied to `generate_window_drawn` ahead of the sampled ones.
type Drawn = (Specified<Force<Binary>>, LogStep, Draw, Specified<Binary>);

/// Both steps of a log under the force of a binary numeral, with the draw
/// that adds the generator to the scores and counts the draws in it, from
/// the seeds 0 and 3.
pub(super) fn draws(library: &mut Library) -> Supply<Drawn> {
    let forces = Forces::bind(library)?;
    let steps = log_steps(library);
    let term = parsed(
        library,
        "λscores generator. pair (binary_add scores generator) (binary_successor generator)",
    );
    let meaning = binary(|scores: Natural, generator: Natural| {
        let drawn = u32::try_from(&(&scores + &generator)).ok()?;
        Some((TokenId::new(drawn), generator.successor()))
    });
    let draw: Draw = Specified::new(Typed::assume(term), meaning);
    let store = library.store_mut();
    let mut supply = Vec::new();
    for step in steps {
        for seed in [0_u64, 3] {
            let seed = Specified::value(Natural::from(seed), store);
            supply.push((forces.binary(), step.clone(), draw.clone(), seed));
        }
    }
    Ok(supply)
}

/// A size, a window and a token for `generate_window_place`.
type Place =
    (Specified<Pair<Binary, Binary>>, Specified<Pair<Binary, List<Token>>>, Specified<Token>);

/// Sizes that keep none, some, all but one and more than they hold, each
/// with windows that have room and windows that are full.
pub(super) fn places(library: &mut Library) -> Supply<Place> {
    let token = TokenId::new;
    let recent: Vec<TokenId> = [5, 4, 3, 2, 1].map(token).to_vec();
    let store = library.store_mut();
    let mut supply = Vec::new();
    for (width, keep) in [(5_u64, 0_u64), (5, 2), (5, 4), (2, 3), (1, 0)] {
        for room in [0_u64, 1, 3] {
            let held = usize::try_from(width.saturating_sub(room)).unwrap_or(0);
            let size = (Natural::from(width), Natural::from(keep));
            let window = (Natural::from(room), recent.iter().take(held).copied().collect());
            supply.push((
                Specified::value(size, store),
                Specified::value(window, store),
                Specified::value(token(9), store),
            ));
        }
    }
    Ok(supply)
}
