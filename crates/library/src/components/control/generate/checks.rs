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
//!
//! The loops that show their text are checked with the same steps and a
//! show that doubles what is shown and adds the token, so that a token
//! shown twice, out of order or not at all gives itself away; and
//! `generate_show` with decodings that give a token's byte once and twice
//! and appends at the end and at the front.

use std::rc::Rc;

use lambda_term::TermId;

use super::ShowType;
use crate::components::ComponentGroup;
use crate::components::control::force::Forces;
use crate::components::display::grid::Shape;
use crate::components::display::pixel::{self, PixelSize};
use crate::components::display::text::{
    GlyphBitmap, GlyphSet, Leading, Page, PageState, TextLayout,
};
use crate::components::text::token::TokenId;
use crate::library::Library;
use crate::number::Natural;
use crate::reference::native::{binary, unary};
use crate::reference::{Specified, Supply};
use crate::typed::number::Binary;
use crate::typed::{Byte, Force, Function, Function2, List, NativeFunction, Pair, Token, Typed};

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

/// A show on binary numerals.
type Show = Specified<ShowType<Binary>>;

/// The show that doubles what is shown and adds the token, so that a token
/// shown twice, left out or shown out of order gives itself away.
fn show(library: &mut Library) -> Show {
    let term =
        parsed(library, "pair (λshown token. binary_add token (binary_double shown)) force_binary");
    let meaning = binary(|shown: Natural, token: TokenId| {
        &(&shown + &shown) + &Natural::from(u64::from(token.get()))
    });
    Specified::new(Typed::assume(term), (meaning, ()))
}

/// The steps of a log under a force, the choice, the show and what is
/// shown at first: the arguments supplied to `generate_window_shown`
/// ahead of the sampled ones.
type Shown = (Specified<Force<Binary>>, LogStep, Choice, Show, Specified<Binary>);

/// Both steps of a log under the force of a binary numeral, the counting
/// one showing from 0 and the summing one from 5.
pub(super) fn shows(library: &mut Library) -> Supply<Shown> {
    let forces = Forces::bind(library)?;
    let steps = log_steps(library);
    let choice = choice(library);
    let show = show(library);
    let store = library.store_mut();
    Ok(steps
        .into_iter()
        .zip([0_u64, 5])
        .map(|(step, shown)| {
            let shown = Specified::value(Natural::from(shown), store);
            (forces.binary(), step, choice.clone(), show.clone(), shown)
        })
        .collect())
}

/// The steps of a log under a force, a draw, the show, and a seed with
/// what is shown at first: the arguments supplied to
/// `generate_window_drawn_shown` ahead of the sampled ones.
type DrawnShown = (Specified<Force<Binary>>, LogStep, Draw, Show, Specified<Pair<Binary, Binary>>);

/// The draws of [`draws`] with the show, the counting step from the seed 3
/// showing from 0 and the summing one from the seed 0 showing from 5.
pub(super) fn drawn_shows(library: &mut Library) -> Supply<DrawnShown> {
    let show = show(library);
    let drawn = draws(library)?;
    let store = library.store_mut();
    Ok(drawn
        .into_iter()
        .zip([None, Some(0_u64), Some(5), None])
        .filter_map(|((force, step, draw, seed), shown)| {
            let from = (seed.reference().ok()?.clone(), Natural::from(shown?));
            Some((force, step, draw, show.clone(), Specified::value(from, store)))
        })
        .collect())
}

/// A decoding of tokens into bytes.
type Decoding = Specified<Function<List<Token>, List<Byte>>>;

/// An append of bytes to bytes.
type Appending = Specified<Function2<List<Byte>, List<Byte>, List<Byte>>>;

/// The bytes of `tokens`, a byte a token, each `times` times.
fn bytes_of(tokens: &[TokenId], times: usize) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    for token in tokens {
        let byte = u8::try_from(token.get()).ok()?;
        bytes.extend(std::iter::repeat_n(byte, times));
    }
    Some(bytes)
}

/// Decodings that make a token its byte, once and twice, with an append at
/// the end and one at the front, so that bytes in the wrong place give
/// themselves away, each showing on nothing and on some bytes: the
/// arguments supplied to `generate_show` ahead of the token.
pub(super) fn token_shows(
    library: &mut Library,
) -> Supply<(Decoding, Appending, Specified<List<Byte>>)> {
    let once = parsed(library, "λtokens. tokens");
    let once: Decoding =
        Specified::new(Typed::assume(once), unary(|tokens: Vec<TokenId>| bytes_of(&tokens, 1)));
    let twice = parsed(library, "fold (λt rest. cons t (cons t rest)) nil");
    let twice: Decoding =
        Specified::new(Typed::assume(twice), unary(|tokens: Vec<TokenId>| bytes_of(&tokens, 2)));
    let after = parsed(library, "append");
    let after: Appending = Specified::new(
        Typed::assume(after),
        binary(|shown: Vec<u8>, bytes: Vec<u8>| [shown, bytes].concat()),
    );
    let before = parsed(library, "λshown bytes. append bytes shown");
    let before: Appending = Specified::new(
        Typed::assume(before),
        binary(|shown: Vec<u8>, bytes: Vec<u8>| [bytes, shown].concat()),
    );
    let store = library.store_mut();
    let mut supply = Vec::new();
    for (decode, append) in [(once, after), (twice, before)] {
        for shown in [&b""[..], b"Hi"] {
            let shown = Specified::value(shown.to_vec(), store);
            supply.push((decode.clone(), append.clone(), shown));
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

/// Pages of a terminal of two cells by one in a font of one glyph: empty,
/// written on, and with a character pending: the pages supplied to
/// `generate_page_force`.
pub(super) fn pages(library: &mut Library) -> Supply<(Specified<Page>,)> {
    let i = GlyphBitmap::drawn(&["#", "#"]).expect("a glyph");
    let glyphs = GlyphSet::new(i.size(), [('i', i)]).expect("a font");
    let binary = pixel::Binary::new(PixelSize::new(2).expect("a size"));
    let cells = Shape { columns: 2, rows: 1 };
    let layout = TextLayout::new(Rc::new(glyphs), cells, Leading(1), binary).expect("a terminal");
    let store = library.store_mut();
    let empty = PageState::empty(&layout);
    let pages = [&b"i"[..], b"ii\ni\xC3"].map(|bytes| empty.appended(&layout, bytes));
    Ok([Ok(empty), pages[0].clone(), pages[1].clone()]
        .into_iter()
        .map(|page| (Specified::value(page.expect("a page of its terminal"), store),))
        .collect())
}
