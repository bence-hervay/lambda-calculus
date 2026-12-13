//! Generation: the loop of a language model as one term, whose reduction
//! is the whole run.
//!
//! A model is a step and a choice. The step takes the model's state and a
//! token and gives the next state and the scores of every token; the
//! choice picks a token from the scores. `generate_tokens force step
//! choose count end state token` feeds `token` to the step, puts out the
//! token the choice picks and feeds that in turn, until it has put out
//! `count` tokens, or put out `end` if that is some token. `force` forces
//! the state at the start of every round, so that the loop holds one state
//! however long it runs, and the tokens come out as a list made as it is
//! read. What the loop costs a token beside its step and its choice, and
//! what it keeps, are laws of the group.
//!
//! In a staged run the loop is the component [`Generate`], the top of a
//! model's hierarchy: its native definition applies the model's step and
//! its choice through the evaluator, round after round, so that a run
//! reduces the whole loop as its term, computes it natively, compares the
//! two, or descends into it and stages every step and every choice as its
//! policy says, and a journal of the run holds the loop's application with
//! every step's and every choice's below it. A model says what its loop is
//! made of by [`Generation`]: its step and its choice as components, its
//! constants, held once and handed to every step, and the definition of
//! its loop in the library, `generate_tokens` applied to the force of its
//! state, its step with its constants and its choice.
//!
//! # A rolling window
//!
//! A model of `W` positions reads no more than `W` tokens. `generate_window
//! force step choose empty count end (pair W K) prompt` feeds the prompt
//! and then the tokens it chooses, as `generate_tokens` does, and when all
//! `W` positions are taken it rolls: the state is cleared to `empty`, the
//! last `K` tokens are fed again at positions 0 to `K − 1`, the earliest
//! first, and the token goes on at position `K`. `K` is less than `W`, so
//! that the token always has a place; with `K = 0` a roll begins afresh,
//! and with `K = W − 1` every token after the first window rolls. The loop
//! stops after `count` tokens, or before the first that is `end`, which,
//! unlike `generate_tokens`, it leaves out: what it puts out is the
//! continuation alone. The last token it puts out is never fed.
//!
//! Its two pieces of bookkeeping are components of their own:
//! [`generate_window_place`](Generations::window_place) says where a token
//! goes and what a roll feeds again, and
//! [`generate_window_next`](Generations::window_next) whether a chosen
//! token is put out and how many are left. [`GenerateWindow`] is the loop
//! in a staged run: its native definition applies the model's step and
//! choice and the two pieces through the evaluator, so that a run that
//! descends into it reduces every piece of the loop as its term while the
//! step and the choice are computed natively, or reduced in turn. What a
//! token and a roll cost the loop are laws of the group.

mod checks;
mod component;
mod laws;
#[cfg(test)]
mod tests;
pub(super) mod tiny;
#[cfg(test)]
mod window_tests;

pub use self::component::{
    Generate, GenerateWindow, Generation, HeldArgument, WindowNext, WindowPlace, WindowedGeneration,
};
use crate::component_group;
use crate::components::Naming;
use crate::components::text::token::TokenId;
use crate::number::Natural;
use crate::reference::ReferenceOverflow;
use crate::reference::native::curried;
use crate::typed::number::Binary;
use crate::typed::{
    Force, Function, Function2, Function3, Function5, List, NativeFunction, Optional, Pair,
    TermType, Token,
};

/// The window of a loop: how many positions are free, and the tokens fed
/// since it began, the latest first.
pub type Window = (Natural, Vec<TokenId>);

/// Where a token goes: the tokens to feed again first, if the window
/// rolls, and the window once the token is in.
pub type Placed = (Option<Vec<TokenId>>, Window);

/// The meaning of `generate_window_place size place token`: where `token`
/// goes in the window `place` of `size`, its width and how many tokens a
/// roll keeps.
#[must_use]
pub fn placed(
    (width, keep): &(Natural, Natural),
    (room, recent): &Window,
    token: TokenId,
) -> Placed {
    let latest = std::iter::once(token);
    if room.is_zero() {
        let kept = usize::try_from(keep).unwrap_or(usize::MAX);
        let kept: Vec<TokenId> = recent.iter().take(kept).copied().collect();
        let again = kept.iter().rev().copied().collect();
        let after = latest.chain(kept).collect();
        (Some(again), (width.saturating_subtract(keep).predecessor(), after))
    } else {
        (None, (room.predecessor(), latest.chain(recent.iter().copied()).collect()))
    }
}

/// The meaning of `generate_window_next end count chosen`: none if
/// `chosen` is the end, and otherwise how many tokens are left after it.
#[must_use]
pub fn next(end: Option<TokenId>, count: &Natural, chosen: TokenId) -> Option<Natural> {
    (end != Some(chosen)).then(|| count.predecessor())
}

/// A model run by the windowed loop, part by part: natively or through an
/// evaluator.
trait WindowRun {
    /// The model's state.
    type State: Clone;
    /// The scores a step gives.
    type Scores;
    /// Why a part fails.
    type Error;

    /// The state and the scores after `token` is fed to `state`.
    fn step(
        &mut self,
        state: &Self::State,
        token: TokenId,
    ) -> Result<(Self::State, Self::Scores), Self::Error>;

    /// The token chosen from `scores`.
    fn choose(&mut self, scores: &Self::Scores) -> Result<TokenId, Self::Error>;

    /// Where `token` goes in `window`.
    fn place(
        &mut self,
        size: &(Natural, Natural),
        window: &Window,
        token: TokenId,
    ) -> Result<Placed, Self::Error>;

    /// Whether `chosen` is put out, and how many are left after it.
    fn next(
        &mut self,
        end: Option<TokenId>,
        count: &Natural,
        chosen: TokenId,
    ) -> Result<Option<Natural>, Self::Error>;

    /// The end of a step of the model.
    fn finish_step(&mut self);
}

/// What a windowed loop is given beside its model.
struct WindowRequest<'r, S> {
    empty: &'r S,
    count: &'r Natural,
    end: Option<TokenId>,
    size: &'r (Natural, Natural),
    prompt: &'r [TokenId],
}

/// `token` fed to `state` at the next place of `window`, after a roll if
/// the window is full: the state, the window and the scores after it.
fn fed<R: WindowRun>(
    run: &mut R,
    request: &WindowRequest<'_, R::State>,
    state: R::State,
    window: &Window,
    token: TokenId,
) -> Result<(R::State, Window, R::Scores), R::Error> {
    let (roll, after) = run.place(request.size, window, token)?;
    let ready = match roll {
        None => state,
        Some(again) => {
            let mut ready = request.empty.clone();
            for token in again {
                ready = run.step(&ready, token)?.0;
                run.finish_step();
            }
            ready
        }
    };
    let (next, scores) = run.step(&ready, token)?;
    Ok((next, after, scores))
}

/// The tokens the windowed loop puts out, as `generate_window` makes them.
fn windowed<R: WindowRun>(
    run: &mut R,
    request: &WindowRequest<'_, R::State>,
) -> Result<Vec<TokenId>, R::Error> {
    let Some((&last, earlier)) = request.prompt.split_last() else {
        return Ok(Vec::new());
    };
    if request.count.is_zero() {
        return Ok(Vec::new());
    }
    let mut window: Window = (request.size.0.clone(), Vec::new());
    let mut state = request.empty.clone();
    for &token in earlier {
        (state, window, _) = fed(run, request, state, &window, token)?;
        run.finish_step();
    }
    let (mut count, mut token, mut tokens) = (request.count.clone(), last, Vec::new());
    loop {
        let (next, after, scores) = fed(run, request, state, &window, token)?;
        let chosen = run.choose(&scores)?;
        let left = run.next(request.end, &count, chosen)?;
        run.finish_step();
        let Some(left) = left else { break };
        tokens.push(chosen);
        if left.is_zero() {
            break;
        }
        (state, window, token, count) = (next, after, chosen, left);
    }
    Ok(tokens)
}

/// A model of native functions, for the meaning of `generate_window`.
struct NativeWindow<S: TermType, P: TermType> {
    step: NativeFunction<S, Function<Token, Pair<S, P>>>,
    choose: NativeFunction<P, Token>,
}

impl<S: TermType, P: TermType> WindowRun for NativeWindow<S, P> {
    type State = S::Value;
    type Scores = P::Value;
    type Error = ReferenceOverflow;

    fn step(
        &mut self,
        state: &S::Value,
        token: TokenId,
    ) -> Result<(S::Value, P::Value), ReferenceOverflow> {
        (self.step)(state.clone())?(token)
    }

    fn choose(&mut self, scores: &P::Value) -> Result<TokenId, ReferenceOverflow> {
        (self.choose)(scores.clone())
    }

    fn place(
        &mut self,
        size: &(Natural, Natural),
        window: &Window,
        token: TokenId,
    ) -> Result<Placed, ReferenceOverflow> {
        Ok(placed(size, window, token))
    }

    fn next(
        &mut self,
        end: Option<TokenId>,
        count: &Natural,
        chosen: TokenId,
    ) -> Result<Option<Natural>, ReferenceOverflow> {
        Ok(next(end, count, chosen))
    }

    fn finish_step(&mut self) {}
}

/// The meaning of `generate_window force step choose empty count end size
/// prompt`: the loop with a rolling window, run natively.
#[expect(clippy::too_many_arguments, reason = "the arguments of the term, in its order")]
#[expect(clippy::needless_pass_by_value, reason = "a native meaning takes its values")]
pub(crate) fn generated_window<S: TermType, P: TermType>(
    (): (),
    step: NativeFunction<S, Function<Token, Pair<S, P>>>,
    choose: NativeFunction<P, Token>,
    empty: S::Value,
    count: Natural,
    end: Option<TokenId>,
    size: (Natural, Natural),
    prompt: Vec<TokenId>,
) -> Result<Vec<TokenId>, ReferenceOverflow> {
    let request = WindowRequest { empty: &empty, count: &count, end, size: &size, prompt: &prompt };
    windowed(&mut NativeWindow::<S, P> { step, choose }, &request)
}

/// The meaning of `generate_tokens force step choose count end state
/// token`: the loop, run natively.
pub(crate) fn generated<S: TermType, P: TermType>(
    (): (),
    step: NativeFunction<S, Function<Token, Pair<S, P>>>,
    choose: NativeFunction<P, Token>,
    count: Natural,
    end: Option<TokenId>,
    mut state: S::Value,
    mut token: TokenId,
) -> Result<Vec<TokenId>, ReferenceOverflow> {
    // A count past a u64 is more rounds than any run makes.
    let rounds = u64::try_from(&count).unwrap_or(u64::MAX);
    let mut tokens = Vec::new();
    for _ in 0..rounds {
        let (next, scores) = step(state)?(token)?;
        let chosen = choose(scores)?;
        tokens.push(chosen);
        if end == Some(chosen) {
            break;
        }
        (state, token) = (next, chosen);
    }
    Ok(tokens)
}

component_group! {
    /// The loop of a language model.
    pub struct Generations {
        family: "control",
        group: "generate",
        names: Naming::Prefixed(&["generate"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `generate_tokens force step choose count end state token`: the
    /// tokens a model of states `S` and scores `P` generates from `state`
    /// and `token`, `count` of them or fewer if the last is `end`.
    tokens<S = Binary, P = Binary> = "generate_tokens"
        : Function2<
            Force<S>,
            Function2<S, Token, Pair<S, P>>,
            Function5<Function<P, Token>, Binary, Optional<Token>, S, Token, List<Token>>,
        >
        => curried(generated::<S, P>),
        checked with checks::runs;

    /// `generate_window_place size place token`: where `token` goes in the
    /// window `place` of `size`, `pair width keep`; see the
    /// [module](self).
    window_place = "generate_window_place"
        : Function3<
            Pair<Binary, Binary>,
            Pair<Binary, List<Token>>,
            Token,
            Pair<Optional<List<Token>>, Pair<Binary, List<Token>>>,
        >
        => curried(|size: (Natural, Natural), window: Window, token: TokenId| {
            placed(&size, &window, token)
        }),
        checked with checks::places;

    /// `generate_window_next end count chosen`: none if `chosen` is `end`,
    /// and otherwise some count after it.
    window_next = "generate_window_next"
        : Function3<Optional<Token>, Binary, Token, Optional<Binary>>
        => curried(|end: Option<TokenId>, count: Natural, chosen: TokenId| {
            next(end, &count, chosen)
        });

    /// `generate_window force step choose empty count end size prompt`:
    /// the tokens a model of states `S` and scores `P` generates after
    /// `prompt` in a rolling window of `size`, `pair width keep`, from the
    /// state `empty`: `count` of them, or fewer if the next would be `end`.
    window<S = Binary, P = Binary> = "generate_window"
        : Function2<
            Force<S>,
            Function2<S, Token, Pair<S, P>>,
            Function<
                Function<P, Token>,
                Function5<S, Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>, List<Token>>,
            >,
        >
        => curried(generated_window::<S, P>),
        checked with checks::windows;
}
