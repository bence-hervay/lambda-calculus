//! Suspended computations and their values.

use std::num::NonZeroU32;

use lambda_term::{Depth, Level, TermId};

use super::list::{Environment, ListId, Spine};
use crate::machine::code::{CodeId, FreeVariables};

/// Handle to a thunk on the heap.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ThunkId(NonZeroU32);

impl ThunkId {
    /// The thunk that a binding no code can look up any more is bound to.
    pub(super) const HOLE: Self = Self(NonZeroU32::MIN);

    pub(super) fn new(position: usize) -> Self {
        let raw = u32::try_from(position).ok().and_then(NonZeroU32::new);
        Self(raw.expect("heap holds between 1 and 2^32 - 1 thunks"))
    }

    pub(crate) const fn position(self) -> usize {
        self.0.get() as usize
    }

    pub(super) const fn to_raw(self) -> u32 {
        self.0.get()
    }

    /// Rebuilds a handle from a raw word; zero means "no thunk".
    pub(super) const fn from_raw(raw: u32) -> Option<Self> {
        match NonZeroU32::new(raw) {
            Some(raw) => Some(Self(raw)),
            None => None,
        }
    }
}

/// A term evaluated as far as its head: a weak head normal form.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Value {
    /// An abstraction together with the bindings of its free variables.
    Closure { body: CodeId, environment: Environment },
    /// A variable that will never be replaced, applied to arguments that
    /// therefore cannot be consumed. Arises only when reducing under binders.
    Neutral { level: Level, spine: Spine },
}

/// What a thunk currently holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ThunkState {
    /// Code that has not been run, and the environment to run it in.
    Delayed { code: CodeId, environment: Environment },
    /// The result of running it.
    Evaluated(Value),
}

/// What a thunk holds, indirections included.
pub(super) enum Contents {
    /// A state of its own.
    State(ThunkState),
    /// Whatever the other thunk holds.
    Indirection(ThunkId),
}

/// What a walk over the heap follows from a thunk.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Walked {
    /// Code, and the environment it runs in or would have run in.
    Code { code: CodeId, list: ListId },
    /// The list of a neutral value's arguments.
    List(ListId),
    /// The thunk an indirection defers to.
    Thunk(ThunkId),
    /// Nothing: the thunk is being evaluated, is the hole or fills a slot.
    Nothing,
}

/// What a collection follows from a thunk it has copied.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Traced {
    /// Code, in an environment of which it uses these bindings: those of a
    /// delayed computation, or of a closure's body outside its binder, and
    /// the binders the code lies inside of beyond those of its environment:
    /// one for a closure's body.
    Code { code: CodeId, environment: ListId, uses: FreeVariables, binders: u32 },
    /// A spine, every argument of which is needed.
    Spine(ListId),
    /// Nothing: the thunk is being evaluated, or is the hole.
    Nothing,
}

/// A thunk in eight bytes.
///
/// `tagged` holds a three-bit tag and, above it, a code position or a level.
/// `link` holds the environment or spine, or for an indirection the thunk it
/// points to.
///
/// The full normal form of a thunk, once it has been read back, is not kept
/// here but in a [`NormalForm`] beside the thunks. Most thunks never get
/// one, and those that do get it at the end; while a term is evaluated,
/// twice as many thunks then fit in the processor's cache and the collector
/// moves half as much.
#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct Thunk {
    tagged: u32,
    link: u32,
}

/// The full normal form of a thunk and the depth at which it was read back,
/// or the fact that it has not been read back yet.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct NormalForm {
    term: Option<TermId>,
    depth: Depth,
}

impl NormalForm {
    /// What a thunk has before it is read back.
    pub(super) const UNKNOWN: Self = Self { term: None, depth: Depth::ZERO };

    pub(super) const fn new(depth: Depth, term: TermId) -> Self {
        Self { term: Some(term), depth }
    }

    /// The depth the thunk was read back at and the term that gave.
    pub(super) fn get(self) -> Option<(Depth, TermId)> {
        Some((self.depth, self.term?))
    }

    pub(super) const fn is_known(self) -> bool {
        self.term.is_some()
    }
}

/// The number of low bits of `tagged` taken by the tag.
pub(crate) const TAG_BITS: u32 = 3;
const TAG_MASK: u32 = (1 << TAG_BITS) - 1;
const TAG_DELAYED: u32 = 0;
const TAG_CLOSURE: u32 = 1;
const TAG_NEUTRAL: u32 = 2;
/// The thunk's value is whatever another thunk's value is.
const TAG_INDIRECTION: u32 = 3;
/// Left behind by the collector where a thunk used to be.
const TAG_FORWARDED: u32 = 4;
/// The thunk is being evaluated: what it stands for is the work in progress
/// above its update on the stack, and until the update it holds nothing.
const TAG_EVALUATING: u32 = 5;
/// What a binding is bound to once no code can look it up: see
/// [`ThunkId::HOLE`].
const TAG_HOLE: u32 = 6;

impl Thunk {
    /// Fills slot zero of the heap, which no handle refers to.
    pub(super) const UNUSED: Self = Self { tagged: TAG_FORWARDED, link: 0 };

    /// A thunk being evaluated. It refers to no code and to the empty list,
    /// so that the collector keeps nothing for it.
    pub(super) const EVALUATING: Self = Self { tagged: TAG_EVALUATING, link: 0 };

    /// The thunk at [`ThunkId::HOLE`]. It refers to nothing, and nothing
    /// ever reads it.
    pub(super) const HOLE: Self = Self { tagged: TAG_HOLE, link: 0 };

    pub(super) fn new(state: ThunkState) -> Self {
        let (tagged, link) = pack(state);
        Self { tagged, link }
    }

    /// The thunk this one defers to, if it is an indirection.
    pub(super) fn indirection(self) -> Option<ThunkId> {
        if self.tagged & TAG_MASK == TAG_INDIRECTION { ThunkId::from_raw(self.link) } else { None }
    }

    /// What the thunk holds: its state, or the thunk it defers to, from one
    /// read of the thunk.
    ///
    /// The indirection is tested on its own first: decoding all four tags
    /// in one `match` becomes a jump table, and the indirect jump costs
    /// more than the test.
    #[inline]
    pub(super) fn contents(self) -> Contents {
        if self.tagged & TAG_MASK == TAG_INDIRECTION {
            match ThunkId::from_raw(self.link) {
                Some(target) => Contents::Indirection(target),
                None => unreachable!("an indirection points at a thunk"),
            }
        } else {
            Contents::State(self.state())
        }
    }

    /// Makes this thunk defer to `target` from now on.
    pub(super) fn redirect(&mut self, target: ThunkId) {
        *self = Self { tagged: TAG_INDIRECTION, link: target.to_raw() };
    }

    /// The state of a thunk that is not an indirection.
    pub(super) fn state(self) -> ThunkState {
        let payload = self.tagged >> TAG_BITS;
        let list = ListId::from_raw(self.link);
        match self.tagged & TAG_MASK {
            TAG_DELAYED => ThunkState::Delayed {
                code: CodeId::from_raw(payload),
                environment: Environment::from_list(list),
            },
            TAG_CLOSURE => ThunkState::Evaluated(Value::Closure {
                body: CodeId::from_raw(payload),
                environment: Environment::from_list(list),
            }),
            TAG_NEUTRAL => ThunkState::Evaluated(Value::Neutral {
                level: Level::new(payload),
                spine: Spine::from_list(list),
            }),
            _ => unreachable!(
                "indirections are resolved, a thunk being evaluated is read from its update, \
                 no code looks up a hole, and forwarding ends with collection"
            ),
        }
    }

    /// Replaces the state.
    pub(super) fn set_state(&mut self, state: ThunkState) {
        (self.tagged, self.link) = pack(state);
    }

    /// What a collection follows from this thunk, which it has copied, given
    /// the free variables of every piece of code.
    #[inline(always)]
    pub(super) fn traced(self, free_variables: impl FnOnce(CodeId) -> FreeVariables) -> Traced {
        // A collection asks this of every thunk it copies, so the tags are
        // tested one by one, the commonest first, rather than through a
        // table of jumps.
        let tag = self.tagged & TAG_MASK;
        let list = ListId::from_raw(self.link);
        if tag == TAG_NEUTRAL {
            Traced::Spine(list)
        } else if tag == TAG_DELAYED || tag == TAG_CLOSURE {
            let code = CodeId::from_raw(self.tagged >> TAG_BITS);
            let free = free_variables(code);
            let closure = tag == TAG_CLOSURE;
            let uses = if closure { free.under_binder() } else { free };
            Traced::Code { code, environment: list, uses, binders: u32::from(closure) }
        } else {
            debug_assert!(
                tag == TAG_EVALUATING || tag == TAG_HOLE,
                "indirections and forwarding markers are never copied"
            );
            Traced::Nothing
        }
    }

    /// Points the thunk's list reference at the list's new place.
    pub(super) fn set_list(&mut self, list: ListId) {
        self.link = list.to_raw();
    }

    /// What a walk over the heap follows from this thunk, whatever it is.
    pub(super) fn walked(self) -> Walked {
        let tag = self.tagged & TAG_MASK;
        let list = ListId::from_raw(self.link);
        if tag == TAG_DELAYED || tag == TAG_CLOSURE {
            Walked::Code { code: CodeId::from_raw(self.tagged >> TAG_BITS), list }
        } else if tag == TAG_NEUTRAL {
            Walked::List(list)
        } else if let Some(target) = self.indirection() {
            Walked::Thunk(target)
        } else {
            Walked::Nothing
        }
    }

    /// Points a delayed thunk or a closure at code that stands where its
    /// code stood, in a program that has been compacted; any other thunk
    /// refers to no code and is left as it is.
    pub(super) fn renumber_code(&mut self, renumber: impl FnOnce(CodeId) -> CodeId) {
        let tag = self.tagged & TAG_MASK;
        if tag == TAG_DELAYED || tag == TAG_CLOSURE {
            let code = renumber(CodeId::from_raw(self.tagged >> TAG_BITS));
            self.tagged = (code.to_raw() << TAG_BITS) | tag;
        }
    }

    /// Where the collector moved this thunk, if it already has.
    pub(super) fn forwarded(self) -> Option<ThunkId> {
        if self.tagged & TAG_MASK == TAG_FORWARDED { ThunkId::from_raw(self.link) } else { None }
    }

    /// The marker the collector leaves behind after moving a thunk.
    pub(super) fn forward_to(destination: ThunkId) -> Self {
        Self { tagged: TAG_FORWARDED, link: destination.to_raw() }
    }
}

fn pack(state: ThunkState) -> (u32, u32) {
    match state {
        ThunkState::Delayed { code, environment } => {
            ((code.to_raw() << TAG_BITS) | TAG_DELAYED, environment.list().to_raw())
        }
        ThunkState::Evaluated(Value::Closure { body, environment }) => {
            ((body.to_raw() << TAG_BITS) | TAG_CLOSURE, environment.list().to_raw())
        }
        ThunkState::Evaluated(Value::Neutral { level, spine }) => {
            // The machine checks its capacity where it makes a level, and
            // reports a term that needs more: see `Capacity`.
            debug_assert!(level.get() < CodeId::LIMIT, "more than 2^29 nested binders");
            ((level.get() << TAG_BITS) | TAG_NEUTRAL, spine.list().to_raw())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thunk_and_a_normal_form_are_eight_bytes_each() {
        assert_eq!(size_of::<Thunk>(), 8);
        assert_eq!(size_of::<NormalForm>(), 8);
        assert_eq!(size_of::<Option<ThunkId>>(), 4);
    }

    #[test]
    fn a_normal_form_is_unknown_until_it_is_given() {
        assert_eq!(NormalForm::UNKNOWN.get(), None);
        assert!(!NormalForm::UNKNOWN.is_known());
        let term = TermId::from_raw(NonZeroU32::new(9).unwrap());
        let known = NormalForm::new(Depth::new(4), term);
        assert_eq!(known.get(), Some((Depth::new(4), term)));
        assert!(known.is_known());
        // Depth zero is a depth like any other, not the mark of "unknown".
        let at_the_root = NormalForm::new(Depth::ZERO, term);
        assert_eq!(at_the_root.get(), Some((Depth::ZERO, term)));
        assert_ne!(at_the_root, NormalForm::UNKNOWN);
    }

    #[test]
    fn every_state_survives_packing() {
        let environment = Environment::from_list(ListId::from_raw(77));
        let spine = Spine::from_list(ListId::from_raw(5));
        let last_code = CodeId::from_raw(CodeId::LIMIT - 1);
        for state in [
            ThunkState::Delayed { code: CodeId::from_raw(0), environment: Environment::EMPTY },
            ThunkState::Delayed { code: last_code, environment },
            ThunkState::Evaluated(Value::Closure { body: last_code, environment }),
            ThunkState::Evaluated(Value::Neutral { level: Level::new(0), spine: Spine::EMPTY }),
            ThunkState::Evaluated(Value::Neutral { level: Level::new(CodeId::LIMIT - 1), spine }),
        ] {
            let thunk = Thunk::new(state);
            assert_eq!(thunk.state(), state);
            assert_eq!(thunk.forwarded(), None);
        }
    }

    #[test]
    fn an_indirection_remembers_its_target_and_nothing_else() {
        let mut thunk = Thunk::new(ThunkState::Delayed {
            code: CodeId::from_raw(3),
            environment: Environment::EMPTY,
        });
        assert_eq!(thunk.indirection(), None);
        thunk.redirect(ThunkId::new(12));
        assert_eq!(thunk.indirection(), Some(ThunkId::new(12)));
        assert_eq!(thunk.forwarded(), None);
    }

    #[test]
    fn a_thunk_being_evaluated_refers_to_nothing() {
        let thunk = Thunk::EVALUATING;
        assert_eq!(thunk.traced(|_| unreachable!()), Traced::Nothing);
        assert_eq!(thunk.indirection(), None);
        assert_eq!(thunk.forwarded(), None);
    }

    #[test]
    fn a_collection_follows_what_a_thunk_uses_of_its_list() {
        let used = FreeVariables::variable(lambda_term::Index::new(2));
        let code = CodeId::from_raw(0);
        let list = ListId::from_raw(7);
        let environment = Environment::from_list(list);
        let delayed = Thunk::new(ThunkState::Delayed { code, environment });
        assert_eq!(
            delayed.traced(|_| used),
            Traced::Code { code, environment: list, uses: used, binders: 0 }
        );
        let closure = Thunk::new(ThunkState::Evaluated(Value::Closure { body: code, environment }));
        let outside = FreeVariables::variable(lambda_term::Index::new(1));
        assert_eq!(
            closure.traced(|_| used),
            Traced::Code { code, environment: list, uses: outside, binders: 1 }
        );
        let spine = Spine::from_list(list);
        let neutral =
            Thunk::new(ThunkState::Evaluated(Value::Neutral { level: Level::new(3), spine }));
        assert_eq!(neutral.traced(|_| used), Traced::Spine(list));
        assert_eq!(Thunk::HOLE.traced(|_| used), Traced::Nothing);
    }

    #[test]
    fn forwarding_markers_carry_the_destination() {
        let destination = ThunkId::new(42);
        assert_eq!(Thunk::forward_to(destination).forwarded(), Some(destination));
        assert_eq!(Thunk::UNUSED.forwarded(), None);
    }
}
