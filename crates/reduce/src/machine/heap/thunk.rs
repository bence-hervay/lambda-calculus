//! Suspended computations and their values.

use std::num::NonZeroU32;

use lambda_term::{Depth, Level, TermId};

use super::list::{Environment, ListId, Spine};
use crate::machine::code::CodeId;

/// Handle to a thunk on the heap.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ThunkId(NonZeroU32);

impl ThunkId {
    pub(super) fn new(position: usize) -> Self {
        let raw = u32::try_from(position).ok().and_then(NonZeroU32::new);
        Self(raw.expect("heap holds between 1 and 2^32 - 1 thunks"))
    }

    pub(super) const fn position(self) -> usize {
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

/// A thunk in sixteen bytes.
///
/// `tagged` holds a three-bit tag and, above it, a code position or a level.
/// `link` holds the environment or spine, or for an indirection the thunk it
/// points to. The last two words cache the thunk's full normal form, once it
/// has been read back, and the depth at which that was done.
#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct Thunk {
    tagged: u32,
    link: u32,
    normal_form: u32,
    normal_depth: u32,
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

impl Thunk {
    /// Fills slot zero of the heap, which no handle refers to.
    pub(super) const UNUSED: Self =
        Self { tagged: TAG_FORWARDED, link: 0, normal_form: 0, normal_depth: 0 };

    pub(super) fn new(state: ThunkState) -> Self {
        let (tagged, link) = pack(state);
        Self { tagged, link, normal_form: 0, normal_depth: 0 }
    }

    /// The thunk this one defers to, if it is an indirection.
    pub(super) fn indirection(self) -> Option<ThunkId> {
        if self.tagged & TAG_MASK == TAG_INDIRECTION { ThunkId::from_raw(self.link) } else { None }
    }

    /// Makes this thunk defer to `target` from now on.
    pub(super) fn redirect(&mut self, target: ThunkId) {
        *self = Self { tagged: TAG_INDIRECTION, link: target.to_raw(), ..*self };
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
            _ => unreachable!("indirections are resolved and forwarding ends with collection"),
        }
    }

    /// Replaces the state, keeping any cached normal form.
    pub(super) fn set_state(&mut self, state: ThunkState) {
        (self.tagged, self.link) = pack(state);
    }

    pub(super) fn normal_form(self) -> Option<(Depth, TermId)> {
        let term = TermId::from_raw(NonZeroU32::new(self.normal_form)?);
        Some((Depth::new(self.normal_depth), term))
    }

    pub(super) fn set_normal_form(&mut self, depth: Depth, term: TermId) {
        self.normal_form = term.to_raw().get();
        self.normal_depth = depth.get();
    }

    /// The code this thunk will run or, for a closure, can run. Neutral
    /// values and indirections refer to no code.
    pub(super) fn code(self) -> Option<CodeId> {
        match self.tagged & TAG_MASK {
            TAG_DELAYED | TAG_CLOSURE => Some(CodeId::from_raw(self.tagged >> TAG_BITS)),
            _ => None,
        }
    }

    /// The environment or spine this thunk refers to. An indirection refers
    /// to a thunk instead and has none.
    pub(super) fn list(self) -> Option<ListId> {
        match self.indirection() {
            Some(_) => None,
            None => Some(ListId::from_raw(self.link)),
        }
    }

    /// Points the thunk's list reference at the list's new place.
    pub(super) fn set_list(&mut self, list: ListId) {
        self.link = list.to_raw();
    }

    /// Where the collector moved this thunk, if it already has.
    pub(super) fn forwarded(self) -> Option<ThunkId> {
        if self.tagged & TAG_MASK == TAG_FORWARDED { ThunkId::from_raw(self.link) } else { None }
    }

    /// The marker the collector leaves behind after moving a thunk.
    pub(super) fn forward_to(destination: ThunkId) -> Self {
        Self { tagged: TAG_FORWARDED, link: destination.to_raw(), normal_form: 0, normal_depth: 0 }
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
            assert!(level.get() < CodeId::LIMIT, "more than 2^29 nested binders");
            ((level.get() << TAG_BITS) | TAG_NEUTRAL, spine.list().to_raw())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thunk_is_sixteen_bytes() {
        assert_eq!(size_of::<Thunk>(), 16);
        assert_eq!(size_of::<Option<ThunkId>>(), 4);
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
            assert_eq!(thunk.normal_form(), None);
        }
    }

    #[test]
    fn updating_the_state_keeps_the_cached_normal_form() {
        let term = TermId::from_raw(NonZeroU32::new(9).unwrap());
        let mut thunk = Thunk::new(ThunkState::Delayed {
            code: CodeId::from_raw(3),
            environment: Environment::EMPTY,
        });
        thunk.set_normal_form(Depth::new(4), term);
        let value = Value::Neutral { level: Level::new(1), spine: Spine::EMPTY };
        thunk.set_state(ThunkState::Evaluated(value));
        assert_eq!(thunk.state(), ThunkState::Evaluated(value));
        assert_eq!(thunk.normal_form(), Some((Depth::new(4), term)));
    }

    #[test]
    fn an_indirection_remembers_its_target_and_nothing_else_changes() {
        let term = TermId::from_raw(NonZeroU32::new(9).unwrap());
        let mut thunk = Thunk::new(ThunkState::Delayed {
            code: CodeId::from_raw(3),
            environment: Environment::EMPTY,
        });
        assert_eq!(thunk.indirection(), None);
        thunk.set_normal_form(Depth::new(1), term);
        thunk.redirect(ThunkId::new(12));
        assert_eq!(thunk.indirection(), Some(ThunkId::new(12)));
        assert_eq!(thunk.forwarded(), None);
        assert!(
            matches!(thunk.reference(), Reference::Thunk(target) if target == ThunkId::new(12))
        );
    }

    #[test]
    fn forwarding_markers_carry_the_destination() {
        let destination = ThunkId::new(42);
        assert_eq!(Thunk::forward_to(destination).forwarded(), Some(destination));
        assert_eq!(Thunk::UNUSED.forwarded(), None);
    }
}
