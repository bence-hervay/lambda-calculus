//! What a loop shows its text on: a sink, its state and its append, and
//! the show a loop is handed, a token's bytes appended to the state.

use std::marker::PhantomData;

use lambda_reduce::SessionError;
use lambda_term::{Importer, TermId, TermStore};

use super::HeldArgument;
use crate::components::text::token::HeldVocabulary;
use crate::encoding::Encoding;
use crate::evaluation::{
    Argument, ArgumentVisitor, Built, Carried, Component, Entered, Entering, Held, HeldName,
    HeldTerm,
};
use crate::library::Library;
use crate::typed::control::Force;
use crate::typed::{Byte, Function2, List, Pair, TermType, Token, Typed};

/// What a loop shows its text on: a state, the text shown so far, and the
/// append that shows more bytes on it, with what the append holds for the
/// whole run, a display's terminal. A display's text writer is a sink
/// whose state is its page; a list of bytes is one whose state is the
/// text itself.
pub trait Sink: 'static {
    /// What the append holds for the whole run, natively: a terminal's
    /// layout.
    type Value: 'static;
    /// The type of its term: a terminal.
    type Held: TermType + 'static;
    /// What is shown so far: a page.
    type State: Encoding;
    /// `append held state bytes`: the state once `bytes` are shown after
    /// what it shows. The state is the last append's result, carried from
    /// it ([`Carried`]): in a staged session, the root of that append if
    /// it was reduced there and is [carried as a
    /// root](crate::evaluation::Component::CARRYING), so that the state is
    /// not entered again at every token.
    type Append: Component<
            Arguments = (Built<Self::Value, Self::Held>, Carried<Self::State>, List<Byte>),
            Result = Self::State,
        >;

    /// The name of the force of the state in the library, which a loop
    /// applies to what is shown after every token, so that it holds the
    /// state as a value and not a chain of appends still to be made.
    const FORCE: &'static str;
}

/// The type of a show: a function from what is shown and a token to what
/// is shown after it, and the force of what is shown.
pub type ShowType<S> = Pair<Function2<S, Token, S>, Force<S>>;

/// How a loop shows its tokens on the sink `K`: every token decoded by a
/// vocabulary and appended to the state, which is then forced, the term
/// of `pair (generate_show (token_decode vocabulary) (append held))
/// force` built once in a library's store and held for the run under a
/// name of its own.
pub struct HeldShow<K: Sink> {
    vocabulary: HeldVocabulary,
    held: HeldTerm<K::Value, K::Held>,
    show: HeldTerm<(), ShowType<K::State>>,
}

impl<K: Sink> HeldShow<K> {
    /// The show of `vocabulary` and the sink's `held` value, held as
    /// `name`: both terms built in `library`'s store, where the show's is
    /// built.
    ///
    /// # Panics
    ///
    /// Panics if the library lacks `generate_show`, `token_decode`, the
    /// sink's append or its force, or if a term was built in another
    /// store.
    pub fn new(
        name: HeldName,
        vocabulary: HeldVocabulary,
        held: HeldTerm<K::Value, K::Held>,
        library: &mut Library,
    ) -> Self {
        let definition = |library: &Library, name: &str| {
            library.lookup(name).unwrap_or_else(|| panic!("the library has no `{name}`"))
        };
        let show = definition(library, "generate_show");
        let decode = definition(library, "token_decode");
        let append = definition(library, K::Append::NAME);
        let force = definition(library, K::FORCE);
        let pair = definition(library, "pair");
        let store = library.store_mut();
        let decode = store.app(decode, vocabulary.term(store).term());
        let append = store.app(append, held.term(store).term());
        let show = store.app_many(show, [decode, append]);
        let term = store.app_many(pair, [show, force]);
        let show = HeldTerm::new(Held::new(name, ()), Typed::assume(term), store);
        Self { vocabulary, held, show }
    }

    /// The vocabulary that decodes the tokens.
    #[must_use]
    pub const fn vocabulary(&self) -> &HeldVocabulary {
        &self.vocabulary
    }

    /// What the sink's append holds.
    #[must_use]
    pub const fn held(&self) -> &HeldTerm<K::Value, K::Held> {
        &self.held
    }

    /// The show as a held term: what a journal records a loop to be passed.
    #[must_use]
    pub const fn show(&self) -> &HeldTerm<(), ShowType<K::State>> {
        &self.show
    }

    /// The show's term copied into `store` from `library`'s, where it was
    /// built: what a journal rebuilds the show with.
    ///
    /// # Panics
    ///
    /// Panics if the show was built in another library's store.
    pub fn term_in(&self, library: &Library, store: &mut TermStore) -> TermId {
        let term = self.show.term(library.store()).term();
        Importer::new().import(library.store(), term, store)
    }
}

/// A [`HeldShow`] passed to a loop: its term held for the session, as a
/// [`Built`] term is, and recorded by a journal as one, under the show's
/// name. The native definition receives the show, and applies the
/// decoding and the append through its evaluator.
pub struct Showing<K>(PhantomData<K>);

impl<K: Sink> Argument for Showing<K> {
    type Passed<'a> = &'a HeldShow<K>;

    fn encode(passed: &Self::Passed<'_>, library: &mut Library) -> TermId {
        <Built<(), ShowType<K::State>> as Argument>::encode(&&passed.show, library)
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        <Built<(), ShowType<K::State>> as Argument>::enter(&&passed.show, entering)
    }

    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
        visitor.built::<(), ShowType<K::State>>(&passed.show);
    }
}

impl<K: Sink> HeldArgument for Showing<K> {
    fn again<'b>(passed: &'b &HeldShow<K>) -> &'b HeldShow<K> {
        passed
    }
}
