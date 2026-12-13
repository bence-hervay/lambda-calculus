//! How long a held constant stays entered in a staged evaluator's session.

use lambda_term::option::named_option;

/// How long a staged evaluator keeps a held constant, and each of its
/// rows, entered in its session: chosen when the constant is made.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Lifetime {
    /// Entered the first time an application needs it and held for the
    /// session's life, with whatever its applications forced: right for
    /// what every step uses (the components' tables, the rotary table) and
    /// for a model small enough to be held twice, natively and as terms.
    #[default]
    Session,
    /// Encoded into a store of its own, entered and let go for every
    /// application that takes it, so that the session's compaction takes
    /// its nodes back and the library's store never holds them: a model
    /// whose weights do not fit in memory a second time as terms. A step
    /// uses each row of a matrix once, so a single step loses nothing by
    /// it; across steps, every row is encoded and entered again.
    Application,
}

named_option! {
    Lifetime: "lifetime" {
        Session => "session",
        Application => "application",
    }
}

/// How long a value passed to an application stays entered.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Holding {
    /// To the end of the step: a value a native definition passes to many
    /// applications.
    Step,
    /// For the session's life: a held constant, a row of one, an entry of
    /// a kept list.
    Session,
    /// For the application alone.
    Application,
}

impl Holding {
    /// How a row or a whole constant of `lifetime` is held.
    pub(crate) const fn of(lifetime: Lifetime) -> Self {
        match lifetime {
            Lifetime::Session => Self::Session,
            Lifetime::Application => Self::Application,
        }
    }
}
