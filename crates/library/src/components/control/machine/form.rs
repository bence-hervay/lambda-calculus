//! The two forms a program of a machine is compiled to.

use lambda_term::option::named_option;
use lambda_term::{TermId, TermStore};

use crate::reference::Specified;
use crate::typed::{List, TermType, Typed};

/// What a program becomes as a term.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Form {
    /// Closures, one for each instruction, each handed the code that runs
    /// the machine from wherever it goes on: nothing is fetched or taken
    /// apart, and a jump goes through a table of the code at each target.
    #[default]
    Threaded,
    /// A list of instructions, data, run by one term that fetches each
    /// instruction and takes it apart.
    Listed,
}

named_option! {
    Form: "form" {
        Threaded => "threaded",
        Listed => "listed",
    }
}

/// How a program of a machine is compiled.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct CompileOptions {
    /// The form of the term.
    pub form: Form,
}

impl CompileOptions {
    /// The threaded form, the cheaper to run.
    pub const DEFAULT: Self = Self { form: Form::Threaded };
}

/// The list of `elements`, as a term and natively.
pub(super) fn list_of<A: TermType>(
    elements: &[Specified<A>],
    store: &mut TermStore,
) -> Specified<List<A>> {
    use crate::encoding::list::{CELL, CONSTRUCTORS, EMPTY};
    let mut list: TermId = CONSTRUCTORS.construct(EMPTY, &[], store);
    for element in elements.iter().rev() {
        list = CONSTRUCTORS.construct(CELL, &[element.term().term(), list], store);
    }
    let values: Result<Vec<A::Value>, _> =
        elements.iter().map(|element| element.reference().cloned()).collect();
    Specified::from_parts(Typed::assume(list), values)
}
