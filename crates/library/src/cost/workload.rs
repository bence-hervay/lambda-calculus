//! The same computation in both numeral systems.

use std::fmt;
use std::str::FromStr;

use lambda_term::{TermId, TermStore};

use crate::components::Components;
use crate::encoding::Encoding;
use crate::library::Library;
use crate::typed::{Function, Function2, List, Typed};

/// One of the two ways this crate writes natural numbers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Numerals {
    /// Church numerals: unary, as large as the number.
    Church,
    /// Binary numerals: as large as the logarithm of the number.
    Binary,
}

/// A computation on one number `n` that exists for both kinds of numeral.
///
/// The operations with two arguments are measured on equal arguments.
/// That makes a workload a function of a single number, and it is the
/// expensive case for a comparison, which then has to look at everything.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Operation {
    /// `n + 1`. Hardest in binary when `n` is all ones.
    Successor,
    /// `n - 1`. Hardest in binary when `n` is a power of two.
    Predecessor,
    /// `n + n`.
    Add,
    /// `n × n`.
    Multiply,
    /// The three-way comparison of `n` with `n`.
    Compare,
    /// Whether `n` equals `n`.
    Equal,
    /// `n!`.
    Factorial,
    /// The dot product of the vector `[n, n, n, n]` with itself.
    DotProduct,
}

impl Numerals {
    /// Both kinds of numeral.
    pub const ALL: [Self; 2] = [Self::Church, Self::Binary];

    /// The name of the kind, in lower case: what [`FromStr`] reads and
    /// `Display` writes.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Church => "church",
            Self::Binary => "binary",
        }
    }
}

impl Operation {
    /// Every operation, in the order of the cost table.
    pub const ALL: [Self; 8] = [
        Self::Successor,
        Self::Predecessor,
        Self::Add,
        Self::Multiply,
        Self::Compare,
        Self::Equal,
        Self::Factorial,
        Self::DotProduct,
    ];

    /// The name of the operation, in lower case: what [`FromStr`] reads and
    /// `Display` writes.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Successor => "successor",
            Self::Predecessor => "predecessor",
            Self::Add => "add",
            Self::Multiply => "multiply",
            Self::Compare => "compare",
            Self::Equal => "equal",
            Self::Factorial => "factorial",
            Self::DotProduct => "dot-product",
        }
    }

    /// The length of the vectors of [`Operation::DotProduct`].
    pub const VECTOR_LENGTH: usize = 4;

    /// What the operation computes, as a formula in `n`.
    #[must_use]
    pub const fn formula(self) -> &'static str {
        match self {
            Self::Successor => "n + 1",
            Self::Predecessor => "n - 1",
            Self::Add => "n + n",
            Self::Multiply => "n × n",
            Self::Compare => "compare n n",
            Self::Equal => "n = n",
            Self::Factorial => "n!",
            Self::DotProduct => "[n n n n] · [n n n n]",
        }
    }

    /// Builds the term that performs the operation on `number`, written in
    /// the given numerals and applied to the matching component.
    ///
    /// The term is closed and has a normal form; nothing is reduced here.
    pub fn term(
        self,
        numerals: Numerals,
        number: u64,
        library: &mut Library,
        components: &Components,
    ) -> TermId {
        let store = library.store_mut();
        let church = &components.church;
        let binary = &components.binary;
        let composites = &components.composites;
        match (self, numerals) {
            (Self::Successor, Numerals::Church) => once(store, church.successor().term(), number),
            (Self::Successor, Numerals::Binary) => once(store, binary.successor().term(), number),
            (Self::Predecessor, Numerals::Church) => {
                once(store, church.predecessor().term(), number)
            }
            (Self::Predecessor, Numerals::Binary) => {
                once(store, binary.predecessor().term(), number)
            }
            (Self::Add, Numerals::Church) => twice(store, church.add().term(), number),
            (Self::Add, Numerals::Binary) => twice(store, binary.add().term(), number),
            (Self::Multiply, Numerals::Church) => twice(store, church.multiply().term(), number),
            (Self::Multiply, Numerals::Binary) => twice(store, binary.multiply().term(), number),
            (Self::Compare, Numerals::Church) => twice(store, church.compare().term(), number),
            (Self::Compare, Numerals::Binary) => twice(store, binary.compare().term(), number),
            (Self::Equal, Numerals::Church) => twice(store, church.equal().term(), number),
            (Self::Equal, Numerals::Binary) => twice(store, binary.equal().term(), number),
            (Self::Factorial, Numerals::Church) => {
                once(store, composites.church_factorial().term(), number)
            }
            (Self::Factorial, Numerals::Binary) => {
                once(store, composites.binary_factorial().term(), number)
            }
            (Self::DotProduct, Numerals::Church) => {
                on_vectors(store, composites.church_dot_product().term(), number)
            }
            (Self::DotProduct, Numerals::Binary) => {
                on_vectors(store, composites.binary_dot_product().term(), number)
            }
        }
    }
}

/// `function number`, with the number written in the numerals `T`.
fn once<T: Encoding<Value = u64>, R>(
    store: &mut TermStore,
    function: Typed<Function<T, R>>,
    number: u64,
) -> TermId {
    let number = T::encode(&number, store);
    function.apply(number, store).term()
}

/// `function number number`, with the number written in the numerals `T`.
fn twice<T: Encoding<Value = u64>, R>(
    store: &mut TermStore,
    function: Typed<Function2<T, T, R>>,
    number: u64,
) -> TermId {
    let number = T::encode(&number, store);
    function.apply(number, store).apply(number, store).term()
}

/// `function vector vector`, where the vector repeats the number
/// [`Operation::VECTOR_LENGTH`] times.
fn on_vectors<T: Encoding<Value = u64>, R>(
    store: &mut TermStore,
    function: Typed<Function2<List<T>, List<T>, R>>,
    number: u64,
) -> TermId {
    let vector = <List<T>>::encode(&vec![number; Operation::VECTOR_LENGTH], store);
    function.apply(vector, store).apply(vector, store).term()
}

impl fmt::Display for Numerals {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl fmt::Display for Operation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// A name that is not the name of any alternative of an enumeration.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UnknownName {
    /// What the name was supposed to name: `"operation"`.
    pub kind: &'static str,
    /// The name that was given.
    pub name: String,
    /// The names that exist.
    pub known: Vec<&'static str>,
}

impl FromStr for Numerals {
    type Err = UnknownName;

    fn from_str(name: &str) -> Result<Self, UnknownName> {
        Self::ALL.into_iter().find(|numerals| numerals.name() == name).ok_or_else(|| UnknownName {
            kind: "kind of numeral",
            name: name.to_owned(),
            known: Self::ALL.map(Self::name).to_vec(),
        })
    }
}

impl FromStr for Operation {
    type Err = UnknownName;

    fn from_str(name: &str) -> Result<Self, UnknownName> {
        Self::ALL.into_iter().find(|operation| operation.name() == name).ok_or_else(|| {
            UnknownName {
                kind: "operation",
                name: name.to_owned(),
                known: Self::ALL.map(Self::name).to_vec(),
            }
        })
    }
}

impl fmt::Display for UnknownName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "there is no {} called `{}`; the names are {}",
            self.kind,
            self.name,
            self.known.join(", ")
        )
    }
}

impl std::error::Error for UnknownName {}
