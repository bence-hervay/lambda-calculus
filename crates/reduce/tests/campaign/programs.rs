//! The library's linked components applied to small encoded arguments:
//! where real programs live.
//!
//! [`LINKED_COMPONENTS`], `corpus/library/linked-components.tsv`, holds
//! every component of the standard library with its type and its linked
//! term, as the command writes them, if that term is at most
//! `LARGEST_TERM` bytes long. A test of `lambda-cli` fails when the
//! library has changed them; the file is then written again by
//!
//! ```sh
//! cargo build --release -p lambda-cli
//! L=target/release/lambda
//! $L library list | awk -F '  +' 'NR > 1 { print $2 "\t" $3 }' |
//!   while IFS="$(printf '\t')" read -r name type; do
//!     printf '%s\t%s\t%s\n' "$name" "$type" "$($L library show --linked "$name")"
//!   done | LC_ALL=C awk -F '\t' 'length($3) <= 16384' > corpus/library/linked-components.tsv
//! ```
//!
//! A program is one component applied to as many arguments as its type
//! takes. Each argument is a value of the type asked for, written in the
//! library's encoding, or, while the budget lasts, another component
//! applied to arguments of its own whose result has that type. Type
//! variables are fixed by unification as the arguments are chosen; a
//! function is another component, partly applied, or a constant function;
//! and where nothing fits, the identity stands in.

use std::collections::HashMap;
use std::sync::OnceLock;

use lambda_corpus::library::LINKED_COMPONENTS;
use lambda_syntax::named::{self, ParseOptions};
use lambda_term::{Index, TermId, TermStore};

use super::choices::Choices;
use super::types::{self, Signature, Substitution, Type};

/// The most arguments generated for one program, nested ones included.
const WORK: u32 = 16;

/// The largest type an argument is generated for. Unification can bind
/// variables to types that hold variables, and so make a type written
/// with a few nodes stand for exponentially many.
const TYPE_NODES: usize = 256;

/// One component of the library.
pub struct Component {
    /// Its name.
    pub name: String,
    /// Its type.
    pub signature: Signature,
    /// Its linked term, in the store of the [`Library`].
    pub term: TermId,
}

/// Every component, in a store that every program starts from.
pub struct Library {
    /// Holds every component.
    pub store: TermStore,
    /// The components in the order of the file.
    pub components: Vec<Component>,
    /// The term of each component by name, for reading programs back.
    pub names: HashMap<String, TermId>,
}

/// The library, read once for the whole test binary.
pub fn library() -> &'static Library {
    static LIBRARY: OnceLock<Library> = OnceLock::new();
    LIBRARY.get_or_init(|| {
        let mut store = TermStore::new();
        let mut components = Vec::new();
        let mut names = HashMap::new();
        for line in LINKED_COMPONENTS.lines() {
            let mut fields = line.split('\t');
            let (Some(name), Some(written_type), Some(text), None) =
                (fields.next(), fields.next(), fields.next(), fields.next())
            else {
                panic!("a line of the components is a name, a type and a term: {line}");
            };
            let term = named::parse(text, &mut store)
                .unwrap_or_else(|error| panic!("the term of {name} does not parse: {error}"));
            names.insert(name.to_owned(), term);
            let signature = types::parse(written_type);
            components.push(Component { name: name.to_owned(), signature, term });
        }
        Library { store, components, names }
    })
}

/// A program and how it is written with the names of the components.
pub struct Program {
    /// A copy of the library's store that holds the program.
    pub store: TermStore,
    /// The program.
    pub term: TermId,
    /// The program in named text, with the components by name: what
    /// [`read`] reads.
    pub text: String,
}

/// Decodes a program from `bytes`.
pub fn program(bytes: &[u8]) -> Program {
    let library = library();
    let mut generator = Generator {
        library,
        store: library.store.clone(),
        substitution: Substitution::default(),
        choices: Choices::new(bytes),
        work: 0,
    };
    let component = &library.components[generator.choices.below(library.components.len())];
    let budget = generator.choices.below(2) as u32;
    let (arguments, _) =
        generator.substitution.instantiate(&component.signature).arguments_and_result();
    let mut term = component.term;
    let mut text = component.name.clone();
    for argument in arguments {
        let (value, written) = generator.generate(&argument, budget);
        term = generator.store.app(term, value);
        text = format!("{text} {}", parenthesised(&written));
    }
    Program { store: generator.store, term, text }
}

/// Reads a program written with the names of the components, into a copy
/// of the library's store.
pub fn read(text: &str) -> (TermStore, TermId) {
    let library = library();
    let mut store = library.store.clone();
    let options = ParseOptions { definitions: &library.names, ..ParseOptions::default() };
    let term = named::parse_with(text, &mut store, options)
        .unwrap_or_else(|error| panic!("{text} does not parse: {error}"));
    (store, term)
}

fn parenthesised(text: &str) -> String {
    if text.contains(' ') { format!("({text})") } else { text.to_owned() }
}

/// What a type variable that nothing fixed becomes.
fn bases() -> [Type; 9] {
    let data = |name: &str| Type::data(name, []);
    [
        data("Boolean"),
        data("Church"),
        data("Binary"),
        data("Signed"),
        data("Unary"),
        data("Comparison"),
        Type::data("List", [data("Binary")]),
        Type::data("Pair", [data("Binary"), data("Boolean")]),
        Type::data("Optional", [data("Church")]),
    ]
}

struct Generator<'bytes> {
    library: &'static Library,
    store: TermStore,
    substitution: Substitution,
    choices: Choices<'bytes>,
    /// Arguments generated so far.
    work: u32,
}

impl Generator<'_> {
    /// A closed term of type `target`, and its text. With `budget` left it
    /// may be a component applied to arguments of a budget one smaller.
    fn generate(&mut self, target: &Type, budget: u32) -> (TermId, String) {
        self.work += 1;
        if self.work > WORK {
            return self.identity();
        }
        if !self.substitution.is_within(target, TYPE_NODES) {
            return self.identity();
        }
        let target = self.substitution.resolve(target);
        if let Type::Variable(variable) = target {
            let bases = bases();
            let base = bases[self.choices.below(bases.len())].clone();
            self.substitution.bind(variable, base.clone());
            return self.generate(&base, budget);
        }
        let encodable = is_encodable(&target);
        if budget > 0
            && (!encodable || self.choices.below(4) == 0)
            && let Some(applied) = self.apply_component(&target, budget - 1)
        {
            return applied;
        }
        if encodable {
            return self.encode(&target);
        }
        if let Type::Function(_, result) = &target {
            if budget == 0
                && let Some(applied) = self.apply_component(&target, 0)
            {
                return applied;
            }
            let (body, text) = self.generate(result, budget);
            return (self.store.abs(body), format!("λunused. {text}"));
        }
        self.apply_component(&target, 0).unwrap_or_else(|| self.identity())
    }

    /// A component applied to as many arguments as leave a result of type
    /// `target`, if some component has such a result.
    fn apply_component(&mut self, target: &Type, budget: u32) -> Option<(TermId, String)> {
        let mut candidates = Vec::new();
        for (position, component) in self.library.components.iter().enumerate() {
            let mark = self.substitution.mark();
            let (arguments, result) =
                self.substitution.instantiate(&component.signature).arguments_and_result();
            for taken in 0..=arguments.len() {
                let remaining = arguments[taken..]
                    .iter()
                    .rev()
                    .fold(result.clone(), |to, from| Type::function(from.clone(), to));
                if !may_match(&remaining, target) {
                    continue;
                }
                let inner = self.substitution.mark();
                if self.substitution.unify(&remaining, target) {
                    candidates.push((position, taken));
                }
                self.substitution.undo(inner);
            }
            self.substitution.undo(mark);
        }
        if candidates.is_empty() {
            return None;
        }
        let (position, taken) = candidates[self.choices.below(candidates.len())];
        let component = &self.library.components[position];
        let (arguments, result) =
            self.substitution.instantiate(&component.signature).arguments_and_result();
        let remaining = arguments[taken..]
            .iter()
            .rev()
            .fold(result, |to, from| Type::function(from.clone(), to));
        assert!(self.substitution.unify(&remaining, target), "the candidate fits");
        let mut term = component.term;
        let mut text = component.name.clone();
        for argument in &arguments[..taken] {
            let (value, written) = self.generate(argument, budget);
            term = self.store.app(term, value);
            text = format!("{text} {}", parenthesised(&written));
        }
        Some((term, text))
    }

    /// A value of `target`, which [`is_encodable`], in the library's
    /// encoding. Its parts may be anything of their types.
    fn encode(&mut self, target: &Type) -> (TermId, String) {
        match target {
            Type::Data(name, arguments) => match (name.as_str(), arguments.as_slice()) {
                ("Boolean", []) => {
                    let chosen = self.choices.below(2);
                    self.scott(2, chosen, Vec::new())
                }
                ("Comparison", []) => {
                    let chosen = self.choices.below(3);
                    self.scott(3, chosen, Vec::new())
                }
                ("Church", []) => {
                    let value = self.choices.below(4);
                    self.church(value)
                }
                ("Unary", []) => {
                    let mut value = self.scott(2, 0, Vec::new());
                    for _ in 0..self.choices.below(4) {
                        value = self.scott(2, 1, vec![value]);
                    }
                    value
                }
                ("Binary", []) => {
                    let value = self.choices.below(8);
                    self.binary(value)
                }
                ("Signed" | "Fixed", _) => {
                    let magnitude = self.choices.below(4);
                    if magnitude == 0 {
                        return self.scott(3, 0, Vec::new());
                    }
                    let sign = 1 + self.choices.below(2);
                    let magnitude = self.binary(magnitude);
                    self.scott(3, sign, vec![magnitude])
                }
                ("Digit", []) => {
                    let digit = self.choices.below(10);
                    self.scott(10, digit, Vec::new())
                }
                ("Decimal", []) => {
                    let count = 1 + self.choices.below(2);
                    let mut digits = Vec::with_capacity(count);
                    for _ in 0..count {
                        let digit = self.choices.below(10);
                        digits.push(self.scott(10, digit, Vec::new()));
                    }
                    self.list(digits)
                }
                ("Pair", [first, second]) => {
                    let first = self.generate(first, 0);
                    let second = self.generate(second, 0);
                    self.scott(1, 0, vec![first, second])
                }
                ("Optional", [element]) => {
                    if self.choices.below(2) == 0 {
                        return self.scott(2, 0, Vec::new());
                    }
                    let element = self.generate(element, 0);
                    self.scott(2, 1, vec![element])
                }
                ("List", [element]) => {
                    let count = self.choices.below(4);
                    let elements: Vec<_> = (0..count).map(|_| self.generate(element, 0)).collect();
                    self.list(elements)
                }
                ("Vector", [element, length]) => {
                    let length = match self.substitution.resolve(length) {
                        Type::Size(size) => size,
                        Type::Variable(variable) => {
                            let size = self.choices.below(3) as u32;
                            self.substitution.bind(variable, Type::Size(size));
                            size
                        }
                        other => panic!("a vector's length is a size, not {other:?}"),
                    };
                    let elements: Vec<_> = (0..length).map(|_| self.generate(element, 0)).collect();
                    self.list(elements)
                }
                _ => unreachable!("{name} is not encodable"),
            },
            Type::Tuple(fields) => {
                let fields: Vec<_> = fields.iter().map(|field| self.generate(field, 0)).collect();
                self.scott(1, 0, fields)
            }
            Type::Variable(_) | Type::Function(..) | Type::Size(_) => {
                unreachable!("{target:?} is not encodable")
            }
        }
    }

    /// The value of a data type with `constructors` constructors built by
    /// the one numbered `chosen`, with `fields`: `λh₀ … hₖ₋₁. hᵢ fields…`.
    /// The fields are closed, so they need no shifting under the handlers.
    fn scott(
        &mut self,
        constructors: usize,
        chosen: usize,
        fields: Vec<(TermId, String)>,
    ) -> (TermId, String) {
        let handler = self.store.var(Index::new((constructors - 1 - chosen) as u32));
        let body = self.store.app_many(handler, fields.iter().map(|(field, _)| *field));
        let term = self.store.abs_many(constructors as u32, body);
        let handlers: Vec<String> = (0..constructors).map(|number| format!("h{number}")).collect();
        let mut text = format!("λ{}. h{chosen}", handlers.join(" "));
        for (_, written) in &fields {
            text = format!("{text} {}", parenthesised(written));
        }
        (term, text)
    }

    /// The Church numeral `value`.
    fn church(&mut self, value: usize) -> (TermId, String) {
        let mut body = self.store.var(Index::ZERO);
        let function = self.store.var(Index::new(1));
        let mut text = "x".to_owned();
        for _ in 0..value {
            body = self.store.app(function, body);
            text = format!("f {}", parenthesised(&text));
        }
        (self.store.abs_many(2, body), format!("λf x. {text}"))
    }

    /// The binary numeral `value`: its bits, the lowest first, then the end.
    fn binary(&mut self, value: usize) -> (TermId, String) {
        let mut bits = Vec::new();
        let mut rest = value;
        while rest > 0 {
            bits.push(rest % 2);
            rest /= 2;
        }
        let mut numeral = self.scott(3, 0, Vec::new());
        for bit in bits.into_iter().rev() {
            numeral = self.scott(3, 1 + bit, vec![numeral]);
        }
        numeral
    }

    /// The list of `elements`.
    fn list(&mut self, elements: Vec<(TermId, String)>) -> (TermId, String) {
        let mut list = self.scott(2, 0, Vec::new());
        for element in elements.into_iter().rev() {
            list = self.scott(2, 1, vec![element, list]);
        }
        list
    }

    /// What stands in where nothing of the type can be made.
    fn identity(&mut self) -> (TermId, String) {
        let variable = self.store.var(Index::ZERO);
        (self.store.abs(variable), "λx. x".to_owned())
    }
}

/// Whether a value of `target` can be written down directly.
fn is_encodable(target: &Type) -> bool {
    match target {
        Type::Data(name, arguments) => matches!(
            (name.as_str(), arguments.len()),
            ("Boolean" | "Comparison" | "Church" | "Unary" | "Binary" | "Signed" | "Digit", 0)
                | ("Decimal", 0)
                | ("Fixed" | "Optional" | "List", 1)
                | ("Pair" | "Vector", 2)
        ),
        Type::Tuple(_) => true,
        Type::Variable(_) | Type::Function(..) | Type::Size(_) => false,
    }
}

/// Whether `candidate` can possibly unify with `target`, judged by their
/// outermost shapes only: a cheap test before the real one.
fn may_match(candidate: &Type, target: &Type) -> bool {
    match (candidate, target) {
        (Type::Variable(_), _) | (_, Type::Variable(_)) => true,
        (Type::Data(one, these), Type::Data(other, those)) => {
            one == other && these.len() == those.len()
        }
        (Type::Tuple(these), Type::Tuple(those)) => these.len() == those.len(),
        (Type::Function(..), Type::Function(..)) | (Type::Size(_), Type::Size(_)) => true,
        _ => false,
    }
}
