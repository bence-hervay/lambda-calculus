//! The types of the library's components, as `lambda library list` writes
//! them, and unification over them.
//!
//! A single capital letter is a variable, any other name a data type; the
//! arrow associates to the right. The composite types of the model and of
//! the control components are written out as what they are underneath (a
//! statement is a function from states to states, a head of attention a
//! tuple of three matrices), so that values of them can be built.

use std::collections::HashMap;

/// A type, its variables numbered.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Type {
    /// A type variable, or a size such as the length of a vector.
    Variable(u32),
    /// A data type applied to its arguments.
    Data(String, Vec<Type>),
    /// A tuple: one constructor with these fields.
    Tuple(Vec<Type>),
    /// A function.
    Function(Box<Type>, Box<Type>),
    /// A size that has been chosen.
    Size(u32),
}

impl Type {
    /// The data type `name` with `arguments`.
    pub fn data<const N: usize>(name: &str, arguments: [Self; N]) -> Self {
        Self::Data(name.to_owned(), arguments.into())
    }

    /// A function from `from` to `to`.
    pub fn function(from: Self, to: Self) -> Self {
        Self::Function(Box::new(from), Box::new(to))
    }

    /// The types of the arguments and of the result, as many arguments as
    /// there are arrows at the top.
    pub fn arguments_and_result(mut self) -> (Vec<Self>, Self) {
        let mut arguments = Vec::new();
        while let Self::Function(from, to) = self {
            arguments.push(*from);
            self = *to;
        }
        (arguments, self)
    }
}

/// The type of a component, with its variables numbered from zero.
#[derive(Clone, Debug)]
pub struct Signature {
    /// The type.
    pub template: Type,
    /// How many variables it has.
    pub variables: u32,
}

/// Reads a type as `lambda library list` writes it.
///
/// # Panics
///
/// Panics if `text` is not such a type: the file it comes from is written
/// by the command.
pub fn parse(text: &str) -> Signature {
    let spaced = text.replace('(', " ( ").replace(')', " ) ");
    let tokens: Vec<&str> = spaced.split_whitespace().collect();
    let mut parser = Parser { tokens: &tokens, position: 0, variables: HashMap::new() };
    let template = parser.arrow();
    assert_eq!(parser.position, tokens.len(), "a type ends where its text does: {text}");
    Signature { template, variables: parser.variables.len() as u32 }
}

struct Parser<'text> {
    tokens: &'text [&'text str],
    position: usize,
    variables: HashMap<&'text str, u32>,
}

impl<'text> Parser<'text> {
    fn peek(&self) -> Option<&'text str> {
        self.tokens.get(self.position).copied()
    }

    fn arrow(&mut self) -> Type {
        let from = self.application();
        if self.peek() == Some("→") {
            self.position += 1;
            let to = self.arrow();
            return Type::function(from, to);
        }
        from
    }

    fn application(&mut self) -> Type {
        let token = self.peek().expect("a type goes on");
        if token == "(" || is_variable(token) {
            return self.atom();
        }
        self.position += 1;
        let mut arguments = Vec::new();
        while matches!(self.peek(), Some(next) if next != ")" && next != "→") {
            arguments.push(self.atom());
        }
        expand(token, arguments)
    }

    fn atom(&mut self) -> Type {
        let token = self.peek().expect("a type goes on");
        self.position += 1;
        if token == "(" {
            let inner = self.arrow();
            assert_eq!(self.peek(), Some(")"), "a parenthesis is closed");
            self.position += 1;
            return inner;
        }
        if is_variable(token) {
            let count = self.variables.len() as u32;
            return Type::Variable(*self.variables.entry(token).or_insert(count));
        }
        expand(token, Vec::new())
    }
}

fn is_variable(token: &str) -> bool {
    token.len() == 1 && token.chars().all(|character| character.is_ascii_uppercase())
}

/// The data type `name` applied to `arguments`, written out as what it is
/// underneath where that is known.
fn expand(name: &str, arguments: Vec<Type>) -> Type {
    let matrix = |entry: &Type, rows: &Type, columns: &Type| {
        Type::data("Vector", [Type::data("Vector", [entry.clone(), columns.clone()]), rows.clone()])
    };
    let vector =
        |entry: &Type, length: &Type| Type::data("Vector", [entry.clone(), length.clone()]);
    match (name, arguments.as_slice()) {
        ("Statement", [state]) => Type::function(state.clone(), state.clone()),
        ("Escapable", [state]) => {
            let statement = Type::function(state.clone(), state.clone());
            Type::function(statement.clone(), statement)
        }
        ("Head", [scale, width, key]) => {
            let entry = Type::data("Fixed", [scale.clone()]);
            Type::Tuple(vec![
                matrix(&entry, key, width),
                matrix(&entry, key, width),
                matrix(&entry, width, width),
            ])
        }
        ("FeedForward", [scale, width, hidden]) => {
            let entry = Type::data("Fixed", [scale.clone()]);
            Type::Tuple(vec![
                matrix(&entry, hidden, width),
                vector(&entry, hidden),
                matrix(&entry, width, hidden),
                vector(&entry, width),
            ])
        }
        ("Block", [scale, width, key, hidden]) => Type::Tuple(vec![
            expand("Head", vec![scale.clone(), width.clone(), key.clone()]),
            expand("FeedForward", vec![scale.clone(), width.clone(), hidden.clone()]),
        ]),
        ("Transformer", [scale, tokens, positions, width, key, hidden]) => {
            let entry = Type::data("Fixed", [scale.clone()]);
            let block =
                expand("Block", vec![scale.clone(), width.clone(), key.clone(), hidden.clone()]);
            Type::Tuple(vec![
                matrix(&entry, tokens, width),
                matrix(&entry, positions, width),
                Type::data("List", [block]),
                matrix(&entry, tokens, width),
            ])
        }
        _ => Type::Data(name.to_owned(), arguments),
    }
}

/// What the variables met so far stand for.
#[derive(Default, Debug)]
pub struct Substitution {
    bindings: Vec<Option<Type>>,
    /// The variables bound, in order, so that a trial can be undone.
    trail: Vec<u32>,
}

/// A point to come back to: the variables that existed and the bindings
/// made by then.
#[derive(Clone, Copy, Debug)]
pub struct Mark {
    variables: usize,
    bindings: usize,
}

impl Substitution {
    /// `signature` with variables of its own, none of them bound yet.
    pub fn instantiate(&mut self, signature: &Signature) -> Type {
        let base = self.bindings.len() as u32;
        self.bindings.extend((0..signature.variables).map(|_| None));
        shift(&signature.template, base)
    }

    /// The present state, to [`undo`](Self::undo) to.
    pub fn mark(&self) -> Mark {
        Mark { variables: self.bindings.len(), bindings: self.trail.len() }
    }

    /// Forgets every variable and binding made since `mark`.
    pub fn undo(&mut self, mark: Mark) {
        for variable in self.trail.drain(mark.bindings..) {
            self.bindings[variable as usize] = None;
        }
        self.bindings.truncate(mark.variables);
    }

    /// Binds the unbound variable `variable` to `value`.
    pub fn bind(&mut self, variable: u32, value: Type) {
        let binding = &mut self.bindings[variable as usize];
        assert!(binding.is_none(), "a variable is bound once");
        *binding = Some(value);
        self.trail.push(variable);
    }

    /// `value` with every bound variable replaced, as far down as it goes.
    ///
    /// Variables bound to types that hold variables can make the result
    /// exponentially larger than what was written: check with
    /// [`is_within`](Self::is_within) first.
    pub fn resolve(&self, value: &Type) -> Type {
        match self.shallow(value) {
            Type::Variable(variable) => Type::Variable(*variable),
            Type::Data(name, arguments) => Type::Data(
                name.clone(),
                arguments.iter().map(|argument| self.resolve(argument)).collect(),
            ),
            Type::Tuple(fields) => {
                Type::Tuple(fields.iter().map(|field| self.resolve(field)).collect())
            }
            Type::Function(from, to) => Type::function(self.resolve(from), self.resolve(to)),
            Type::Size(size) => Type::Size(*size),
        }
    }

    /// Whether `value`, resolved, has at most `nodes` nodes. Stops counting
    /// as soon as it has more.
    pub fn is_within(&self, value: &Type, nodes: usize) -> bool {
        let mut left = nodes;
        let mut pending = vec![value];
        while let Some(next) = pending.pop() {
            let Some(fewer) = left.checked_sub(1) else {
                return false;
            };
            left = fewer;
            match self.shallow(next) {
                Type::Variable(_) | Type::Size(_) => {}
                Type::Data(_, arguments) | Type::Tuple(arguments) => pending.extend(arguments),
                Type::Function(from, to) => pending.extend([&**from, &**to]),
            }
        }
        true
    }

    /// `value` with the bindings of its outermost variables followed.
    fn shallow<'value>(&'value self, mut value: &'value Type) -> &'value Type {
        while let Type::Variable(variable) = value {
            match &self.bindings[*variable as usize] {
                Some(bound) => value = bound,
                None => break,
            }
        }
        value
    }

    /// Makes `left` and `right` the same type by binding variables, or says
    /// that they cannot be. On failure the bindings are left half made:
    /// [`undo`](Self::undo) them.
    pub fn unify(&mut self, left: &Type, right: &Type) -> bool {
        // Only the outermost node is resolved, so the work stays in
        // proportion to the types as written.
        let left = self.shallow(left).clone();
        let right = self.shallow(right).clone();
        match (&left, &right) {
            (Type::Variable(one), Type::Variable(other)) if one == other => true,
            (Type::Variable(variable), other) | (other, Type::Variable(variable)) => {
                if self.occurs(*variable, other) {
                    return false;
                }
                self.bind(*variable, other.clone());
                true
            }
            (Type::Data(one, these), Type::Data(other, those)) => {
                one == other
                    && these.len() == those.len()
                    && these.iter().zip(those).all(|(this, that)| self.unify(this, that))
            }
            (Type::Tuple(these), Type::Tuple(those)) => {
                these.len() == those.len()
                    && these.iter().zip(those).all(|(this, that)| self.unify(this, that))
            }
            (Type::Function(from, to), Type::Function(other_from, other_to)) => {
                self.unify(from, other_from) && self.unify(to, other_to)
            }
            (Type::Size(one), Type::Size(other)) => one == other,
            _ => false,
        }
    }

    /// Whether `variable` occurs in `value` once its bindings are followed,
    /// each bound variable looked into once.
    fn occurs(&self, variable: u32, value: &Type) -> bool {
        let mut looked_into = std::collections::HashSet::new();
        let mut pending = vec![value];
        while let Some(next) = pending.pop() {
            match next {
                Type::Variable(other) if *other == variable => return true,
                Type::Variable(other) => {
                    if let Some(bound) = &self.bindings[*other as usize]
                        && looked_into.insert(*other)
                    {
                        pending.push(bound);
                    }
                }
                Type::Data(_, arguments) | Type::Tuple(arguments) => pending.extend(arguments),
                Type::Function(from, to) => pending.extend([&**from, &**to]),
                Type::Size(_) => {}
            }
        }
        false
    }
}

/// `value` with every variable numbered `base` higher.
fn shift(value: &Type, base: u32) -> Type {
    match value {
        Type::Variable(variable) => Type::Variable(variable + base),
        Type::Data(name, arguments) => Type::Data(
            name.clone(),
            arguments.iter().map(|argument| shift(argument, base)).collect(),
        ),
        Type::Tuple(fields) => Type::Tuple(fields.iter().map(|field| shift(field, base)).collect()),
        Type::Function(from, to) => Type::function(shift(from, base), shift(to, base)),
        Type::Size(size) => Type::Size(*size),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_type_is_read_with_its_variables_numbered_in_order() {
        let signature = parse("(A → B) → List A → List B");
        assert_eq!(signature.variables, 2);
        let list = |element| Type::data("List", [element]);
        assert_eq!(
            signature.template,
            Type::function(
                Type::function(Type::Variable(0), Type::Variable(1)),
                Type::function(list(Type::Variable(0)), list(Type::Variable(1))),
            )
        );
    }

    #[test]
    fn a_variable_cannot_stand_for_a_type_that_contains_it() {
        let mut substitution = Substitution::default();
        let element = substitution.instantiate(&parse("A"));
        let mark = substitution.mark();
        assert!(!substitution.unify(&element, &Type::data("List", [element.clone()])));
        substitution.undo(mark);
        assert!(substitution.unify(&element, &Type::data("Binary", [])));
        assert_eq!(substitution.resolve(&element), Type::data("Binary", []));
    }
}
