//! The free variables a term may use.

use lambda_syntax::named;
use lambda_term::Depth;

use crate::error::Error;

/// The free variables a term may use: none, some with names, or a number of
/// nameless ones.
///
/// The parsers accept closed terms unless told otherwise. The named
/// notation is told the names, outermost first; the nameless formats only
/// need to know how many there are, which the names say as well.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct FreeVariables {
    names: Vec<String>,
    /// The number of variables, when it was given without names.
    nameless: Option<Depth>,
}

impl FreeVariables {
    /// The free variables the options `--free` and `--free-depth` declare.
    ///
    /// # Errors
    ///
    /// Fails if a name is not a variable name or is given twice, or if the
    /// number is more than a term can have.
    pub fn declared(names: &[String], depth: Option<u32>) -> Result<Self, Error> {
        for (position, name) in names.iter().enumerate() {
            if !named::is_name(name) {
                return Err(Error::usage(format!(
                    "--free: {name:?} is not a variable name; names are given as `--free x,y`"
                )));
            }
            if names[..position].contains(name) {
                return Err(Error::usage(format!("--free: the name `{name}` is given twice")));
            }
        }
        let nameless = match depth {
            None => None,
            Some(depth) if depth <= Depth::MAX.get() => Some(Depth::new(depth)),
            Some(depth) => {
                return Err(Error::usage(format!(
                    "--free-depth: {depth} is more free variables than a term can have ({})",
                    Depth::MAX.get()
                )));
            }
        };
        Ok(Self { names: names.to_vec(), nameless })
    }

    /// The names, outermost first. Empty if the variables have none.
    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        self.names.iter().map(String::as_str).collect()
    }

    /// Whether the variables were declared by number, without names.
    #[must_use]
    pub const fn are_nameless(&self) -> bool {
        self.nameless.is_some()
    }

    /// How many free variables there are: the largest free depth the term
    /// may have.
    #[must_use]
    pub fn depth(&self) -> Depth {
        match self.nameless {
            Some(depth) => depth,
            // Fewer names than `Depth::MAX` fit on a command line.
            None => Depth::new(u32::try_from(self.names.len()).unwrap_or(Depth::MAX.get())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::status::ExitStatus;

    fn names(names: &[&str]) -> Vec<String> {
        names.iter().map(|&name| name.to_owned()).collect()
    }

    #[test]
    fn names_say_how_many_variables_there_are() {
        let free = FreeVariables::declared(&names(&["x", "y"]), None).unwrap();
        assert_eq!(free.names(), ["x", "y"]);
        assert_eq!(free.depth(), Depth::new(2));
        assert!(!free.are_nameless());
        let none = FreeVariables::declared(&[], None).unwrap();
        assert_eq!(none, FreeVariables::default());
        assert_eq!(none.depth(), Depth::ZERO);
    }

    #[test]
    fn a_number_declares_variables_without_names() {
        let free = FreeVariables::declared(&[], Some(3)).unwrap();
        assert!(free.names().is_empty());
        assert_eq!(free.depth(), Depth::new(3));
        assert!(free.are_nameless());
        let most = FreeVariables::declared(&[], Some(Depth::MAX.get())).unwrap();
        assert_eq!(most.depth(), Depth::MAX);
    }

    #[test]
    fn what_is_no_name_or_no_possible_number_is_a_usage_error() {
        for bad in [&["1x"][..], &["x", "λ"], &[""], &["x y"], &["x", "y", "x"]] {
            let error = FreeVariables::declared(&names(bad), None).unwrap_err();
            assert_eq!(error.status(), ExitStatus::Usage, "{bad:?}");
            assert!(error.to_string().starts_with("--free: "), "{error}");
        }
        let error = FreeVariables::declared(&[], Some(Depth::MAX.get() + 1)).unwrap_err();
        assert_eq!(error.status(), ExitStatus::Usage);
        assert_eq!(
            error.to_string(),
            "--free-depth: 2147483648 is more free variables than a term can have (2147483647)"
        );
    }
}
