//! Loading several definition files in the order their mentions demand.

use std::cell::RefCell;
use std::collections::HashMap;

use lambda_syntax::named::{self, Definitions, ParseOptions};
use lambda_term::{Index, TermId, TermStore};

use super::Library;
use super::file::{DefinitionFile, LoadError};
use super::namespace::Definition;

impl Library {
    /// Adds the definitions of every file in `files`, each file after the
    /// files whose definitions it mentions, and otherwise in the order
    /// given. Returns the definitions that were added, in the order they
    /// were added.
    ///
    /// This is how a set of groups is loaded without anyone having to put
    /// the groups in order by hand: a file that mentions `pair` waits for
    /// the file that defines `pair`, wherever that file stands in the list.
    /// A file that mentions an internal name of its family (one that starts
    /// with an underscore) waits for the file of the family that defines
    /// it. Names that the library already defines need no file.
    ///
    /// ```
    /// use lambda_library::library::{DefinitionFile, Library};
    ///
    /// let file = |name, text| DefinitionFile { name, text, family: None };
    /// let files = [
    ///     file("numbers.lam", "two = successor (successor zero)\n"),
    ///     file("basics.lam", "zero = λf x. x\nsuccessor = λn f x. f (n f x)\n"),
    /// ];
    /// let mut library = Library::new();
    /// let added = library.load_all(&files)?;
    /// let names: Vec<&str> = added.iter().map(|definition| definition.name.as_str()).collect();
    /// assert_eq!(names, ["zero", "successor", "two"]);
    /// # Ok::<(), lambda_library::library::LoadError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Fails as [`load`](Self::load) does, on the first file that does not
    /// load. Files that mention each other in a circle cannot be put in
    /// order; the first of them is loaded first and fails on the name it
    /// lacks. The library is left as it was: nothing of any file is added.
    pub fn load_all(&mut self, files: &[DefinitionFile<'_>]) -> Result<&[Definition], LoadError> {
        let order = load_order(files)?;
        let mark = self.namespace.mark();
        let already_defined = self.namespace.len();
        for position in order {
            if let Err(error) = self.load(&files[position]) {
                self.namespace.rollback(mark);
                return Err(error);
            }
        }
        Ok(&self.namespace.all()[already_defined..])
    }
}

/// The positions of `files` in an order in which each file comes after the
/// files that define what it mentions: the earliest file that is ready
/// comes next, and if none is, the earliest that is left.
fn load_order(files: &[DefinitionFile<'_>]) -> Result<Vec<usize>, LoadError> {
    let mut entries = Vec::with_capacity(files.len());
    for file in files {
        entries.push(file.entries()?);
    }
    // Who defines what: public names across all files, internal names
    // within a family. The first definition counts; a second one is an
    // error that loading reports.
    let mut public: HashMap<&str, usize> = HashMap::new();
    let mut internal: HashMap<(&str, &str), usize> = HashMap::new();
    for (position, (file, entries)) in files.iter().zip(&entries).enumerate() {
        for entry in entries {
            match (entry.is_internal(), file.family) {
                (false, _) => {
                    public.entry(entry.name).or_insert(position);
                }
                (true, Some(family)) => {
                    internal.entry((family, entry.name)).or_insert(position);
                }
                // Local to its file: nobody else can mention it.
                (true, None) => {}
            }
        }
    }

    // What each file needs: the files that define the names it mentions.
    let mut scratch = TermStore::new();
    let variable = scratch.var(Index::ZERO);
    let placeholder = scratch.abs(variable);
    let mut needs: Vec<Vec<usize>> = vec![Vec::new(); files.len()];
    for (position, (file, entries)) in files.iter().zip(&entries).enumerate() {
        for entry in entries {
            let mentions = Mentions { placeholder, names: RefCell::new(Vec::new()) };
            let options = ParseOptions { free_variables: &[], definitions: &mentions };
            // A malformed term mentions nothing here; loading reports it.
            let _ = named::parse_with(entry.term, &mut scratch, &options);
            for name in mentions.names.into_inner() {
                let provider = match (name.starts_with('_'), file.family) {
                    (false, _) => public.get(name.as_str()),
                    (true, Some(family)) => internal.get(&(family, name.as_str())),
                    (true, None) => None,
                };
                if let Some(&provider) = provider
                    && provider != position
                    && !needs[position].contains(&provider)
                {
                    needs[position].push(provider);
                }
            }
        }
    }

    let mut loaded = vec![false; files.len()];
    let mut order = Vec::with_capacity(files.len());
    while order.len() < files.len() {
        let ready = (0..files.len()).find(|&position| {
            !loaded[position] && needs[position].iter().all(|&needed| loaded[needed])
        });
        // In a circle nobody is ready; the first file left goes, and fails.
        let next = ready.or_else(|| loaded.iter().position(|&done| !done));
        let next = next.expect("a file is left while the order is incomplete");
        loaded[next] = true;
        order.push(next);
    }
    Ok(order)
}

/// Definitions that stand for any name at all and remember which names
/// were asked for: the names a term mentions, whoever defines them.
struct Mentions {
    placeholder: TermId,
    names: RefCell<Vec<String>>,
}

impl Definitions for Mentions {
    fn lookup(&self, name: &str) -> Option<TermId> {
        self.names.borrow_mut().push(name.to_owned());
        Some(self.placeholder)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::LoadErrorKind;

    fn file<'text>(name: &'text str, text: &'text str) -> DefinitionFile<'text> {
        DefinitionFile { name, text, family: None }
    }

    fn member<'text>(name: &'text str, text: &'text str) -> DefinitionFile<'text> {
        DefinitionFile { name, text, family: Some("bits") }
    }

    fn names(library: &Library) -> Vec<&str> {
        library.definitions().iter().map(|definition| definition.name.as_str()).collect()
    }

    #[test]
    fn files_that_need_nothing_of_each_other_load_in_the_order_given() {
        let files = [file("b.lam", "b = λx. x\n"), file("a.lam", "a = λx y. x\n")];
        assert_eq!(load_order(&files).unwrap(), [0, 1]);
        let mut library = Library::new();
        assert_eq!(library.load_all(&files).unwrap().len(), 2);
        assert_eq!(names(&library), ["b", "a"]);
    }

    #[test]
    fn a_file_waits_for_the_files_that_define_what_it_mentions() {
        let files = [
            file("four.lam", "four = double two\n"),
            file("two.lam", "two = double one\n"),
            file("double.lam", "double = λn f x. n f (n f x)\n"),
            file("one.lam", "one = λf x. f x\n"),
        ];
        assert_eq!(load_order(&files).unwrap(), [2, 3, 1, 0]);
        let mut library = Library::new();
        library.load_all(&files).unwrap();
        assert_eq!(names(&library), ["double", "one", "two", "four"]);
        let four = library.parse("λf x. f (f (f (f x)))").unwrap();
        assert_eq!(
            library
                .normalize(library.lookup("four").unwrap(), lambda_reduce::Fuel::steps(100))
                .unwrap()
                .term,
            four
        );
    }

    #[test]
    fn a_bound_variable_or_a_name_the_library_has_is_no_reason_to_wait() {
        let files = [
            file("user.lam", "user = λhelper. helper given\n"),
            file("helper.lam", "helper = λx. x\n"),
        ];
        assert_eq!(load_order(&files).unwrap(), [0, 1]);
        let mut library = Library::new();
        library.define("given", "λx. x").unwrap();
        library.load_all(&files).unwrap();
        assert_eq!(names(&library), ["given", "user", "helper"]);
    }

    #[test]
    fn an_internal_name_is_waited_for_within_its_family_only() {
        let files = [
            member("bits/use.lam", "two = _zero_bit one\n"),
            member("bits/make.lam", "_zero_bit = λr e z o. z r\none = λe z o. o (λe z o. e)\n"),
            // Its own `_zero_bit` is local, and it waits for nobody.
            file("other.lam", "_zero_bit = λx. x\nthree = _zero_bit\n"),
        ];
        assert_eq!(load_order(&files).unwrap(), [1, 0, 2]);
        let mut library = Library::new();
        library.load_all(&files).unwrap();
        assert_eq!(names(&library), ["one", "two", "three"]);
    }

    #[test]
    fn files_in_a_circle_fail_on_the_name_the_first_of_them_lacks() {
        let files = [
            file("ping.lam", "ping = pong\n"),
            file("pong.lam", "pong = ping\n"),
            file("fine.lam", "fine = λx. x\n"),
        ];
        assert_eq!(load_order(&files).unwrap(), [2, 0, 1]);
        let mut library = Library::new();
        let error = library.load_all(&files).unwrap_err();
        assert_eq!(error.file, "ping.lam");
        assert_eq!(error.kind, LoadErrorKind::UnknownName("pong".into()));
        assert!(library.definitions().is_empty(), "the file that loaded is taken back");
    }

    #[test]
    fn a_file_whose_lines_are_wrong_is_reported_before_anything_loads() {
        let files = [file("fine.lam", "fine = λx. x\n"), file("wrong.lam", "1 = λx. x\n")];
        let mut library = Library::new();
        let error = library.load_all(&files).unwrap_err();
        assert_eq!((error.file.as_str(), error.kind), ("wrong.lam", LoadErrorKind::ExpectedName));
        assert!(library.definitions().is_empty());
    }

    #[test]
    fn a_malformed_term_is_reported_by_the_load_and_takes_everything_back() {
        let files = [file("fine.lam", "fine = λx. x\n"), file("wrong.lam", "wrong = (λx. x\n")];
        let mut library = Library::new();
        let error = library.load_all(&files).unwrap_err();
        assert_eq!(error.file, "wrong.lam");
        assert!(matches!(error.kind, LoadErrorKind::MalformedTerm(_)));
        assert!(library.definitions().is_empty());
        assert!(library.load_all(&[]).unwrap().is_empty());
    }
}
