//! The store a command works in.

use lambda_library::Library;
use lambda_library::StandardLibrary;
use lambda_syntax::named::{Definitions, NoDefinitions};
use lambda_term::TermStore;

/// A term store, and the standard library if the user asked for its names.
///
/// With the library, the store starts out holding every component and a
/// name in a term's text may stand for one. The store is a copy of the
/// library's own: a clone holds the same terms under the same handles, so
/// the library's definitions mean in the copy what they mean in the
/// original.
pub struct Workspace {
    /// Every term the command reads or builds.
    pub store: TermStore,
    library: Option<Library>,
}

impl Workspace {
    /// An empty store without definitions.
    #[must_use]
    pub fn new() -> Self {
        Self { store: TermStore::new(), library: None }
    }

    /// A store that holds the standard library, whose names are
    /// [definitions](Self::definitions).
    #[must_use]
    pub fn with_standard_library() -> Self {
        let StandardLibrary { library, .. } = StandardLibrary::new();
        Self { store: library.store().clone(), library: Some(library) }
    }

    /// What a name that no lambda binds may stand for.
    #[must_use]
    pub fn definitions(&self) -> &dyn Definitions {
        match &self.library {
            Some(library) => library,
            None => &NoDefinitions,
        }
    }

    /// The store, to build terms in, together with the definitions that
    /// text read into it may use.
    pub fn parts(&mut self) -> (&mut TermStore, &dyn Definitions) {
        let definitions: &dyn Definitions = match &self.library {
            Some(library) => library,
            None => &NoDefinitions,
        };
        (&mut self.store, definitions)
    }
}

impl Default for Workspace {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_workspace_defines_nothing() {
        let workspace = Workspace::new();
        assert!(workspace.store.is_empty());
        assert_eq!(workspace.definitions().lookup("true"), None);
    }

    #[test]
    fn the_library_s_names_mean_the_same_in_the_copy_of_its_store() {
        let StandardLibrary { library, .. } = StandardLibrary::new();
        let mut workspace = Workspace::with_standard_library();
        assert_eq!(workspace.store.len(), library.store().len());
        for definition in library.definitions() {
            assert_eq!(workspace.definitions().lookup(&definition.name), Some(definition.term));
            assert_eq!(
                workspace.store.node(definition.term),
                library.store().node(definition.term),
                "{}",
                definition.name
            );
        }
        let (store, definitions) = workspace.parts();
        assert!(definitions.lookup("church_add").is_some());
        assert!(!store.is_empty());
    }
}
