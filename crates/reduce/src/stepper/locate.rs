//! Finding the redex a strategy contracts next.

use lambda_term::{Node, TermId, TermStore};
use rustc_hash::FxHashSet;

use super::strategy::Strategy;

/// One step on the way from the root of a term down to a subterm, recording
/// what was passed so the term can be rebuilt around a changed subterm.
#[derive(Clone, Copy, Debug)]
pub(super) enum Crumb {
    /// Went into the body of an abstraction.
    Body,
    /// Went into the function of an application with this argument.
    Function { argument: TermId },
    /// Went into the argument of an application with this function.
    Argument { function: TermId },
}

/// A stage of the depth-first search used for call-by-value.
enum Visit {
    Enter(TermId),
    FunctionExplored(TermId),
    ArgumentExplored(TermId),
}

/// Finds redexes, keeping its buffers between calls and, until it is told to
/// [`forget`](Self::forget), what it has learned about the terms of a store.
#[derive(Default)]
pub(super) struct Locator {
    path: Vec<Crumb>,
    visits: Vec<Visit>,
    /// Terms known to contain no call-by-value redex. The property depends
    /// only on the term, so it stays valid across the steps of a run. It is
    /// recorded by handle, though, and a handle means something else in
    /// another store.
    call_by_value_normal: FxHashSet<TermId>,
}

impl Locator {
    /// The way from the root to the redex found by the last [`locate`] call.
    ///
    /// [`locate`]: Self::locate
    pub(super) fn path(&self) -> &[Crumb] {
        &self.path
    }

    /// Forgets what earlier searches learned about terms. Must be called
    /// before searching a store other than the one searched last.
    pub(super) fn forget(&mut self) {
        // Clearing a table costs time in proportion to its capacity unless
        // it is known to be empty, and this runs before every single step.
        if !self.call_by_value_normal.is_empty() {
            self.call_by_value_normal.clear();
        }
    }

    /// The redex `strategy` contracts next in `root`, if any.
    pub(super) fn locate(
        &mut self,
        store: &TermStore,
        root: TermId,
        strategy: Strategy,
    ) -> Option<TermId> {
        self.path.clear();
        match strategy {
            Strategy::NormalOrder => self.leftmost_outermost(store, root),
            Strategy::ApplicativeOrder => self.leftmost_innermost(store, root),
            Strategy::CallByName => self.head(store, root),
            Strategy::CallByValue => self.call_by_value(store, root),
        }
    }

    fn leftmost_outermost(&mut self, store: &TermStore, root: TermId) -> Option<TermId> {
        if store.is_normal(root) {
            return None;
        }
        let mut term = root;
        loop {
            // Invariant: `term` contains a redex.
            match store.node(term) {
                Node::Var(_) => unreachable!("a variable contains no redex"),
                Node::Abs(body) => {
                    self.path.push(Crumb::Body);
                    term = body;
                }
                Node::App(function, _) if store.is_abs(function) => return Some(term),
                Node::App(function, argument) => {
                    if store.has_redex(function) {
                        self.path.push(Crumb::Function { argument });
                        term = function;
                    } else {
                        self.path.push(Crumb::Argument { function });
                        term = argument;
                    }
                }
            }
        }
    }

    fn leftmost_innermost(&mut self, store: &TermStore, root: TermId) -> Option<TermId> {
        if store.is_normal(root) {
            return None;
        }
        let mut term = root;
        loop {
            // Invariant: `term` contains a redex.
            match store.node(term) {
                Node::Var(_) => unreachable!("a variable contains no redex"),
                Node::Abs(body) => {
                    self.path.push(Crumb::Body);
                    term = body;
                }
                Node::App(function, argument) => {
                    if store.has_redex(function) {
                        self.path.push(Crumb::Function { argument });
                        term = function;
                    } else if store.has_redex(argument) {
                        self.path.push(Crumb::Argument { function });
                        term = argument;
                    } else {
                        return Some(term);
                    }
                }
            }
        }
    }

    fn head(&mut self, store: &TermStore, root: TermId) -> Option<TermId> {
        let mut term = root;
        loop {
            match store.node(term) {
                Node::Var(_) | Node::Abs(_) => return None,
                Node::App(function, _) if store.is_abs(function) => return Some(term),
                Node::App(function, argument) => {
                    self.path.push(Crumb::Function { argument });
                    term = function;
                }
            }
        }
    }

    /// Depth-first, function before argument before the application itself,
    /// never entering an abstraction.
    fn call_by_value(&mut self, store: &TermStore, root: TermId) -> Option<TermId> {
        self.visits.clear();
        self.visits.push(Visit::Enter(root));
        while let Some(visit) = self.visits.pop() {
            match visit {
                Visit::Enter(term) => {
                    if self.call_by_value_normal.contains(&term) {
                        continue;
                    }
                    match store.node(term) {
                        Node::Var(_) | Node::Abs(_) => {
                            self.call_by_value_normal.insert(term);
                        }
                        Node::App(function, argument) => {
                            self.visits.push(Visit::FunctionExplored(term));
                            self.path.push(Crumb::Function { argument });
                            self.visits.push(Visit::Enter(function));
                        }
                    }
                }
                Visit::FunctionExplored(term) => {
                    let Node::App(function, argument) = store.node(term) else {
                        unreachable!("only applications are revisited");
                    };
                    self.path.pop();
                    self.visits.push(Visit::ArgumentExplored(term));
                    self.path.push(Crumb::Argument { function });
                    self.visits.push(Visit::Enter(argument));
                }
                Visit::ArgumentExplored(term) => {
                    let Node::App(function, _) = store.node(term) else {
                        unreachable!("only applications are revisited");
                    };
                    self.path.pop();
                    if store.is_abs(function) {
                        return Some(term);
                    }
                    self.call_by_value_normal.insert(term);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use lambda_syntax::named;

    use super::*;

    const IDENTITY: &str = "(λi. i)";
    const OMEGA: &str = "((λw. w w) (λw. w w))";

    /// Parses a term that may use the free variables `a` and `b`, and after
    /// them the names in `binders`: the context of a subterm found under
    /// binders of those names.
    fn parse(store: &mut TermStore, source: &str, binders: &[&str]) -> TermId {
        let free_variables: Vec<&str> =
            ["a", "b"].into_iter().chain(binders.iter().copied()).collect();
        let options = named::ParseOptions { free_variables: &free_variables, ..Default::default() };
        named::parse_with(source, store, &options).unwrap_or_else(|error| {
            panic!("test term does not parse:\n{}", error.render(source));
        })
    }

    /// The way to the located redex as text: `B` into a body, `F` into a
    /// function, `A` into an argument.
    fn trail(locator: &Locator) -> String {
        locator
            .path()
            .iter()
            .map(|crumb| match crumb {
                Crumb::Body => 'B',
                Crumb::Function { .. } => 'F',
                Crumb::Argument { .. } => 'A',
            })
            .collect()
    }

    /// Checks which redex `strategy` picks in `source`: the subterm reached
    /// by `expected_trail`, which reads `expected_redex` in the scope of the
    /// `binders` crossed on the way. `None` means no redex is picked.
    #[track_caller]
    fn assert_picks(strategy: Strategy, source: &str, expected: Option<(&str, &[&str], &str)>) {
        let mut store = TermStore::new();
        let term = parse(&mut store, source, &[]);
        let mut locator = Locator::default();
        let located = locator.locate(&store, term, strategy);
        match expected {
            None => assert_eq!(located, None, "{strategy:?} on {source}"),
            Some((expected_trail, binders, expected_redex)) => {
                let expected_redex = parse(&mut store, expected_redex, binders);
                assert_eq!(located, Some(expected_redex), "{strategy:?} on {source}");
                assert_eq!(trail(&locator), expected_trail, "{strategy:?} on {source}");
            }
        }
    }

    /// Follows the crumbs of the last search down from `root`.
    fn follow(store: &TermStore, root: TermId, path: &[Crumb]) -> TermId {
        path.iter().fold(root, |term, crumb| match (*crumb, store.node(term)) {
            (Crumb::Body, Node::Abs(body)) => body,
            (Crumb::Function { argument }, Node::App(function, actual)) => {
                assert_eq!(argument, actual, "the crumb remembers the sibling it passed");
                function
            }
            (Crumb::Argument { function }, Node::App(actual, argument)) => {
                assert_eq!(function, actual, "the crumb remembers the sibling it passed");
                argument
            }
            (crumb, node) => panic!("crumb {crumb:?} does not fit node {node:?}"),
        })
    }

    #[test]
    fn normal_order_picks_the_leftmost_outermost_redex() {
        let strategy = Strategy::NormalOrder;
        // The outer redex goes before the one in its argument.
        let duplicating = format!("(λx. x x) ({IDENTITY} {IDENTITY})");
        assert_picks(strategy, &duplicating, Some(("", &[], &duplicating)));
        // … and before the one in its own body.
        assert_picks(
            strategy,
            &format!("(λx. {IDENTITY} x) a"),
            Some(("", &[], "(λx. (λi. i) x) a")),
        );
        // An argument that would be discarded is not looked at.
        let discarding = format!("(λx. a) {OMEGA}");
        assert_picks(strategy, &discarding, Some(("", &[], &discarding)));
        // Of two redexes side by side, the left one.
        assert_picks(
            strategy,
            &format!("a ({IDENTITY} a) ({IDENTITY} b)"),
            Some(("FA", &[], "(λi. i) a")),
        );
        // The function part of an application comes before its argument,
        // and the search goes under binders.
        assert_picks(
            strategy,
            &format!("{IDENTITY} ({IDENTITY} a) ({IDENTITY} b)"),
            Some(("F", &[], "(λi. i) ((λi. i) a)")),
        );
        assert_picks(strategy, &format!("λz. {IDENTITY} z"), Some(("B", &["z"], "(λi. i) z")));
        assert_picks(
            strategy,
            &format!("λy z. z ({IDENTITY} y)"),
            Some(("BBA", &["y", "z"], "(λi. i) y")),
        );
    }

    #[test]
    fn applicative_order_picks_the_leftmost_innermost_redex() {
        let strategy = Strategy::ApplicativeOrder;
        // The argument is reduced before the redex it is the argument of.
        assert_picks(
            strategy,
            &format!("(λx. x x) ({IDENTITY} {IDENTITY})"),
            Some(("A", &[], "(λi. i) (λi. i)")),
        );
        // So is the body of the function, although it is under a binder.
        assert_picks(strategy, &format!("(λx. {IDENTITY} x) a"), Some(("FB", &["x"], "(λi. i) x")));
        // Even an argument that would be discarded.
        assert_picks(strategy, &format!("(λx. a) {OMEGA}"), Some(("A", &[], OMEGA)));
        // Innermost first, and leftmost among those.
        assert_picks(
            strategy,
            &format!("{IDENTITY} ({IDENTITY} a) ({IDENTITY} b)"),
            Some(("FA", &[], "(λi. i) a")),
        );
        assert_picks(
            strategy,
            &format!("a ({IDENTITY} a) ({IDENTITY} b)"),
            Some(("FA", &[], "(λi. i) a")),
        );
        // A redex whose parts are normal is innermost itself.
        assert_picks(strategy, &format!("λz. {IDENTITY} z"), Some(("B", &["z"], "(λi. i) z")));
    }

    #[test]
    fn call_by_name_picks_the_head_redex_and_nothing_else() {
        let strategy = Strategy::CallByName;
        let duplicating = format!("(λx. x x) ({IDENTITY} {IDENTITY})");
        assert_picks(strategy, &duplicating, Some(("", &[], &duplicating)));
        let discarding = format!("(λx. a) {OMEGA}");
        assert_picks(strategy, &discarding, Some(("", &[], &discarding)));
        // The head redex may have arguments waiting to its right.
        assert_picks(
            strategy,
            &format!("{IDENTITY} ({IDENTITY} a) ({IDENTITY} b)"),
            Some(("F", &[], "(λi. i) ((λi. i) a)")),
        );
        assert_picks(strategy, &format!("{IDENTITY} a b b"), Some(("FF", &[], "(λi. i) a")));
        // Not under a binder, and not in an argument of a variable.
        assert_picks(strategy, &format!("λz. {IDENTITY} z"), None);
        assert_picks(strategy, &format!("a ({IDENTITY} a) ({IDENTITY} b)"), None);
        assert_picks(strategy, &format!("a {OMEGA}"), None);
    }

    #[test]
    fn call_by_value_picks_function_then_argument_then_the_redex_itself() {
        let strategy = Strategy::CallByValue;
        // The argument first.
        assert_picks(
            strategy,
            &format!("(λx. x x) ({IDENTITY} {IDENTITY})"),
            Some(("A", &[], "(λi. i) (λi. i)")),
        );
        assert_picks(strategy, &format!("(λx. a) {OMEGA}"), Some(("A", &[], OMEGA)));
        // The function before the argument.
        assert_picks(
            strategy,
            &format!("{IDENTITY} {IDENTITY} ({IDENTITY} a)"),
            Some(("F", &[], "(λi. i) (λi. i)")),
        );
        assert_picks(
            strategy,
            &format!("{IDENTITY} ({IDENTITY} a) ({IDENTITY} b)"),
            Some(("FA", &[], "(λi. i) a")),
        );
        // Arguments of a variable are evaluated too, left to right.
        assert_picks(
            strategy,
            &format!("a ({IDENTITY} a) ({IDENTITY} b)"),
            Some(("FA", &[], "(λi. i) a")),
        );
        assert_picks(strategy, &format!("a b ({IDENTITY} b)"), Some(("A", &[], "(λi. i) b")));
        // Never inside an abstraction: neither a function's body …
        let body_redex = format!("(λx. {IDENTITY} x) a");
        assert_picks(strategy, &body_redex, Some(("", &[], &body_redex)));
        // … nor an abstraction that is an argument or the whole term.
        assert_picks(strategy, &format!("a (λz. {IDENTITY} z)"), None);
        assert_picks(strategy, &format!("λz. {IDENTITY} z"), None);
    }

    #[test]
    fn a_normal_form_has_no_redex_for_any_strategy() {
        for source in ["a", "λx. x", "a b", "λf. f (λx. x) a", "a (λx. x b) (b a)"] {
            for strategy in Strategy::ALL {
                assert_picks(strategy, source, None);
            }
        }
    }

    #[test]
    fn the_path_leads_from_the_root_to_the_redex() {
        let sources = [
            format!("(λx. x x) ({IDENTITY} {IDENTITY})"),
            format!("λy z. z ({IDENTITY} y) ({IDENTITY} {IDENTITY} z)"),
            format!("a (λz. z ({IDENTITY} a)) ({IDENTITY} b)"),
            format!("{IDENTITY} ({IDENTITY} a) ({IDENTITY} b) (λz. {IDENTITY} z)"),
            format!("(λx. a) {OMEGA}"),
        ];
        let mut located = 0;
        for source in &sources {
            for strategy in Strategy::ALL {
                let mut store = TermStore::new();
                let term = parse(&mut store, source, &[]);
                let mut locator = Locator::default();
                if let Some(redex) = locator.locate(&store, term, strategy) {
                    assert!(store.is_redex(redex), "{strategy:?} on {source}");
                    assert_eq!(follow(&store, term, locator.path()), redex);
                    located += 1;
                }
            }
        }
        assert!(located >= 16, "most of the searches find a redex: {located}");
    }

    #[test]
    fn a_search_leaves_nothing_behind_for_the_next_one() {
        let mut store = TermStore::new();
        let nested = parse(&mut store, &format!("λy z. z ({IDENTITY} y)"), &[]);
        let normal = parse(&mut store, "λy z. z y", &[]);
        let mut locator = Locator::default();
        for strategy in [Strategy::NormalOrder, Strategy::ApplicativeOrder] {
            assert!(locator.locate(&store, nested, strategy).is_some());
            assert_eq!(locator.path().len(), 3);
            assert_eq!(locator.locate(&store, normal, strategy), None);
            assert!(locator.path().is_empty(), "the path of the earlier search is gone");
        }
    }

    #[test]
    fn forgetting_makes_a_locator_fit_for_another_store() {
        let mut locator = Locator::default();
        let mut first = TermStore::new();
        let stuck = parse(&mut first, "b a", &[]);
        assert_eq!(locator.locate(&first, stuck, Strategy::CallByValue), None);

        // The same handle, but a redex: `I b`.
        let mut second = TermStore::new();
        let redex = parse(&mut second, &format!("{IDENTITY} b"), &[]);
        assert_eq!(stuck, redex);
        locator.forget();
        assert_eq!(locator.locate(&second, redex, Strategy::CallByValue), Some(redex));
    }

    #[test]
    fn call_by_value_finds_the_same_redex_when_asked_again() {
        let mut store = TermStore::new();
        let source = format!("a (b a) ({IDENTITY} b) ({IDENTITY} a)");
        let term = parse(&mut store, &source, &[]);
        let expected = parse(&mut store, "(λi. i) b", &[]);
        let mut locator = Locator::default();
        for _ in 0..3 {
            // The second and third search skip `a (b a)`, known to be
            // finished, and must still arrive at the same place by the same way.
            assert_eq!(locator.locate(&store, term, Strategy::CallByValue), Some(expected));
            assert_eq!(trail(&locator), "FA");
        }
    }
}
