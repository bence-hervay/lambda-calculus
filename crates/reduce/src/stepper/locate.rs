//! Finding the redex a strategy contracts next.
//!
//! A search does not start from the root every time. The [`Locator`] is a
//! cursor into the term: a path from the root to the subterm in *focus*.
//! After a redex has been contracted the search for the next one goes on
//! from where the last one was, down into the contractum or up and over to
//! what the strategy looks at next, and the term is put together again only
//! as far as the search goes up. A run therefore pays for the distance from
//! one redex to the next, not for the depth of each.
//!
//! The term that the cursor stands for is its focus with the path's
//! ancestors rebuilt around it: [`Locator::whole`].

use lambda_term::{Node, TermId, TermSet, TermStore};

use super::strategy::Strategy;

/// The child of a node that a path goes into.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Side {
    /// The body of an abstraction.
    Body,
    /// The function of an application.
    Function,
    /// The argument of an application.
    Argument,
}

/// One step on the way from the root of a term down to a subterm: a node
/// that was passed and the child of it the path went into.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Crumb {
    /// The node as it was when the path went through it. Once something
    /// below has been replaced it only says what the other child was.
    pub(super) node: TermId,
    /// The child of the node that is on the path.
    pub(super) side: Side,
}

/// A cursor into a term that moves from each redex of a strategy to the
/// next.
///
/// It keeps its buffers between searches and, while it is used on one
/// store, what it has learned about the terms of that store.
#[derive(Default)]
pub(super) struct Locator {
    /// The way from the root to the focus.
    path: Vec<Crumb>,
    /// The subterm the cursor is at. `None` before the first search.
    focus: Option<TermId>,
    /// How many crumbs, counted from the root, have had something replaced
    /// below them since they were made: their nodes are out of date and
    /// have to be rebuilt when the cursor comes back up. The crumbs after
    /// them are as they are in the store.
    stale: usize,
    /// Applications known to contain no call-by-value redex. The property
    /// depends only on the term, so it stays valid from step to step and
    /// from run to run. It is recorded by handle, though, and a handle
    /// means something else in another store: the set is attached to the
    /// store of the search, which empties it when the store is another.
    settled: TermSet,
    /// The number of moves the cursor has made since it was last started:
    /// one for every step down into a child and every step back up.
    moves: u64,
}

impl Locator {
    /// Puts the cursor at the root of `root`, a term of `store`.
    pub(super) fn start(&mut self, store: &TermStore, root: TermId) {
        self.path.clear();
        self.focus = Some(root);
        self.stale = 0;
        self.settled.attach(store);
        self.moves = 0;
    }

    /// Moves the cursor to the redex `strategy` contracts next and returns
    /// it, or returns `None` if there is none left. Every call after the
    /// first follows a [`replace`](Self::replace) of the redex found by the
    /// call before, or repeats its answer.
    ///
    /// The store is written to only where the cursor moves up past a
    /// replaced subterm: the ancestor it comes to is the old one with the
    /// new subterm in place.
    pub(super) fn next(&mut self, store: &mut TermStore, strategy: Strategy) -> Option<TermId> {
        match strategy {
            Strategy::NormalOrder => self.next_leftmost_outermost(store),
            Strategy::ApplicativeOrder => self.next_leftmost_innermost(store),
            Strategy::CallByName => self.next_head(store),
            Strategy::CallByValue => self.next_call_by_value(store),
        }
    }

    /// The redex `strategy` contracts first in `root`, if any: a search
    /// from the root.
    #[cfg(test)]
    pub(super) fn locate(
        &mut self,
        store: &mut TermStore,
        root: TermId,
        strategy: Strategy,
    ) -> Option<TermId> {
        self.start(store, root);
        self.next(store, strategy)
    }

    /// Puts `contractum` where the focus is: the redex found last has been
    /// contracted.
    pub(super) fn replace(&mut self, contractum: TermId) {
        self.focus = Some(contractum);
        self.stale = self.path.len();
    }

    /// The whole term the cursor stands for: the focus with everything on
    /// the path rebuilt around it. Costs one node for every crumb that has
    /// had something replaced below it, which is the price of having every
    /// intermediate term of a reduction as a term of its own.
    pub(super) fn whole(&mut self, store: &mut TermStore) -> TermId {
        let mut term = match self.path.get(self.stale) {
            Some(unchanged) => unchanged.node,
            None => self.focus(),
        };
        for crumb in self.path[..self.stale].iter_mut().rev() {
            term = rebuilt(store, *crumb, term);
            crumb.node = term;
        }
        self.stale = 0;
        term
    }

    /// The way from the root to the focus.
    #[cfg(test)]
    pub(super) fn path(&self) -> &[Crumb] {
        &self.path
    }

    /// The number of moves the cursor has made since it was started.
    pub(super) fn moves(&self) -> u64 {
        self.moves
    }

    fn focus(&self) -> TermId {
        self.focus.expect("a search starts at a term")
    }

    /// Moves the focus to one of its children.
    fn descend(&mut self, store: &TermStore, side: Side) {
        let node = self.focus();
        let child = match (side, store.node(node)) {
            (Side::Body, Node::Abs(body)) => body,
            (Side::Function, Node::App(function, _)) => function,
            (Side::Argument, Node::App(_, argument)) => argument,
            (side, node) => unreachable!("{node:?} has no {side:?}"),
        };
        self.path.push(Crumb { node, side });
        self.focus = Some(child);
        self.moves += 1;
    }

    /// Moves the focus to its parent and returns the side it came up from,
    /// or `None` if the focus is the whole term.
    fn ascend(&mut self, store: &mut TermStore) -> Option<Side> {
        let crumb = self.path.pop()?;
        self.moves += 1;
        if self.path.len() < self.stale {
            self.stale = self.path.len();
            self.focus = Some(rebuilt(store, crumb, self.focus()));
        } else {
            self.focus = Some(crumb.node);
        }
        Some(crumb.side)
    }

    /// The side of its parent that the focus is on.
    fn side(&self) -> Option<Side> {
        self.path.last().map(|crumb| crumb.side)
    }

    /// Normal order: the first redex met when the term is read from the
    /// left, an application before anything inside it.
    ///
    /// Everything to the left of the path is normal and no ancestor of the
    /// focus is a redex: that was so when the last redex was chosen, and
    /// contracting it changed nothing outside it, with one exception. A
    /// contractum that is an abstraction in function position makes a
    /// redex of its parent, which is then the outermost there is.
    fn next_leftmost_outermost(&mut self, store: &mut TermStore) -> Option<TermId> {
        loop {
            let focus = self.focus();
            if store.is_abs(focus) && self.side() == Some(Side::Function) {
                self.ascend(store);
                return self.focus;
            }
            if store.has_redex(focus) {
                break;
            }
            // Nothing left here: on to what comes next to the right, which
            // is somewhere in an ancestor.
            self.ascend(store)?;
        }
        loop {
            let focus = self.focus();
            match store.node(focus) {
                Node::Var(_) => unreachable!("a variable contains no redex"),
                Node::Abs(_) => self.descend(store, Side::Body),
                Node::App(function, _) if store.is_abs(function) => return Some(focus),
                Node::App(function, _) if store.has_redex(function) => {
                    self.descend(store, Side::Function);
                }
                Node::App(..) => self.descend(store, Side::Argument),
            }
        }
    }

    /// Applicative order: the first redex, read from the left, that has no
    /// redex inside it.
    ///
    /// The function part of every application the path leaves by its
    /// argument is normal, and so is everything the cursor has come up out
    /// of. A subterm that has just become normal can make a redex of the
    /// application it is part of, which the store's own flags then show.
    fn next_leftmost_innermost(&mut self, store: &mut TermStore) -> Option<TermId> {
        while store.is_normal(self.focus()) {
            self.ascend(store)?;
        }
        loop {
            let focus = self.focus();
            match store.node(focus) {
                Node::Var(_) => unreachable!("a variable contains no redex"),
                Node::Abs(_) => self.descend(store, Side::Body),
                Node::App(function, _) if store.has_redex(function) => {
                    self.descend(store, Side::Function);
                }
                Node::App(_, argument) if store.has_redex(argument) => {
                    self.descend(store, Side::Argument);
                }
                Node::App(..) => return Some(focus),
            }
        }
    }

    /// Call by name: the head redex, at the end of the chain of functions
    /// that starts at the root, and nothing else.
    fn next_head(&mut self, store: &mut TermStore) -> Option<TermId> {
        loop {
            let focus = self.focus();
            match store.node(focus) {
                Node::Var(_) => return None,
                // An abstraction at the head takes the next argument, if
                // the chain has one.
                Node::Abs(_) => {
                    self.side()?;
                    self.ascend(store);
                    return self.focus;
                }
                Node::App(function, _) if store.is_abs(function) => return Some(focus),
                Node::App(..) => self.descend(store, Side::Function),
            }
        }
    }

    /// Call by value: function before argument before the application
    /// itself, never entering an abstraction.
    fn next_call_by_value(&mut self, store: &mut TermStore) -> Option<TermId> {
        loop {
            let focus = self.focus();
            if !self.is_settled(store, focus) {
                let Node::App(function, argument) = store.node(focus) else {
                    unreachable!("only an application can be unsettled");
                };
                if !self.is_settled(store, function) {
                    self.descend(store, Side::Function);
                    continue;
                }
                if !self.is_settled(store, argument) {
                    self.descend(store, Side::Argument);
                    continue;
                }
                if store.is_abs(function) {
                    return Some(focus);
                }
                self.settled.insert(focus);
            }
            // The focus has no call-by-value redex: on to its parent, which
            // looks at its argument next or at itself.
            self.ascend(store)?;
        }
    }

    /// Whether `term` is known to have no call-by-value redex: it is a
    /// variable, an abstraction, or an application found to have none.
    fn is_settled(&self, store: &TermStore, term: TermId) -> bool {
        match store.node(term) {
            Node::Var(_) | Node::Abs(_) => true,
            Node::App(..) => self.settled.contains(term),
        }
    }
}

/// The node of `crumb` with `child` in place of the child the path went
/// into.
fn rebuilt(store: &mut TermStore, crumb: Crumb, child: TermId) -> TermId {
    match (crumb.side, store.node(crumb.node)) {
        (Side::Body, Node::Abs(_)) => store.abs(child),
        (Side::Function, Node::App(_, argument)) => store.app(child, argument),
        (Side::Argument, Node::App(function, _)) => store.app(function, child),
        (side, node) => unreachable!("{node:?} has no {side:?}"),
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
            .map(|crumb| match crumb.side {
                Side::Body => 'B',
                Side::Function => 'F',
                Side::Argument => 'A',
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
        let nodes = store.len();
        let located = locator.locate(&mut store, term, strategy);
        assert_eq!(store.len(), nodes, "a search from the root builds nothing");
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
        path.iter().fold(root, |term, crumb| {
            assert_eq!(crumb.node, term, "the crumb remembers the node it passed");
            match (crumb.side, store.node(term)) {
                (Side::Body, Node::Abs(body)) => body,
                (Side::Function, Node::App(function, _)) => function,
                (Side::Argument, Node::App(_, argument)) => argument,
                (side, node) => panic!("{side:?} does not fit node {node:?}"),
            }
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
                if let Some(redex) = locator.locate(&mut store, term, strategy) {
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
            assert!(locator.locate(&mut store, nested, strategy).is_some());
            assert_eq!(locator.path().len(), 3);
            assert_eq!(locator.moves(), 3);
            assert_eq!(locator.locate(&mut store, normal, strategy), None);
            assert!(locator.path().is_empty(), "the path of the earlier search is gone");
            assert_eq!(locator.moves(), 0, "a normal form is known by its flag");
        }
    }

    #[test]
    fn a_locator_starts_afresh_in_another_store() {
        let mut locator = Locator::default();
        let mut first = TermStore::new();
        let stuck = parse(&mut first, "b a", &[]);
        assert_eq!(locator.locate(&mut first, stuck, Strategy::CallByValue), None);
        assert!(locator.settled.contains(stuck), "remembered for the next search in this store");

        // The same handle, but a redex: `I b`.
        let mut second = TermStore::new();
        let redex = parse(&mut second, &format!("{IDENTITY} b"), &[]);
        assert_eq!(stuck, redex);
        assert_eq!(locator.locate(&mut second, redex, Strategy::CallByValue), Some(redex));
        // And back: what was learned about the first store went with it,
        // so it is found out again, not taken from the second.
        assert_eq!(locator.locate(&mut first, stuck, Strategy::CallByValue), None);
        // A clone is another store as well, though it has the same terms.
        let mut clone = second.clone();
        assert_eq!(locator.locate(&mut clone, redex, Strategy::CallByValue), Some(redex));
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
            assert_eq!(locator.locate(&mut store, term, Strategy::CallByValue), Some(expected));
            assert_eq!(trail(&locator), "FA");
        }
    }

    /// Contracts the redex in focus by hand: `(λ. body) argument` for a
    /// body that does not use its variable or is the variable itself.
    fn contract(store: &mut TermStore, locator: &mut Locator, redex: TermId, contractum: &str) {
        assert!(store.is_redex(redex));
        let contractum = parse(store, contractum, &[]);
        locator.replace(contractum);
    }

    #[test]
    fn the_search_goes_on_from_the_redex_that_was_contracted() {
        // a (I (I b)) (I a), in applicative order: the inner `I b`, then
        // the `I b` that is left of the outer one, then `I a` next door.
        let mut store = TermStore::new();
        let source = format!("a ({IDENTITY} ({IDENTITY} b)) ({IDENTITY} a)");
        let term = parse(&mut store, &source, &[]);
        let identity_b = parse(&mut store, &format!("{IDENTITY} b"), &[]);
        let identity_a = parse(&mut store, &format!("{IDENTITY} a"), &[]);
        let mut locator = Locator::default();
        let strategy = Strategy::ApplicativeOrder;

        assert_eq!(locator.locate(&mut store, term, strategy), Some(identity_b));
        assert_eq!((trail(&locator).as_str(), locator.moves()), ("FAA", 3));
        contract(&mut store, &mut locator, identity_b, "b");

        // One move up: the application the contractum is the argument of.
        assert_eq!(locator.next(&mut store, strategy), Some(identity_b));
        assert_eq!((trail(&locator).as_str(), locator.moves()), ("FA", 4));
        contract(&mut store, &mut locator, identity_b, "b");

        // Up twice to `a b (I a)`, and down into its argument.
        assert_eq!(locator.next(&mut store, strategy), Some(identity_a));
        assert_eq!((trail(&locator).as_str(), locator.moves()), ("A", 7));
        contract(&mut store, &mut locator, identity_a, "a");

        assert_eq!(locator.next(&mut store, strategy), None);
        assert_eq!((trail(&locator).as_str(), locator.moves()), ("", 8));
        let expected = parse(&mut store, "a b a", &[]);
        assert_eq!(locator.whole(&mut store), expected);
    }

    #[test]
    fn the_whole_term_is_the_focus_in_its_place_and_asking_changes_nothing() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &format!("λz. a ({IDENTITY} z) ({IDENTITY} b)"), &[]);
        let redex = parse(&mut store, &format!("{IDENTITY} z"), &["z"]);
        let mut locator = Locator::default();
        assert_eq!(locator.locate(&mut store, term, Strategy::NormalOrder), Some(redex));
        assert_eq!(trail(&locator), "BFA");
        // Nothing replaced: the whole is the term, and nothing is built.
        let nodes = store.len();
        assert_eq!(locator.whole(&mut store), term);
        assert_eq!(store.len(), nodes);

        let z = parse(&mut store, "z", &["z"]);
        locator.replace(z);
        let after = parse(&mut store, &format!("λz. a z ({IDENTITY} b)"), &[]);
        assert_eq!(locator.whole(&mut store), after);
        assert_eq!(follow(&store, after, locator.path()), z, "the path is that of the new term");
        let nodes = store.len();
        assert_eq!(locator.whole(&mut store), after, "asking again");
        assert_eq!(store.len(), nodes);
        // And the search goes on from there all the same.
        let next = parse(&mut store, &format!("{IDENTITY} b"), &["z"]);
        assert_eq!(locator.next(&mut store, Strategy::NormalOrder), Some(next));
        assert_eq!(trail(&locator), "BA");
    }

    #[test]
    fn a_contractum_that_is_an_abstraction_makes_a_redex_of_the_application_around_it() {
        // I (λz. z) a b: the head redex leaves an abstraction in function
        // position, and every strategy that looks there takes its parent.
        let source = format!("{IDENTITY} (λz. z) a b");
        for strategy in Strategy::ALL {
            let mut store = TermStore::new();
            let term = parse(&mut store, &source, &[]);
            let first = parse(&mut store, &format!("{IDENTITY} (λz. z)"), &[]);
            let second = parse(&mut store, "(λz. z) a", &[]);
            let mut locator = Locator::default();
            assert_eq!(locator.locate(&mut store, term, strategy), Some(first), "{strategy:?}");
            assert_eq!(trail(&locator), "FF");
            contract(&mut store, &mut locator, first, "λz. z");
            assert_eq!(locator.next(&mut store, strategy), Some(second), "{strategy:?}");
            assert_eq!(trail(&locator), "F");
            contract(&mut store, &mut locator, second, "a");
            assert_eq!(locator.next(&mut store, strategy), None, "{strategy:?}");
            let expected = parse(&mut store, "a b", &[]);
            assert_eq!(locator.whole(&mut store), expected, "{strategy:?}");
        }
    }

    #[test]
    fn each_search_from_where_the_last_ended_finds_what_a_search_from_the_root_finds() {
        let sources = [
            format!("(λx. x x) ({IDENTITY} {IDENTITY}) ({IDENTITY} a)"),
            format!("λy z. z ({IDENTITY} y) ({IDENTITY} {IDENTITY} z)"),
            format!("a (λz. z ({IDENTITY} a)) ({IDENTITY} b)"),
            format!("{IDENTITY} ({IDENTITY} a) ({IDENTITY} b) (λz. {IDENTITY} z)"),
            format!("(λx. a) ({IDENTITY} b) ({IDENTITY} {IDENTITY} {IDENTITY})"),
            format!("(λf. f (f a)) (λx. {IDENTITY} x b)"),
            format!("(λx. λy. y x) ({IDENTITY} a) (λz. z {IDENTITY} b)"),
        ];
        let mut steps = 0;
        for source in &sources {
            for strategy in Strategy::ALL {
                let mut store = TermStore::new();
                let term = parse(&mut store, source, &[]);
                let mut instantiator = lambda_term::operations::Instantiator::new();
                let mut resumed = Locator::default();
                let mut fresh = Locator::default();
                resumed.start(&store, term);
                loop {
                    let found = resumed.next(&mut store, strategy);
                    // The same question asked of the whole term, from its root.
                    let whole = resumed.whole(&mut store);
                    let expected = fresh.locate(&mut store, whole, strategy);
                    assert_eq!(found, expected, "{strategy:?} on {source} after {steps} steps");
                    let Some(redex) = found else { break };
                    assert_eq!(
                        trail(&resumed),
                        trail(&fresh),
                        "{strategy:?} on {source} after {steps} steps"
                    );
                    let Node::App(function, argument) = store.node(redex) else { unreachable!() };
                    let Node::Abs(body) = store.node(function) else { unreachable!() };
                    let contractum =
                        instantiator.instantiate(&mut store, body, argument).unwrap().term;
                    resumed.replace(contractum);
                    steps += 1;
                }
            }
        }
        assert!(steps >= 60, "the terms take some reducing: {steps}");
    }
}
