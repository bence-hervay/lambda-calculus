//! Linking: a term with its definitions bound once.

use std::collections::{HashMap, HashSet};
use std::fmt;

use lambda_term::traversal::{Folded, tabulate};
use lambda_term::{Depth, Index, Node, TermId, TermStore, TermTable};

use super::Library;

#[cfg(test)]
mod tests;

/// A linked term: see [`Library::link`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Linked {
    /// The linked term, in the library's store.
    pub term: TermId,
    /// The number of definitions the term binds. Contracting that many
    /// redexes, outermost first, gives back the term that was linked.
    pub bindings: u32,
}

/// Why a term could not be linked.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LinkError {
    /// The term has free variables, which the bindings around it would
    /// capture.
    NotClosed {
        /// How many enclosing binders the term would need to be closed.
        free_depth: Depth,
    },
}

impl fmt::Display for LinkError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotClosed { free_depth } => write!(
                formatter,
                "the term is not closed (it needs {free_depth} more binder(s)), so it cannot be \
                 linked"
            ),
        }
    }
}

impl std::error::Error for LinkError {}

impl Library {
    /// The term with the definitions it uses bound once each, instead of
    /// spliced in wherever they are mentioned.
    ///
    /// Mentioning a definition splices its term in. In the store that costs
    /// nothing, because equal terms exist once, but written out as a tree
    /// (as text, or as bits of binary lambda calculus) a term then contains
    /// a copy of `binary_add` for every mention of it, inside copies of
    /// whatever mentions that. The linked term says the same with each
    /// definition written once:
    ///
    /// ```text
    /// (λd₀. (λd₁. … body …) definition₁) definition₀
    /// ```
    ///
    /// where the body and the later definitions refer to the bound ones by
    /// variable. It is an ordinary closed term in the library's store, and
    /// contracting its outermost redex [`bindings`](Linked::bindings) times
    /// gives back exactly `term`, so the two have the same normal form.
    ///
    /// What is bound is every subterm that is the term of a definition, be
    /// it a definition of the library, an internal one of a family or a
    /// local one of a file, however the subterm came to be there. A
    /// definition is bound only if that makes the tree smaller: one that is
    /// used once, or is as small as a variable and its binding, stays
    /// spliced in. A term that uses no definition worth binding is returned
    /// as it is.
    ///
    /// ```
    /// use lambda_library::Library;
    /// use lambda_term::analysis::measure;
    ///
    /// let mut library = Library::new();
    /// library.define("twice", "λf x. f (f x)")?;
    /// library.define("thrice", "λf x. f (f (f x))")?;
    /// let term = library.parse("twice thrice (thrice twice) (twice twice thrice)")?;
    /// let linked = library.link(term)?;
    /// assert_eq!(linked.bindings, 2);
    /// let spliced_size = measure(library.store(), term).tree_nodes;
    /// let linked_size = measure(library.store(), linked.term).tree_nodes;
    /// assert!(linked_size < spliced_size, "{linked_size} < {spliced_size}");
    /// # Ok::<(), lambda_library::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Fails if `term` is not closed.
    ///
    /// # Panics
    ///
    /// Panics if a variable of the linked term would need an index beyond
    /// [`Index::MAX`], which takes a term that is some two billion binders
    /// deep: a store that large is out of memory first.
    pub fn link(&mut self, term: TermId) -> Result<Linked, LinkError> {
        if !self.store.is_closed(term) {
            return Err(LinkError::NotClosed { free_depth: self.store.free_depth(term) });
        }
        let named: HashSet<TermId> = self.namespace.named_terms().iter().copied().collect();
        let plan = Plan::new(&self.store, &named, term);
        Ok(plan.build(&mut self.store, term))
    }
}

/// The size of `root` written out as a tree in which every subterm that is
/// one of `mentioned` counts as a single node: the size of a definition as
/// its text writes it, each definition it mentions by name one word.
/// Saturates at `u64::MAX`.
///
/// A subterm that equals a mentioned definition counts as a mention of it
/// even where the text spells it out: in the store the two are one term.
pub(crate) fn own_nodes(store: &TermStore, mentioned: &HashSet<TermId>, root: TermId) -> u64 {
    if mentioned.contains(&root) {
        // The definition is another name for one it mentions.
        return 1;
    }
    Skeleton::new(store, mentioned, root).size()
}

/// What a term or a definition consists of when the definitions it mentions
/// are left out.
struct Skeleton {
    /// The number of nodes of the tree that belong to no mentioned
    /// definition, mentions themselves not counted. Saturating.
    own_nodes: u64,
    /// The definitions mentioned, in the order they are first met, each
    /// with the number of times it occurs in the tree. Saturating.
    mentions: Vec<(TermId, u64)>,
}

impl Skeleton {
    /// Takes `root` apart: walks its graph from the top and stops at every
    /// subterm that a definition names.
    fn new(store: &TermStore, named: &HashSet<TermId>, root: TermId) -> Self {
        // Children before parents, so that the reverse hands every node the
        // number of paths that lead to it before the node is expanded.
        let mut order = Vec::new();
        let mut seen: HashSet<TermId> = HashSet::new();
        let mut pending = vec![(root, false)];
        while let Some((node, expanded)) = pending.pop() {
            if expanded {
                order.push(node);
                continue;
            }
            if !seen.insert(node) {
                continue;
            }
            pending.push((node, true));
            if node != root && named.contains(&node) {
                continue;
            }
            match store.node(node) {
                Node::Var(_) => {}
                Node::Abs(body) => pending.push((body, false)),
                Node::App(function, argument) => {
                    pending.push((argument, false));
                    pending.push((function, false));
                }
            }
        }
        let mut occurrences: HashMap<TermId, u64> = HashMap::from([(root, 1)]);
        let mut skeleton = Self { own_nodes: 0, mentions: Vec::new() };
        for &node in order.iter().rev() {
            let count = occurrences[&node];
            if node != root && named.contains(&node) {
                skeleton.mentions.push((node, count));
                continue;
            }
            skeleton.own_nodes = skeleton.own_nodes.saturating_add(count);
            let mut reach = |child: TermId| {
                let reached = occurrences.entry(child).or_insert(0);
                *reached = reached.saturating_add(count);
            };
            match store.node(node) {
                Node::Var(_) => {}
                Node::Abs(body) => reach(body),
                Node::App(function, argument) => {
                    reach(function);
                    reach(argument);
                }
            }
        }
        skeleton
    }

    /// The size of the tree if every mention were a single variable.
    fn size(&self) -> u64 {
        self.mentions.iter().fold(self.own_nodes, |size, &(_, count)| size.saturating_add(count))
    }
}

/// Which definitions a term binds, and in which order.
struct Plan {
    /// The definitions to bind, each after the ones it mentions, with its
    /// position among the binders counted from the outermost.
    bound: Vec<TermId>,
    positions: HashMap<TermId, u32>,
}

impl Plan {
    fn new(store: &TermStore, named: &HashSet<TermId>, root: TermId) -> Self {
        // Every definition the term reaches, each after those it mentions.
        // A definition never reaches itself: what it mentions is a proper
        // subterm of it.
        let mut skeletons: HashMap<TermId, Skeleton> = HashMap::new();
        skeletons.insert(root, Skeleton::new(store, named, root));
        let mut reached: Vec<TermId> = Vec::new();
        let mut path = vec![(root, 0_usize)];
        while let Some(&mut (term, ref mut next)) = path.last_mut() {
            let mention = skeletons[&term].mentions.get(*next).map(|&(mention, _)| mention);
            *next += 1;
            match mention {
                Some(mention) if skeletons.contains_key(&mention) => {}
                Some(mention) => {
                    skeletons.insert(mention, Skeleton::new(store, named, mention));
                    path.push((mention, 0));
                }
                None => {
                    path.pop();
                    if term != root {
                        reached.push(term);
                    }
                }
            }
        }

        // Decide from the outside in: how often a definition is written
        // depends on how often its users are, and a user that stays spliced
        // in is written as often as it is used.
        let mut written: HashMap<TermId, u64> = HashMap::from([(root, 1)]);
        let mut uses: HashMap<TermId, u64> = HashMap::new();
        let mut is_bound: HashSet<TermId> = HashSet::new();
        for &term in std::iter::once(&root).chain(reached.iter().rev()) {
            let skeleton = &skeletons[&term];
            if term != root {
                let used = uses.get(&term).copied().unwrap_or(0);
                // Binding writes the definition once, plus a variable per
                // use, an abstraction and an application; splicing writes
                // it once per use.
                let saves =
                    used.saturating_sub(1).saturating_mul(skeleton.size().saturating_sub(1));
                let bind = saves > 3;
                if bind {
                    is_bound.insert(term);
                }
                written.insert(term, if bind { 1 } else { used });
            }
            let copies = written[&term];
            for &(mention, count) in &skeleton.mentions {
                let used = uses.entry(mention).or_insert(0);
                *used = used.saturating_add(count.saturating_mul(copies));
            }
        }

        let bound: Vec<TermId> =
            reached.into_iter().filter(|term| is_bound.contains(term)).collect();
        let positions = bound
            .iter()
            .enumerate()
            .map(|(position, &term)| {
                let position = u32::try_from(position).expect("a store holds fewer than 2³² terms");
                (term, position)
            })
            .collect();
        Self { bound, positions }
    }

    /// Builds the linked term in `store`.
    fn build(&self, store: &mut TermStore, root: TermId) -> Linked {
        let bindings = u32::try_from(self.bound.len()).expect("a store holds fewer than 2³² terms");
        if bindings == 0 {
            return Linked { term: root, bindings };
        }
        // Whether a term has a bound definition somewhere inside it, or is
        // one: only such terms change.
        let mut mentions_bound: TermTable<bool> = TermTable::new();
        let mut changes = |store: &TermStore, term: TermId| {
            tabulate(store, term, &mut mentions_bound, |term, folded| {
                self.positions.contains_key(&term)
                    || match folded {
                        Folded::Var(_) => false,
                        Folded::Abs(body) => body,
                        Folded::App(function, argument) => function || argument,
                    }
            })
        };
        changes(store, root);
        for &definition in &self.bound {
            changes(store, definition);
        }

        // The definition at position i stands in the scope of the i binders
        // before it, and the root in the scope of all of them.
        let definitions: Vec<TermId> = self
            .bound
            .iter()
            .zip(0..)
            .map(|(&definition, scope)| self.rewrite(store, &mentions_bound, definition, scope))
            .collect();
        let mut term = self.rewrite(store, &mentions_bound, root, bindings);
        for &definition in definitions.iter().rev() {
            let binder = store.abs(term);
            term = store.app(binder, definition);
        }
        Linked { term, bindings }
    }

    /// `root` with every bound definition inside it replaced by the
    /// variable of its binder, for a place in the scope of the first
    /// `scope` binders. `root` itself is kept even if it is bound: this is
    /// how a bound definition's own term is written.
    fn rewrite(
        &self,
        store: &mut TermStore,
        mentions_bound: &TermTable<bool>,
        root: TermId,
        scope: u32,
    ) -> TermId {
        // The same subterm is rewritten differently at different depths,
        // because the binders it refers to are further away.
        let mut rewritten: HashMap<(TermId, u32), TermId> = HashMap::new();
        let mut pending = vec![(root, 0_u32, false)];
        while let Some((term, depth, expanded)) = pending.pop() {
            if rewritten.contains_key(&(term, depth)) {
                continue;
            }
            let unchanged = !mentions_bound.get(term).copied().unwrap_or(false);
            let result = if unchanged {
                term
            } else if let Some(&position) = self.positions.get(&term).filter(|_| term != root) {
                let index = u64::from(depth) + u64::from(scope - 1 - position);
                let index = u32::try_from(index)
                    .ok()
                    .and_then(Index::try_new)
                    .expect("an index of the linked term is within Index::MAX");
                store.var(index)
            } else {
                match store.node(term) {
                    Node::Var(_) => term,
                    Node::Abs(body) => match rewritten.get(&(body, depth + 1)) {
                        Some(&body) if expanded => store.abs(body),
                        _ => {
                            pending.push((term, depth, true));
                            pending.push((body, depth + 1, false));
                            continue;
                        }
                    },
                    Node::App(function, argument) => {
                        let parts = (
                            rewritten.get(&(function, depth)).copied(),
                            rewritten.get(&(argument, depth)).copied(),
                        );
                        match parts {
                            (Some(function), Some(argument)) if expanded => {
                                store.app(function, argument)
                            }
                            _ => {
                                pending.push((term, depth, true));
                                pending.push((argument, depth, false));
                                pending.push((function, depth, false));
                                continue;
                            }
                        }
                    }
                }
            };
            rewritten.insert((term, depth), result);
        }
        rewritten[&(root, 0)]
    }
}
