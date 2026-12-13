//! Linking: a term with its definitions bound once.

use std::collections::{HashMap, HashSet};

use lambda_term::option::named_option;
use lambda_term::traversal::{Folded, tabulate};
use lambda_term::{Index, Node, TermId, TermStore, TermTable};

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

/// What linking makes small: see [`Library::link_with`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum LinkMeasure {
    /// The length of the term in binary lambda calculus, in which a
    /// variable costs a bit for every binder between it and its own, so
    /// that a small definition used deep inside a term costs fewer bits
    /// written out than referred to.
    #[default]
    Bits,
    /// The number of nodes of the term written out as a tree, as text
    /// writes it, in which a variable is one word however far its binder.
    Nodes,
}

named_option! {
    LinkMeasure: "measure of linking" {
        Bits => "bits",
        Nodes => "nodes",
    }
}

/// How [`Library::link_with`] links.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct LinkOptions {
    /// What the linked term is made small in.
    pub measure: LinkMeasure,
}

impl Library {
    /// [`link_with`](Self::link_with) by the default measure, the length
    /// in binary lambda calculus.
    ///
    /// # Panics
    ///
    /// As [`link_with`](Self::link_with).
    pub fn link(&mut self, term: TermId) -> Linked {
        self.link_with(term, LinkOptions::default())
    }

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
    /// What can be bound is every subterm that is the term of a
    /// definition, be it a definition of the library, an internal one of a
    /// family or a local one of a file, however the subterm came to be
    /// there. What is bound is chosen by the [measure](LinkOptions::measure)
    /// the linked term is to be small in, and the linked term is never
    /// larger in it than `term`. A term that uses no definition worth
    /// binding is returned as it is.
    ///
    /// * By [nodes](LinkMeasure::Nodes), a definition is bound if that
    ///   makes the tree smaller, decided from the outside in: one that is
    ///   used once, or is as small as a variable and its binding, stays
    ///   spliced in.
    /// * By [bits](LinkMeasure::Bits), the choice is made smaller until no
    ///   definition can be bound or left spliced in to make the encoding
    ///   in binary lambda calculus shorter, from the better of the choice
    ///   by nodes and binding nothing. A variable costs a bit for every
    ///   binder between it and its own, so a definition such as `true`,
    ///   used deep inside a term, stays spliced in, and one used once can
    ///   be bound, when the variables inside it then sit nearer their
    ///   binders. Every choice is counted on the graph, exactly, without
    ///   building it; a term whose encoding is too long to count, 2⁶⁴ bits
    ///   or more however it is linked, is linked by nodes.
    ///
    /// ```
    /// use lambda_library::{LinkMeasure, LinkOptions, Library};
    /// use lambda_syntax::blc;
    /// use lambda_term::analysis::measure;
    ///
    /// let mut library = Library::new();
    /// library.define("twice", "λf x. f (f x)")?;
    /// library.define("thrice", "λf x. f (f (f x))")?;
    /// let term = library.parse("twice thrice (thrice twice) (twice twice thrice)")?;
    /// let linked = library.link(term);
    /// assert_eq!(linked.bindings, 2);
    /// let spliced_bits = blc::encoded_length(library.store(), term);
    /// let linked_bits = blc::encoded_length(library.store(), linked.term);
    /// assert!(linked_bits < spliced_bits, "{linked_bits} < {spliced_bits}");
    ///
    /// let by_nodes = library.link_with(term, LinkOptions { measure: LinkMeasure::Nodes });
    /// let spliced_size = measure(library.store(), term).tree_nodes;
    /// let linked_size = measure(library.store(), by_nodes.term).tree_nodes;
    /// assert!(linked_size < spliced_size, "{linked_size} < {spliced_size}");
    /// # Ok::<(), lambda_library::Error>(())
    /// ```
    ///
    /// Linking cannot fail on the library's own terms: its definitions
    /// are closed, and so is everything built from them and from encoded
    /// values. A term from elsewhere can be asked first with
    /// [`TermStore::is_closed`].
    ///
    /// # Panics
    ///
    /// Panics if `term` is not closed: the bindings around it would capture
    /// its free variables. Panics also if a variable of the linked term
    /// would need an index beyond [`Index::MAX`], which takes a term that is
    /// some two billion binders deep: a store that large is out of memory
    /// first.
    pub fn link_with(&mut self, term: TermId, options: LinkOptions) -> Linked {
        assert!(
            self.store.is_closed(term),
            "only a closed term can be linked, and this one needs {} more binder(s)",
            self.store.free_depth(term)
        );
        let named: HashSet<TermId> = self.namespace.named_terms().iter().copied().collect();
        let reached = Reached::new(&self.store, &named, term);
        let by_nodes = reached.bound_by_nodes();
        let chosen = match options.measure {
            LinkMeasure::Nodes => by_nodes,
            LinkMeasure::Bits => Written::new(&reached).bound_by_bits(by_nodes),
        };
        Plan::new(&reached, &chosen).build(&mut self.store, term)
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
    /// The bits of those nodes in binary lambda calculus. Saturating.
    own_bits: u64,
    /// The definitions mentioned, in the order they are first met.
    mentions: Vec<Mentioned>,
}

/// A definition that a term mentions, and where.
#[derive(Clone, Copy, Debug)]
struct Mentioned {
    /// The definition's term.
    term: TermId,
    /// The number of times it occurs in the tree. Saturating.
    count: u64,
    /// The sum of the depths at which it occurs, each the number of
    /// binders between the occurrence and the top of the term. Saturating.
    depths: u64,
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
        // How often each node occurs in the tree, and the sum of the depths
        // at which it does.
        let mut occurrences: HashMap<TermId, (u64, u64)> = HashMap::from([(root, (1, 0))]);
        let mut skeleton = Self { own_nodes: 0, own_bits: 0, mentions: Vec::new() };
        for &node in order.iter().rev() {
            let (count, depths) = occurrences[&node];
            if node != root && named.contains(&node) {
                skeleton.mentions.push(Mentioned { term: node, count, depths });
                continue;
            }
            skeleton.own_nodes = skeleton.own_nodes.saturating_add(count);
            let mut reach = |child: TermId, deeper: u64| {
                let (reached, at) = occurrences.entry(child).or_insert((0, 0));
                *reached = reached.saturating_add(count);
                *at = at.saturating_add(depths).saturating_add(deeper);
            };
            let bits = match store.node(node) {
                Node::Var(index) => u64::from(index.get()) + 2,
                Node::Abs(body) => {
                    reach(body, count);
                    2
                }
                Node::App(function, argument) => {
                    reach(function, 0);
                    reach(argument, 0);
                    2
                }
            };
            skeleton.own_bits = skeleton.own_bits.saturating_add(count.saturating_mul(bits));
        }
        skeleton
    }

    /// The size of the tree if every mention were a single variable.
    fn size(&self) -> u64 {
        self.mentions
            .iter()
            .fold(self.own_nodes, |size, mention| size.saturating_add(mention.count))
    }
}

/// The definitions a term reaches, each after the ones it mentions, and
/// what each of them and the term consist of.
struct Reached {
    root: TermId,
    /// The definitions, each after those it mentions. A definition never
    /// reaches itself: what it mentions is a proper subterm of it.
    terms: Vec<TermId>,
    skeletons: HashMap<TermId, Skeleton>,
}

impl Reached {
    fn new(store: &TermStore, named: &HashSet<TermId>, root: TermId) -> Self {
        let mut skeletons: HashMap<TermId, Skeleton> = HashMap::new();
        skeletons.insert(root, Skeleton::new(store, named, root));
        let mut terms: Vec<TermId> = Vec::new();
        let mut path = vec![(root, 0_usize)];
        while let Some(&mut (term, ref mut next)) = path.last_mut() {
            let mention = skeletons[&term].mentions.get(*next).map(|mention| mention.term);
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
                        terms.push(term);
                    }
                }
            }
        }
        Self { root, terms, skeletons }
    }

    /// Which of the definitions to bind so that the tree is smallest,
    /// decided from the outside in: how often a definition is written
    /// depends on how often its users are, and a user that stays spliced in
    /// is written as often as it is used.
    fn bound_by_nodes(&self) -> Vec<bool> {
        let mut written: HashMap<TermId, u64> = HashMap::from([(self.root, 1)]);
        let mut uses: HashMap<TermId, u64> = HashMap::new();
        let mut is_bound: HashSet<TermId> = HashSet::new();
        for &term in std::iter::once(&self.root).chain(self.terms.iter().rev()) {
            let skeleton = &self.skeletons[&term];
            if term != self.root {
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
            for mention in &skeleton.mentions {
                let used = uses.entry(mention.term).or_insert(0);
                *used = used.saturating_add(mention.count.saturating_mul(copies));
            }
        }
        self.terms.iter().map(|term| is_bound.contains(term)).collect()
    }
}

/// What the term and the definitions it reaches write of their own, and
/// where each mentions which: enough to count the bits of the linked term
/// for any choice of definitions to bind, on the graph.
struct Written {
    /// For every definition, in the order of [`Reached::terms`], and then
    /// for the term, the bits of its own nodes.
    own_bits: Vec<u64>,
    /// For each of the same, what it mentions.
    mentions: Vec<Vec<Use>>,
}

/// A mention of a definition, in [`Written`].
#[derive(Clone, Copy, Debug)]
struct Use {
    /// The definition's place in the order of [`Reached::terms`].
    place: usize,
    /// How often it is mentioned. Saturating.
    count: u64,
    /// The sum of the depths at which it is. Saturating.
    depths: u64,
}

/// What a definition costs written out where it is used, as a function of
/// where: `bits + variables · (depth + scope) − positions`, for a copy
/// under `depth` binders of its own place, in a place inside `scope`
/// binders of definitions. A variable of a bound definition costs two bits
/// and one more for every binder between it and its own.
#[derive(Clone, Copy, Debug)]
struct Cost {
    /// The bits at depth and scope zero, but for the positions. Saturating.
    bits: u64,
    /// The variables of bound definitions it holds. Saturating.
    variables: u64,
    /// The sum of the positions among the binders of the definitions those
    /// variables stand for. Saturating.
    positions: u64,
}

impl Cost {
    /// The bits of a copy at depth zero inside `scope` binders: as many as
    /// a written term has, the term inside all the binders and a bound
    /// definition inside those before it. Saturating.
    fn at(self, scope: u64) -> u64 {
        let total = self.bits.saturating_add(self.variables.saturating_mul(scope));
        // Each variable's definition is bound before the place, so the
        // positions are fewer than the variables times the scope.
        if total == u64::MAX { total } else { total - self.positions }
    }
}

impl Written {
    fn new(reached: &Reached) -> Self {
        let place: HashMap<TermId, usize> =
            reached.terms.iter().enumerate().map(|(place, &term)| (term, place)).collect();
        let (own_bits, mentions) = reached
            .terms
            .iter()
            .chain(std::iter::once(&reached.root))
            .map(|term| {
                let skeleton = &reached.skeletons[term];
                let mentions: Vec<Use> = skeleton
                    .mentions
                    .iter()
                    .map(|mention| Use {
                        place: place[&mention.term],
                        count: mention.count,
                        depths: mention.depths,
                    })
                    .collect();
                (skeleton.own_bits, mentions)
            })
            .unzip();
        Self { own_bits, mentions }
    }

    /// The bits of the linked term that binds the definitions `bound` says,
    /// in the order of [`Reached::terms`]. Saturating.
    fn bits(&self, bound: &[bool]) -> u64 {
        let mut positions = Vec::with_capacity(bound.len());
        let mut binders = 0_u64;
        for &is_bound in bound {
            positions.push(binders);
            binders += u64::from(is_bound);
        }
        // Every definition after those it mentions, and the term last.
        let mut costs: Vec<Cost> = Vec::with_capacity(self.own_bits.len());
        for (&own_bits, mentions) in self.own_bits.iter().zip(&self.mentions) {
            let mut cost = Cost { bits: own_bits, variables: 0, positions: 0 };
            for &Use { place, count, depths } in mentions {
                if bound[place] {
                    // A variable per occurrence, of depth + 2 + scope - 1
                    // - position bits.
                    cost.bits = cost.bits.saturating_add(depths).saturating_add(count);
                    cost.variables = cost.variables.saturating_add(count);
                    let at = count.saturating_mul(positions[place]);
                    cost.positions = cost.positions.saturating_add(at);
                } else {
                    // A copy per occurrence, each under its own depth.
                    let inner = costs[place];
                    let bits = count.saturating_mul(inner.bits);
                    let deeper = depths.saturating_mul(inner.variables);
                    cost.bits = cost.bits.saturating_add(bits).saturating_add(deeper);
                    let variables = count.saturating_mul(inner.variables);
                    cost.variables = cost.variables.saturating_add(variables);
                    let at = count.saturating_mul(inner.positions);
                    cost.positions = cost.positions.saturating_add(at);
                }
            }
            costs.push(cost);
        }
        let root = costs.last().expect("the term is counted last");
        let mut total = root.at(binders);
        for ((&is_bound, cost), &position) in bound.iter().zip(&costs).zip(&positions) {
            if is_bound {
                // An abstraction and an application, and the definition
                // inside the binders before it.
                total = total.saturating_add(4).saturating_add(cost.at(position));
            }
        }
        total
    }

    /// Which definitions to bind so that the encoding is short. From each
    /// of three choices, binding nothing, binding what `by_nodes` binds and
    /// binding everything, a definition is bound or left spliced in, one at
    /// a time from the outside in, wherever that makes the encoding shorter
    /// (or, left spliced in, no longer), until none does; the shortest of
    /// the three is kept, the one with fewer bindings if two are as short.
    /// Each change makes the encoding shorter or binds one definition
    /// fewer, so each search ends, and where it ends every bound definition
    /// makes the encoding shorter. Starting from everything finds the
    /// definitions that pay only together: one used once, whose variables
    /// sit nearer the definitions they stand for once it is bound.
    ///
    /// An encoding of 2⁶⁴ bits or more is not counted, and if even the
    /// shortest is that long, what `by_nodes` binds is bound.
    fn bound_by_bits(&self, by_nodes: Vec<bool>) -> Vec<bool> {
        let places = by_nodes.len();
        let (bound, bits) = [vec![false; places], by_nodes.clone(), vec![true; places]]
            .into_iter()
            .map(|start| self.improved(start))
            .min_by_key(|(bound, bits)| (*bits, bound.iter().filter(|&&is_bound| is_bound).count()))
            .expect("three choices are searched");
        if bits == u64::MAX { by_nodes } else { bound }
    }

    /// `bound` changed one definition at a time while that makes the
    /// encoding shorter, or no longer with one binding fewer; and its bits.
    fn improved(&self, mut bound: Vec<bool>) -> (Vec<bool>, u64) {
        let mut best = self.bits(&bound);
        let mut changed = true;
        while changed {
            changed = false;
            for place in (0..bound.len()).rev() {
                bound[place] = !bound[place];
                let bits = self.bits(&bound);
                if bits < best || (bits == best && !bound[place]) {
                    best = bits;
                    changed = true;
                } else {
                    bound[place] = !bound[place];
                }
            }
        }
        (bound, best)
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
    /// The definitions of `reached` that `chosen` says, in its order.
    fn new(reached: &Reached, chosen: &[bool]) -> Self {
        let bound: Vec<TermId> = reached
            .terms
            .iter()
            .zip(chosen)
            .filter(|&(_, &is_bound)| is_bound)
            .map(|(&term, _)| term)
            .collect();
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
