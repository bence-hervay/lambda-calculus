//! Measuring a term: a walk over the term as a graph.

use lambda_term::traversal::{FoldMemo, Folded, fold};
use lambda_term::{Node, TermId, TermStore};
use rustc_hash::FxHashMap;

use super::limit::{TextLength, TextLimit};
use super::notation::{Notation, Punctuation, ScopeLevel};
use super::position::{APPLY, CLOSE, OPEN, Position, Shape};

/// What the text of a term comes to, as far as it is the same wherever the
/// term stands.
#[derive(Clone, Copy, Debug)]
struct Footprint {
    shape: Shape,
    /// The bytes of the text that do not depend on where the term stands:
    /// without parentheses around it, without any name, and for an
    /// abstraction without the lambda symbol, which the abstraction around
    /// it may already have written.
    fixed: u64,
    /// How many names the text contains: one for every binder and one for
    /// every variable occurrence. Saturating.
    names: u64,
    /// How many binders are nested at most inside the term.
    binders: u32,
}

impl Footprint {
    /// The footprint of a node from those of its subterms.
    fn of<N: Notation>(folded: Folded<Self>, punctuation: &Punctuation, notation: &N) -> Self {
        match folded {
            Folded::Var(index) => Self {
                shape: Shape::Variable,
                fixed: notation.variable_length(index),
                names: 1,
                binders: 0,
            },
            Folded::Abs(body) => {
                // After the binder comes the next binder of the same run, or
                // the body.
                let after_binder = match body.shape {
                    Shape::Abstraction => punctuation.between_binders,
                    Shape::Variable | Shape::Application => punctuation.before_body,
                };
                Self {
                    shape: Shape::Abstraction,
                    fixed: bytes(after_binder).saturating_add(body.fixed),
                    names: body.names.saturating_add(1),
                    binders: body.binders.saturating_add(1),
                }
            }
            Folded::App(function, argument) => Self {
                shape: Shape::Application,
                fixed: function
                    .fixed_at(Position::Function, punctuation)
                    .saturating_add(bytes(APPLY))
                    .saturating_add(argument.fixed_at(Position::Argument, punctuation)),
                names: function.names.saturating_add(argument.names),
                binders: function.binders.max(argument.binders),
            },
        }
    }

    /// The bytes of the term's text at `position`, names aside.
    fn fixed_at(self, position: Position, punctuation: &Punctuation) -> u64 {
        let lambda = match self.shape {
            Shape::Abstraction => bytes(punctuation.lambda),
            Shape::Variable | Shape::Application => 0,
        };
        let parentheses =
            if self.shape.needs_parentheses(position) { bytes(OPEN) + bytes(CLOSE) } else { 0 };
        self.fixed.saturating_add(lambda).saturating_add(parentheses)
    }
}

fn bytes(text: &str) -> u64 {
    text.len() as u64
}

/// How far measuring goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Effort {
    /// Until the length is known, whatever that takes.
    Exact,
    /// Until it is known whether the text is within this limit. The length
    /// of a text that is not is worked out exactly only as far as that
    /// takes a number of steps in proportion to the term as a graph.
    Deciding(TextLimit),
}

/// How often subterms may be entered again for their names once the text is
/// known to be too long: this many times for every distinct subterm, and
/// [`REVISITS_ALLOWED_ANYWAY`] times on top.
const REVISITS_PER_SUBTERM: usize = 4;

/// See [`REVISITS_PER_SUBTERM`].
const REVISITS_ALLOWED_ANYWAY: usize = 1 << 12;

/// The length of a text and what it took to work it out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Measured {
    /// The number of bytes [`write`](super::write::write) produces for the
    /// term.
    pub(crate) length: TextLength,
    /// The distinct subterms of the term: each was visited once for the
    /// text that is the same wherever it stands.
    pub(crate) distinct_subterms: usize,
    /// The subterms that were visited again for their names, once for each
    /// depth at which their names have different lengths.
    pub(crate) revisited_for_names: usize,
}

/// Measures the text of `term` in the given notation without writing it.
///
/// # Cost
///
/// Everything that is the same wherever a subterm stands is added up in one
/// fold over the term as a graph, so that part is linear in the number of
/// distinct subterms. That is all there is to a notation without names.
///
/// A name is as long as its binder is deep, so the same subterm can come to
/// different lengths in different places. A subterm all of whose names have
/// one length where it stands, which is every subterm of a term nested less
/// deeply than the alphabet is long, costs nothing more: its names are
/// counted, not visited. Only a subterm whose scope crosses a level at which
/// names grow longer is entered again, once for each depth at which it
/// occurs, and its subterms likewise until their names are of one length.
///
/// That is at most once for every node of the term as a tree, and a tree
/// has at most twice as many nodes as its text has bytes besides names, so
/// measuring a text never takes more steps than writing it would. It can
/// take far more than reading the graph, though: up to the number of
/// distinct subterms times the number of depths they occur at. What is done
/// about that depends on the `effort`:
///
/// * a text within the limit is always measured exactly, in a number of
///   steps in proportion to the limit at most;
/// * a text whose other bytes alone exceed the limit is measured exactly if
///   that takes no more than a fixed number of visits for every distinct
///   subterm, and otherwise reported as at least as long as those bytes;
/// * with no limit, the length is exact, whatever it takes.
pub(crate) fn measure<N: Notation>(
    store: &TermStore,
    term: TermId,
    notation: &N,
    effort: Effort,
) -> Measured {
    measure_with(store, term, notation, |fixed, distinct_subterms| match effort {
        Effort::Deciding(limit) if fixed > limit.get() => distinct_subterms
            .saturating_mul(REVISITS_PER_SUBTERM)
            .saturating_add(REVISITS_ALLOWED_ANYWAY),
        // The text may be within the limit, or there is none. The tree has
        // at most `2 * fixed + 1` nodes, which bounds the walk by itself.
        Effort::Deciding(_) | Effort::Exact => usize::MAX,
    })
}

/// Measures the text of `term`, entering at most as many subterms again for
/// their names as `revisits` allows, given the bytes of the text besides
/// names and the number of distinct subterms.
fn measure_with<N: Notation>(
    store: &TermStore,
    term: TermId,
    notation: &N,
    revisits: impl FnOnce(u64, usize) -> usize,
) -> Measured {
    let punctuation = notation.punctuation();
    let mut footprints: FoldMemo<Footprint> = FoldMemo::default();
    let root = fold(store, term, &mut footprints, |_, folded| {
        Footprint::of(folded, &punctuation, notation)
    });
    let fixed = root.fixed_at(Position::Body, &punctuation);
    let distinct_subterms = footprints.len();
    if fixed == u64::MAX {
        // Whatever the names come to, the sum has saturated.
        let length = TextLength::AtLeast(u64::MAX);
        return Measured { length, distinct_subterms, revisited_for_names: 0 };
    }
    let revisits = revisits(fixed, distinct_subterms);
    let (names, revisited_for_names) = names_length(store, term, &footprints, notation, revisits);
    let length = match names {
        Some(names) => TextLength::saturating(fixed.saturating_add(names)),
        None => TextLength::AtLeast(fixed),
    };
    Measured { length, distinct_subterms, revisited_for_names }
}

/// One step of the walk that adds up names.
enum Task {
    /// Deliver the bytes of the names of a term that stands where the next
    /// binder receives this level.
    Visit(TermId, ScopeLevel),
    /// Add the name of an abstraction's binder to what its body delivered.
    Abs(TermId, ScopeLevel),
    /// Add up what the function and the argument of an application
    /// delivered.
    App(TermId, ScopeLevel),
}

/// The bytes that all names in the text of `root` take together, and the
/// number of subterms that had to be entered to find out; or no bytes, if
/// that would have been more than `revisits` subterms.
fn names_length<N: Notation>(
    store: &TermStore,
    root: TermId,
    footprints: &FoldMemo<Footprint>,
    notation: &N,
    revisits: usize,
) -> (Option<u64>, usize) {
    // The names of a term depend on the term and on how deep it stands.
    let mut known: FxHashMap<(TermId, ScopeLevel), u64> = FxHashMap::default();
    let mut tasks = vec![Task::Visit(root, notation.outermost_level())];
    let mut delivered: Vec<u64> = Vec::new();
    while let Some(task) = tasks.pop() {
        let (key, length) = match task {
            Task::Visit(term, level) => {
                let node = store.node(term);
                if let Node::Var(index) = node {
                    delivered.push(notation.name_length(level.of_variable(index)));
                    continue;
                }
                // Every name in the term belongs to a binder between the
                // outermost its free variables reach and the innermost it
                // nests. If those are all of one length, counting is enough.
                let footprint = footprints[&term];
                let outermost = level.outwards(store.free_depth(term).get());
                let innermost = level.inwards(footprint.binders);
                if let Some(length) = notation.uniform_name_length(outermost..innermost) {
                    delivered.push(length.saturating_mul(footprint.names));
                    continue;
                }
                if let Some(&length) = known.get(&(term, level)) {
                    delivered.push(length);
                    continue;
                }
                match node {
                    Node::Var(_) => unreachable!("variables were delivered above"),
                    Node::Abs(body) => {
                        tasks.push(Task::Abs(term, level));
                        tasks.push(Task::Visit(body, level.inwards(1)));
                    }
                    Node::App(function, argument) => {
                        tasks.push(Task::App(term, level));
                        tasks.push(Task::Visit(argument, level));
                        tasks.push(Task::Visit(function, level));
                    }
                }
                continue;
            }
            Task::Abs(term, level) => {
                let body = delivered.pop().expect("the body has delivered");
                ((term, level), notation.name_length(level).saturating_add(body))
            }
            Task::App(term, level) => {
                let argument = delivered.pop().expect("the argument has delivered");
                let function = delivered.pop().expect("the function has delivered");
                ((term, level), function.saturating_add(argument))
            }
        };
        if known.len() == revisits {
            return (None, known.len());
        }
        known.insert(key, length);
        delivered.push(length);
    }
    (Some(delivered.pop().expect("the root has delivered")), known.len())
}

#[cfg(test)]
mod tests {
    use lambda_term::Index;

    use super::*;
    use crate::named::{self, NamedNotation, PrintOptions};

    /// A term that is as costly to measure as a term of its size can be: a
    /// tower of `height` binders that stands, the same subterm each time,
    /// under one, two, three and so on up to `occurrences` binders.
    ///
    /// Written as `λ. (λ. (λ. … T) T) T`. Every part of the tower `T`
    /// occurs at `occurrences` depths, and where its binders cross the
    /// step from `z9` to `a10` its names are of different lengths at each.
    fn ladder(store: &mut TermStore, occurrences: u32, height: u32) -> TermId {
        let variable = store.var(Index::ZERO);
        let tower = store.abs_many(height, variable);
        let mut term = store.abs(tower);
        for _ in 1..occurrences {
            let applied = store.app(term, tower);
            term = store.abs(applied);
        }
        term
    }

    fn measured(store: &TermStore, term: TermId, revisits: usize) -> Measured {
        let notation = NamedNotation::new(store, term, &PrintOptions::default());
        measure_with(store, term, &notation, |_, _| revisits)
    }

    #[test]
    fn the_names_walk_stops_at_exactly_the_visits_it_is_allowed() {
        let mut store = TermStore::new();
        let term = ladder(&mut store, 40, 40);
        let text = named::print(&store, term);
        let exact = measured(&store, term, usize::MAX);
        assert_eq!(exact.length, TextLength::Exactly(text.len() as u64));
        let needed = exact.revisited_for_names;
        assert!(needed > exact.distinct_subterms, "{needed} visits");

        assert_eq!(measured(&store, term, needed), exact);
        let stopped = measured(&store, term, needed - 1);
        assert_eq!(stopped.revisited_for_names, needed - 1);
        // What is left is every byte that is not part of a name, and
        // generated names are ASCII letters and digits.
        let besides_names = text.bytes().filter(|byte| !byte.is_ascii_alphanumeric()).count();
        assert_eq!(stopped.length, TextLength::AtLeast(besides_names as u64));
        assert_eq!(measured(&store, term, 0).length, stopped.length);
    }

    #[test]
    fn a_text_that_is_too_long_is_measured_in_proportion_to_the_graph() {
        // Crossing the step at 260 binders takes some 34 000 visits here,
        // of a graph of under 800 nodes.
        let mut store = TermStore::new();
        let term = ladder(&mut store, 260, 262);
        let notation = NamedNotation::new(&store, term, &PrintOptions::default());
        let exact = measure(&store, term, &notation, Effort::Exact);
        let allowed = exact.distinct_subterms * REVISITS_PER_SUBTERM + REVISITS_ALLOWED_ANYWAY;
        assert!(exact.distinct_subterms < 800, "{} subterms", exact.distinct_subterms);
        assert!(exact.revisited_for_names > 2 * allowed, "{} visits", exact.revisited_for_names);
        let TextLength::Exactly(length) = exact.length else {
            panic!("the length fits 64 bits");
        };
        assert_eq!(length, named::print(&store, term).len() as u64);

        // Far beyond the limit: the walk gives up at what it is allowed.
        let short = TextLimit::bytes(1_000);
        let refused = measure(&store, term, &notation, Effort::Deciding(short));
        assert_eq!(refused.revisited_for_names, allowed);
        let TextLength::AtLeast(bound) = refused.length else {
            panic!("the walk was cut short: {refused:?}");
        };
        assert!(short.get() < bound && bound < length, "{bound} of {length}");

        // The bound is the text besides names. A limit of exactly that
        // might still hold the text, so the length is worked out in full,
        // as it is for every limit above; one byte less, and it is not.
        for limit in [bound, length - 1, length, length + 1, u64::MAX] {
            let decided =
                measure(&store, term, &notation, Effort::Deciding(TextLimit::bytes(limit)));
            assert_eq!(decided, exact, "under a limit of {limit}");
        }
        let below = measure(&store, term, &notation, Effort::Deciding(TextLimit::bytes(bound - 1)));
        assert_eq!(below, refused);
    }

    #[test]
    fn a_text_that_is_too_long_is_measured_exactly_where_that_is_cheap() {
        // The same shape below the first step at which names grow: no
        // subterm is entered twice, whatever the limit.
        let mut store = TermStore::new();
        let term = ladder(&mut store, 12, 12);
        let notation = NamedNotation::new(&store, term, &PrintOptions::default());
        let exact = measure(&store, term, &notation, Effort::Exact);
        assert_eq!(exact.revisited_for_names, 0);
        assert_eq!(exact.length, TextLength::Exactly(named::print(&store, term).len() as u64));
        let limit = TextLimit::bytes(3);
        assert_eq!(measure(&store, term, &notation, Effort::Deciding(limit)), exact);
    }

    #[test]
    fn a_saturated_length_is_known_without_a_look_at_the_names() {
        // 300 doublings under 30 binders: every subterm occurs at one depth
        // only, but the names are of two lengths, and there are 2³⁰⁰.
        let mut store = TermStore::new();
        let mut term = store.var(Index::new(29));
        for _ in 0..300 {
            term = store.app(term, term);
        }
        let term = store.abs_many(30, term);
        let notation = NamedNotation::new(&store, term, &PrintOptions::default());
        for effort in [Effort::Exact, Effort::Deciding(TextLimit::DEFAULT)] {
            let measured = measure(&store, term, &notation, effort);
            assert_eq!(measured.length, TextLength::AtLeast(u64::MAX));
            assert_eq!(measured.revisited_for_names, 0);
        }
    }
}
