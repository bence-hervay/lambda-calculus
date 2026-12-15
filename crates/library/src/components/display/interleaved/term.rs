//! The term of a display, each distinct part made once.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::Hash;

use lambda_term::{NodeLimit, TermStore};

use super::bits::{Bits, LitRun};
use super::layout::{Form, Layout};
use crate::components::text::token::TooManyNodes;
use crate::encoding::build::Nodes;
use crate::typed::{Signature, TermType, Typed};

/// An interleaved display as a term, in either [`Form`]. Its native value
/// is its [`Bits`], whose layout says the form; the term is made by
/// [`Bits::term`] and not decoded.
pub struct Interleaved(());

impl TermType for Interleaved {
    type Value = Bits;

    fn signature() -> Signature {
        Signature::named("Interleaved")
    }
}

/// A rod, `R(h, b) = λx₀ … x_{h−1}. x_b`: `h` binders and the variable of
/// the `b`th from the outside, de Bruijn index `h − 1 − b`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Rod {
    /// The binders, `h`.
    pub height: u32,
    /// The binder the variable is bound by, from the outside, `b`.
    pub binder: u32,
}

impl Rod {
    /// The rod's variable as a de Bruijn index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.height - 1 - self.binder
    }
}

/// One slot of a cycle: a run of lit pixels, or nothing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Pair {
    /// `P[a, z)`: the run of rows `a..z`, lit.
    Run(LitRun),
    /// `U`: no run.
    Neutral,
}

impl Pair {
    /// The two rods of the pair, in the order the term has them: in a
    /// picture `R(e, b) R(L, b)`, the short rod applied to the long one;
    /// in a value `d R(L, b) R(e, b)`, the long one first, so that the
    /// short one's wire goes on down to the link below the display as the
    /// argument's. A neutral pair is `R(L, L − 1)` twice.
    #[must_use]
    pub fn rods(self, layout: Layout) -> [Rod; 2] {
        let long = layout.rod_height().0;
        match self {
            Self::Neutral => [Rod { height: long, binder: long - 1 }; 2],
            Self::Run(run) => {
                let half = layout.pixel_side().0 / 2;
                let binder = run.top * half;
                let short = Rod { height: run.bottom * half, binder };
                let long = Rod { height: long, binder };
                match layout.form() {
                    Form::Picture => [short, long],
                    Form::Value => [long, short],
                }
            }
        }
    }
}

/// The cycle of `column`: a pair for each run of lit pixels, from the
/// top, and neutral pairs after them, [`Layout::intervals`] in all.
///
/// # Panics
///
/// Panics if the display has no such column.
#[must_use]
pub fn cycle(bits: &Bits, column: u32) -> Vec<Pair> {
    let slots = bits.layout().intervals().0 as usize;
    let mut pairs: Vec<Pair> = bits.lit_runs(column).into_iter().map(Pair::Run).collect();
    pairs.resize(slots, Pair::Neutral);
    pairs
}

impl Bits {
    /// The distinct nodes of the display's term: every rod is a chain of
    /// binders that the rods of the same index share, and every repeated
    /// pair and subtree is one node. The most the term adds to a store.
    #[must_use]
    pub fn term_nodes(&self) -> u64 {
        let mut count = Distinct(0);
        make(self, &mut count);
        count.0
    }

    /// The display's term, as [`Interleaved`] and its form describe.
    ///
    /// # Errors
    ///
    /// Fails with [`TooManyNodes`], having made nothing, if the term has
    /// more distinct nodes ([`Bits::term_nodes`]) than `limit` allows.
    pub fn term(
        &self,
        store: &mut TermStore,
        limit: NodeLimit,
    ) -> Result<Typed<Interleaved>, TooManyNodes> {
        let nodes = self.term_nodes();
        if !limit.allows(nodes) {
            let nodes = usize::try_from(nodes).unwrap_or(usize::MAX);
            return Err(TooManyNodes { nodes, limit });
        }
        Ok(Typed::assume(make(self, store)))
    }
}

/// A count of the nodes a store is asked for, each request a new node: the
/// maker asks for each distinct node once.
struct Distinct(u64);

impl Nodes for Distinct {
    type Node = u64;

    fn var(&mut self, _index: u32) -> u64 {
        self.fresh()
    }

    fn abs(&mut self, _body: u64) -> u64 {
        self.fresh()
    }

    fn app(&mut self, _function: u64, _argument: u64) -> u64 {
        self.fresh()
    }
}

impl Distinct {
    fn fresh(&mut self) -> u64 {
        self.0 += 1;
        self.0
    }
}

/// Makes the term of `bits` with `nodes`, asking for each distinct node
/// once.
fn make<N: Nodes>(bits: &Bits, nodes: &mut N) -> N::Node
where
    N::Node: Hash + Eq,
{
    let layout = bits.layout();
    let shape = layout.shape();
    let cycles: Vec<Vec<Pair>> = (0..shape.columns).map(|column| cycle(bits, column)).collect();
    // The identity is the rod `R(1, 0)`; `d` is the variable at its foot.
    let identity = Rod { height: 1, binder: 0 };
    let mut wanted: Vec<Rod> = match layout.form() {
        Form::Picture => vec![identity],
        Form::Value => Vec::new(),
    };
    wanted.extend(cycles.iter().flatten().flat_map(|pair| pair.rods(layout)));
    let mut maker = Maker::new(nodes, &wanted);
    let variable = maker.variable;
    let mut made: HashMap<Pair, N::Node> = HashMap::new();
    let repeats = layout.cycles().get() as usize;
    let mut leaves = Vec::with_capacity(usize::try_from(layout.pairs().0).unwrap_or(0));
    for cycle in &cycles {
        let pairs: Vec<N::Node> = cycle
            .iter()
            .map(|&pair| {
                if let Some(&node) = made.get(&pair) {
                    return node;
                }
                let [first, second] = pair.rods(layout).map(|rod| maker.rods[&rod]);
                let node = match layout.form() {
                    Form::Picture => maker.app(first, second),
                    Form::Value => {
                        let given = maker.app(variable, first);
                        maker.app(given, second)
                    }
                };
                made.insert(pair, node);
                node
            })
            .collect();
        for _ in 0..repeats {
            leaves.extend_from_slice(&pairs);
        }
    }
    let tree = maker.balanced(&leaves);
    let padding = match layout.form() {
        Form::Picture => maker.rods[&identity],
        Form::Value => variable,
    };
    let padding = maker.balanced(&vec![padding; layout.padding().0 as usize]);
    let display = maker.app(tree, padding);
    match layout.form() {
        Form::Picture => display,
        Form::Value => maker.nodes.abs(display),
    }
}

/// What the maker has made: every rod wanted, and every application.
struct Maker<'a, N: Nodes> {
    nodes: &'a mut N,
    /// The variable of index zero, the foot of every rod of that index.
    variable: N::Node,
    rods: HashMap<Rod, N::Node>,
    applications: HashMap<(N::Node, N::Node), N::Node>,
}

impl<'a, N: Nodes> Maker<'a, N>
where
    N::Node: Hash + Eq,
{
    /// Makes the rods `wanted`: one chain of binders for each index, as
    /// high as its highest rod, over a variable of that index.
    fn new(nodes: &'a mut N, wanted: &[Rod]) -> Self {
        let mut chains: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        chains.entry(0).or_default();
        for rod in wanted {
            chains.entry(rod.index()).or_default().insert(rod.height);
        }
        let mut rods = HashMap::new();
        let mut variable = None;
        for (&index, heights) in &chains {
            let mut chain = nodes.var(index);
            if index == 0 {
                variable = Some(chain);
            }
            let highest = heights.last().copied().unwrap_or(0);
            for height in 1..=highest {
                chain = nodes.abs(chain);
                if heights.contains(&height) {
                    rods.insert(Rod { height, binder: height - 1 - index }, chain);
                }
            }
        }
        let variable = variable.expect("the chain of index zero is always made");
        Self { nodes, variable, rods, applications: HashMap::new() }
    }

    fn app(&mut self, function: N::Node, argument: N::Node) -> N::Node {
        if let Some(&node) = self.applications.get(&(function, argument)) {
            return node;
        }
        let node = self.nodes.app(function, argument);
        self.applications.insert((function, argument), node);
        node
    }

    /// `Bal(leaves)`: the first `⌊n/2⌋` leaves on the left, the rest on
    /// the right, all the way down; a single leaf is itself.
    fn balanced(&mut self, leaves: &[N::Node]) -> N::Node {
        enum Task {
            Visit { start: usize, length: usize },
            Join,
        }
        assert!(!leaves.is_empty(), "a balanced tree has a leaf");
        let mut tasks = vec![Task::Visit { start: 0, length: leaves.len() }];
        let mut made = Vec::new();
        while let Some(task) = tasks.pop() {
            match task {
                Task::Visit { start, length: 1 } => made.push(leaves[start]),
                Task::Visit { start, length } => {
                    let half = length / 2;
                    tasks.push(Task::Join);
                    tasks.push(Task::Visit { start: start + half, length: length - half });
                    tasks.push(Task::Visit { start, length: half });
                }
                Task::Join => {
                    let argument = made.pop().expect("a right subtree");
                    let function = made.pop().expect("a left subtree");
                    made.push(self.app(function, argument));
                }
            }
        }
        made.pop().expect("the tree")
    }
}
