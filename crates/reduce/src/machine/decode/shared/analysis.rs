//! The first pass: what the state is made of, what of it is shared, and
//! how far out each shared piece can be bound.
//!
//! The pass walks the state as the decoding will, from the stack and the
//! control, or from the roots of a session, and records each piece it
//! meets once, as an element of a graph:
//! a thunk, a shared closed subterm without a thunk, code in an
//! environment, an abstraction in an environment, or the frames of one
//! computation in progress. An element points at the elements its term is
//! made of, as often as its term uses them.
//!
//! Three facts come out of the graph. How often each thunk is used in the
//! term the decoding writes, counted up to two: a thunk used twice is
//! shared, and is bound once. The deepest level each element refers to,
//! which says how far out its binding can go. And an order in which every
//! element comes after the elements it refers to, so that bindings at one
//! depth can be written each before those that use it.

use lambda_term::operations::ScratchMap;
use lambda_term::{Depth, Level, Node, TermId, TermStore};

use crate::machine::code::{CodeId, GlobalId, HeadKind, Instruction};
use crate::machine::frame::Frame;
use crate::machine::heap::{Binding, Environment, HeapMark, Spine, ThunkId, ThunkState, Value};
use crate::machine::{Control, Machine};

use super::SharedFormOptions;
use super::copied::{ClosedValue, Copies};
use super::index::ElementIndex;
use super::memory::{map_bytes, vector_bytes};

/// An element of the graph, by its position.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct ElementId(u32);

impl ElementId {
    pub(super) fn from_position(position: usize) -> Self {
        Self(u32::try_from(position).expect("a state has fewer than 2^32 pieces"))
    }

    pub(super) const fn position(self) -> usize {
        self.0 as usize
    }
}

/// A computation in progress, by its position among the [`Cut`]s.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct CutId(u32);

impl CutId {
    fn from_position(position: usize) -> Self {
        Self(to_u32(position))
    }

    pub(super) const fn position(self) -> usize {
        self.0 as usize
    }
}

/// What an element is.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Key {
    /// The frames below every computation in progress, and the control if
    /// there is none; for a session, the tuple of its roots.
    Main,
    /// The frames of the computation in progress of this [`Cut`]: those
    /// above its frame, up to the next cut.
    Region(CutId),
    /// A thunk that is not a bare variable.
    Thunk(ThunkId),
    /// A shared closed subterm that has no thunk yet.
    Global(GlobalId),
    /// Code in an environment, the environment left out if the code is
    /// closed.
    Code(CodeId, Environment),
    /// An abstraction: its body in the environment outside it.
    Closure(CodeId, Environment),
}

/// What the term of a state is, inside the bindings at its root.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Top<'a> {
    /// A machine's: the frames below every computation in progress, around
    /// the control or the first of them.
    Machine,
    /// A session's: the tuple `λf. f r₀ r₁ …` of these thunks, its roots,
    /// each bound however often it is used. The stack holds the run of a
    /// root, if one is paused, and is written only as far as the roots
    /// reach it.
    Session(&'a [ThunkId]),
}

// Twelve bytes: the tables of the decoding hold one key for every element
// and for every piece of code written, past a hundred million for a large
// model's state.
const _: () = assert!(size_of::<Key>() == 12);

impl Key {
    /// Whether the element is decoded once, wherever it is used: a thunk, a
    /// computation in progress or the frames of the whole state. Code and
    /// abstractions are decoded wherever they are used.
    const fn is_decoded_once(self) -> bool {
        match self {
            Self::Main | Self::Region(_) | Self::Thunk(_) | Self::Global(_) => true,
            Self::Code(..) | Self::Closure(..) => false,
        }
    }
}

/// A computation in progress: a frame that updates a thunk or caches its
/// normal form, the lowest of those for its thunk. The frames above it, up
/// to the next cut, are what the thunk currently stands for.
#[derive(Clone, Copy, Debug)]
pub(super) struct Cut {
    /// The position of the frame on the stack.
    pub(super) position: usize,
    /// The thunk, resolved.
    pub(super) thunk: ThunkId,
    /// The number of binders the machine was under at the frame.
    pub(super) depth: Depth,
    /// Whether the thunk is being evaluated, and so holds nothing to read
    /// its levels from: the frames above it are only evaluation, and they
    /// say. Otherwise it is being read back, and its value says.
    pub(super) evaluating: bool,
}

/// One use of an element by another.
#[derive(Clone, Copy, Debug)]
struct Child {
    element: ElementId,
    /// Whether the use is part of the term: the element is written there.
    counted: bool,
    /// Whether the levels of the element count for the user's.
    scoped: bool,
    /// Whether the use is inside an abstraction of the user's term: the
    /// body of an abstraction, or frames above a binder the reading back
    /// entered.
    inside_binder: bool,
}

/// Where the depth-first walk of the graph is with an element.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Visit {
    New,
    Open,
    Done,
}

/// An element of the graph and what the pass found about it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Element {
    pub(super) key: Key,
    /// Its uses of other elements: a range of [`Analysis::children`].
    children: (u32, u32),
    /// One more than the deepest level the element refers to directly, as
    /// a variable of the state.
    direct: Depth,
    /// One more than the deepest level it refers to, directly or through
    /// the elements it uses.
    pub(super) scope: Depth,
    /// How often its term is written in the decoded term, up to two.
    pub(super) uses: u8,
    /// Whether it is a computation, which a term would repeat each time it
    /// were written: a thunk not yet evaluated or in progress, or a shared
    /// closed subterm without a thunk.
    computation: bool,
    /// Whether a use of it is inside an abstraction that may be applied
    /// more than once, with no binding in between.
    under: bool,
    /// Whether it is bound, rather than written where it is used.
    pub(super) bound: bool,
    /// Whether it is a root of a session, which is bound even if it is
    /// used once.
    root: bool,
    visit: Visit,
}

impl Element {
    /// Whether its only use is as an element of a session's tuple, where
    /// nothing applies it.
    pub(super) const fn is_only_in_the_tuple(&self) -> bool {
        self.root && self.uses == 1
    }
}

/// What the first pass found, kept between decodings for its memory.
#[derive(Default)]
pub(super) struct Analysis {
    pub(super) elements: Vec<Element>,
    children: Vec<Child>,
    ids: ElementIndex,
    /// The computations in progress, from the bottom of the stack up.
    pub(super) cuts: Vec<Cut>,
    /// The cut of each thunk in progress.
    cut_of: ScratchMap<ThunkId, usize>,
    /// A thunk for each normal form the heap remembers, by the normal form
    /// and the number of binders it was read back under.
    read_back: ScratchMap<(TermId, Depth), ThunkId>,
    /// The elements in an order in which each comes after all it uses.
    pub(super) order: Vec<ElementId>,
    walk: Vec<(ElementId, u32)>,
    /// The values of the frames of one region that hold the function of a
    /// spine, by position.
    spine_values: Vec<(usize, Value)>,
    /// The heap as it was before the decoding: what was allocated since is
    /// the decoding's own.
    mark: Option<HeapMark>,
    /// Whether the state is a session's, whose term is the tuple of its
    /// roots.
    pub(super) session: bool,
    /// The roots of the session, resolved, in the order of the tuple.
    pub(super) roots: Vec<ThunkId>,
    /// The closed values written in every place they are used.
    pub(super) copies: Copies,
    /// The number of tasks performed.
    pub(super) effort: u64,
}

impl Analysis {
    /// The bytes the tables of the pass take.
    pub(super) fn bytes(&self) -> usize {
        vector_bytes(&self.elements)
            + vector_bytes(&self.children)
            + self.ids.bytes()
            + vector_bytes(&self.cuts)
            + map_bytes(&self.cut_of)
            + map_bytes(&self.read_back)
            + vector_bytes(&self.order)
            + vector_bytes(&self.walk)
            + vector_bytes(&self.spine_values)
            + vector_bytes(&self.roots)
            + self.copies.bytes()
    }

    fn start_over(&mut self, mark: HeapMark, top: Top<'_>, options: SharedFormOptions) {
        self.ids.start_over(self.elements.iter().map(|element| element.key));
        self.elements.clear();
        self.children.clear();
        self.cuts.clear();
        self.cut_of.start_over();
        self.read_back.start_over();
        self.order.clear();
        self.walk.clear();
        self.mark = Some(mark);
        self.roots.clear();
        self.session = match top {
            Top::Machine => false,
            Top::Session(roots) => {
                self.roots.extend_from_slice(roots);
                true
            }
        };
        self.copies.start_over(options.copied_values);
        self.effort = 0;
    }

    /// The element for `key`, if the pass met it.
    pub(super) fn element(&self, key: Key) -> Option<ElementId> {
        self.ids.get(key)
    }

    /// The cut of a thunk in progress.
    pub(super) fn cut_of(&self, thunk: ThunkId) -> Option<usize> {
        self.cut_of.get(&thunk).copied()
    }

    /// Whether `thunk` was allocated by the decoding, as the variable of an
    /// abstraction it went under.
    pub(super) fn is_decoding_variable(&self, machine: &Machine, thunk: ThunkId) -> bool {
        let mark = self.mark.expect("the pass has started");
        machine.heap.allocated_since(mark, thunk)
    }

    /// A thunk the machine read back to `term` under `depth` binders, and
    /// which is not in progress, if there is one.
    pub(super) fn read_back_to(&self, term: TermId, depth: Depth) -> Option<ThunkId> {
        self.read_back.get(&(term, depth)).copied().filter(|&thunk| self.cut_of(thunk).is_none())
    }

    /// Whether the thunk of the cut at `position` is used more than once,
    /// and so is bound rather than written in place.
    pub(super) fn is_bound_cut(&self, position: usize) -> bool {
        let thunk = self.cuts[position].thunk;
        self.element(Key::Thunk(thunk)).is_some_and(|id| self.elements[id.position()].bound)
    }

    fn intern(&mut self, key: Key) -> ElementId {
        if let Some(id) = self.ids.get(key) {
            return id;
        }
        let id = ElementId::from_position(self.elements.len());
        self.elements.push(Element {
            key,
            children: (0, 0),
            direct: Depth::ZERO,
            scope: Depth::ZERO,
            uses: 0,
            computation: false,
            under: false,
            bound: false,
            root: false,
            visit: Visit::New,
        });
        self.ids.insert(key, id);
        id
    }
}

/// The uses an element is being given, as they are found.
struct Uses<'a> {
    analysis: &'a mut Analysis,
    direct: Depth,
    /// Whether the uses found now are inside a binder of the element.
    inside_binder: bool,
    computation: bool,
}

impl Uses<'_> {
    fn element(&mut self, key: Key, counted: bool, scoped: bool) {
        let element = self.analysis.intern(key);
        let inside_binder = self.inside_binder;
        self.analysis.children.push(Child { element, counted, scoped, inside_binder });
    }

    fn level(&mut self, level: Level) {
        self.direct = self.direct.max(Depth::new(level.get() + 1));
    }
}

impl Machine {
    /// Runs the first pass over the current state, whose term is `top`.
    pub(super) fn analyse(
        &mut self,
        store: &TermStore,
        analysis: &mut Analysis,
        mark: HeapMark,
        top: Top<'_>,
        options: SharedFormOptions,
    ) {
        analysis.start_over(mark, top, options);
        for root in &mut analysis.roots {
            *root = self.heap.resolve(*root);
        }
        analysis.copies.note_roots(&analysis.roots);
        self.find_cuts(analysis);
        for (thunk, depth, term) in self.heap.normal_forms() {
            analysis.effort += 1;
            analysis.read_back.entry((term, depth)).or_insert(thunk);
        }
        let main = analysis.intern(Key::Main);
        self.walk_graph(store, analysis, main);
        for position in 0..analysis.roots.len() {
            let root = analysis.element(Key::Thunk(analysis.roots[position]));
            let root = root.expect("the tuple uses every root");
            analysis.elements[root.position()].root = true;
        }
        count_uses(analysis, main);
    }

    /// Finds the computations in progress on the stack.
    fn find_cuts(&mut self, analysis: &mut Analysis) {
        let mut depth = self.free_depth;
        for position in 0..self.stack.len() {
            analysis.effort += 1;
            match self.stack[position] {
                Frame::Abstraction => depth = depth.inside_binder(),
                Frame::Update(thunk) => {
                    let thunk = self.heap.resolve(thunk);
                    match analysis.cut_of.get(&thunk) {
                        // Read back, it had first to be evaluated.
                        Some(&cut) => analysis.cuts[cut].evaluating = true,
                        None => {
                            let cut = Cut { position, thunk, depth, evaluating: true };
                            analysis.cut_of.insert(thunk, analysis.cuts.len());
                            analysis.cuts.push(cut);
                        }
                    }
                }
                Frame::CacheNormalForm(thunk) => {
                    let thunk = self.heap.resolve(thunk);
                    // A variable being read back is written as itself
                    // wherever it is used; the frames above it are nothing
                    // else. Its update, if any, is the frame just above.
                    let evaluating = matches!(
                        self.stack.get(position + 1),
                        Some(&Frame::Update(above)) if self.heap.resolve(above) == thunk
                    );
                    if !evaluating && self.is_bare_variable(thunk).is_some() {
                        continue;
                    }
                    if !analysis.cut_of.contains_key(&thunk) {
                        let cut = Cut { position, thunk, depth, evaluating: false };
                        analysis.cut_of.insert(thunk, analysis.cuts.len());
                        analysis.cuts.push(cut);
                    }
                }
                Frame::Argument(_) | Frame::SpineArgument(_) | Frame::SpineFunction(_) => {}
            }
        }
    }

    /// The values that the frames from `start` to `end` holding the
    /// function of a spine stand for, by position, where the machine is
    /// reading back the arguments of a thunk's value: the variable applied
    /// to the arguments read back so far. The frames are those above the
    /// cut `first`, if any.
    ///
    /// Reading back a variable applied to arguments, the machine keeps the
    /// arguments still to read as frames and the variable applied to the
    /// normal forms of the others as a term. The arguments are those of the
    /// thunk's value, so the term is the value with fewer arguments: as
    /// many fewer as there are frames of arguments below it, and one more
    /// for the argument it is reading.
    pub(super) fn spine_values(
        &mut self,
        analysis: &Analysis,
        (start, end): (usize, usize),
        first: Option<usize>,
        values: &mut Vec<(usize, Value)>,
    ) {
        values.clear();
        let neutral = |machine: &Self, cut: usize| {
            // A thunk being evaluated holds nothing to read.
            let Cut { thunk, evaluating, .. } = analysis.cuts[cut];
            if evaluating {
                return None;
            }
            match machine.heap.state(thunk) {
                ThunkState::Evaluated(Value::Neutral { level, spine }) => {
                    Some((level, spine, 0u32))
                }
                ThunkState::Evaluated(Value::Closure { .. }) | ThunkState::Delayed { .. } => None,
            }
        };
        let mut reading = first.and_then(|cut| neutral(self, cut));
        for position in start..end {
            match self.stack[position] {
                Frame::Update(thunk) | Frame::CacheNormalForm(thunk) => {
                    let thunk = self.heap.resolve(thunk);
                    if let Some(cut) = analysis.cut_of(thunk)
                        && analysis.cuts[cut].position == position
                    {
                        reading = neutral(self, cut);
                    }
                }
                Frame::SpineArgument(_) => {
                    if let Some((_, _, below)) = &mut reading {
                        *below += 1;
                    }
                }
                Frame::SpineFunction(_) => {
                    if let Some((level, mut spine, below)) = reading.take() {
                        for _ in 0..=below {
                            let (_, before) =
                                self.heap.last_argument(spine).expect("the spine has the argument");
                            spine = before;
                        }
                        values.push((position, Value::Neutral { level, spine }));
                    }
                }
                Frame::Abstraction => reading = None,
                Frame::Argument(_) => {}
            }
        }
    }

    /// Whether a thunk not in progress is written as the normal form the
    /// machine read back from it, rather than as its state.
    ///
    /// Only an abstraction is: the normal form of a variable applied to
    /// arguments is the variable applied to theirs, which were read back
    /// and remembered on the way, so the state says the same with the
    /// sharing of the arguments kept. The normal form of an abstraction was
    /// read back under a binder of its own, from thunks that may be gone.
    pub(super) fn written_as_normal_form(&self, thunk: ThunkId) -> bool {
        self.heap.normal_form(thunk).is_some()
            && matches!(self.heap.state(thunk), ThunkState::Evaluated(Value::Closure { .. }))
    }

    /// The number of abstractions being read back that something besides
    /// their reading back uses: their binding is defined as the reading
    /// back in progress, where the machine would apply the closure. A root
    /// of a session used only by the tuple is applied nowhere.
    pub(super) fn readings_in_progress(&self, analysis: &Analysis) -> u64 {
        let bound = |thunk| {
            analysis.element(Key::Thunk(thunk)).is_some_and(|element| {
                let element = &analysis.elements[element.position()];
                element.bound && !element.is_only_in_the_tuple()
            })
        };
        let readings = analysis.cuts.iter().filter(|cut| {
            !cut.evaluating
                && bound(cut.thunk)
                && matches!(
                    self.heap.state(cut.thunk),
                    ThunkState::Evaluated(Value::Closure { .. })
                )
        });
        readings.count() as u64
    }

    /// Whether a shared closed subterm is a computation, an application
    /// the machine runs once, rather than a constant abstraction.
    pub(super) fn is_shared_computation(&self, global: GlobalId) -> bool {
        let body = self.code.global_body(global);
        !matches!(self.code.instruction(body), Instruction::ClosedAbstraction { .. })
    }

    /// The level of a thunk that holds a bare variable of the state: a
    /// neutral value with no arguments, which is written as itself
    /// wherever it is used. The thunk must not be in evaluation.
    pub(super) fn is_bare_variable(&self, thunk: ThunkId) -> Option<Level> {
        match self.heap.state(thunk) {
            ThunkState::Evaluated(Value::Neutral { level, spine }) if spine == Spine::EMPTY => {
                Some(level)
            }
            ThunkState::Evaluated(_) | ThunkState::Delayed { .. } => None,
        }
    }

    /// Walks the graph from `root` depth first, giving every element it
    /// reaches its uses, its scope and its place in the order.
    fn walk_graph(&mut self, store: &TermStore, analysis: &mut Analysis, root: ElementId) {
        self.open(store, analysis, root);
        while let Some(&(element, cursor)) = analysis.walk.last() {
            analysis.effort += 1;
            let (start, end) = analysis.elements[element.position()].children;
            let next = start + cursor;
            if next < end {
                analysis.walk.last_mut().expect("the walk is at an element").1 += 1;
                let child = analysis.children[next as usize].element;
                match analysis.elements[child.position()].visit {
                    Visit::New => self.open(store, analysis, child),
                    Visit::Done => {}
                    Visit::Open => unreachable!("the heap and the stack refer only downwards"),
                }
            } else {
                analysis.walk.pop();
                let mut scope = analysis.elements[element.position()].direct;
                for child in &analysis.children[start as usize..end as usize] {
                    if child.scoped {
                        scope = scope.max(analysis.elements[child.element.position()].scope);
                    }
                }
                let finished = &mut analysis.elements[element.position()];
                finished.scope = scope;
                finished.visit = Visit::Done;
                analysis.order.push(element);
            }
        }
    }

    /// Finds the uses of an element met for the first time, and puts it on
    /// the walk.
    fn open(&mut self, store: &TermStore, analysis: &mut Analysis, element: ElementId) {
        let key = analysis.elements[element.position()].key;
        let start = analysis.children.len();
        let mut uses =
            Uses { analysis, direct: Depth::ZERO, inside_binder: false, computation: false };
        match key {
            Key::Main if uses.analysis.session => {
                for position in 0..uses.analysis.roots.len() {
                    let root = uses.analysis.roots[position];
                    debug_assert!(
                        uses.analysis.cut_of(root).is_some()
                            || self.is_bare_variable(root).is_none(),
                        "a root is closed"
                    );
                    uses.element(Key::Thunk(root), true, true);
                }
            }
            Key::Main => {
                let end = uses.analysis.cuts.first().map_or(self.stack.len(), |cut| cut.position);
                self.region_uses(store, &mut uses, (0, self.free_depth), end, 0);
            }
            Key::Region(cut) => {
                let Cut { position, depth, .. } = uses.analysis.cuts[cut.position()];
                let next = cut.position() + 1;
                let end = uses.analysis.cuts.get(next).map_or(self.stack.len(), |cut| cut.position);
                self.region_uses(store, &mut uses, (position + 1, depth), end, next);
            }
            Key::Thunk(thunk) => self.thunk_uses(store, &mut uses, thunk),
            Key::Global(global) => {
                let body = self.code.global_body(global);
                uses.computation = self.is_shared_computation(global);
                self.code_use(store, &mut uses, body, Environment::EMPTY);
            }
            Key::Code(code, environment) => self.code_uses(store, &mut uses, code, environment),
            Key::Closure(body, environment) => {
                // The abstraction's variable is the decoding's own, and
                // refers to no level of the state.
                let variable = Value::Neutral { level: Level::new(0), spine: Spine::EMPTY };
                let variable = self.heap.allocate(ThunkState::Evaluated(variable));
                let inside = self.heap.bind(environment, variable);
                uses.inside_binder = true;
                self.code_use(store, &mut uses, body, inside);
            }
        }
        let (direct, computation) = (uses.direct, uses.computation);
        let end = analysis.children.len();
        let opened = &mut analysis.elements[element.position()];
        opened.children = (to_u32(start), to_u32(end));
        opened.direct = direct;
        opened.computation = computation;
        opened.visit = Visit::Open;
        analysis.walk.push((element, 0));
    }

    /// The uses of the frames from `start` to `end` and of what is above
    /// them: the next cut, or the control.
    fn region_uses(
        &mut self,
        store: &TermStore,
        uses: &mut Uses<'_>,
        (start, depth): (usize, Depth),
        end: usize,
        next: usize,
    ) {
        let mut depth = depth;
        let mut values = std::mem::take(&mut uses.analysis.spine_values);
        let first = next.checked_sub(1);
        self.spine_values(uses.analysis, (start, end), first, &mut values);
        let mut values_left = values.iter().copied().peekable();
        for position in start..end {
            uses.analysis.effort += 1;
            match self.stack[position] {
                Frame::SpineFunction(_)
                    if values_left.peek().is_some_and(|&(at, _)| at == position) =>
                {
                    let (_, value) = values_left.next().expect("the value was peeked at");
                    self.value_uses(store, uses, value, true, true);
                }
                Frame::Argument(thunk) | Frame::SpineArgument(thunk) => {
                    self.thunk_use(store, uses, thunk, true, true);
                }
                Frame::Abstraction => {
                    uses.inside_binder = true;
                    depth = depth.inside_binder();
                }
                // Elsewhere, the first arguments with the variable, or the
                // arguments one by one, whose normal forms the heap
                // remembers as those of thunks are the thunks. The rest is
                // built, and the levels of the built terms of a computation
                // in progress are read from its thunk's value.
                Frame::SpineFunction(function) => {
                    let mut function = function;
                    loop {
                        uses.analysis.effort += 1;
                        if let Some(thunk) = uses.analysis.read_back_to(function, depth) {
                            self.thunk_use(store, uses, thunk, true, true);
                            break;
                        }
                        let Node::App(head, argument) = store.node(function) else { break };
                        if let Some(thunk) = uses.analysis.read_back_to(argument, depth) {
                            self.thunk_use(store, uses, thunk, true, true);
                        }
                        function = head;
                    }
                }
                Frame::Update(_) | Frame::CacheNormalForm(_) => {}
            }
        }
        uses.analysis.spine_values = values;
        if let Some(cut) = uses.analysis.cuts.get(next) {
            let thunk = cut.thunk;
            uses.element(Key::Thunk(thunk), true, true);
            return;
        }
        match self.control {
            Control::Evaluate { code, environment } => {
                self.code_use(store, uses, code, environment);
            }
            Control::Continue(value) | Control::Normalize(value) => {
                self.value_uses(store, uses, value, true, true);
            }
            Control::Rebuild(_) | Control::Halted(_) => {}
        }
    }

    /// The uses of a thunk's term.
    fn thunk_uses(&mut self, store: &TermStore, uses: &mut Uses<'_>, thunk: ThunkId) {
        if let Some(cut) = uses.analysis.cut_of(thunk) {
            uses.computation = true;
            // What it stands for is the work in progress. Unless that is
            // evaluation, which refers to nothing its thunk did not, the
            // levels are those of the value being read back: the frames
            // above may be under binders of their own.
            let evaluating = uses.analysis.cuts[cut].evaluating;
            uses.element(Key::Region(CutId::from_position(cut)), true, evaluating);
            if !evaluating {
                let ThunkState::Evaluated(value) = self.heap.state(thunk) else {
                    unreachable!("a thunk is read back once it has been evaluated")
                };
                self.value_uses(store, uses, value, false, true);
            }
        } else if self.written_as_normal_form(thunk) {
            // Written as its normal form, which refers to no more levels
            // than the value it was read back from.
            match self.heap.state(thunk) {
                ThunkState::Evaluated(value) => self.value_uses(store, uses, value, false, true),
                ThunkState::Delayed { .. } => unreachable!("a normal form is read from a value"),
            }
        } else {
            match self.heap.state(thunk) {
                // A constant is no computation: evaluating it takes no
                // beta-step.
                ThunkState::Delayed { code, environment } => {
                    if self.constant(store, code).is_none() {
                        uses.computation = true;
                        self.code_use(store, uses, code, environment);
                    }
                }
                ThunkState::Evaluated(value) => self.value_uses(store, uses, value, true, true),
            }
        }
    }

    /// The uses of a value.
    fn value_uses(
        &mut self,
        store: &TermStore,
        uses: &mut Uses<'_>,
        value: Value,
        counted: bool,
        scoped: bool,
    ) {
        match value {
            Value::Closure { body, environment } => {
                if self.constant_body(store, body).is_none() {
                    uses.element(Key::Closure(body, environment), counted, scoped);
                }
            }
            Value::Neutral { level, mut spine } => {
                uses.level(level);
                while let Some((thunk, before)) = self.heap.last_argument(spine) {
                    self.thunk_use(store, uses, thunk, counted, scoped);
                    spine = before;
                }
            }
        }
    }

    /// A use of a thunk: of its element, or of the level of the variable it
    /// holds.
    fn thunk_use(
        &mut self,
        store: &TermStore,
        uses: &mut Uses<'_>,
        thunk: ThunkId,
        counted: bool,
        scoped: bool,
    ) {
        let thunk = self.heap.resolve(thunk);
        if uses.analysis.is_decoding_variable(self, thunk) {
            return;
        }
        if uses.analysis.cut_of(thunk).is_none() {
            if let Some(level) = self.is_bare_variable(thunk) {
                uses.level(level);
                return;
            }
            if let Some(value) = self.closed_value(store, uses.analysis, thunk)
                && uses.analysis.copies.measure(store, value)
            {
                return;
            }
        }
        uses.element(Key::Thunk(thunk), counted, scoped);
    }

    /// The closed value a thunk holds, if it is not a root of a session,
    /// which the decoding may write in every place the thunk is used: the
    /// thunk's code if that is a [constant](Self::constant), or the
    /// abstraction it evaluated to if its body is one.
    pub(super) fn closed_value(
        &self,
        store: &TermStore,
        analysis: &Analysis,
        thunk: ThunkId,
    ) -> Option<ClosedValue> {
        if analysis.copies.is_root(thunk) {
            return None;
        }
        match self.heap.state(thunk) {
            ThunkState::Delayed { code, .. } => self.constant(store, code).map(ClosedValue::Term),
            ThunkState::Evaluated(Value::Closure { body, .. }) => {
                self.constant_body(store, body).map(ClosedValue::Abstraction)
            }
            ThunkState::Evaluated(Value::Neutral { .. }) => None,
        }
    }

    /// The uses of code in an environment.
    fn code_uses(
        &mut self,
        store: &TermStore,
        uses: &mut Uses<'_>,
        code: CodeId,
        environment: Environment,
    ) {
        let head =
            |machine: &mut Self, uses: &mut Uses<'_>, head: crate::machine::code::Head| match head
                .kind()
            {
                HeadKind::Code(function) => machine.code_use(store, uses, function, environment),
                HeadKind::Variable(index) => machine.variable_use(store, uses, environment, index),
            };
        match self.code.instruction(code) {
            Instruction::Variable(index) => self.variable_use(store, uses, environment, index),
            Instruction::Global(global) => self.global_use(store, uses, global),
            Instruction::Abstraction { body } => self.closure_use(store, uses, body, environment),
            Instruction::ClosedAbstraction { body } => {
                self.closure_use(store, uses, body, Environment::EMPTY);
            }
            Instruction::Apply { function, argument } => {
                head(self, uses, function);
                self.code_use(store, uses, argument, environment);
            }
            Instruction::ApplyVariable { function, argument } => {
                head(self, uses, function);
                self.variable_use(store, uses, environment, argument);
            }
            Instruction::ApplyGlobal { function, argument } => {
                head(self, uses, function);
                self.global_use(store, uses, argument);
            }
            Instruction::ApplyAbstraction { function, body } => {
                head(self, uses, function);
                self.closure_use(store, uses, body, environment);
            }
        }
    }

    fn variable_use(
        &mut self,
        store: &TermStore,
        uses: &mut Uses<'_>,
        environment: Environment,
        index: lambda_term::Index,
    ) {
        match self.heap.find(environment, index) {
            Binding::Bound(thunk) => self.thunk_use(store, uses, thunk, true, true),
            Binding::Outside(index) => {
                let Value::Neutral { level, .. } = self.free_variable(index) else {
                    unreachable!("a free variable is neutral")
                };
                uses.level(level);
            }
        }
    }

    /// A use of code in an environment: of its element, or of nothing if
    /// it is a constant, which is written as it is.
    fn code_use(
        &mut self,
        store: &TermStore,
        uses: &mut Uses<'_>,
        code: CodeId,
        environment: Environment,
    ) {
        if self.constant(store, code).is_none() {
            let key = self.code_key(store, code, environment);
            uses.element(key, true, true);
        }
    }

    /// A use of an abstraction: of its element, or of nothing if it is a
    /// constant.
    fn closure_use(
        &mut self,
        store: &TermStore,
        uses: &mut Uses<'_>,
        body: CodeId,
        environment: Environment,
    ) {
        if self.constant_body(store, body).is_none() {
            uses.element(Key::Closure(body, environment), true, true);
        }
    }

    fn global_use(&mut self, store: &TermStore, uses: &mut Uses<'_>, global: GlobalId) {
        if self.constant(store, self.code.global_body(global)).is_some() {
            return;
        }
        match self.globals[global.position()] {
            Some(thunk) => self.thunk_use(store, uses, thunk, true, true),
            None => uses.element(Key::Global(global), true, true),
        }
    }

    /// The term of code that is a constant, closed and in normal form,
    /// which the decoding writes as it is.
    ///
    /// No state of the machine is anything but such a term: its
    /// abstractions are made again wherever they are applied, its shared
    /// closed subterms are constants too, and a normal form read back from
    /// it is itself. So it is written as its source, which the store holds
    /// already, and nothing in it is analysed, walked or bound: a model's
    /// weights cost the decoding nothing, and every form of a run holds
    /// them as the same terms.
    pub(super) fn constant(&self, store: &TermStore, code: CodeId) -> Option<TermId> {
        let source = self.code.source(code);
        (store.is_closed(source) && store.is_normal(source)).then_some(source)
    }

    /// The body of an abstraction that is a [constant](Self::constant),
    /// whatever its environment: one that refers to no variable but its
    /// own, and is in normal form.
    pub(super) fn constant_body(&self, store: &TermStore, body: CodeId) -> Option<TermId> {
        let source = self.code.source(body);
        (store.free_depth(source).get() <= 1 && store.is_normal(source)).then_some(source)
    }

    /// The key of code in an environment: closed code means the same in
    /// every environment.
    pub(super) fn code_key(
        &self,
        store: &TermStore,
        code: CodeId,
        environment: Environment,
    ) -> Key {
        if store.is_closed(self.code.source(code)) {
            Key::Code(code, Environment::EMPTY)
        } else {
            Key::Code(code, environment)
        }
    }
}

/// Counts how often each element is written, up to two, from the root
/// down, and decides which are bound.
///
/// An element decoded once is written once if it is written at all, and
/// passes that on; code and abstractions pass on as often as they are
/// written themselves. A thunk or shared closed subterm written twice is
/// bound, and so is a computation written once inside an abstraction that
/// may be applied more than once: written there, it would be computed at
/// each application, where the machine computes it once. An abstraction
/// of the state may be applied as often as it is used, and so may a binder
/// of a reading back in progress whose thunk is used elsewhere too; the
/// binders the reading back of the whole term entered are entered once.
///
/// In a session every root written is bound, and so is the lowest
/// computation in progress that is written: the frames below it, if any,
/// are those of a run whose root was released, which nothing writes, so
/// its own frames are a path of their own.
fn count_uses(analysis: &mut Analysis, root: ElementId) {
    analysis.elements[root.position()].uses = 1;
    for &element in analysis.order.iter().rev() {
        analysis.effort += 1;
        let Element { key, children: (start, end), uses, computation, under, root, .. } =
            analysis.elements[element.position()];
        let shared = uses >= 2 || (uses == 1 && under && computation);
        let pinned = uses >= 1 && (root || is_lowest_written_cut(analysis, key));
        let bound = matches!(key, Key::Thunk(_) | Key::Global(_)) && (shared || pinned);
        analysis.elements[element.position()].bound = bound;
        let written = if key.is_decoded_once() { uses.min(1) } else { uses };
        if written == 0 {
            continue;
        }
        // Whether the uses are under an abstraction that may be applied
        // more than once: always, inside binders of the element's own, or
        // as the element's own use is.
        let (inside, outside) = match key {
            Key::Main => (false, false),
            Key::Region(cut) => {
                // A computation in progress bound only because it is a root
                // or the lowest one written is used once, and its binders
                // are entered once.
                let thunk = analysis.cuts[cut.position()].thunk;
                let thunk = analysis.element(Key::Thunk(thunk)).expect("the cut's thunk was met");
                let node = analysis.elements[thunk.position()];
                if node.uses >= 2 || (node.under && node.computation) {
                    (true, false)
                } else {
                    (under, under)
                }
            }
            Key::Thunk(_) | Key::Global(_) => (under && !bound, under && !bound),
            Key::Code(..) => (under, under),
            Key::Closure(..) => (true, true),
        };
        for index in start as usize..end as usize {
            let child = analysis.children[index];
            if child.counted {
                let used = &mut analysis.elements[child.element.position()];
                used.uses = used.uses.saturating_add(written).min(2);
                used.under |= if child.inside_binder { inside } else { outside };
            }
        }
    }
}

/// Whether `key` is a session's computation in progress that the frames
/// below it do not write: the lowest on the stack, or one above a
/// computation that is written nowhere. Its uses are final by now, and so
/// are those of the frames below it, which use it.
fn is_lowest_written_cut(analysis: &Analysis, key: Key) -> bool {
    let Key::Thunk(thunk) = key else { return false };
    if !analysis.session {
        return false;
    }
    analysis.cut_of(thunk).is_some_and(|cut| {
        cut.checked_sub(1)
            .and_then(|below| analysis.element(Key::Region(CutId::from_position(below))))
            .is_none_or(|below| analysis.elements[below.position()].uses == 0)
    })
}

fn to_u32(position: usize) -> u32 {
    u32::try_from(position).expect("a state has fewer than 2^32 uses")
}
