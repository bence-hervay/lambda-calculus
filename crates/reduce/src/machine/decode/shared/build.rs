//! The last two passes: counting what the shared form takes to build, and
//! building it.
//!
//! Both are one walk, over a [`Sink`] that either counts the nodes it is
//! asked for or builds them. Everything the walk remembers is keyed by
//! pieces of the state and depths, never by what it built, so the count is
//! exactly what the building then does.

use lambda_term::operations::ScratchMap;
use lambda_term::{Depth, Index, Level, Node, TermId, TermStore};

use super::analysis::{Analysis, ElementId, Key};
use super::copied::ClosedValue;
use super::layout::{Layout, Path};
use super::memory::{map_bytes, vector_bytes};
use super::sink::Sink;
use crate::machine::code::{CodeId, GlobalId, Head, HeadKind, Instruction};
use crate::machine::error::MachineError;
use crate::machine::frame::Frame;
use crate::machine::heap::{Binding, Environment, Spine, ThunkId, ThunkState, Value};
use crate::machine::{Control, Machine};

/// One piece of pending work. Depths are depths in the term.
#[derive(Clone, Copy)]
enum Task {
    Code {
        code: CodeId,
        environment: Environment,
        depth: u32,
    },
    Closure {
        body: CodeId,
        environment: Environment,
        depth: u32,
    },
    Thunk {
        thunk: ThunkId,
        depth: u32,
    },
    Global {
        global: GlobalId,
        depth: u32,
    },
    Value {
        value: Value,
        depth: u32,
    },
    /// A term the machine built under `from` binders, as it reads under
    /// `depth` binders of the term, inside `cutoff` binders of its own.
    Rename {
        term: TermId,
        from: u32,
        cutoff: u32,
        depth: u32,
    },
    /// The function of a spine being read back: a variable applied to the
    /// normal forms of the first arguments, built under `from` binders.
    /// Those of the normal forms the heap remembers as a thunk's are
    /// written as the thunk.
    Spine {
        function: TermId,
        from: u32,
        depth: u32,
    },
    BuildAbstraction,
    BuildApplication,
    RememberCode(Key, u32),
    RememberClosure(CodeId, Environment, u32),
    RememberRename(TermId, u32, u32, u32),
}

/// The tables of one walk, kept between decodings for their memory.
pub(super) struct Builder<T> {
    tasks: Vec<Task>,
    terms: Vec<T>,
    code: ScratchMap<(Key, u32), T>,
    closures: ScratchMap<(CodeId, Environment, u32), T>,
    renamed: ScratchMap<(TermId, u32, u32, u32), T>,
    /// The term each bound element is defined as.
    definitions: ScratchMap<ElementId, T>,
    /// The values of the frames of one path that hold the function of a
    /// spine, by position.
    spine_values: Vec<(usize, Value)>,
    /// The number of thunks written as their normal form.
    pub(super) normal_forms: u64,
    pub(super) effort: u64,
}

impl<T> Default for Builder<T> {
    fn default() -> Self {
        Self {
            tasks: Vec::new(),
            terms: Vec::new(),
            code: ScratchMap::new(),
            closures: ScratchMap::new(),
            renamed: ScratchMap::new(),
            definitions: ScratchMap::new(),
            spine_values: Vec::new(),
            normal_forms: 0,
            effort: 0,
        }
    }
}

impl<T: Copy> Builder<T> {
    /// The bytes the tables of the walk take.
    pub(super) fn bytes(&self) -> usize {
        vector_bytes(&self.tasks)
            + vector_bytes(&self.terms)
            + map_bytes(&self.code)
            + map_bytes(&self.closures)
            + map_bytes(&self.renamed)
            + map_bytes(&self.definitions)
            + vector_bytes(&self.spine_values)
    }

    fn start_over(&mut self) {
        self.tasks.clear();
        self.terms.clear();
        self.code.start_over();
        self.closures.start_over();
        self.renamed.start_over();
        self.definitions.start_over();
        self.normal_forms = 0;
        self.effort = 0;
    }
}

/// What the walk reads: the state's analysis and layout.
#[derive(Clone, Copy)]
pub(super) struct Plan<'a> {
    pub(super) analysis: &'a Analysis,
    pub(super) layout: &'a Layout,
}

impl Machine {
    /// Walks the shared form into `sink`: its term, if the sink builds.
    pub(super) fn write_shared<S: Sink>(
        &mut self,
        plan: Plan<'_>,
        sink: &mut S,
        builder: &mut Builder<S::Term>,
    ) -> Result<S::Term, MachineError> {
        builder.start_over();
        let Plan { analysis, layout } = plan;
        // The definitions of bound thunks and globals, each where it is
        // bound; then those of computations in progress, the innermost
        // first, since a path holds the bindings made inside it.
        let free = self.free_depth.get();
        for bucket in 0..=(self.depth.get() - free) {
            for &element in layout.bound_at(Depth::new(free + bucket)) {
                let key = analysis.elements[element.position()].key;
                if let Key::Thunk(thunk) = key
                    && analysis.cut_of(thunk).is_some()
                {
                    continue;
                }
                let location = layout.location(element).expect("a bound element has a place");
                let term = self.definition(plan, sink, builder, element, location)?;
                builder.definitions.insert(element, term);
            }
        }
        let mut root = None;
        for path in layout.paths.iter().rev() {
            let term = self.path(plan, sink, builder, path)?;
            match path.cut {
                Some(cut) => {
                    let thunk = analysis.cuts[cut].thunk;
                    let element = analysis.element(Key::Thunk(thunk)).expect("the cut was met");
                    builder.definitions.insert(element, term);
                }
                None => root = Some(term),
            }
        }
        let mut term = root.expect("there is a path at the root");
        for &element in layout.bound_at(self.free_depth).iter().rev() {
            term = bind(sink, builder, term, element);
        }
        Ok(term)
    }

    /// The term of a bound element, written at `depth`.
    fn definition<S: Sink>(
        &mut self,
        plan: Plan<'_>,
        sink: &mut S,
        builder: &mut Builder<S::Term>,
        element: ElementId,
        depth: u32,
    ) -> Result<S::Term, MachineError> {
        let task = self.definition_task(plan, builder, element, depth);
        self.run_tasks(plan, sink, builder, task)
    }

    /// The task that writes an element's term at `depth`: a thunk that is
    /// not in progress, or a shared closed subterm.
    fn definition_task<T>(
        &self,
        plan: Plan<'_>,
        builder: &mut Builder<T>,
        element: ElementId,
        depth: u32,
    ) -> Task {
        let element = &plan.analysis.elements[element.position()];
        match element.key {
            Key::Thunk(thunk) => {
                debug_assert!(plan.analysis.cut_of(thunk).is_none(), "written in its path");
                if self.written_as_normal_form(thunk)
                    && let Some((from, term)) = self.heap.normal_form(thunk)
                {
                    // A root of a session used only by the tuple is applied
                    // nowhere.
                    builder.normal_forms += u64::from(!element.is_only_in_the_tuple());
                    Task::Rename { term, from: from.get(), cutoff: 0, depth }
                } else {
                    match self.heap.state(thunk) {
                        ThunkState::Delayed { code, environment } => {
                            Task::Code { code, environment, depth }
                        }
                        ThunkState::Evaluated(value) => Task::Value { value, depth },
                    }
                }
            }
            Key::Global(global) => Task::Code {
                code: self.code.global_body(global),
                environment: Environment::EMPTY,
                depth,
            },
            Key::Main | Key::Region(_) | Key::Code(..) | Key::Closure(..) => {
                unreachable!("only thunks and globals are bound")
            }
        }
    }

    /// The term of a path: its frames around what is above them.
    fn path<S: Sink>(
        &mut self,
        plan: Plan<'_>,
        sink: &mut S,
        builder: &mut Builder<S::Term>,
        path: &Path,
    ) -> Result<S::Term, MachineError> {
        let Plan { analysis, layout } = plan;
        let mut depth = path.top_depth;
        let mut term_depth = path.top_term_depth;
        let mut focus = match path.next {
            None if analysis.session && path.cut.is_none() => {
                self.tuple(plan, sink, builder, term_depth)?
            }
            Some(next) => {
                let thunk = analysis.cuts[next].thunk;
                let element = analysis.element(Key::Thunk(thunk)).expect("the cut was met");
                let location = layout.location(element).expect("the cut is bound");
                sink.variable(term_depth - 1 - location)
            }
            None => {
                let task = match self.control {
                    Control::Evaluate { code, environment } => {
                        Task::Code { code, environment, depth: term_depth }
                    }
                    Control::Continue(value) | Control::Normalize(value) => {
                        Task::Value { value, depth: term_depth }
                    }
                    Control::Rebuild(term) | Control::Halted(term) => {
                        Task::Rename { term, from: depth.get(), cutoff: 0, depth: term_depth }
                    }
                };
                self.run_tasks(plan, sink, builder, task)?
            }
        };
        let mut values = std::mem::take(&mut builder.spine_values);
        self.spine_values(analysis, path.frames, path.cut, &mut values);
        for position in (path.frames.0..path.frames.1).rev() {
            builder.effort += 1;
            match self.stack[position] {
                Frame::SpineFunction(_) if values.last().is_some_and(|&(at, _)| at == position) => {
                    let (_, value) = values.pop().expect("the value was looked at");
                    let task = Task::Value { value, depth: term_depth };
                    let function = self.run_tasks(plan, sink, builder, task)?;
                    focus = sink.application(function, focus);
                }
                Frame::Argument(thunk) | Frame::SpineArgument(thunk) => {
                    let task = Task::Thunk { thunk, depth: term_depth };
                    let argument = self.run_tasks(plan, sink, builder, task)?;
                    focus = sink.application(focus, argument);
                }
                Frame::SpineFunction(function) => {
                    let task = Task::Spine { function, from: depth.get(), depth: term_depth };
                    let function = self.run_tasks(plan, sink, builder, task)?;
                    focus = sink.application(function, focus);
                }
                // Within a path a computation in progress is written in
                // place: it is used nowhere else.
                Frame::Update(_) | Frame::CacheNormalForm(_) => {}
                Frame::Abstraction => {
                    for &element in layout.bound_at(depth).iter().rev() {
                        focus = bind(sink, builder, focus, element);
                    }
                    focus = sink.abstraction(focus);
                    depth = depth.outside_binder();
                    term_depth = layout.term_level(depth.next_level());
                }
            }
        }
        debug_assert_eq!((depth, term_depth), (path.start_depth, path.start_term_depth));
        builder.spine_values = values;
        Ok(focus)
    }

    /// The tuple of a session's roots, `λf. f r₀ r₁ …`, written at `depth`.
    fn tuple<S: Sink>(
        &mut self,
        plan: Plan<'_>,
        sink: &mut S,
        builder: &mut Builder<S::Term>,
        depth: u32,
    ) -> Result<S::Term, MachineError> {
        let mut tuple = sink.variable(0);
        for position in 0..plan.analysis.roots.len() {
            let thunk = plan.analysis.roots[position];
            let task = Task::Thunk { thunk, depth: depth + 1 };
            let root = self.run_tasks(plan, sink, builder, task)?;
            tuple = sink.application(tuple, root);
        }
        Ok(sink.abstraction(tuple))
    }

    /// Runs one task to completion and returns its term.
    fn run_tasks<S: Sink>(
        &mut self,
        plan: Plan<'_>,
        sink: &mut S,
        builder: &mut Builder<S::Term>,
        task: Task,
    ) -> Result<S::Term, MachineError> {
        builder.tasks.push(task);
        while let Some(task) = builder.tasks.pop() {
            builder.effort += 1;
            match task {
                Task::Code { code, environment, depth } => {
                    if let Some(constant) = self.constant(sink.store(), code) {
                        let term = sink.existing(constant);
                        builder.terms.push(term);
                    } else {
                        self.write_code(sink.store(), builder, code, environment, depth);
                    }
                }
                Task::Closure { body, environment, depth } => {
                    if let Some(constant) = self.constant_body(sink.store(), body) {
                        let body = sink.existing(constant);
                        let term = sink.abstraction(body);
                        builder.terms.push(term);
                    } else {
                        self.write_closure(builder, body, environment, depth)?;
                    }
                }
                Task::Thunk { thunk, depth } => {
                    self.write_thunk(plan, sink, builder, thunk, depth);
                }
                Task::Global { global, depth } => {
                    let task = self.shared_global_task(plan, sink, builder, global, depth);
                    if let Some(task) = task {
                        builder.tasks.push(task);
                    }
                }
                Task::Value { value, depth } => {
                    self.write_value(plan, sink, builder, value, depth);
                }
                Task::Rename { term, from, cutoff, depth } => {
                    write_renamed(plan.layout, sink, builder, term, from, cutoff, depth);
                }
                Task::Spine { function, from, depth } => {
                    let read_back = Depth::new(from);
                    if let Some(thunk) = plan.analysis.read_back_to(function, read_back) {
                        builder.tasks.push(Task::Thunk { thunk, depth });
                        continue;
                    }
                    match sink.store().node(function) {
                        Node::App(head, argument) => {
                            builder.tasks.push(Task::BuildApplication);
                            builder.tasks.push(
                                match plan.analysis.read_back_to(argument, read_back) {
                                    Some(thunk) => Task::Thunk { thunk, depth },
                                    None => Task::Rename { term: argument, from, cutoff: 0, depth },
                                },
                            );
                            builder.tasks.push(Task::Spine { function: head, from, depth });
                        }
                        Node::Var(_) | Node::Abs(_) => {
                            builder.tasks.push(Task::Rename {
                                term: function,
                                from,
                                cutoff: 0,
                                depth,
                            });
                        }
                    }
                }
                Task::BuildAbstraction => {
                    let body = builder.terms.pop().expect("a body was written");
                    let term = sink.abstraction(body);
                    builder.terms.push(term);
                }
                Task::BuildApplication => {
                    let argument = builder.terms.pop().expect("an argument was written");
                    let function = builder.terms.pop().expect("a function was written");
                    let term = sink.application(function, argument);
                    builder.terms.push(term);
                }
                Task::RememberCode(key, depth) => {
                    let term = *builder.terms.last().expect("the code was written");
                    builder.code.insert((key, depth), term);
                }
                Task::RememberClosure(body, environment, depth) => {
                    let term = *builder.terms.last().expect("the abstraction was written");
                    builder.closures.insert((body, environment, depth), term);
                }
                Task::RememberRename(term, from, cutoff, depth) => {
                    let renamed = *builder.terms.last().expect("the term was renamed");
                    builder.renamed.insert((term, from, cutoff, depth), renamed);
                }
            }
        }
        Ok(builder.terms.pop().expect("the task wrote a term"))
    }

    fn write_code<T: Copy>(
        &mut self,
        store: &TermStore,
        builder: &mut Builder<T>,
        code: CodeId,
        environment: Environment,
        depth: u32,
    ) {
        let key = self.code_key(store, code, environment);
        if let Some(&term) = builder.code.get(&(key, depth)) {
            builder.terms.push(term);
            return;
        }
        builder.tasks.push(Task::RememberCode(key, depth));
        let tasks: [Task; 3] = match self.code.instruction(code) {
            Instruction::Variable(index) => {
                builder.tasks.push(self.shared_variable_task(environment, index, depth));
                return;
            }
            Instruction::Global(global) => {
                builder.tasks.push(Task::Global { global, depth });
                return;
            }
            Instruction::Abstraction { body } => {
                builder.tasks.push(Task::Closure { body, environment, depth });
                return;
            }
            Instruction::ClosedAbstraction { body } => {
                let environment = Environment::EMPTY;
                builder.tasks.push(Task::Closure { body, environment, depth });
                return;
            }
            Instruction::Apply { function, argument } => [
                Task::BuildApplication,
                Task::Code { code: argument, environment, depth },
                self.shared_head_task(environment, function, depth),
            ],
            Instruction::ApplyVariable { function, argument } => [
                Task::BuildApplication,
                self.shared_variable_task(environment, argument, depth),
                self.shared_head_task(environment, function, depth),
            ],
            Instruction::ApplyGlobal { function, argument } => [
                Task::BuildApplication,
                Task::Global { global: argument, depth },
                self.shared_head_task(environment, function, depth),
            ],
            Instruction::ApplyAbstraction { function, body } => [
                Task::BuildApplication,
                Task::Closure { body, environment, depth },
                self.shared_head_task(environment, function, depth),
            ],
        };
        builder.tasks.extend(tasks);
    }

    /// The task that writes the function of an application.
    fn shared_head_task(&mut self, environment: Environment, head: Head, depth: u32) -> Task {
        match head.kind() {
            HeadKind::Code(code) => Task::Code { code, environment, depth },
            HeadKind::Variable(index) => self.shared_variable_task(environment, index, depth),
        }
    }

    /// The task that writes the variable with this index.
    fn shared_variable_task(&mut self, environment: Environment, index: Index, depth: u32) -> Task {
        match self.heap.find(environment, index) {
            Binding::Bound(thunk) => Task::Thunk { thunk, depth },
            Binding::Outside(index) => Task::Value { value: self.free_variable(index), depth },
        }
    }

    /// Writes an abstraction: its body, with its variable bound to a
    /// variable of the decoding that holds the level of the binder in the
    /// term.
    fn write_closure<T: Copy>(
        &mut self,
        builder: &mut Builder<T>,
        body: CodeId,
        environment: Environment,
        depth: u32,
    ) -> Result<(), MachineError> {
        if let Some(&term) = builder.closures.get(&(body, environment, depth)) {
            builder.terms.push(term);
            return Ok(());
        }
        if depth >= self.capacity.levels {
            return Err(self.too_many_binders(Depth::new(depth)));
        }
        let variable = Value::Neutral { level: Level::new(depth), spine: Spine::EMPTY };
        let variable = self.heap.allocate(ThunkState::Evaluated(variable));
        let inside = self.heap.bind(environment, variable);
        builder.tasks.push(Task::RememberClosure(body, environment, depth));
        builder.tasks.push(Task::BuildAbstraction);
        builder.tasks.push(Task::Code { code: body, environment: inside, depth: depth + 1 });
        Ok(())
    }

    /// Writes a use of a thunk: a variable, or the thunk's term in place.
    fn write_thunk<S: Sink>(
        &mut self,
        plan: Plan<'_>,
        sink: &mut S,
        builder: &mut Builder<S::Term>,
        thunk: ThunkId,
        depth: u32,
    ) {
        let thunk = self.heap.resolve(thunk);
        let Plan { analysis, layout } = plan;
        if analysis.is_decoding_variable(self, thunk) {
            let Some(level) = self.is_bare_variable(thunk) else {
                unreachable!("the decoding allocates variables only")
            };
            let term = sink.variable(depth - 1 - level.get());
            builder.terms.push(term);
            return;
        }
        if analysis.cut_of(thunk).is_none() {
            if let Some(level) = self.is_bare_variable(thunk) {
                let term = sink.variable(depth - 1 - layout.term_level(level));
                builder.terms.push(term);
                return;
            }
            if let Some(value) = self.closed_value(sink.store(), analysis, thunk)
                && analysis.copies.copied(value)
            {
                let term = match value {
                    ClosedValue::Term(term) => sink.existing(term),
                    ClosedValue::Abstraction(body) => {
                        let body = sink.existing(body);
                        sink.abstraction(body)
                    }
                };
                builder.terms.push(term);
                return;
            }
        }
        let element = analysis.element(Key::Thunk(thunk)).expect("the analysis met every thunk");
        match layout.location(element) {
            Some(location) => {
                let term = sink.variable(depth - 1 - location);
                builder.terms.push(term);
            }
            None => {
                let task = self.definition_task(plan, builder, element, depth);
                builder.tasks.push(task);
            }
        }
    }

    /// The task that writes a shared closed subterm, or nothing if it has
    /// been written: as itself if it is a constant, or as the variable of
    /// its binding.
    fn shared_global_task<S: Sink>(
        &self,
        plan: Plan<'_>,
        sink: &mut S,
        builder: &mut Builder<S::Term>,
        global: GlobalId,
        depth: u32,
    ) -> Option<Task> {
        if let Some(constant) = self.constant(sink.store(), self.code.global_body(global)) {
            let term = sink.existing(constant);
            builder.terms.push(term);
            return None;
        }
        if let Some(thunk) = self.globals[global.position()] {
            return Some(Task::Thunk { thunk, depth });
        }
        let element = plan.analysis.element(Key::Global(global)).expect("the analysis met it");
        match plan.layout.location(element) {
            Some(location) => {
                let term = sink.variable(depth - 1 - location);
                builder.terms.push(term);
                None
            }
            None => Some(self.definition_task(plan, builder, element, depth)),
        }
    }

    fn write_value<S: Sink>(
        &mut self,
        plan: Plan<'_>,
        sink: &mut S,
        builder: &mut Builder<S::Term>,
        value: Value,
        depth: u32,
    ) {
        match value {
            Value::Closure { body, environment } => {
                builder.tasks.push(Task::Closure { body, environment, depth });
            }
            Value::Neutral { level, spine } => {
                let head = sink.variable(depth - 1 - plan.layout.term_level(level));
                builder.terms.push(head);
                // The spine yields its last argument first; pushing in that
                // order leaves the first argument on top, to be applied first.
                let mut remaining = spine;
                while let Some((thunk, before)) = self.heap.last_argument(remaining) {
                    builder.tasks.push(Task::BuildApplication);
                    builder.tasks.push(Task::Thunk { thunk, depth });
                    remaining = before;
                }
            }
        }
    }
}

/// Wraps `body` in the binding of `element`: `(λ. body) definition`.
fn bind<S: Sink>(
    sink: &mut S,
    builder: &Builder<S::Term>,
    body: S::Term,
    element: ElementId,
) -> S::Term {
    let definition = *builder.definitions.get(&element).expect("definitions are written first");
    let abstraction = sink.abstraction(body);
    sink.application(abstraction, definition)
}

/// Renames a term the machine built: its free variables, numbered by the
/// machine's levels, are numbered by the levels of their binders in the
/// term.
fn write_renamed<S: Sink>(
    layout: &Layout,
    sink: &mut S,
    builder: &mut Builder<S::Term>,
    term: TermId,
    from: u32,
    cutoff: u32,
    depth: u32,
) {
    // Bound inside the part being renamed, or numbered alike in both: the
    // binders of the term between its outermost free variable and the
    // place it is written are those of the machine, with nothing between
    // them. A binder of the term lies at least as many levels above the
    // machine's as any binder outside it, so it is enough to compare the
    // outermost.
    let free_depth = sink.store().free_depth(term).get();
    if free_depth <= cutoff || {
        let outermost = from + cutoff - free_depth;
        layout.term_level(Level::new(outermost)) + from == outermost + depth
    } {
        let term = sink.existing(term);
        builder.terms.push(term);
        return;
    }
    if let Some(&renamed) = builder.renamed.get(&(term, from, cutoff, depth)) {
        builder.terms.push(renamed);
        return;
    }
    match sink.store().node(term) {
        Node::Var(index) => {
            let level = Level::new(from - 1 - (index.get() - cutoff));
            let renamed = sink.variable(depth + cutoff - 1 - layout.term_level(level));
            builder.terms.push(renamed);
        }
        Node::Abs(body) => {
            builder.tasks.push(Task::RememberRename(term, from, cutoff, depth));
            builder.tasks.push(Task::BuildAbstraction);
            builder.tasks.push(Task::Rename { term: body, from, cutoff: cutoff + 1, depth });
        }
        Node::App(function, argument) => {
            builder.tasks.push(Task::RememberRename(term, from, cutoff, depth));
            builder.tasks.push(Task::BuildApplication);
            builder.tasks.push(Task::Rename { term: argument, from, cutoff, depth });
            builder.tasks.push(Task::Rename { term: function, from, cutoff, depth });
        }
    }
}
