use lambda_term::{Depth, Index, Level, TermId};

use super::*;
use crate::machine::code::CodeId;
use crate::machine::heap::{Binding, Spine, ThunkState, Value};

/// The indices free in a piece of code, as ranges.
type Free = Vec<std::ops::RangeInclusive<u32>>;

/// The code the thunks of a test run, as far as a collection sees it:
/// the code at position `i` has the free variables at `i` of the table.
struct Program {
    code: Code,
    free_variables: FreeVariableTable,
}

impl Program {
    fn new(free_variables: &[Free]) -> Self {
        Self { code: Code::default(), free_variables: FreeVariableTable::knowing(free_variables) }
    }

    /// Code at every position the tests use that can look up every
    /// binding, so that the collector keeps them all.
    fn everything() -> Self {
        Self::new(&vec![vec![0..=u32::MAX]; 16])
    }

    fn collect<'heap>(&'heap mut self, heap: &'heap mut Heap) -> Collection<'heap> {
        heap.collect(&self.code, &mut self.free_variables)
    }

    fn collect_young<'heap>(&'heap mut self, heap: &'heap mut Heap) -> Collection<'heap> {
        heap.collect_young(&self.code, &mut self.free_variables)
    }
}

/// Code that can look up every binding, in [`Program::everything`].
const EVERY_BINDING: CodeId = CodeId::from_raw(0);

fn variable(heap: &mut Heap, level: u32) -> ThunkId {
    heap.allocate(ThunkState::Evaluated(Value::Neutral {
        level: Level::new(level),
        spine: Spine::EMPTY,
    }))
}

/// The thunk a variable that the environment binds is bound to.
#[track_caller]
fn bound(heap: &Heap, environment: Environment, index: Index) -> ThunkId {
    match heap.lookup(environment, index) {
        Binding::Bound(thunk) => thunk,
        Binding::Outside(_) => panic!("the environment does not bind {index:?}"),
    }
}

#[test]
fn the_empty_list_ends_every_walk_after_a_collection_as_before() {
    let mut heap = Heap::new();
    let kept = variable(&mut heap, 7);
    let mut environment = heap.bind(Environment::EMPTY, kept);
    for round in 0..3 {
        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, EVERY_BINDING);
        collection.finish(|_, _| {});
        assert_eq!(heap.cells[0], Cell::EMPTY_LIST, "round {round}");
        assert_eq!(
            heap.lookup(environment, Index::new(1_000_000)),
            Binding::Outside(Index::new(999_999)),
            "round {round}"
        );
        assert_eq!(heap.lookup(Environment::EMPTY, Index::ZERO), Binding::Outside(Index::ZERO));
        // Enough garbage for the next round to take the other path:
        // survivors moved back, then arenas exchanged, then back again.
        if round == 1 {
            let garbage = variable(&mut heap, 1);
            for _ in 0..10 {
                heap.bind(Environment::EMPTY, garbage);
            }
        }
    }
}

#[test]
fn a_far_variable_is_found_after_a_collection_moves_the_cells() {
    // Every far index is found as the walk finds it.
    let agree = |heap: &mut Heap, environment: Environment, reach: u32| {
        for index in (0..reach + 3).map(Index::new) {
            assert_eq!(heap.find(environment, index), heap.lookup(environment, index));
        }
    };
    let mut heap = Heap::new();
    // Garbage first, so that the survivors move down.
    for level in 0..50 {
        let garbage = variable(&mut heap, level);
        heap.bind(Environment::EMPTY, garbage);
    }
    let mut environment = levels(&mut heap, 200);
    agree(&mut heap, environment, 200);
    let mut program = Program::everything();
    let mut collection = program.collect(&mut heap);
    collection.environment(&mut environment, EVERY_BINDING);
    collection.finish(|_, _| {});
    heap.promote();
    agree(&mut heap, environment, 200);
    assert_eq!(level_at(&heap, environment, 150), Some(150));

    // Young cells over the old ones, garbage between, and a collection
    // of the young.
    for level in 0..30 {
        let garbage = variable(&mut heap, level);
        heap.bind(Environment::EMPTY, garbage);
    }
    for level in 0..100 {
        let thunk = variable(&mut heap, 1000 + level);
        environment = heap.bind(environment, thunk);
    }
    agree(&mut heap, environment, 300);
    let mut program = Program::everything();
    let mut collection = program.collect_young(&mut heap);
    collection.environment(&mut environment, EVERY_BINDING);
    collection.finish(|_, _| {});
    agree(&mut heap, environment, 300);
    assert_eq!(level_at(&heap, environment, 0), Some(1099));
    assert_eq!(level_at(&heap, environment, 250), Some(150));
}

/// The free variables of code that uses exactly these indices.
fn uses(indices: &[u32]) -> Free {
    indices.iter().map(|&index| index..=index).collect()
}

/// An environment that binds index `i` to a neutral value of level `i`,
/// for `i` below `size`.
fn levels(heap: &mut Heap, size: u32) -> Environment {
    (0..size).rev().fold(Environment::EMPTY, |environment, level| {
        let thunk = variable(heap, level);
        heap.bind(environment, thunk)
    })
}

/// The level of the neutral value the variable `index` is bound to, or
/// `None` for a hole.
#[track_caller]
fn level_at(heap: &Heap, environment: Environment, index: u32) -> Option<u32> {
    let thunk = bound(heap, environment, Index::new(index));
    if thunk == ThunkId::HOLE {
        return None;
    }
    match heap.state(thunk) {
        ThunkState::Evaluated(Value::Neutral { level, .. }) => Some(level.get()),
        other => panic!("index {index} is bound to {other:?}"),
    }
}

#[test]
fn only_the_bindings_the_code_uses_survive_and_the_list_ends_after_the_last() {
    let mut heap = Heap::new();
    let mut environment = levels(&mut heap, 4);
    let mut program = Program::new(&[uses(&[0, 2])]);
    let mut collection = program.collect(&mut heap);
    collection.environment(&mut environment, CodeId::from_raw(0));
    assert_eq!(collection.finish(|_, _| {}).objects, 5, "two thunks and three cells");

    assert_eq!(level_at(&heap, environment, 0), Some(0));
    assert_eq!(level_at(&heap, environment, 1), None, "passed through, and a hole");
    assert_eq!(level_at(&heap, environment, 2), Some(2));
    // The list ends after the third cell now.
    assert_eq!(heap.lookup(environment, Index::new(3)), Binding::Outside(Index::ZERO));
}

#[test]
fn a_cell_shared_by_two_lists_keeps_what_either_needs() {
    let mut heap = Heap::new();
    let base = levels(&mut heap, 2);
    let [left, right] = [10, 11].map(|level| variable(&mut heap, level));
    let mut left = heap.bind(base, left);
    let mut right = heap.bind(base, right);

    let mut program = Program::new(&[uses(&[2]), uses(&[1])]);
    let mut collection = program.collect(&mut heap);
    collection.environment(&mut left, CodeId::from_raw(0));
    collection.environment(&mut right, CodeId::from_raw(1));
    assert_eq!(collection.finish(|_, _| {}).objects, 6, "two thunks and four cells");

    assert_eq!(level_at(&heap, left, 0), None);
    assert_eq!(level_at(&heap, right, 0), None);
    for environment in [left, right] {
        assert_eq!(level_at(&heap, environment, 1), Some(0));
        assert_eq!(level_at(&heap, environment, 2), Some(1));
    }
}

#[test]
fn a_thunk_keeps_what_its_code_uses_and_a_closure_what_its_body_uses_outside_its_binder() {
    let mut table = vec![vec![0..=u32::MAX]; 16];
    table[11] = uses(&[0, 2]);
    table[12] = uses(&[]);
    // A thunk over three bindings, collected alone: the heap after, the
    // thunk, what survived and the environment it kept.
    let collected = |state: fn(Environment) -> ThunkState| {
        let mut heap = Heap::new();
        let environment = levels(&mut heap, 3);
        let mut thunk = heap.allocate(state(environment));
        let mut program = Program::new(&table);
        let mut collection = program.collect(&mut heap);
        collection.thunk(&mut thunk);
        let live = collection.finish(|_, _| {}).objects;
        let kept = match heap.state(thunk) {
            ThunkState::Delayed { environment, .. }
            | ThunkState::Evaluated(Value::Closure { environment, .. }) => environment,
            ThunkState::Evaluated(Value::Neutral { .. }) => unreachable!(),
        };
        let levels: Vec<Option<u32>> = (0..)
            .map_while(|index| match heap.lookup(kept, Index::new(index)) {
                Binding::Bound(_) => Some(level_at(&heap, kept, index)),
                Binding::Outside(_) => None,
            })
            .collect();
        (live, kept, levels)
    };

    let (live, _, levels) =
        collected(|environment| ThunkState::Delayed { code: CodeId::from_raw(11), environment });
    assert_eq!(live, 1 + 2 + 3);
    assert_eq!(levels, [Some(0), None, Some(2)]);

    // The body's index 2 is the closure's index 1.
    let (live, _, levels) = collected(|environment| {
        ThunkState::Evaluated(Value::Closure { body: CodeId::from_raw(11), environment })
    });
    assert_eq!(live, 1 + 1 + 2);
    assert_eq!(levels, [None, Some(1)]);

    // Closed code keeps no environment at all.
    let (live, kept, levels) =
        collected(|environment| ThunkState::Delayed { code: CodeId::from_raw(12), environment });
    assert_eq!(live, 1);
    assert_eq!(kept, Environment::EMPTY);
    assert!(levels.is_empty());
}

#[test]
fn a_use_past_sixty_one_keeps_that_binding_and_no_other() {
    let mut heap = Heap::new();
    let mut environment = levels(&mut heap, 200);
    let mut program = Program::new(&[uses(&[5, 64, 65, 130])]);
    let mut collection = program.collect(&mut heap);
    collection.environment(&mut environment, CodeId::from_raw(0));
    // The list to its end, the bindings not used as holes.
    assert_eq!(collection.finish(|_, _| {}).objects, 200 + 4);
    let kept: Vec<u32> =
        (0..200).filter(|&index| level_at(&heap, environment, index).is_some()).collect();
    assert_eq!(kept, [5, 64, 65, 130]);
    assert_eq!(heap.lookup(environment, Index::new(200)), Binding::Outside(Index::ZERO));
}

#[test]
fn a_closure_keeps_what_its_body_uses_past_sixty_one_outside_its_binder() {
    let mut heap = Heap::new();
    let environment = levels(&mut heap, 100);
    let body = CodeId::from_raw(0);
    let mut closure = heap.allocate(ThunkState::Evaluated(Value::Closure { body, environment }));
    // The body's index 62 is the closure's 61, and its 90 the 89.
    let mut program = Program::new(&[uses(&[0, 62, 90])]);
    let mut collection = program.collect(&mut heap);
    collection.thunk(&mut closure);
    assert_eq!(collection.finish(|_, _| {}).objects, 1 + 100 + 2);
    let ThunkState::Evaluated(Value::Closure { environment, .. }) = heap.state(closure) else {
        panic!("a closure stays a closure");
    };
    let kept: Vec<u32> =
        (0..100).filter(|&index| level_at(&heap, environment, index).is_some()).collect();
    assert_eq!(kept, [61, 89]);
}

#[test]
fn a_use_past_the_end_of_the_list_stops_at_its_end() {
    // Indices past the list are free in the whole term.
    let mut heap = Heap::new();
    let mut environment = levels(&mut heap, 70);
    let mut program = Program::new(&[uses(&[66, 75, 1_000])]);
    let mut collection = program.collect(&mut heap);
    collection.environment(&mut environment, CodeId::from_raw(0));
    assert_eq!(collection.finish(|_, _| {}).objects, 70 + 1);
    assert_eq!(level_at(&heap, environment, 66), Some(66));
    assert_eq!(heap.lookup(environment, Index::new(75)), Binding::Outside(Index::new(5)));
}

#[test]
fn a_young_collection_reaches_a_far_index_through_young_cells_and_stops_at_old_ones() {
    let mut heap = Heap::new();
    let mut environment = levels(&mut heap, 10);
    let mut program = Program::everything();
    let mut collection = program.collect(&mut heap);
    collection.environment(&mut environment, EVERY_BINDING);
    collection.finish(|_, _| {});
    heap.promote();
    for level in 10..200 {
        let thunk = variable(&mut heap, level);
        environment = heap.bind(environment, thunk);
    }
    let mut program = Program::new(&[uses(&[70, 150, 195])]);
    let mut collection = program.collect_young(&mut heap);
    collection.environment(&mut environment, CodeId::from_raw(0));
    // The old objects, the young cells, and the two young bindings used.
    assert_eq!(collection.finish(|_, _| {}).objects, 20 + 190 + 2);
    let young: Vec<u32> =
        (0..190).filter(|&index| level_at(&heap, environment, index).is_some()).collect();
    assert_eq!(young, [70, 150]);
    // The old list, from index 190 on, stays as it was.
    assert_eq!(level_at(&heap, environment, 195), Some(5));
}

/// A list of `size` cells and, for every `step`-th cell from the
/// head, a thunk whose list starts there and whose code uses the
/// indices `far`, all of them past 61: the program, the thunks, and
/// how many objects and links a collection of the thunks took.
fn far_uses(size: u32, step: u32, far: &[u32]) -> (u64, u64) {
    let mut heap = Heap::new();
    let mut lists = vec![Environment::EMPTY];
    for level in 0..size {
        let thunk = variable(&mut heap, level);
        let list = heap.bind(*lists.last().expect("one"), thunk);
        lists.push(list);
    }
    let code = CodeId::from_raw(0);
    let mut thunks: Vec<ThunkId> = (0..size)
        .step_by(step as usize)
        .map(|from_head| {
            let environment = lists[(size - from_head) as usize];
            heap.allocate(ThunkState::Delayed { code, environment })
        })
        .collect();
    let mut program = Program::new(&[uses(far)]);
    let mut collection = program.collect(&mut heap);
    for thunk in &mut thunks {
        collection.thunk(thunk);
    }
    let collected = collection.finish(|_, _| {});
    (collected.objects as u64, collected.cells_walked)
}

#[test]
fn a_far_index_is_reached_in_jumps_whatever_the_depth() {
    // A thousand thunks along a chain of a quarter of a million
    // bindings, each using bindings a hundred thousand down from its
    // own list and further: walked cell by cell, a collection would
    // pass a hundred and fifty million cells. Copying the list costs a
    // link a cell, once, and each far index a few links more.
    let far = [100_000, 100_001, 150_000];
    let (size, step) = (250_000, 250);
    let (objects, walked) = far_uses(size, step, &far);
    let thunks = u64::from(size / step);
    assert!(objects <= u64::from(size) + thunks * 4, "{objects} objects");
    let per_index = (walked - u64::from(size)) / (thunks * far.len() as u64);
    assert!(per_index <= 3 * 18, "{walked} links, {per_index} a far index");
}

#[test]
fn the_links_a_far_index_takes_grow_with_the_logarithm_of_its_depth() {
    // The same uses, ten times as far down the list.
    let links = |depth: u32| {
        let far = [depth, depth + 1, depth + depth / 2];
        let size = 3 * depth;
        let (_, walked) = far_uses(size, size / 100, &far);
        walked - u64::from(size)
    };
    let (near, far) = (links(1_000), links(100_000));
    assert!(far < 2 * near, "{near} links at a thousand, {far} at a hundred thousand");
}

#[test]
fn unreachable_objects_are_reclaimed_and_survivors_keep_their_contents() {
    let mut heap = Heap::new();
    let kept = variable(&mut heap, 7);
    for level in 0..100 {
        let garbage = variable(&mut heap, level);
        heap.bind(Environment::EMPTY, garbage);
    }
    let mut environment = heap.bind(Environment::EMPTY, kept);
    assert_eq!(heap.objects(), 202);

    let mut program = Program::everything();
    let mut collection = program.collect(&mut heap);
    collection.environment(&mut environment, EVERY_BINDING);
    assert_eq!(collection.finish(|_, _| {}).objects, 2);

    let moved = bound(&heap, environment, Index::ZERO);
    assert_eq!(
        heap.state(moved),
        ThunkState::Evaluated(Value::Neutral { level: Level::new(7), spine: Spine::EMPTY })
    );
}

#[test]
fn shared_objects_are_copied_once_and_stay_shared() {
    let mut heap = Heap::new();
    let shared = variable(&mut heap, 0);
    let base = heap.bind(Environment::EMPTY, shared);
    let mut left = heap.bind(base, shared);
    let mut right = heap.bind(base, shared);

    let mut program = Program::everything();
    let mut collection = program.collect(&mut heap);
    collection.environment(&mut left, EVERY_BINDING);
    collection.environment(&mut right, EVERY_BINDING);
    assert_eq!(collection.finish(|_, _| {}).objects, 4, "one thunk and three cells");

    let through_left = bound(&heap, left, Index::new(1));
    let through_right = bound(&heap, right, Index::new(1));
    assert_eq!(through_left, through_right);
    assert_eq!(bound(&heap, left, Index::ZERO), through_left);
}

#[test]
fn references_inside_thunks_are_followed() {
    let mut heap = Heap::new();
    let inner = variable(&mut heap, 3);
    let captured = heap.bind(Environment::EMPTY, inner);
    let mut closure =
        heap.allocate(ThunkState::Delayed { code: CodeId::from_raw(11), environment: captured });
    let spine = heap.push_argument(Spine::EMPTY, closure);
    let neutral = Value::Neutral { level: Level::new(1), spine };
    let mut neutral = heap.allocate(ThunkState::Evaluated(neutral));

    let mut program = Program::everything();
    let mut collection = program.collect(&mut heap);
    collection.thunk(&mut closure);
    collection.thunk(&mut neutral);
    let mut reported = Vec::new();
    let live = collection.finish(|code, _| reported.push(code)).objects;
    assert_eq!(live, 5, "three thunks and two cells");
    assert_eq!(reported, [CodeId::from_raw(11)], "only the delayed thunk refers to code");

    let ThunkState::Delayed { code, environment } = heap.state(closure) else {
        panic!("the thunk kept its state");
    };
    assert_eq!(code, CodeId::from_raw(11));
    let inner = bound(&heap, environment, Index::ZERO);
    assert!(matches!(
        heap.state(inner),
        ThunkState::Evaluated(Value::Neutral { level, .. }) if level == Level::new(3)
    ));
    let ThunkState::Evaluated(Value::Neutral { spine, .. }) = heap.state(neutral) else {
        panic!("the neutral thunk kept its state");
    };
    assert_eq!(heap.last_argument(spine).map(|(thunk, _)| thunk), Some(closure));
}

#[test]
fn indirections_are_replaced_by_their_targets() {
    let mut heap = Heap::new();
    let delayed =
        ThunkState::Delayed { code: CodeId::from_raw(5), environment: Environment::EMPTY };
    let mut start = heap.allocate(delayed);
    let middle = heap.allocate(delayed);
    let mut end = variable(&mut heap, 9);
    heap.redirect(start, middle);
    heap.redirect(middle, end);
    let mut also_start = start;

    let mut program = Program::everything();
    let mut collection = program.collect(&mut heap);
    collection.thunk(&mut start);
    collection.thunk(&mut also_start);
    collection.thunk(&mut end);
    assert_eq!(collection.finish(|_, _| {}).objects, 1, "only the target survives");
    assert_eq!(start, end);
    assert_eq!(also_start, end);
    assert_eq!(heap.resolve(start), start);
    assert!(matches!(
        heap.state(start),
        ThunkState::Evaluated(Value::Neutral { level, .. }) if level == Level::new(9)
    ));
}

#[test]
fn a_normal_form_moves_with_its_thunk_and_with_no_other() {
    let term = |raw: u32| TermId::from_raw(std::num::NonZeroU32::new(raw).unwrap());
    let mut heap = Heap::new();
    let mut thunks: Vec<ThunkId> = (0..8).map(|level| variable(&mut heap, level)).collect();
    // Every other thunk has been read back, each to its own term.
    for (position, &thunk) in thunks.iter().enumerate().filter(|(position, _)| position % 2 == 1) {
        let position = u32::try_from(position).unwrap();
        heap.record_normal_form(thunk, Depth::new(position), term(100 + position));
    }
    // An indirection hands on its target's normal form, not its own.
    let delayed =
        ThunkState::Delayed { code: CodeId::from_raw(5), environment: Environment::EMPTY };
    let mut indirection = heap.allocate(delayed);
    heap.record_normal_form(indirection, Depth::new(9), term(999));
    heap.redirect(indirection, thunks[3]);

    // Keep the last five and drop the first three, so that every
    // survivor changes its position.
    let mut program = Program::everything();
    let mut collection = program.collect(&mut heap);
    for thunk in &mut thunks[3..] {
        collection.thunk(thunk);
    }
    collection.thunk(&mut indirection);
    assert_eq!(collection.finish(|_, _| {}).objects, 5);

    for (position, &thunk) in thunks.iter().enumerate().skip(3) {
        let level = u32::try_from(position).unwrap();
        assert_eq!(
            heap.state(thunk),
            ThunkState::Evaluated(Value::Neutral { level: Level::new(level), spine: Spine::EMPTY })
        );
        let expected = (position % 2 == 1).then(|| (Depth::new(level), term(100 + level)));
        assert_eq!(heap.normal_form(thunk), expected, "thunk {position}");
    }
    assert_eq!(indirection, thunks[3]);
    assert!(
        heap.normal_forms.span()
            <= heap.thunks.len().next_multiple_of(ChunkedTable::<NormalForm>::CHUNK)
    );

    // A second collection finds them in the table the first one wrote.
    let mut last = thunks[7];
    let mut program = Program::everything();
    let mut collection = program.collect(&mut heap);
    collection.thunk(&mut last);
    assert_eq!(collection.finish(|_, _| {}).objects, 1);
    assert_eq!(heap.normal_form(last), Some((Depth::new(7), term(107))));
    let fresh = variable(&mut heap, 0);
    assert_eq!(heap.normal_form(fresh), None);
}

#[test]
fn roots_named_while_scanning_are_kept_too() {
    let mut heap = Heap::new();
    let mut late = variable(&mut heap, 4);
    let mut early = heap.allocate(ThunkState::Delayed {
        code: CodeId::from_raw(1),
        environment: Environment::EMPTY,
    });
    let mut program = Program::everything();
    let mut collection = program.collect(&mut heap);
    collection.thunk(&mut early);
    let live = collection.finish(|_, collection| collection.thunk(&mut late)).objects;
    assert_eq!(live, 2);
    assert!(matches!(
        heap.state(late),
        ThunkState::Evaluated(Value::Neutral { level, .. }) if level == Level::new(4)
    ));
}

#[test]
fn long_chains_do_not_exhaust_the_host_stack() {
    let mut heap = Heap::new();
    let thunk = variable(&mut heap, 0);
    let mut environment = Environment::EMPTY;
    for _ in 0..500_000 {
        environment = heap.bind(environment, thunk);
    }
    let mut program = Program::everything();
    let mut collection = program.collect(&mut heap);
    collection.environment(&mut environment, EVERY_BINDING);
    assert_eq!(collection.finish(|_, _| {}).objects, 500_001);
    assert_eq!(
        bound(&heap, environment, Index::new(499_999)),
        bound(&heap, environment, Index::ZERO)
    );
}

#[test]
fn the_heap_stays_in_the_memory_it_has() {
    let mut heap = Heap::new();
    let kept = variable(&mut heap, 7);
    let mut environment = heap.bind(Environment::EMPTY, kept);
    let fill = |heap: &mut Heap| {
        for level in 0..1_000 {
            let garbage = variable(heap, level);
            heap.bind(Environment::EMPTY, garbage);
        }
    };
    let collect = |heap: &mut Heap, environment: &mut Environment| {
        let mut program = Program::everything();
        let mut collection = program.collect(heap);
        collection.environment(environment, EVERY_BINDING);
        assert_eq!(collection.finish(|_, _| {}).objects, 2);
    };
    // Where each arena is and how much it holds: all of it changes if
    // anything is allocated or given back.
    let memory = |heap: &Heap| {
        [
            (heap.thunks.as_ptr() as usize, heap.thunks.capacity()),
            (heap.cells.as_ptr() as usize, heap.cells.capacity()),
            (heap.spare_thunks.as_ptr() as usize, heap.spare_thunks.capacity()),
            (heap.spare_cells.as_ptr() as usize, heap.spare_cells.capacity()),
        ]
    };

    // The first round brings every arena to its working size.
    fill(&mut heap);
    collect(&mut heap, &mut environment);
    let settled = memory(&heap);
    let [thunks, cells, spare_thunks, spare_cells] = settled.map(|(_, capacity)| capacity);
    assert!(thunks > 1_000 && cells > 1_000, "room for a round of garbage: {settled:?}");
    // The arenas the survivors pass through are only as large as they.
    assert!(spare_thunks < 16 && spare_cells < 16, "room for two survivors: {settled:?}");

    // From then on nothing is allocated and nothing moves.
    for _ in 0..5 {
        fill(&mut heap);
        assert_eq!(memory(&heap), settled);
        collect(&mut heap, &mut environment);
        assert_eq!(memory(&heap), settled);
    }
    let moved = bound(&heap, environment, Index::ZERO);
    assert_eq!(
        heap.state(moved),
        ThunkState::Evaluated(Value::Neutral { level: Level::new(7), spine: Spine::EMPTY })
    );
}

#[test]
fn thunks_that_are_most_of_their_arena_are_not_moved_back_and_cells_always_are() {
    let mut heap = Heap::new();
    let mut environment = Environment::EMPTY;
    for level in 0..1_000 {
        let kept = variable(&mut heap, level);
        environment = heap.bind(environment, kept);
    }
    let before = (heap.thunks.as_ptr(), heap.cells.as_ptr());
    assert!(heap.spare_thunks.capacity() == 0 && heap.spare_cells.capacity() == 0);

    let mut program = Program::everything();
    let mut collection = program.collect(&mut heap);
    collection.environment(&mut environment, EVERY_BINDING);
    assert_eq!(collection.finish(|_, _| {}).objects, 2_000);

    // The arena of thunks the heap had is now the spare one, as it was,
    // and the heap's thunks live in the one they were copied into. The
    // cells are back where they were.
    assert_eq!(heap.spare_thunks.as_ptr(), before.0);
    assert_ne!(heap.thunks.as_ptr(), before.0);
    assert_eq!(heap.cells.as_ptr(), before.1);
    for index in [0_u32, 1, 500, 999] {
        let moved = bound(&heap, environment, Index::new(index));
        let level = Level::new(999 - index);
        assert_eq!(
            heap.state(moved),
            ThunkState::Evaluated(Value::Neutral { level, spine: Spine::EMPTY })
        );
    }

    // Half of them at most are moved back: here, none of the garbage
    // and both of the two that are kept.
    let kept = bound(&heap, environment, Index::ZERO);
    let mut environment = heap.bind(Environment::EMPTY, kept);
    let home = (heap.thunks.as_ptr(), heap.cells.as_ptr());
    let mut program = Program::everything();
    let mut collection = program.collect(&mut heap);
    collection.environment(&mut environment, EVERY_BINDING);
    assert_eq!(collection.finish(|_, _| {}).objects, 2);
    assert_eq!((heap.thunks.as_ptr(), heap.cells.as_ptr()), home);
}

#[test]
fn collecting_with_no_roots_empties_the_heap() {
    let mut heap = Heap::new();
    let thunk = variable(&mut heap, 0);
    heap.bind(Environment::EMPTY, thunk);
    assert_eq!(Program::everything().collect(&mut heap).finish(|_, _| {}).objects, 0);
    assert_eq!(heap.objects(), 0);
}

/// A heap whose objects are all old: `size` neutral values, bound in an
/// environment that the code keeps whole, and what binds them.
fn old_levels(size: u32) -> (Heap, Environment) {
    let mut heap = Heap::new();
    let mut environment = levels(&mut heap, size);
    let mut program = Program::everything();
    let mut collection = program.collect(&mut heap);
    collection.environment(&mut environment, EVERY_BINDING);
    collection.finish(|_, _| {});
    heap.promote();
    (heap, environment)
}

#[test]
fn a_collection_of_the_young_objects_leaves_the_old_where_they_are() {
    let (mut heap, mut old) = old_levels(3);
    let old_objects = heap.objects();
    let garbage = variable(&mut heap, 20);
    heap.bind(old, garbage);
    let kept = variable(&mut heap, 10);
    let mut young = heap.bind(old, kept);

    let mut program = Program::everything();
    let mut collection = program.collect_young(&mut heap);
    collection.environment(&mut young, EVERY_BINDING);
    let before = old;
    collection.environment(&mut old, EVERY_BINDING);
    // A thunk and the cell that binds it, after the old objects.
    assert_eq!(collection.finish(|_, _| {}).objects, old_objects + 2);
    assert_eq!(old, before, "an old list stays where it is");
    assert_eq!(level_at(&heap, young, 0), Some(10));
    for index in 0..3 {
        assert_eq!(level_at(&heap, young, index + 1), Some(index));
        assert_eq!(level_at(&heap, old, index), Some(index));
    }
}

#[test]
fn an_old_thunk_written_since_the_last_collection_keeps_what_it_now_refers_to() {
    let (mut heap, environment) = old_levels(2);
    let old = bound(&heap, environment, Index::ZERO);
    let young = variable(&mut heap, 30);
    let spine = heap.push_argument(Spine::EMPTY, young);
    heap.update(old, Value::Neutral { level: Level::new(5), spine });

    // No root but the old thunk's write.
    let mut program = Program::everything();
    assert_eq!(program.collect_young(&mut heap).finish(|_, _| {}).objects, 4 + 2);
    let ThunkState::Evaluated(Value::Neutral { level, spine }) = heap.state(old) else {
        panic!("the old thunk is as it was written");
    };
    assert_eq!(level.get(), 5);
    let (argument, rest) = heap.last_argument(spine).expect("one argument");
    assert_eq!(rest, Spine::EMPTY);
    assert_eq!(
        heap.state(argument),
        ThunkState::Evaluated(Value::Neutral { level: Level::new(30), spine: Spine::EMPTY })
    );
    // Remembered no longer: the next collection of the young objects
    // has nothing to copy.
    heap.promote();
    assert_eq!(program.collect_young(&mut heap).finish(|_, _| {}).objects, 6);
}

#[test]
fn an_old_indirection_to_a_young_thunk_leads_to_its_copy() {
    let (mut heap, environment) = old_levels(1);
    let old = bound(&heap, environment, Index::ZERO);
    variable(&mut heap, 40);
    let young = variable(&mut heap, 41);
    heap.record_normal_form(young, Depth::ZERO, TermId::from_raw(std::num::NonZeroU32::MIN));
    heap.redirect(old, young);

    let mut program = Program::everything();
    assert_eq!(program.collect_young(&mut heap).finish(|_, _| {}).objects, 2 + 1);
    let copy = heap.resolve(old);
    assert_ne!(copy, old);
    assert_eq!(
        heap.state(copy),
        ThunkState::Evaluated(Value::Neutral { level: Level::new(41), spine: Spine::EMPTY })
    );
    assert!(heap.normal_form(copy).is_some(), "the normal form moved with it");
}

#[test]
fn an_old_thunk_being_evaluated_is_emptied_where_it_stands() {
    let (mut heap, environment) = old_levels(1);
    let mut old = bound(&heap, environment, Index::ZERO);
    let before = old;
    let mut program = Program::everything();
    let mut collection = program.collect_young(&mut heap);
    collection.evaluating(&mut old);
    collection.finish(|_, _| {});
    assert_eq!(old, before);
    assert_eq!(heap.thunks[old.position()].traced(|_| unreachable!()), Traced::Nothing);
}
