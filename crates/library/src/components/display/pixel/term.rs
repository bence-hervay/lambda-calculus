//! A shade as a term: the pixel's lines, built in the store.

use lambda_term::{Index, Node, TermId, TermStore};

use super::shade::{Shade, Unit};

/// The application of `leaves` to each other as a balanced tree, the left
/// half the larger: `⌈log₂ n⌉` levels of links below the leaves. Built with
/// a stack of its own, not on the host's.
pub(crate) fn balanced(store: &mut TermStore, leaves: &[TermId]) -> TermId {
    enum Step {
        Visit(usize, usize),
        Join,
    }
    assert!(!leaves.is_empty(), "a tree has at least one leaf");
    let mut steps = vec![Step::Visit(0, leaves.len())];
    let mut built = Vec::new();
    while let Some(step) = steps.pop() {
        match step {
            Step::Visit(start, end) if end - start == 1 => built.push(leaves[start]),
            Step::Visit(start, end) => {
                let middle = start + (end - start).div_ceil(2);
                steps.extend([Step::Join, Step::Visit(middle, end), Step::Visit(start, middle)]);
            }
            Step::Join => {
                let argument = built.pop().expect("a join follows both of its parts");
                let function = built.pop().expect("a join follows both of its parts");
                built.push(store.app(function, argument));
            }
        }
    }
    built.pop().expect("the tree is built")
}

/// The pixel `λp. …` of `shade`, under `depth` binders below the root `d`
/// of the display it belongs to, which its keeper refers to.
///
/// Every unit is `T(p) BLOCK`, `T` a balanced tree of `p` for its two
/// stems and its dark slots, and every unit after the first is `p` applied
/// to that, for the stem the selector stands for in the first. A block is
/// `λ^h` over its lined slots (`p`, index `h`, where a slot has a stem, and
/// the block's innermost variable where it has none) and its bar, `p`.
/// The last block's bar is the keeper instead, `λ^…. d`, reaching as deep
/// as makes every shade one height. The pixel is the tree of the units
/// before the last, applied to the last.
pub(crate) fn pixel(store: &mut TermStore, shade: Shade, depth: u32) -> TermId {
    let size = shade.size();
    let block_depth = size.block_depth();
    let units = shade.units();
    let last = units.len() - 1;
    let unlined_last = units[last].stems.is_empty();
    let extra = u32::from(unlined_last) + if units.len() == 1 { 2 } else { 0 };
    let p = store.var(Index::ZERO);
    let mut pieces = Vec::with_capacity(units.len());
    for (position, Unit { dark, stems }) in units.iter().enumerate() {
        let heads = vec![p; *dark as usize + 1];
        let head = balanced(store, &heads);
        let slots: Vec<TermId> = stems
            .iter()
            .map(|&stem| store.var(Index::new(if stem { block_depth } else { 0 })))
            .collect();
        let bar = if position == last {
            let tail_binders = size.keeper_depth() - block_depth + extra;
            let root = store.var(Index::new(size.keeper_depth() + extra + 1 + depth));
            store.abs_many(tail_binders, root)
        } else {
            store.var(Index::new(block_depth))
        };
        let body = if slots.is_empty() {
            bar
        } else {
            let lined = balanced(store, &slots);
            store.app(lined, bar)
        };
        let block = store.abs_many(block_depth, body);
        let piece = store.app(head, block);
        pieces.push(if position == 0 { piece } else { store.app(p, piece) });
    }
    let body = match pieces.split_last() {
        Some((only, [])) => *only,
        Some((last, rest)) => {
            let rest = balanced(store, rest);
            store.app(rest, *last)
        }
        None => unreachable!("a shade has at least one mark"),
    };
    store.abs(body)
}

/// The units of a pixel built by [`pixel`], read back, or `None` if the
/// term is not of that form. Only the form is read: whether the units are
/// those of a shade is for the caller to check, by building it again.
pub(super) fn units_of(store: &TermStore, pixel: TermId, block_depth: u32) -> Option<Vec<Unit>> {
    let Node::Abs(body) = store.node(pixel) else { return None };
    // The pieces, in order: the tree of the units before the last, then the last.
    let mut pieces = Vec::new();
    let mut pending = vec![body];
    let mut first = true;
    while let Some(term) = pending.pop() {
        match store.node(term) {
            Node::App(function, argument) if is_abs(store, argument) => {
                pieces.push((first, function, argument));
                first = false;
            }
            Node::App(function, argument)
                if !first && store.node(function) == Node::Var(Index::ZERO) =>
            {
                let Node::App(head, block) = store.node(argument) else { return None };
                if !is_abs(store, block) {
                    return None;
                }
                pieces.push((false, head, block));
            }
            Node::App(function, argument) => pending.extend([argument, function]),
            _ => return None,
        }
    }
    let mut units = Vec::with_capacity(pieces.len());
    for (_, head, block) in pieces {
        let dark = leaves_of(store, head, |node| node == Node::Var(Index::ZERO))?.checked_sub(1)?;
        let mut inner = block;
        for _ in 0..block_depth {
            let Node::Abs(body) = store.node(inner) else { return None };
            inner = body;
        }
        let stems = match store.node(inner) {
            Node::App(lined, _) => {
                let mut stems = Vec::new();
                let mut pending = vec![lined];
                while let Some(term) = pending.pop() {
                    match store.node(term) {
                        Node::Var(index) if index.get() == block_depth => stems.push(true),
                        Node::Var(index) if index.get() == 0 => stems.push(false),
                        Node::App(function, argument) => pending.extend([argument, function]),
                        _ => return None,
                    }
                }
                stems
            }
            _ => Vec::new(),
        };
        units.push(Unit { dark, stems });
    }
    Some(units)
}

fn is_abs(store: &TermStore, term: TermId) -> bool {
    matches!(store.node(term), Node::Abs(_))
}

/// The leaves of an application tree that all pass `leaf`, or `None`.
fn leaves_of(store: &TermStore, tree: TermId, leaf: impl Fn(Node) -> bool) -> Option<u32> {
    let mut count = 0;
    let mut pending = vec![tree];
    while let Some(term) = pending.pop() {
        match store.node(term) {
            Node::App(function, argument) => pending.extend([argument, function]),
            node if leaf(node) => count += 1,
            _ => return None,
        }
    }
    Some(count)
}
