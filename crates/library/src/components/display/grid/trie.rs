//! The pre-order trie: one cell a node, every node `λs. s CELL C1 C2`.

/// A node of a pre-order trie of `n` cells: its cell is the node's place in
/// pre-order, its children follow it, the first holding the larger half of
/// the rest.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Node {
    /// How many nodes are above it.
    pub(crate) level: u32,
    /// Its first child, if it has one.
    pub(crate) first: Option<usize>,
    /// Its second child, if it has one.
    pub(crate) second: Option<usize>,
}

/// The nodes of the trie of `count` cells, in pre-order: built with a
/// stack, as every walk of a term is.
pub(crate) fn nodes(count: usize) -> Vec<Node> {
    let mut nodes = vec![Node { level: 0, first: None, second: None }; count];
    let mut pending = if count == 0 { Vec::new() } else { vec![(0, count, 0)] };
    while let Some((start, size, level)) = pending.pop() {
        let rest = size - 1;
        let first = rest.div_ceil(2);
        let second = rest - first;
        nodes[start].level = level;
        if first > 0 {
            nodes[start].first = Some(start + 1);
            pending.push((start + 1, first, level + 1));
        }
        if second > 0 {
            nodes[start].second = Some(start + 1 + first);
            pending.push((start + 1 + first, second, level + 1));
        }
    }
    nodes
}

/// The deepest level of the trie of `count` cells.
pub(crate) fn height(count: usize) -> u32 {
    let mut height = 0;
    let mut size = count;
    while size > 1 {
        size = (size - 1).div_ceil(2);
        height += 1;
    }
    height
}
