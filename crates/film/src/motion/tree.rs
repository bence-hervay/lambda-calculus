//! The tree of a term: every occurrence of every subterm, where the
//! diagram draws it, and the lines it is drawn with.

use std::convert::Infallible;
use std::fmt;
use std::ops::{ControlFlow, Range};

use lambda_diagram::{LayoutError, Layouter, Line, Role, Segment};
use lambda_term::traversal::{Folded, tabulate};
use lambda_term::{Node, TermId, TermStore, TermTable};

use crate::picture::{PictureBox, occurrences_count};

/// A position in the tree of a term: one occurrence of a subterm, numbered
/// in preorder from the root, which is 0.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Position(pub u32);

impl Position {
    /// The root.
    pub const ROOT: Self = Self(0);

    /// The position just after it in preorder: the first child of a
    /// binder or an application.
    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0 + 1)
    }

    /// Its number, as an index into the positions.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// The node at a position.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shape {
    /// A variable, with its de Bruijn index.
    Var(u32),
    /// An abstraction; its body is the next position.
    Abs,
    /// An application; its function is the next position.
    App {
        /// Where its argument is.
        argument: Position,
    },
}

/// What the tree knows of one position.
#[derive(Clone, Debug)]
pub struct Place {
    /// The subterm there.
    pub term: TermId,
    /// Its node.
    pub shape: Shape,
    /// The binders around it, the free variables of the whole counted.
    pub depth: u32,
    /// The first column of the picture it is drawn in.
    pub left: u64,
    /// The position after its subtree.
    pub end: Position,
    /// The lines drawn for its own node, as a range of [`Tree::strokes`].
    pub strokes: Range<usize>,
}

/// A line of the diagram, with the position it is drawn for.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Stroke {
    /// The position.
    pub position: Position,
    /// What the line draws.
    pub role: Role,
    /// The pixels it covers.
    pub rectangle: PictureBox,
}

impl Stroke {
    /// Whether the line runs down rather than across.
    #[must_use]
    pub fn vertical(&self) -> bool {
        !matches!(self.role, Role::AbstractionLine | Role::ApplicationLink)
    }
}

/// The most positions a tree is made for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TreeLimit(u64);

impl TreeLimit {
    /// 2¹⁶ positions: far more than a motion can show legibly.
    pub const DEFAULT: Self = Self(1 << 16);

    /// A limit of `positions` positions.
    #[must_use]
    pub const fn positions(positions: u64) -> Self {
        Self(positions)
    }

    /// The positions it allows.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Why a tree cannot be made.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TreeError {
    /// The term has more positions than the limit.
    TooLarge {
        /// The positions it has, saturating.
        positions: u64,
        /// The limit.
        limit: TreeLimit,
    },
    /// Its diagram cannot be laid out.
    Layout(LayoutError),
}

impl fmt::Display for TreeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { positions, limit } => write!(
                formatter,
                "the term has {positions} positions as a tree, more than the {} a motion follows",
                limit.get()
            ),
            Self::Layout(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for TreeError {}

impl From<LayoutError> for TreeError {
    fn from(error: LayoutError) -> Self {
        Self::Layout(error)
    }
}

/// The tree of a term with its diagram, position by position.
#[derive(Clone, Debug)]
pub struct Tree {
    places: Vec<Place>,
    strokes: Vec<Stroke>,
    whole: PictureBox,
}

impl Tree {
    /// The tree of `term`, laid out by `layouter`.
    ///
    /// # Errors
    ///
    /// Fails if the tree has more positions than `limit`, measured on the
    /// graph before anything is built, or if the diagram cannot be laid
    /// out.
    pub fn new(
        layouter: &mut Layouter,
        store: &TermStore,
        term: TermId,
        limit: TreeLimit,
    ) -> Result<Self, TreeError> {
        let mut sizes: TermTable<u64> = TermTable::new();
        let positions = tabulate(store, term, &mut sizes, |_, folded| match folded {
            Folded::Var(_) => 1,
            Folded::Abs(body) => body.saturating_add(1),
            Folded::App(function, argument) => function.saturating_add(argument).saturating_add(1),
        });
        if positions > limit.get() || u32::try_from(positions).is_err() {
            return Err(TreeError::TooLarge { positions, limit });
        }
        let size = |subterm: TermId| sizes.get(subterm).copied().unwrap_or(0);
        let mut counts = TermTable::new();
        occurrences_count(store, term, &mut counts);

        // Positions in preorder, as the layouter places them.
        let mut places: Vec<Place> = Vec::with_capacity(positions as usize);
        let mut pending = vec![(term, store.free_depth(term).get(), 0u64)];
        while let Some((at, depth, left)) = pending.pop() {
            // Fewer positions than a u32 holds, checked above.
            let own = places.len() as u64;
            let shape = match store.node(at) {
                Node::Var(index) => Shape::Var(index.get()),
                Node::Abs(body) => {
                    pending.push((body, depth + 1, left));
                    Shape::Abs
                }
                Node::App(function, argument) => {
                    let width = counts.get(function).copied().unwrap_or(0);
                    pending.push((argument, depth, left + 4 * width));
                    pending.push((function, depth, left));
                    Shape::App { argument: Position((own + 1 + size(function)) as u32) }
                }
            };
            let end = Position((own + size(at)) as u32);
            places.push(Place { term: at, shape, depth, left, end, strokes: 0..0 });
        }

        let extent = layouter.extent(store, term);
        let mut segments: Vec<Segment> = Vec::new();
        let _ = layouter.place(store, term, &mut |segment: Segment| {
            segments.push(segment);
            ControlFlow::<Infallible>::Continue(())
        })?;
        // Each node's lines come together, in preorder: none or one for a
        // variable, one for an abstraction, and an application's end with
        // its link.
        let mut strokes = Vec::with_capacity(segments.len());
        let mut segments = segments.into_iter().peekable();
        for (index, place) in places.iter_mut().enumerate() {
            let start = strokes.len();
            while let Some(segment) = segments.next_if(|segment| segment.node() == place.term) {
                let role = segment.role();
                strokes.push(Stroke {
                    position: Position(index as u32),
                    role,
                    rectangle: rectangle(segment.line()),
                });
                let done = match place.shape {
                    Shape::Var(_) | Shape::Abs => true,
                    Shape::App { .. } => role == Role::ApplicationLink,
                };
                if done {
                    break;
                }
            }
            place.strokes = start..strokes.len();
        }
        debug_assert!(segments.next().is_none(), "every line belongs to a position");
        let whole = PictureBox {
            left: 0.0,
            top: 0.0,
            right: extent.width as f64,
            bottom: extent.height as f64,
        };
        Ok(Self { places, strokes, whole })
    }

    /// The positions, in preorder.
    #[must_use]
    pub fn places(&self) -> &[Place] {
        &self.places
    }

    /// What is at `position`.
    ///
    /// # Panics
    ///
    /// Panics if the tree has no such position.
    #[must_use]
    pub fn place(&self, position: Position) -> &Place {
        &self.places[position.index()]
    }

    /// Every line of the diagram, position by position in preorder.
    #[must_use]
    pub fn strokes(&self) -> &[Stroke] {
        &self.strokes
    }

    /// The lines drawn for the node at `position`.
    #[must_use]
    pub fn strokes_of(&self, position: Position) -> &[Stroke] {
        &self.strokes[self.place(position).strokes.clone()]
    }

    /// The whole picture.
    #[must_use]
    pub const fn whole(&self) -> PictureBox {
        self.whole
    }
}

/// The pixels a line covers.
pub(crate) fn rectangle(line: Line) -> PictureBox {
    match line {
        Line::Horizontal { row, left, right } => PictureBox {
            left: f64::from(left.get()),
            top: f64::from(row.get()),
            right: f64::from(right.get()) + 1.0,
            bottom: f64::from(row.get()) + 1.0,
        },
        Line::Vertical { column, top, bottom } => PictureBox {
            left: f64::from(column.get()),
            top: f64::from(top.get()),
            right: f64::from(column.get()) + 1.0,
            bottom: f64::from(bottom.get()) + 1.0,
        },
    }
}
