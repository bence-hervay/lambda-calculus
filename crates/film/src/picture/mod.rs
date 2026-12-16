//! The picture of a term, as runs of lit pixels that know which mark
//! they belong to.
//!
//! A [`Picture`] is the Tromp diagram of a term, from
//! [`Layouter::place`](lambda_diagram::Layouter::place), every lit pixel
//! labelled twice: once for the state as it is *arrived at* (what the last
//! step made) and once as it is *left* (what the next step will take
//! apart). A [`Paint`] says which occurrences of which subterm take a
//! label: the segments of an occurrence are those whose node is in the
//! subterm and that lie within its columns, which no line of anything
//! around it does but the stems and lines of what encloses it, and those
//! are of nodes outside it.
//!
//! The pixels are kept as runs along rows, each a rectangle of one pair of
//! labels; runs never overlap. This is for pictures small enough to hold
//! a byte a pixel while they are built: up to a [`PixelLimit`].

mod locate;

use std::convert::Infallible;
use std::fmt;
use std::ops::ControlFlow;

use lambda_diagram::{LayoutError, Layouter, Line, PixelLimit, Role, Segment};
use lambda_term::traversal::{Folded, tabulate};
use lambda_term::{Node, TermId, TermSet, TermStore, TermTable};

pub use self::locate::{first_occurrence, occurrences_count};

/// The label of a pixel: unlit, lit and in no mark, or in a mark.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Label(u8);

impl Label {
    /// No pixel.
    pub const UNLIT: Self = Self(0);
    /// A lit pixel in no mark.
    pub const PLAIN: Self = Self(1);
    /// The most marks a picture tells apart.
    pub const MARKS: usize = 250;

    /// The label of the mark numbered `mark`, below [`MARKS`](Self::MARKS).
    ///
    /// # Panics
    ///
    /// Panics if `mark` is too large.
    #[must_use]
    pub fn mark(mark: usize) -> Self {
        assert!(mark < Self::MARKS, "a mark's number");
        Self(u8::try_from(mark + 2).expect("below 252"))
    }

    /// The number of the mark, if it is one.
    #[must_use]
    pub const fn mark_number(self) -> Option<usize> {
        if self.0 >= 2 { Some(self.0 as usize - 2) } else { None }
    }
}

/// Which of the two labellings of a picture a paint is for.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Labelling {
    /// The state as it is arrived at.
    Arrival,
    /// The state as it is left.
    Departure,
    /// Both.
    Both,
}

/// Which occurrences of a subterm take a label.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Occurrences {
    /// Every one.
    Every,
    /// The one whose left edge is in the given column.
    At(u64),
    /// Every one that lies within the columns from the first to the last
    /// given.
    Within(u64, u64),
}

/// The occurrences of `root` that take `label` in `labelling`. Later
/// paints of a list win over earlier ones.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Paint {
    /// The subterm.
    pub root: TermId,
    /// Which of its occurrences.
    pub occurrences: Occurrences,
    /// The label they take.
    pub label: Label,
    /// For which state.
    pub labelling: Labelling,
}

/// A box of a picture, in its pixels: columns `left` to `right` and rows
/// `top` to `bottom`, each the first and one past the last.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PictureBox {
    /// The first column.
    pub left: f64,
    /// The first row.
    pub top: f64,
    /// One past the last column.
    pub right: f64,
    /// One past the last row.
    pub bottom: f64,
}

impl PictureBox {
    /// The smallest box that holds this one and `other`.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            left: self.left.min(other.left),
            top: self.top.min(other.top),
            right: self.right.max(other.right),
            bottom: self.bottom.max(other.bottom),
        }
    }

    /// The box at `area` from this one's top left: `area` measured from
    /// its corner, which may reach past it.
    #[must_use]
    pub fn part(self, area: Self) -> Self {
        Self {
            left: self.left + area.left,
            top: self.top + area.top,
            right: self.left + area.right,
            bottom: self.top + area.bottom,
        }
    }

    /// The box `amount` of the way, from 0 to 1, from this one to `other`,
    /// each side moving straight.
    #[must_use]
    pub fn mixed(self, other: Self, amount: f64) -> Self {
        let mix = |from: f64, to: f64| from + (to - from) * amount;
        Self {
            left: mix(self.left, other.left),
            top: mix(self.top, other.top),
            right: mix(self.right, other.right),
            bottom: mix(self.bottom, other.bottom),
        }
    }
}

/// A horizontal run of pixels with the same labels.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Run {
    /// The row.
    pub row: u32,
    /// The first column.
    pub start: u32,
    /// One past the last column.
    pub end: u32,
    /// The label as the state is arrived at.
    pub arrival: Label,
    /// The label as it is left.
    pub departure: Label,
}

/// The picture of a term, labelled.
#[derive(Clone, Debug)]
pub struct Picture {
    width: u32,
    height: u32,
    runs: Vec<Run>,
    /// For each mark, the box of the first occurrence of each paint that
    /// labels with it, if it has one.
    boxes: Vec<Option<PictureBox>>,
}

/// Why a picture could not be made.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum PictureError {
    /// The picture is larger than the limit allows, or than a picture can
    /// be.
    TooLarge {
        /// Its width.
        width: u64,
        /// Its height.
        height: u64,
        /// The limit.
        limit: PixelLimit,
    },
}

impl fmt::Display for PictureError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { width, height, limit } => write!(
                formatter,
                "the picture is {width} × {height} pixels, more than the {} a film draws whole",
                limit.get()
            ),
        }
    }
}

impl std::error::Error for PictureError {}

impl From<LayoutError> for PictureError {
    fn from(error: LayoutError) -> Self {
        let extent = error.extent();
        Self::TooLarge { width: extent.width, height: extent.height, limit: PixelLimit::DEFAULT }
    }
}

/// What a paint resolves to: the occurrences' columns and the nodes of
/// the subterm.
struct Resolved {
    /// The first and last column of each occurrence that takes the label,
    /// in order.
    ranges: Vec<(u64, u64)>,
    nodes: TermSet,
}

impl Picture {
    /// The picture of `term` with `paints` applied, in the standard style,
    /// if it has no more pixels than `limit`.
    ///
    /// # Errors
    ///
    /// Fails if the picture would have more pixels than `limit`.
    pub fn new(
        layouter: &mut Layouter,
        store: &TermStore,
        term: TermId,
        paints: &[Paint],
        limit: PixelLimit,
    ) -> Result<Self, PictureError> {
        let extent = layouter.extent(store, term);
        let too_large =
            || PictureError::TooLarge { width: extent.width, height: extent.height, limit };
        if extent.pixel_count() > limit.get() {
            return Err(too_large());
        }
        let width = u32::try_from(extent.width).map_err(|_| too_large())?;
        let height = u32::try_from(extent.height).map_err(|_| too_large())?;
        let mut segments = Vec::new();
        let _ = layouter.place(store, term, &mut |segment: Segment| {
            segments.push(segment);
            ControlFlow::<Infallible>::Continue(())
        })?;
        // Horizontal lines first, so that a stem that crosses a line keeps
        // its own label where they meet.
        segments.sort_by_key(|segment| match segment.role() {
            Role::AbstractionLine | Role::ApplicationLink => 0u8,
            Role::VariableStem | Role::FunctionStemExtension | Role::ArgumentStemExtension => 1,
        });
        let mut counts = TermTable::new();
        let resolved: Vec<Resolved> =
            paints.iter().map(|paint| resolve(store, &segments, paint, &mut counts)).collect();
        let marks = paints.iter().filter_map(|paint| paint.label.mark_number()).max();
        let mut boxes: Vec<Option<PictureBox>> = vec![None; marks.map_or(0, |last| last + 1)];
        // Two labels a pixel: the arrival's in the high byte.
        let mut labels = vec![0u16; width as usize * height as usize];
        for segment in &segments {
            let (first_column, last_column) = columns(segment.line());
            let mut arrival = Label::PLAIN;
            let mut departure = Label::PLAIN;
            for (paint, resolved) in paints.iter().zip(&resolved) {
                if !resolved.nodes.contains(segment.node()) {
                    continue;
                }
                let inside = resolved
                    .ranges
                    .iter()
                    .position(|&(first, last)| first <= first_column && last_column <= last);
                let Some(occurrence) = inside else { continue };
                match paint.labelling {
                    Labelling::Arrival => arrival = paint.label,
                    Labelling::Departure => departure = paint.label,
                    Labelling::Both => {
                        arrival = paint.label;
                        departure = paint.label;
                    }
                }
                if let (0, Some(mark)) = (occurrence, paint.label.mark_number()) {
                    let found = segment_box(segment.line());
                    boxes[mark] = Some(boxes[mark].map_or(found, |known| known.union(found)));
                }
            }
            let value = u16::from(arrival.0) << 8 | u16::from(departure.0);
            paint_line(&mut labels, width, segment.line(), value);
        }
        let mut runs = Vec::new();
        for row in 0..height {
            let line = &labels[row as usize * width as usize..(row as usize + 1) * width as usize];
            let mut column = 0usize;
            while column < line.len() {
                let value = line[column];
                let start = column;
                while column < line.len() && line[column] == value {
                    column += 1;
                }
                if value != 0 {
                    runs.push(Run {
                        row,
                        start: u32::try_from(start).expect("within the width"),
                        end: u32::try_from(column).expect("within the width"),
                        arrival: Label((value >> 8) as u8),
                        departure: Label((value & 0xff) as u8),
                    });
                }
            }
        }
        Ok(Self { width, height, runs, boxes })
    }

    /// The width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// The height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// The whole picture as a box.
    #[must_use]
    pub fn whole(&self) -> PictureBox {
        PictureBox {
            left: 0.0,
            top: 0.0,
            right: f64::from(self.width),
            bottom: f64::from(self.height),
        }
    }

    /// The runs of lit pixels, row after row.
    #[must_use]
    pub fn runs(&self) -> &[Run] {
        &self.runs
    }

    /// The box of the first occurrence of each paint that labelled with
    /// mark `mark`, if any.
    #[must_use]
    pub fn mark_box(&self, mark: usize) -> Option<PictureBox> {
        self.boxes.get(mark).copied().flatten()
    }

    /// The number of lit pixels.
    #[must_use]
    pub fn lit(&self) -> u64 {
        self.runs.iter().map(|run| u64::from(run.end - run.start)).sum()
    }
}

/// The first and last column a line covers.
fn columns(line: Line) -> (u64, u64) {
    match line {
        Line::Horizontal { left, right, .. } => (u64::from(left.get()), u64::from(right.get())),
        Line::Vertical { column, .. } => (u64::from(column.get()), u64::from(column.get())),
    }
}

/// The box of the pixels of a line.
fn segment_box(line: Line) -> PictureBox {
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

fn paint_line(labels: &mut [u16], width: u32, line: Line, value: u16) {
    let width = width as usize;
    match line {
        Line::Horizontal { row, left, right } => {
            let base = row.get() as usize * width;
            labels[base + left.get() as usize..=base + right.get() as usize].fill(value);
        }
        Line::Vertical { column, top, bottom } => {
            for row in top.get()..=bottom.get() {
                labels[row as usize * width + column.get() as usize] = value;
            }
        }
    }
}

/// The columns of the occurrences a paint labels, and the nodes of its
/// subterm.
fn resolve(
    store: &TermStore,
    segments: &[Segment],
    paint: &Paint,
    counts: &mut TermTable<u64>,
) -> Resolved {
    let mut nodes = TermSet::new();
    nodes.attach(store);
    let mut table: TermTable<()> = TermTable::new();
    tabulate(store, paint.root, &mut table, |subterm, _: Folded<()>| {
        nodes.insert(subterm);
    });
    let occurrences = occurrences_count(store, paint.root, counts);
    // The width of an occurrence: four columns a variable, less one.
    let span = occurrences.saturating_mul(4).saturating_sub(1).max(1);
    let root_role = match store.node(paint.root) {
        Node::Var(_) => Role::VariableStem,
        Node::Abs(_) => Role::AbstractionLine,
        Node::App(..) => Role::ApplicationLink,
    };
    let mut ranges: Vec<(u64, u64)> = segments
        .iter()
        .filter(|segment| segment.node() == paint.root && segment.role() == root_role)
        .map(|segment| {
            let (first, _) = columns(segment.line());
            // A stem is in the middle column of its three, a link starts
            // at the function's leftmost stem, a line at the left edge.
            let left = match root_role {
                Role::AbstractionLine => first,
                _ => first.saturating_sub(1),
            };
            (left, left + span - 1)
        })
        .filter(|&(left, last)| match paint.occurrences {
            Occurrences::Every => true,
            Occurrences::At(column) => left == column,
            Occurrences::Within(first, end) => first <= left && last <= end,
        })
        .collect();
    ranges.sort_unstable();
    Resolved { ranges, nodes }
}

#[cfg(test)]
mod tests;
