//! Lines that know what they depict.

use lambda_term::TermId;

use super::role::Role;
use crate::geometry::{Column, Line, Orientation, Row};

/// One line of a diagram, and what it stands for.
///
/// A segment is a [`Line`], the [`Role`] the line plays in the picture, and
/// the node of the term it was drawn for. The role decides which way the
/// line runs, so a segment cannot hold, say, a vertical abstraction line.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Segment {
    role: Role,
    node: TermId,
    /// The row of a horizontal line, the column of a vertical one.
    lane: u32,
    /// The left end of a horizontal line, the top end of a vertical one.
    first: u32,
    /// The right end of a horizontal line, the bottom end of a vertical one.
    last: u32,
}

impl Segment {
    /// The segment that draws `line` for `node` in the given role, or `None`
    /// if lines of that role do not run the way `line` does.
    #[must_use]
    pub const fn new(line: Line, role: Role, node: TermId) -> Option<Self> {
        match (line, role.orientation()) {
            (Line::Horizontal { row, left, right }, Orientation::Horizontal) => {
                Some(Self::horizontal(role, node, row, left, right))
            }
            (Line::Vertical { column, top, bottom }, Orientation::Vertical) => {
                Some(Self::vertical(role, node, column, top, bottom))
            }
            (Line::Horizontal { .. }, Orientation::Vertical)
            | (Line::Vertical { .. }, Orientation::Horizontal) => None,
        }
    }

    /// A horizontal segment. `role` must be one whose lines are horizontal.
    pub(crate) const fn horizontal(
        role: Role,
        node: TermId,
        row: Row,
        left: Column,
        right: Column,
    ) -> Self {
        debug_assert!(matches!(role.orientation(), Orientation::Horizontal));
        Self { role, node, lane: row.get(), first: left.get(), last: right.get() }
    }

    /// A vertical segment. `role` must be one whose lines are vertical.
    pub(crate) const fn vertical(
        role: Role,
        node: TermId,
        column: Column,
        top: Row,
        bottom: Row,
    ) -> Self {
        debug_assert!(matches!(role.orientation(), Orientation::Vertical));
        Self { role, node, lane: column.get(), first: top.get(), last: bottom.get() }
    }

    /// Where the line is.
    #[must_use]
    pub const fn line(&self) -> Line {
        match self.role.orientation() {
            Orientation::Horizontal => Line::Horizontal {
                row: Row::new(self.lane),
                left: Column::new(self.first),
                right: Column::new(self.last),
            },
            Orientation::Vertical => Line::Vertical {
                column: Column::new(self.lane),
                top: Row::new(self.first),
                bottom: Row::new(self.last),
            },
        }
    }

    /// What the line depicts.
    #[must_use]
    pub const fn role(&self) -> Role {
        self.role
    }

    /// The node the line was drawn for: an abstraction for
    /// [`Role::AbstractionLine`], a variable for [`Role::VariableStem`] and
    /// an application for the other three roles.
    ///
    /// Terms are stored with maximal sharing, so a node that occurs several
    /// times in a term has one handle and several sets of segments.
    #[must_use]
    pub const fn node(&self) -> TermId {
        self.node
    }
}

/// The line, the role and the node, as the accessors return them.
impl std::fmt::Debug for Segment {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Segment")
            .field("line", &self.line())
            .field("role", &self.role)
            .field("node", &self.node)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::{Index, TermStore};

    use super::*;

    fn horizontal(row: u32, left: u32, right: u32) -> Line {
        Line::Horizontal { row: Row::new(row), left: Column::new(left), right: Column::new(right) }
    }

    fn vertical(column: u32, top: u32, bottom: u32) -> Line {
        Line::Vertical { column: Column::new(column), top: Row::new(top), bottom: Row::new(bottom) }
    }

    #[test]
    fn a_segment_gives_back_its_line_its_role_and_its_node() {
        let node = TermStore::new().var(Index::ZERO);
        for role in Role::ALL {
            let line = match role.orientation() {
                Orientation::Horizontal => horizontal(6, 1, 9),
                Orientation::Vertical => vertical(5, 3, 4),
            };
            let segment = Segment::new(line, role, node).expect("the line runs the right way");
            assert_eq!((segment.line(), segment.role(), segment.node()), (line, role, node));
        }
    }

    #[test]
    fn a_role_does_not_take_a_line_that_runs_the_wrong_way() {
        let node = TermStore::new().var(Index::ZERO);
        for role in Role::ALL {
            let wrong = match role.orientation() {
                Orientation::Horizontal => vertical(5, 3, 4),
                Orientation::Vertical => horizontal(6, 1, 9),
            };
            assert_eq!(Segment::new(wrong, role, node), None, "{role}");
        }
    }

    #[test]
    fn a_segment_is_five_words() {
        // Three coordinates, the node, and the role: the role says which way
        // the line runs, so the line needs no tag of its own.
        assert_eq!(size_of::<Segment>(), 20);
        assert_eq!(size_of::<Option<Segment>>(), 20);
    }

    #[test]
    fn debug_output_shows_the_line_as_a_line() {
        let node = TermStore::new().var(Index::ZERO);
        let segment = Segment::new(vertical(5, 3, 4), Role::VariableStem, node).unwrap();
        assert_eq!(
            format!("{segment:?}"),
            "Segment { line: Vertical { column: Column(5), top: Row(3), bottom: Row(4) }, \
             role: VariableStem, node: #1 }"
        );
    }
}
