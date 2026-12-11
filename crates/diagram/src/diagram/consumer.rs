//! Taking the segments of a diagram one at a time.

use std::convert::Infallible;
use std::ops::ControlFlow;

use super::segment::Segment;

/// Something that takes the segments of a diagram as they are placed.
///
/// Placement works out where every line of a diagram goes and hands the
/// lines over one by one; what becomes of them is up to the consumer.
/// Collecting them gives a [`Diagram`](crate::Diagram), drawing them gives a
/// [`Bitmap`](crate::Bitmap), and a consumer of your own can count them,
/// write them out or look for a particular node without the list ever
/// existing. Any `FnMut(Segment) -> ControlFlow<Stop>` is a consumer.
///
/// # Order
///
/// Segments arrive in the order a reader meets the nodes of the term: **a
/// node before its subterms, and the function of an application before its
/// argument**. An application hands over the extension of its function's
/// stem, then that of its argument's stem if there is one, then its link.
///
/// The segments of one *occurrence* of a subterm, with everything inside
/// it, are therefore consecutive: they begin with the first segment of the
/// subterm's own node and nothing of another part of the term comes between
/// them. A subterm that occurs several times contributes one such run for
/// each occurrence, all with the same [`node`](Segment::node) handles.
///
/// # Stopping
///
/// A consumer that returns [`ControlFlow::Break`] receives nothing more:
/// placement ends at once and returns the value to its caller.
pub trait SegmentConsumer {
    /// Why this consumer stops placement early. A consumer that never does
    /// says so with [`Infallible`].
    type Stop;

    /// Takes the next segment.
    fn consume(&mut self, segment: Segment) -> ControlFlow<Self::Stop>;
}

impl<Stop, Consume> SegmentConsumer for Consume
where
    Consume: FnMut(Segment) -> ControlFlow<Stop>,
{
    type Stop = Stop;

    fn consume(&mut self, segment: Segment) -> ControlFlow<Stop> {
        self(segment)
    }
}

/// Collects the segments, in the order in which they arrive.
impl SegmentConsumer for Vec<Segment> {
    type Stop = Infallible;

    fn consume(&mut self, segment: Segment) -> ControlFlow<Infallible> {
        self.push(segment);
        ControlFlow::Continue(())
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::{Index, TermStore};

    use super::*;
    use crate::diagram::Role;
    use crate::geometry::{Column, Row};

    fn stem(column: u32) -> Segment {
        let node = TermStore::new().var(Index::ZERO);
        Segment::vertical(Role::VariableStem, node, Column::new(column), Row::new(1), Row::new(2))
    }

    /// Feeds segments to a consumer until it stops.
    fn feed<C: SegmentConsumer>(consumer: &mut C, columns: &[u32]) -> ControlFlow<C::Stop> {
        for &column in columns {
            consumer.consume(stem(column))?;
        }
        ControlFlow::Continue(())
    }

    #[test]
    fn a_vector_collects_in_arrival_order_and_never_stops() {
        let mut collected = Vec::new();
        assert!(feed(&mut collected, &[5, 1, 9]).is_continue());
        assert_eq!(collected, [stem(5), stem(1), stem(9)]);
    }

    #[test]
    fn a_closure_is_a_consumer_and_can_stop() {
        let mut seen = 0;
        let mut until_third = |_segment: Segment| {
            seen += 1;
            if seen == 3 { ControlFlow::Break("enough") } else { ControlFlow::Continue(()) }
        };
        assert_eq!(feed(&mut until_third, &[1, 5, 9, 13, 17]), ControlFlow::Break("enough"));
        assert_eq!(seen, 3);
    }
}
