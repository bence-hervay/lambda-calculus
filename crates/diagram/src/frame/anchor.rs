//! Which point of a picture is held at the same point of its frame.

use lambda_term::option::named_option;

/// The point of a picture that lies at the same point of its frame: a
/// corner, or the centre.
///
/// A picture smaller than its frame, on one axis or both, leaves part of
/// the frame empty; the anchor says where. The pictures of a run drawn at
/// one size are smaller still than the largest of them, and the anchor
/// holds the named corner of every one of them at the same corner of the
/// frame, so that a term growing or shrinking at the other end stays where
/// it is. Cut into [bands](crate::Bands), the horizontal part of the
/// anchor says from which end the picture is cut, from the left unless it
/// names the right, where the last band is then the full one, and the
/// vertical part from which edge of the frame the bands are stacked.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Anchor {
    /// The top left corner.
    TopLeft,
    /// The top right corner.
    TopRight,
    /// The bottom left corner.
    BottomLeft,
    /// The bottom right corner.
    BottomRight,
    /// The centre, which rounds up and to the left: an odd number of
    /// spare pixels leaves one more on the right or at the bottom.
    #[default]
    Centre,
}

named_option! {
    Anchor: "anchor" {
        TopLeft => "top-left",
        TopRight => "top-right",
        BottomLeft => "bottom-left",
        BottomRight => "bottom-right",
        Centre => "centre",
    }
}

/// Where along one axis a picture lies in a longer span.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Edge {
    /// At the start: left, or top.
    Start,
    /// In the middle.
    Middle,
    /// At the end: right, or bottom.
    End,
}

impl Edge {
    /// How much of `spare` lies before the picture.
    pub(crate) const fn before(self, spare: u64) -> u64 {
        match self {
            Self::Start => 0,
            Self::Middle => spare / 2,
            Self::End => spare,
        }
    }
}

impl Anchor {
    /// Where the picture lies across.
    pub(crate) const fn across(self) -> Edge {
        match self {
            Self::TopLeft | Self::BottomLeft => Edge::Start,
            Self::Centre => Edge::Middle,
            Self::TopRight | Self::BottomRight => Edge::End,
        }
    }

    /// Where the picture lies down.
    pub(crate) const fn down(self) -> Edge {
        match self {
            Self::TopLeft | Self::TopRight => Edge::Start,
            Self::Centre => Edge::Middle,
            Self::BottomLeft | Self::BottomRight => Edge::End,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_anchors_have_names_and_the_centre_is_the_default() {
        assert_eq!(
            Anchor::NAMES,
            ["top-left", "top-right", "bottom-left", "bottom-right", "centre"]
        );
        assert_eq!(Anchor::default(), Anchor::Centre);
        for anchor in Anchor::ALL {
            assert_eq!(anchor.name().parse(), Ok(anchor));
            assert_eq!(anchor.to_string(), anchor.name());
        }
        assert!("center".parse::<Anchor>().is_err());
    }

    #[test]
    fn an_anchor_puts_the_spare_pixels_before_after_or_around_the_picture() {
        let spare = |anchor: Anchor| (anchor.across().before(7), anchor.down().before(4));
        assert_eq!(spare(Anchor::TopLeft), (0, 0));
        assert_eq!(spare(Anchor::TopRight), (7, 0));
        assert_eq!(spare(Anchor::BottomLeft), (0, 4));
        assert_eq!(spare(Anchor::BottomRight), (7, 4));
        assert_eq!(spare(Anchor::Centre), (3, 2));
    }
}
