//! The view a layer's camera takes of what it looks at: a card's term in
//! the middle of its room, the fit of a key glided to from the key before,
//! or a camera that follows its target.

use super::LayerState;
use super::frame::{Frame, taking_over};
use super::regions::in_view;
use super::target::Target;
use crate::camera::{LARGEST_PIXEL, View, between, centred, fit, follow, glide};
use crate::picture::PictureBox;
use crate::raster::{ScreenRect, TextWriter};
use crate::storyboard::{CameraTarget, Layer};
use crate::time::progress;

impl LayerState {
    /// The view of the camera of `layer` at `frame` on `target`, the
    /// picture kept clear of the captions `text` writes.
    pub(super) fn view_of(
        &mut self,
        layer: &Layer,
        frame: &Frame,
        target: &Target,
        text: &TextWriter,
    ) -> View {
        let (film, rectangle) = (frame.film, frame.place.rectangle);
        // The picture keeps clear of the captions.
        let height = text.height(film.text_scale);
        let free = Self::free_of_captions(layer, rectangle, height, frame.time.widest);
        if layer.card.is_some() {
            card_view(layer, frame, target.wanted, free)
        } else if layer.follow.get() <= 0.0 {
            self.glide_view(layer, frame, target, free)
        } else {
            self.followed_view(layer, frame, target.wanted, free)
        }
    }

    /// The view of a camera that does not follow: the fit of its key on
    /// every frame; while a key takes over, it glides to it from the view
    /// of the key before on the same frame, that key's fit or, if it is
    /// still taking over, its own glide, so that a move that starts before
    /// the one before has ended goes on from it without stopping; each
    /// scale by a constant ratio, the smaller of the two targets on a
    /// straight path across the screen.
    fn glide_view(&self, layer: &Layer, frame: &Frame, target: &Target, free: ScreenRect) -> View {
        let (local, rectangle) = (frame.time.local, frame.place.rectangle);
        let key = &layer.cameras[frame.place.key];
        let wanted = target.wanted;
        let target_of = |index: usize| -> Option<PictureBox> {
            let other = &layer.cameras[index];
            let looked = if other.target == key.target {
                Some(wanted)
            } else {
                match other.target {
                    CameraTarget::Whole => target.whole,
                    CameraTarget::Display => self.display,
                    CameraTarget::Regions(_) | CameraTarget::Mark(_) => None,
                }
            }?;
            Some(other.area.map_or(looked, |area| looked.part(area)))
        };
        let area = |area: PictureBox| (area.right - area.left) * (area.bottom - area.top);
        let mut shown: Option<(PictureBox, View)> = None;
        for index in frame.place.chain..=frame.place.key {
            let other = &layer.cameras[index];
            let Some(looked) = target_of(index) else {
                shown = None;
                continue;
            };
            let to = fit(looked, free, other.fit, other.margin).extended(free, rectangle);
            shown = Some(match shown {
                Some((before, from)) if taking_over(layer, index, local) => {
                    // The part of it its view shows: all of it, unless the
                    // view shows it at its actual size.
                    let focus = if area(looked) <= area(before) {
                        in_view(looked, to)
                    } else {
                        in_view(before, from)
                    };
                    let focus =
                        ((focus.left + focus.right) / 2.0, (focus.top + focus.bottom) / 2.0);
                    let amount = progress(local, other.at, other.over, other.easing);
                    (looked, glide(from, to, focus, amount))
                }
                _ => (looked, to),
            });
        }
        let wanted = key.area.map_or(wanted, |area| wanted.part(area));
        shown.map_or_else(
            || fit(wanted, free, key.fit, key.margin).extended(free, rectangle),
            |(_, view)| view,
        )
    }

    /// The view of a camera that follows `wanted`: from the view it has
    /// towards the fit of its key, gliding there while a key takes over.
    fn followed_view(
        &mut self,
        layer: &Layer,
        frame: &Frame,
        wanted: PictureBox,
        free: ScreenRect,
    ) -> View {
        let (local, rectangle) = (frame.time.local, frame.place.rectangle);
        let key_index = frame.place.key;
        let key = &layer.cameras[key_index];
        let wanted = key.area.map_or(wanted, |area| wanted.part(area));
        let target = fit(wanted, free, key.fit, key.margin).extended(free, rectangle);
        let Some(view) = self.view else {
            self.key = Some((key_index, target));
            return target;
        };
        // A key that takes over starts from the view the camera has.
        let from = match self.key {
            Some((known, from)) if known == key_index => from,
            _ => {
                self.key = Some((key_index, view));
                view
            }
        };
        if local.get() < key.at.get() + key.over.get() {
            between(from, target, progress(local, key.at, key.over, key.easing))
        } else {
            follow(view, target, local.since(self.last).get(), layer.follow.get())
        }
    }
}

/// The view of a card's camera on `wanted`: the term drawn on every frame
/// in the middle of its room, the part of the card `free` leaves less half
/// the margin of its camera, as that margin moves from key to key, as
/// large as fits at one scale across and down, but stretched across to an
/// eighth of the room's width and down to a quarter of its height if it
/// is less.
fn card_view(layer: &Layer, frame: &Frame, wanted: PictureBox, free: ScreenRect) -> View {
    let (local, key_index) = (frame.time.local, frame.place.key);
    let key = &layer.cameras[key_index];
    let margin = match key_index.checked_sub(1) {
        Some(before) => {
            let amount = progress(local, key.at, key.over, key.easing);
            layer.cameras[before].margin + (key.margin - layer.cameras[before].margin) * amount
        }
        None => key.margin,
    } / 2.0;
    let room = ScreenRect {
        left: free.left + free.width * margin,
        top: free.top + free.height * margin,
        width: free.width * (1.0 - 2.0 * margin),
        height: free.height * (1.0 - 2.0 * margin),
    };
    let wanted = key.area.map_or(wanted, |area| wanted.part(area));
    centred(wanted, (room, frame.place.rectangle), LARGEST_PIXEL).0
}
