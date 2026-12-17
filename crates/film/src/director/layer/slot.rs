//! What the layers that show one reduction share: the reduction, how far
//! it has been shown, and what is kept of its states.

use std::collections::HashMap;

use lambda_diagram::Layouter;
use lambda_library::components::display::interleaved::Layout as DisplayLayout;

use crate::director::counter::BitLengths;
use crate::director::moving::Motions;
use crate::motion::TreeLimit;
use crate::picture::Picture;
use crate::source::{Reduction, Ribbon, RunTerm, SourceError};
use crate::storyboard::ShotIndex;
use crate::time::Seconds;

/// A reduction, shared by the layers that show it.
pub(in crate::director) struct Slot {
    pub(in crate::director) reduction: Reduction,
    /// The beta-steps shown when the shot it is now in started.
    pub(super) base: u64,
    /// That shot.
    pub(super) base_shot: Option<ShotIndex>,
    /// The most beta-steps shown so far.
    pub(in crate::director) shown: u64,
    /// How many arguments the component of its term is applied to, if it
    /// is known.
    pub(super) arguments: Option<u32>,
    /// The cells of the display its term reduces to, if it unfolds into
    /// its screen.
    pub(super) screen: Option<Ribbon>,
    /// The layout of the interleaved display its term reduces to, if it
    /// draws on one.
    pub(super) interleaved: Option<DisplayLayout>,
    /// Pictures drawn lately: the layer, the state and the picture.
    pub(super) pictures: Vec<(usize, u64, Picture)>,
    /// What its steps shown in motion need.
    pub(in crate::director) motions: Motions,
    /// The bits of binary lambda calculus of the states it has counted.
    pub(super) bits: BitLengths,
    /// A second reader of its run's term, which a camera that settles reads
    /// the frames around each with, ahead of it, so that each reader goes
    /// forward as the frames do.
    pub(in crate::director) sampler: Option<Box<RunTerm>>,
    /// The sizes of the pictures of states, by their beta-steps, as a
    /// camera that settles has found them.
    pub(super) sizes: HashMap<u64, (f64, f64)>,
}

impl Slot {
    pub(in crate::director) fn new(
        reduction: Reduction,
        (arguments, screen, interleaved): (Option<u32>, Option<Ribbon>, Option<DisplayLayout>),
        limit: TreeLimit,
    ) -> Self {
        Self {
            reduction,
            base: 0,
            base_shot: None,
            shown: 0,
            arguments,
            screen,
            interleaved,
            pictures: Vec::new(),
            motions: Motions::new(limit),
            bits: BitLengths::default(),
            sampler: None,
            sizes: HashMap::new(),
        }
    }

    /// The size of the picture of the state `state` beta-steps in, read
    /// with the sampler, or found before.
    pub(super) fn sampled_size(
        &mut self,
        state: u64,
        layouter: &mut Layouter,
    ) -> Result<(f64, f64), SourceError> {
        if let Some(&size) = self.sizes.get(&state) {
            return Ok(size);
        }
        let sampler = self.sampler.as_mut().expect("made for a camera that settles");
        sampler.reach(state)?;
        let extent = layouter.extent(sampler.store(), sampler.current());
        let size = (extent.width as f64, extent.height as f64);
        self.sizes.insert(state, size);
        Ok(size)
    }

    /// The bits of binary lambda calculus of the term of `state`, a state
    /// it has reached.
    pub(in crate::director) fn bits_of(&mut self, state: u64) -> u64 {
        let term = self.reduction.state(state);
        self.bits.of(self.reduction.store(), term)
    }
}

/// The most bits of binary lambda calculus of any state of the term of
/// `slot`, from the first to the last: what its count of bits is laid out
/// for. It belongs to the reduction alone, not to the frame that first
/// asks.
pub(in crate::director) fn most_bits(slot: &mut Slot) -> Result<u64, SourceError> {
    let total = slot.reduction.total()?;
    slot.reduction.reach(total)?;
    let mut most = 0;
    for state in 0..=total {
        most = most.max(slot.bits_of(state));
    }
    Ok(most)
}

/// How far apart, in a layer's time, the frames a camera that settles
/// reads the sizes of are.
pub(super) const SETTLE_STRIDE: Seconds = Seconds::milliseconds(100);

/// The frames whose sizes a camera that settles over `window` frames
/// reads for frame `frame`: every `stride`-th frame of the layer within
/// the window but the frame itself, in order, so that the frames around
/// one frame are mostly those around the one before.
pub(super) fn samples_around(frame: u32, window: u32, stride: u32) -> impl Iterator<Item = u32> {
    let first = frame.saturating_sub(window).div_ceil(stride) * stride;
    (first..=frame.saturating_add(window))
        .step_by(stride as usize)
        .filter(move |&sample| sample != frame)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_settling_camera_reads_every_stride_th_frame_within_its_window() {
        let around =
            |frame, window, stride| -> Vec<u32> { samples_around(frame, window, stride).collect() };
        assert_eq!(around(20, 9, 6), [12, 18, 24]);
        assert_eq!(around(18, 6, 6), [12, 24]);
        assert_eq!(around(3, 9, 6), [0, 6, 12]);
        assert_eq!(around(4, 2, 1), [2, 3, 5, 6]);
        assert!(around(4, 0, 1).is_empty());
        // The next frame reads at most one frame the last did not.
        for frame in 0..200 {
            let (now, next) = (around(frame, 54, 6), around(frame + 1, 54, 6));
            assert!(next.iter().filter(|sample| !now.contains(sample)).count() <= 1);
        }
    }

    #[test]
    fn a_card_counts_the_bits_of_its_first_and_last_term_as_their_encodings_are_long() {
        use lambda_library::StandardLibrary;
        use lambda_syntax::blc::encode;

        use crate::source::exhibit::exhibit;
        use crate::storyboard::SourceSpec;

        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let storyboard = crate::storyboard::stories();
        let mut cards = 0;
        for layer in &storyboard.layers {
            let (Some(_), SourceSpec::Exhibit { name, engine }) = (&layer.card, &layer.source)
            else {
                continue;
            };
            let applied = exhibit(name).unwrap().linked(&components, &mut library);
            let reduced =
                crate::director::cast::reduction(library.store().clone(), applied.term, *engine);
            let mut slot = Slot::new(reduced.unwrap(), (None, None, None), TreeLimit::DEFAULT);
            let total = slot.reduction.total().unwrap();
            slot.reduction.reach(total).unwrap();
            for state in [0, total] {
                let term = slot.reduction.state(state);
                let encoded = encode(slot.reduction.store(), term).len() as u64;
                assert_eq!(slot.bits_of(state), encoded, "{name} at {state}");
            }
            cards += 1;
        }
        assert_eq!(cards, 8);
    }
}
