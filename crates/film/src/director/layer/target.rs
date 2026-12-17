//! What a layer's camera looks at, and how the layer is drawn: a step's
//! lines, a page's screen, the pictures of a state and the next, or a term
//! too large to draw whole through a frame, with the regions, the display
//! and the arguments a camera on a run's term can look at.

use lambda_diagram::{Layouter, LocateOptions, Placement};
use lambda_term::TermId;

use super::frame::Frame;
use super::regions::{REGION_OCCURRENCES, widest_band};
use super::slot::{SETTLE_STRIDE, samples_around};
use super::{Drawing, LayerState, Slot, source_failed};
use crate::camera::settled;
use crate::colour::Rgb;
use crate::director::FilmError;
use crate::picture::PictureBox;
use crate::source::Reduction;
use crate::storyboard::{CameraKey, CameraTarget, Layer, MarkRule, RunRegion};
use crate::time::progress;

/// What a layer's camera looks at at a frame, and how the layer draws it.
pub(super) struct Target {
    /// The box of the picture the camera looks at.
    pub(super) wanted: PictureBox,
    /// How the layer draws its reduction.
    pub(super) drawing: Drawing,
    /// The box of the whole term, if it is drawn through a frame.
    pub(super) whole: Option<PictureBox>,
    /// The parts of a term drawn through a frame that are marked, in their
    /// colours.
    pub(super) marks: Vec<(TermId, Rgb)>,
}

/// The box of the picture a subterm was found at.
fn placed_box(placed: &Placement) -> PictureBox {
    PictureBox {
        left: placed.left as f64,
        top: placed.top as f64,
        right: (placed.left + placed.size.width) as f64,
        bottom: (placed.top + placed.size.height) as f64,
    }
}

impl LayerState {
    /// What the camera looks at at `frame`, and how the layer draws it: the
    /// lines of a step in motion, `moved` if there is one; a page's screen;
    /// or the pictures of the state shown and the next, or the state
    /// through a frame if it is too large to draw whole.
    pub(super) fn looked_at(
        &mut self,
        layer: &Layer,
        slot: &mut Slot,
        frame: &Frame,
        moved: Option<PictureBox>,
        layouter: &mut Layouter,
    ) -> Result<Target, FilmError> {
        let plainly = |wanted, drawing| Target { wanted, drawing, whole: None, marks: Vec::new() };
        if let Some(wanted) = moved {
            return Ok(plainly(wanted, Drawing::Moving));
        }
        if let Reduction::Page(page) = &slot.reduction {
            let (right, bottom) = page.current().1.size();
            let whole = PictureBox { left: 0.0, top: 0.0, right, bottom };
            return Ok(plainly(whole, Drawing::Screen));
        }
        let (state, moment) = (frame.time.state, &frame.time.moment);
        // A run's term is never small enough to draw whole.
        let current = if matches!(slot.reduction, Reduction::Run(_)) {
            None
        } else {
            self.picture(slot, state, layouter)
        };
        let next =
            if moment.towards_next > 0.0 { self.picture(slot, state + 1, layouter) } else { None };
        let mark = frame.place.mark;
        match current {
            Some(current) => {
                let mut wanted = Self::target(&slot.pictures[current].2, mark);
                if let Some(next) = next {
                    wanted = wanted.union(Self::target(&slot.pictures[next].2, mark));
                }
                Ok(plainly(wanted, Drawing::Pictures { current, next }))
            }
            None => self.framed(layer, slot, frame, layouter),
        }
    }

    /// The state at `frame` of a term too large to draw whole, drawn
    /// through a frame: the state a mix would show most of, the regions
    /// it colours, and what the camera looks at, the whole term or what
    /// its key names.
    fn framed(
        &mut self,
        layer: &Layer,
        slot: &mut Slot,
        frame: &Frame,
        layouter: &mut Layouter,
    ) -> Result<Target, FilmError> {
        let shown = frame.time.state + u64::from(frame.time.moment.towards_next >= 0.5);
        let term = slot.reduction.state(shown);
        let (right, bottom) = self.framed_size(layer, slot, frame, (shown, term), layouter)?;
        let whole = PictureBox { left: 0.0, top: 0.0, right, bottom };
        // A run marks the arguments of the application it reduces, and a
        // camera on them looks at them all.
        let mut marks = Vec::new();
        let current = self.marks.iter().position(|(rule, _)| matches!(rule, MarkRule::Current));
        let mut wanted = whole;
        self.find_regions(layer, slot, frame, term, layouter)?;
        // A camera on the regions looks at the band of them that holds the
        // most.
        let key = &layer.cameras[frame.place.key];
        if let CameraTarget::Regions(named) = &key.target
            && let Some(band) = self.band_of_regions(named, frame.place.key)
        {
            wanted = band;
        }
        self.find_display(layer, slot, frame, term, layouter)?;
        if let (CameraTarget::Display, Some(display)) = (&key.target, self.display) {
            wanted = display;
        }
        if let (Some(mark), Reduction::Run(run)) = (current, &mut slot.reduction) {
            let arguments = run.current_arguments().map_err(source_failed(layer))?;
            let colour = self.colours[mark];
            marks.extend(arguments.iter().take(8).map(|&term| (term, colour)));
            if frame.place.mark == Some(mark) {
                let placements = layouter.locate(run.store(), term, &arguments);
                let found = placements.into_iter().flatten().map(|placed| placed_box(&placed));
                if let Some(union) = found.reduce(PictureBox::union) {
                    wanted = union;
                }
            }
        }
        Ok(Target { wanted, drawing: Drawing::Framed { term }, whole: Some(whole), marks })
    }

    /// The size the camera fits of the state `shown`, the term `term`,
    /// drawn through a frame: its own, or for a camera that settles, on
    /// each axis, the
    /// largest of the sizes of the frames around, read every tenth of a
    /// second of the layer's time, each blended towards this frame's as it
    /// is further away.
    fn framed_size(
        &self,
        layer: &Layer,
        slot: &mut Slot,
        frame: &Frame,
        (shown, term): (u64, TermId),
        layouter: &mut Layouter,
    ) -> Result<(f64, f64), FilmError> {
        let extent = layouter.extent(slot.reduction.store(), term);
        let own = (extent.width as f64, extent.height as f64);
        if slot.sampler.is_none() {
            return Ok(own);
        }
        let film = frame.film;
        let window = film.rate.frames_in(layer.settle);
        let stride = film.rate.frames_in(SETTLE_STRIDE).max(1);
        slot.sizes.insert(shown, own);
        let schedule = self.schedule.as_ref().expect("made on the first frame");
        let mut around = Vec::new();
        for sample in samples_around(frame.time.frame, window, stride) {
            let at = slot.base + schedule.at(sample).counted();
            let size = slot.sampled_size(at, layouter).map_err(source_failed(layer))?;
            around.push((sample.abs_diff(frame.time.frame), size));
        }
        Ok(settled(own, &around, window))
    }

    /// Finds the regions `layer` colours in the run's term `term` drawn
    /// through a frame at `frame`: where each piece of each lies, and the
    /// parts they are, in their colours until they have turned white.
    fn find_regions(
        &mut self,
        layer: &Layer,
        slot: &mut Slot,
        frame: &Frame,
        term: TermId,
        layouter: &mut Layouter,
    ) -> Result<(), FilmError> {
        self.regions.clear();
        self.region_names.clear();
        self.region_parts.clear();
        let (false, Reduction::Run(run)) = (layer.regions.is_empty(), &mut slot.reduction) else {
            return Ok(());
        };
        let found = run.regions().map_err(source_failed(layer))?;
        // The regions' colours turn to the plain colour when the layer
        // says, and are then not drawn.
        let (film, local) = (frame.film, frame.time.local);
        let plain = layer.tint.unwrap_or(film.plain);
        let whitened =
            layer.whitens.map_or(0.0, |at| progress(local, at, film.tempo.long, film.tempo.easing));
        // A region is known by its place among the run's regions, which no
        // state of the run changes.
        let coloured: Vec<(RunRegion, TermId, Rgb, usize)> = found
            .into_iter()
            .enumerate()
            .filter_map(|(place, (region, part))| {
                let (_, colour) = layer.regions.iter().find(|(named, _)| *named == region)?;
                let colour = colour.blended(plain, whitened as f32);
                Some((region, part, colour, place))
            })
            .collect();
        let parts: Vec<TermId> = coloured.iter().map(|&(_, part, _, _)| part).collect();
        if whitened < 1.0 {
            for &(_, part, colour, _) in &coloured {
                if self.region_parts.iter().all(|&(known, _)| known != part) {
                    self.region_parts.push((part, colour));
                }
            }
        }
        // A part shared between places, such as a matrix of the model and
        // its copy in the step that uses it, is coloured, and framed, at
        // each.
        let options = LocateOptions { occurrences: REGION_OCCURRENCES };
        let placements = layouter.locate_with(run.store(), term, &parts, options);
        for (placed, (region, _, _, place)) in placements.into_iter().zip(coloured) {
            for placed in placed {
                self.region_names.push((region, place));
                self.regions.push(placed_box(&placed));
            }
        }
        Ok(())
    }

    /// The band of the regions `named`, or of all if it names none, that a
    /// camera on them, the key `key`, frames: the one that holds the most,
    /// near the band it held last.
    fn band_of_regions(&mut self, named: &[RunRegion], key: usize) -> Option<PictureBox> {
        if self.held.0 != Some(key) {
            self.held = (Some(key), None);
        }
        let framed: Vec<PictureBox> = self
            .regions
            .iter()
            .zip(&self.region_names)
            .filter(|(_, (name, _))| named.is_empty() || named.contains(name))
            .map(|(&area, _)| area)
            .collect();
        let band = widest_band(&framed, self.held.1)?;
        self.held.1 = Some((band.top + band.bottom) / 2.0);
        Some(band)
    }

    /// Finds the grid of the display in the run's term `term`, where the
    /// term holds it whole, if a camera looks at it at `frame` or glides
    /// from it.
    fn find_display(
        &mut self,
        layer: &Layer,
        slot: &mut Slot,
        frame: &Frame,
        term: TermId,
        layouter: &mut Layouter,
    ) -> Result<(), FilmError> {
        let on_display = |key: &CameraKey| key.target == CameraTarget::Display;
        let needed = layer.cameras[frame.place.chain..=frame.place.key].iter().any(on_display);
        let (true, Reduction::Run(run)) = (needed, &mut slot.reduction) else {
            return Ok(());
        };
        let display = run.display().map_err(source_failed(layer))?;
        let layout = run.run().layout();
        let placed = layouter.locate(run.store(), term, &[display]);
        if let Some(placed) = placed.into_iter().flatten().next() {
            let origin = layout.display_origin();
            let grid = layout.display_dimensions();
            let left = placed.left as f64 + f64::from(origin.column.get());
            let top = placed.top as f64 + f64::from(origin.row.get());
            self.display = Some(PictureBox {
                left,
                top,
                right: left + f64::from(grid.width.get()),
                bottom: top + f64::from(grid.height.get()),
            });
        }
        Ok(())
    }
}
