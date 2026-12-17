//! How the counts of a term on the film are written: the beta-steps
//! taken, and the bits of the term in binary lambda calculus; digits in
//! threes parted by commas, in white, and the words for what is counted
//! after them, in grey; one above the other, the numbers ending at one
//! column and the words starting at another.
//!
//! The director writes them in a corner of the frame, on a backdrop that
//! darkens what is beneath them: the beta-steps the shot in view has shown,
//! and the bits of the run's term most in view.

use lambda_syntax::blc::encoded_length;
use lambda_term::{TermId, TermStore, TermTable};

use super::{Director, presence};
use crate::colour::Rgb;
use crate::raster::TextWriter;
use crate::source::Reduction;
use crate::storyboard::{Corner, Counter, ShotIndex};
use crate::time::{Seconds, progress};

/// A count as the film writes it: its number, in digits parted by commas
/// in threes, and the words for what it counts.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Count {
    /// The number.
    pub number: String,
    /// The words after it.
    pub words: &'static str,
}

impl Count {
    /// `steps` beta-steps: `β-reductions`, of one as of any other number.
    #[must_use]
    pub fn steps(steps: u64) -> Self {
        Self { number: grouped(steps), words: "β-reductions" }
    }

    /// `bits` bits of binary lambda calculus: `bits in BLC`, or `bit in
    /// BLC` for one.
    #[must_use]
    pub fn bits(bits: u64) -> Self {
        let words = if bits == 1 { "bit in BLC" } else { "bits in BLC" };
        Self { number: grouped(bits), words }
    }

    /// The whole line: the number, a space and the words.
    #[must_use]
    pub fn text(&self) -> String {
        format!("{} {}", self.number, self.words)
    }

    /// How many characters the whole line is.
    #[must_use]
    pub fn length(&self) -> usize {
        self.number.chars().count() + 1 + self.words.chars().count()
    }

    /// The line as parts in their colours: the number in white and the
    /// words, after a space, in `grey`.
    #[must_use]
    pub fn parts(&self, grey: Rgb) -> [(String, Rgb); 2] {
        [(self.number.clone(), Rgb::WHITE), (format!(" {}", self.words), grey)]
    }
}

/// `number` in digits, in threes from the right parted by commas.
fn grouped(number: u64) -> String {
    let digits = number.to_string();
    let mut written = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            written.push(',');
        }
        written.push(digit);
    }
    written
}

/// The columns counts written one above another are set in: every number
/// ending at one column, and its words starting one space after it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Columns {
    /// How many characters the widest number is.
    numbers: usize,
    /// How many characters the widest words are.
    words: usize,
}

impl Columns {
    /// The columns of `counts`.
    pub(super) fn of(counts: &[Count]) -> Self {
        let widest = |length: fn(&Count) -> usize| counts.iter().map(length).max().unwrap_or(0);
        Self {
            numbers: widest(|count| count.number.chars().count()),
            words: widest(|count| count.words.chars().count()),
        }
    }

    /// How many characters in from the left of the block `count` starts.
    pub(super) fn start(self, count: &Count) -> usize {
        self.numbers.saturating_sub(count.number.chars().count())
    }

    /// How many characters across the block is.
    pub(super) const fn across(self) -> usize {
        self.numbers + 1 + self.words
    }
}

/// The left edge of the film's counter, `across` pixels wide, in `corner`
/// of a frame `frame_width` pixels wide, `margin` from its edge.
pub(super) fn counter_left(corner: Corner, frame_width: i64, across: i64, margin: i64) -> i64 {
    match corner {
        Corner::TopLeft | Corner::BottomLeft => margin,
        Corner::TopRight | Corner::BottomRight => frame_width - margin - across,
    }
}

/// The tops of the two lines of the film's counter, each `height` pixels
/// high, in `corner` of a frame `frame_height` pixels high, `margin` from
/// its edge: the count of steps above the count of bits, half a line
/// apart, the pair against the top edge in a top corner and against the
/// bottom edge in a bottom one. The count of steps first, then the bits.
pub(super) fn counter_tops(
    corner: Corner,
    frame_height: i64,
    height: i64,
    margin: i64,
) -> (i64, i64) {
    let apart = height + height / 2;
    let steps = match corner {
        Corner::TopLeft | Corner::TopRight => margin,
        Corner::BottomLeft | Corner::BottomRight => frame_height - margin - height - apart,
    };
    (steps, steps + apart)
}

/// The length in bits of the binary lambda calculus of terms of one store,
/// each measured on the graph once and kept.
#[derive(Clone, Default)]
pub(super) struct BitLengths {
    lengths: TermTable<u64>,
}

impl BitLengths {
    /// The bits of `term` in binary lambda calculus.
    pub(super) fn of(&mut self, store: &TermStore, term: TermId) -> u64 {
        self.lengths.attach(store);
        if let Some(&bits) = self.lengths.get(term) {
            return bits;
        }
        let bits = encoded_length(store, term);
        self.lengths.insert(term, bits);
        bits
    }
}

impl Director {
    /// The lines of the counter at `time`: the count of every beta-step
    /// the shot in view has shown so far, in its corner, and below it the
    /// bits of the run's term shown then, if one is in view; none in a shot
    /// that hides it, and faded in over a fade at the start of a shot
    /// after one that hid it.
    pub(super) fn counter(&mut self, time: Seconds) -> Vec<CounterLine> {
        let film = self.storyboard.film;
        let shots = &self.storyboard.shots;
        let shot = shots.iter().rposition(|shot| shot.start <= time).unwrap_or(0);
        let Some(Counter { corner, scale }) = self.storyboard.counter_in(ShotIndex(shot)) else {
            return Vec::new();
        };
        let local = time.since(shots[shot].start);
        let hidden_before = shot
            .checked_sub(1)
            .is_some_and(|before| self.storyboard.counter_in(ShotIndex(before)).is_none());
        let shown_in = if hidden_before {
            progress(local, Seconds::ZERO, film.tempo.short, film.tempo.easing) as f32
        } else {
            1.0
        };
        // A run's page shows the beta-steps its term counts, and the
        // layers that show one run's term count its beta-steps once; the
        // steps of other shots are not counted.
        let in_shot: Vec<usize> = self
            .storyboard
            .layers
            .iter()
            .zip(&self.layers)
            .filter(|(layer, _)| layer.shot.0 == shot)
            .map(|(_, state)| state.slot)
            .collect();
        let shown: Vec<(Option<usize>, u64)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(index, _)| in_shot.contains(index))
            .filter_map(|(_, slot)| match &slot.reduction {
                Reduction::Page(_) => None,
                Reduction::Run(term) => {
                    Some((Some(std::ptr::from_ref(term.run()).addr()), slot.shown))
                }
                Reduction::Stepped(_) | Reduction::Machine(_) => Some((None, slot.shown)),
            })
            .collect();
        let steps = Count::steps(total_shown(&shown));
        // The run's term most in view, which the count of steps has reached.
        let run = self
            .storyboard
            .layers
            .iter()
            .zip(&self.layers)
            .filter(|(layer, state)| {
                layer.shot.0 == shot
                    && matches!(self.slots[state.slot].reduction, Reduction::Run(_))
            })
            .map(|(layer, state)| {
                let appearance = &layer.appearance;
                let range = (appearance.enter, appearance.leave);
                (state.slot, presence(local, range, appearance.fade, film.tempo.easing))
            })
            .filter(|&(_, seen)| seen > 0.0)
            .max_by(|one, other| one.1.total_cmp(&other.1));
        let bits = run.map(|(slot, seen)| {
            let slot = &mut self.slots[slot];
            (Count::bits(slot.bits_of(slot.shown)), seen * shown_in)
        });
        // The lines set in their columns, the block in the corner.
        let counts: Vec<Count> = std::iter::once(steps.clone())
            .chain(bits.iter().map(|(count, _)| count.clone()))
            .collect();
        let columns = Columns::of(&counts);
        let character = self.text.width("0", scale);
        let across = i64::try_from(columns.across()).unwrap_or(i64::MAX / 2) * character;
        let margin = i64::from(film.size.height) / 30;
        let (frame_width, frame_height) = (i64::from(film.size.width), i64::from(film.size.height));
        let block = counter_left(corner, frame_width, across, margin);
        let left = |count: &Count| {
            block + i64::try_from(columns.start(count)).unwrap_or(i64::MAX / 2) * character
        };
        let (top, bits_top) = counter_tops(corner, frame_height, self.text.height(scale), margin);
        let place = (left(&steps), top);
        let mut lines = vec![CounterLine { count: steps, place, scale, amount: shown_in }];
        if let Some((count, amount)) = bits {
            let place = (left(&count), bits_top);
            lines.push(CounterLine { count, place, scale, amount });
        }
        lines
    }
}

/// How much of what is beneath the counter its backdrop darkens: black
/// laid half over it.
pub(super) const BACKDROP: f32 = 0.5;

/// The rectangle of the backdrop the counter's `lines` stand on, from its
/// top left to its bottom right: the lines', as `text` writes them, and
/// half a character around them; none for no lines.
pub(super) fn backdrop(lines: &[CounterLine], text: &TextWriter) -> Option<(i64, i64, i64, i64)> {
    let around = text.width("0", lines.first()?.scale) / 2;
    lines
        .iter()
        .map(|line| line.rectangle(text))
        .reduce(|one, other| {
            (one.0.min(other.0), one.1.min(other.1), one.2.max(other.2), one.3.max(other.3))
        })
        .map(|(left, top, right, bottom)| {
            (left - around, top - around, right + around, bottom + around)
        })
}

/// A line of the counter: its count, where it stands from its top left,
/// its scale and how much of it shows.
pub(super) struct CounterLine {
    pub(super) count: Count,
    pub(super) place: (i64, i64),
    pub(super) scale: u32,
    pub(super) amount: f32,
}

impl CounterLine {
    /// The rectangle the line covers, from its top left to its bottom
    /// right, as `text` writes it.
    fn rectangle(&self, text: &TextWriter) -> (i64, i64, i64, i64) {
        let (left, top) = self.place;
        let width = text.width(&self.count.text(), self.scale);
        (left, top, left + width, top + text.height(self.scale))
    }
}

/// The beta-steps shown in all, of reductions each shown so far as far as
/// given: those of one run, by the run, counted once, as far as the
/// furthest shows it.
fn total_shown(shown: &[(Option<usize>, u64)]) -> u64 {
    let mut runs: Vec<(usize, u64)> = Vec::new();
    let mut total = 0u64;
    for &(run, steps) in shown {
        match run {
            None => total = total.saturating_add(steps),
            Some(run) => match runs.iter_mut().find(|(known, _)| *known == run) {
                Some((_, furthest)) => *furthest = (*furthest).max(steps),
                None => runs.push((run, steps)),
            },
        }
    }
    runs.iter().fold(total, |total, &(_, steps)| total.saturating_add(steps))
}

#[cfg(test)]
mod tests {
    use lambda_syntax::blc::encode;
    use lambda_syntax::named::parse;

    use super::*;
    use crate::director::examples::two_shots;
    use crate::storyboard::Storyboard;
    use crate::time::FrameIndex;

    #[test]
    fn a_count_says_beta_reductions_even_of_one_its_thousands_parted_by_commas() {
        let counted = |steps| Count::steps(steps).text();
        assert_eq!(counted(0), "0 β-reductions");
        assert_eq!(counted(1), "1 β-reductions");
        assert_eq!(counted(2), "2 β-reductions");
        assert_eq!(counted(999), "999 β-reductions");
        assert_eq!(counted(1000), "1,000 β-reductions");
        assert_eq!(counted(4926), "4,926 β-reductions");
        assert_eq!(counted(100_000), "100,000 β-reductions");
        assert_eq!(counted(32_927_808), "32,927,808 β-reductions");
        assert_eq!(counted(1_555_833_271), "1,555,833,271 β-reductions");
        assert_eq!(counted(u64::MAX), "18,446,744,073,709,551,615 β-reductions");
    }

    #[test]
    fn a_count_of_bits_says_bits_in_blc_its_thousands_parted_by_commas_but_of_one() {
        let counted = |bits| Count::bits(bits).text();
        assert_eq!(counted(0), "0 bits in BLC");
        assert_eq!(counted(1), "1 bit in BLC");
        assert_eq!(counted(13), "13 bits in BLC");
        assert_eq!(counted(1737), "1,737 bits in BLC");
        assert_eq!(counted(7161), "7,161 bits in BLC");
        assert_eq!(counted(24_144_899), "24,144,899 bits in BLC");
    }

    #[test]
    fn counts_one_above_another_end_their_numbers_at_one_column_and_start_their_words_at_one() {
        let (steps, bits) = (Count::steps(1_555_833_271), Count::bits(7161));
        let columns = Columns::of(&[steps.clone(), bits.clone()]);
        assert_eq!(columns.across(), "1,555,833,271 β-reductions".chars().count());
        let ends = |count: &Count| columns.start(count) + count.number.chars().count();
        assert_eq!((columns.start(&steps), columns.start(&bits)), (0, 8));
        assert_eq!(ends(&steps), ends(&bits));
        // The bits a character short of the steps' end, their words being
        // a character shorter.
        assert_eq!(columns.start(&bits) + bits.length() + 1, columns.across());
        // A count alone is set as it is written.
        let alone = Columns::of(std::slice::from_ref(&bits));
        assert_eq!((alone.start(&bits), alone.across()), (0, bits.length()));
        // A number wider than the other's moves the other's start, not the
        // words.
        let wider = Count::bits(1_417_394_000);
        let columns = Columns::of(&[Count::steps(4926), wider.clone()]);
        assert_eq!(columns.start(&Count::steps(4926)), 8);
        assert_eq!(columns.start(&wider), 0);
        assert_eq!(columns.across(), 13 + 1 + 12);
    }

    #[test]
    fn a_count_is_its_number_in_white_and_its_words_in_grey() {
        let grey = Rgb::grey(0.5);
        let count = Count::bits(149_215_892);
        let parts = count.parts(grey);
        assert_eq!(parts[0], ("149,215,892".to_owned(), Rgb::WHITE));
        assert_eq!(parts[1], (" bits in BLC".to_owned(), grey));
        let whole: String = parts.iter().map(|(text, _)| text.as_str()).collect();
        assert_eq!(whole, count.text());
        assert_eq!(count.length(), whole.chars().count());
        assert_eq!(Count::steps(1).length(), "1 β-reductions".chars().count());
    }

    #[test]
    fn the_count_of_steps_stands_above_the_count_of_bits_inside_the_frame() {
        // On a frame 1080 high, lines 16 high, 36 from the edge: the steps
        // first, then the bits, below them, in every corner.
        assert_eq!(counter_tops(Corner::BottomRight, 1080, 16, 36), (1004, 1028));
        assert_eq!(counter_tops(Corner::BottomLeft, 1080, 16, 36), (1004, 1028));
        assert_eq!(counter_tops(Corner::TopLeft, 1080, 16, 36), (36, 60));
        assert_eq!(counter_tops(Corner::TopRight, 1080, 16, 36), (36, 60));
    }

    #[test]
    fn the_counter_stands_its_margin_from_the_side_of_its_corner() {
        // On a frame 1920 wide, a counter 832 wide, 36 from the edge.
        assert_eq!(counter_left(Corner::TopRight, 1920, 832, 36), 1052);
        assert_eq!(counter_left(Corner::BottomRight, 1920, 832, 36), 1052);
        assert_eq!(counter_left(Corner::TopLeft, 1920, 832, 36), 36);
        assert_eq!(counter_left(Corner::BottomLeft, 1920, 832, 36), 36);
    }

    #[test]
    fn terms_are_as_many_bits_as_their_encoding_and_measured_once() {
        let mut store = TermStore::new();
        let mut lengths = BitLengths::default();
        // I is 0010, K 0000110, S 00000001011110100111010 and the Church
        // numeral 2 0000011100111010.
        for (text, bits) in
            [("λx. x", 4), ("λx y. x", 7), ("λx y z. x z (y z)", 23), ("λf x. f (f x)", 16)]
        {
            let term = parse(text, &mut store).unwrap();
            assert_eq!(lengths.of(&store, term), bits, "{text}");
            assert_eq!(encode(&store, term).len() as u64, bits, "{text}");
        }
        let two = parse("λf x. f (f x)", &mut store).unwrap();
        assert_eq!(lengths.lengths.len(), 4);
        assert_eq!(lengths.of(&store, two), 16);
        assert_eq!(lengths.lengths.len(), 4);
        // Measured again for another store.
        let mut other = TermStore::new();
        let identity = parse("λx. x", &mut other).unwrap();
        assert_eq!(lengths.of(&other, identity), 4);
        assert_eq!(lengths.lengths.len(), 1);
    }

    #[test]
    fn the_layers_of_one_run_count_its_beta_steps_once() {
        let shown = [(None, 5), (Some(1), 100), (Some(1), 80), (None, 7), (Some(2), 3)];
        assert_eq!(total_shown(&shown), 5 + 100 + 7 + 3);
        assert_eq!(total_shown(&[]), 0);
    }

    #[test]
    fn the_counter_counts_its_own_shot_s_steps_and_fades_in_after_a_shot_that_hid_it() {
        let storyboard = two_shots();
        let rate = storyboard.film.rate;
        let second = rate.frames_in(storyboard.shots[1].start);
        let counted = |director: &mut Director, frame: u32| {
            let frame = FrameIndex::new(frame);
            director.draw(frame).unwrap();
            let lines = director.counter(rate.time(frame));
            lines.into_iter().map(|line| (line.count, line.amount)).collect::<Vec<_>>()
        };
        // The card's steps are counted in its shot, and not in the next.
        let mut director = Director::new(storyboard.clone()).unwrap();
        director.seek(FrameIndex::new(second - 1)).unwrap();
        let before = counted(&mut director, second - 1);
        assert!(before.len() == 1 && before[0].0 != Count::steps(0) && before[0].1 == 1.0);
        assert_eq!(counted(&mut director, second), [(Count::steps(0), 1.0)]);
        // A shot that hides it shows none, and the next fades it in.
        let mut hidden = storyboard;
        hidden.shots[0].counter = crate::storyboard::ShotCounter::Off;
        let mut director = Director::new(hidden.clone()).unwrap();
        director.seek(FrameIndex::new(second - 1)).unwrap();
        assert_eq!(counted(&mut director, second - 1), []);
        let fade = rate.frames_in(hidden.film.tempo.short);
        let amounts: Vec<f32> =
            (second..=second + fade).map(|frame| counted(&mut director, frame)[0].1).collect();
        assert_eq!(amounts[0], 0.0);
        assert!(amounts.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(amounts[amounts.len() - 1], 1.0);
    }

    #[test]
    fn a_film_made_larger_draws_its_counter_as_the_same_pixel_art_in_larger_pixels() {
        use crate::storyboard::{EnlargeOptions, FrameSize};
        // A frame whose height is thirty times a whole number either way,
        // so that the counter's margin is too, and a counter small enough
        // to stand in its corner beside the term, not over it.
        let mut storyboard = two_shots();
        storyboard.film.size = FrameSize { width: 320, height: 240 };
        let counter = storyboard.film.counter.expect("counted");
        storyboard.film.counter = Some(Counter { scale: 1, ..counter });
        let factor = std::num::NonZeroU32::new(2).unwrap();
        let larger = storyboard.clone().enlarged(EnlargeOptions { factor }).unwrap();
        let rate = storyboard.film.rate;
        let frame = FrameIndex::new(rate.frames_in(storyboard.shots[1].start) + 3);
        let draw = |storyboard: Storyboard| {
            let mut director = Director::new(storyboard).unwrap();
            director.seek(frame).unwrap();
            let bytes = director.draw(frame).unwrap().to_vec();
            (bytes, director)
        };
        let ((small, mut director), (large, _)) = (draw(storyboard), draw(larger));
        let lines = director.counter(rate.time(frame));
        let (left, top, right, bottom) = backdrop(&lines, &director.text).unwrap();
        // Wherever the counter stands, on black over nothing, each pixel of
        // the larger frame is the pixel of the frame at its own size that
        // it is part of: its text the same pixel art in larger pixels.
        let pixel = |bytes: &[u8], width: i64, (column, row): (i64, i64)| {
            let index = usize::try_from((row * width + column) * 3).unwrap();
            [bytes[index], bytes[index + 1], bytes[index + 2]]
        };
        let mut shades = std::collections::BTreeSet::new();
        for row in 2 * top..2 * bottom {
            for column in 2 * left..2 * right {
                let own = pixel(&small, 320, (column / 2, row / 2));
                assert_eq!(pixel(&large, 640, (column, row)), own, "{column},{row}");
                shades.insert(own);
            }
        }
        // And it is text: black, the plain colour and white at least.
        assert!(shades.len() >= 3, "{shades:?}");
    }

    #[test]
    fn the_counter_stands_on_black_laid_half_over_what_is_beneath_it() {
        let mut storyboard = two_shots();
        storyboard.film.background = crate::colour::Rgb::WHITE;
        let mut hidden = storyboard.clone();
        hidden.film.counter = None;
        let (rate, size) = (storyboard.film.rate, storyboard.film.size);
        let frame = FrameIndex::new(rate.frames_in(storyboard.shots[1].start) + 3);
        let draw = |storyboard: Storyboard| {
            let mut director = Director::new(storyboard).unwrap();
            director.seek(frame).unwrap();
            let bytes = director.draw(frame).unwrap().to_vec();
            (bytes, director)
        };
        let (bytes, mut director) = draw(storyboard);
        let (beneath, _) = draw(hidden);
        let lines = director.counter(rate.time(frame));
        let (left, top, right, bottom) = backdrop(&lines, &director.text).unwrap();
        // Half a character around the line.
        let around = director.text.width("0", lines[0].scale) / 2;
        let (line_left, line_top, line_right, line_bottom) = lines[0].rectangle(&director.text);
        assert_eq!(
            (left, top, right, bottom),
            (line_left - around, line_top - around, line_right + around, line_bottom + around)
        );
        // Around the line and its shadow, what is beneath it half black
        // within the backdrop, and as it is outside it.
        let shadow = i64::from(lines[0].scale);
        let (mut darkened, mut kept) = (0, 0);
        for row in 0..i64::from(size.height) {
            for column in 0..i64::from(size.width) {
                let index =
                    usize::try_from((row * i64::from(size.width) + column) * 3 + 1).unwrap();
                let (with, without) = (bytes[index], beneath[index]);
                let inside = (left..right).contains(&column) && (top..bottom).contains(&row);
                let on_line = (line_left..line_right + shadow).contains(&column)
                    && (line_top..line_bottom + shadow).contains(&row);
                if !inside {
                    assert_eq!(with, without, "{column},{row}");
                    kept += 1;
                } else if !on_line {
                    assert!(with.abs_diff(without / 2) <= 1, "{column},{row}: {with} {without}");
                    darkened += 1;
                }
            }
        }
        assert!(darkened > 0 && kept > 0);
        // No lines, no backdrop.
        assert_eq!(backdrop(&[], &director.text), None);
    }
}
