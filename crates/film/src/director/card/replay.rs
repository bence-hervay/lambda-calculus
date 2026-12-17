//! A card that replays its own time, fading through black.

use crate::storyboard::{Card, Tempo};
use crate::time::{Seconds, progress};

/// The time of its own that `card` shows at `local`, from the start of the
/// shot, and how much of what it shows inside its frame but its title
/// shows, from 0 to 1. A card that replays shows, from when it starts
/// replaying, its own time from its example's appearance to its first move
/// over and over, each time fading in from black over the tempo's short
/// time at the start and out to black at the end; and, the short time
/// before, it fades out what it shows. It depends on `local` alone.
pub(in crate::director) fn replayed(card: &Card, local: Seconds, tempo: Tempo) -> (Seconds, f32) {
    let Some(replay) = card.replay else {
        return (local, 1.0);
    };
    let length = replay.to.get() - replay.from.get();
    let fade = |at: f64, from: f64| {
        let (at, from) = (Seconds::new(at.max(0.0)), Seconds::new(from.max(0.0)));
        at.zip(from).map_or(0.0, |(at, from)| progress(at, from, tempo.short, tempo.easing))
    };
    if local < replay.at {
        let out = fade(local.get(), replay.at.get() - tempo.short.get());
        return (local, (1.0 - out) as f32);
    }
    let into = (local.get() - replay.at.get()).rem_euclid(length);
    let shown = Seconds::new(replay.from.get() + into).expect("a time inside the card's own");
    let inside = fade(into, 0.0) * (1.0 - fade(into, length - tempo.short.get()));
    (shown, inside as f32)
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::director::card::examples::beats;

    use crate::storyboard::Replay;

    #[test]
    fn a_replay_repeats_the_card_s_own_time_and_fades_through_black() {
        let at = |seconds| Seconds::new(seconds).unwrap();
        let mut card = Card { example: Some(beats()), ..Card::default() };
        let tempo = Tempo::DEFAULT;
        // Without a replay, the shot's own time, all of it shown.
        assert_eq!(replayed(&card, at(30.0), tempo), (at(30.0), 1.0));
        card.replay = Some(Replay { at: at(18.7), from: at(0.5), to: at(17.0) });
        let length = 16.5;
        // Before it replays, the card's time as it is, and what it shows
        // fades out just before.
        assert_eq!(replayed(&card, at(10.0), tempo), (at(10.0), 1.0));
        let (time, inside) = replayed(&card, at(18.7 - tempo.short.get() / 2.0), tempo);
        assert!((time.get() - (18.7 - tempo.short.get() / 2.0)).abs() < 1e-12);
        assert!((inside - 0.5).abs() < 1e-6);
        // Then from the example's appearance, faded out, fading in, shown
        // whole, and faded out again at the end of each time.
        assert_eq!(replayed(&card, at(18.7), tempo), (at(0.5), 0.0));
        let (time, inside) = replayed(&card, at(18.7 + 8.0), tempo);
        assert!((time.get() - 8.5).abs() < 1e-9 && inside == 1.0);
        let (time, inside) = replayed(&card, at(18.7 + length - 1e-9), tempo);
        assert!((time.get() - 17.0).abs() < 1e-6 && inside < 1e-6);
        // The same every time round.
        for offset in [0.0, 0.1, 0.37, 4.0, 16.4] {
            let once = replayed(&card, at(18.7 + offset), tempo);
            for times in [1.0, 2.0, 5.0] {
                let again = replayed(&card, at(18.7 + offset + times * length), tempo);
                assert!((again.0.get() - once.0.get()).abs() < 1e-9, "{offset} + {times}");
                assert!((again.1 - once.1).abs() < 1e-6, "{offset} + {times}");
            }
        }
        // Continuous from what it showed through black to each new time.
        let step = 1.0 / 600.0;
        let steepest = (1.875 * step / tempo.short.get()) as f32 + 1e-4;
        let mut last = replayed(&card, at(17.0), tempo).1;
        for index in 1..=(40.0 / step) as u32 {
            let now = replayed(&card, at(17.0 + f64::from(index) * step), tempo).1;
            assert!((now - last).abs() <= steepest, "at {}", 17.0 + f64::from(index) * step);
            last = now;
        }
    }
}
