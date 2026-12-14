//! Easing curves: how a motion speeds up and slows down.

use lambda_term::option::named_option;

/// The shape of a motion from 0 to 1: each maps the time gone, from 0 to 1,
/// to the distance gone, from 0 to 1, and starts at 0 and ends at 1.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Easing {
    /// At one speed throughout.
    Linear,
    /// Starting slowly, as a cube.
    EaseIn,
    /// Ending slowly, as a cube.
    EaseOut,
    /// Starting and ending slowly, as two cubes.
    EaseInOut,
    /// Smoothstep, `3t² − 2t³`: starting and ending gently.
    Smooth,
    /// Ken Perlin's smootherstep: starting and ending slowly, with no jolt.
    Smoother,
    /// Starting very slowly, as a power of two.
    ExpoIn,
    /// Ending very slowly, as a power of two.
    ExpoOut,
    /// Starting and ending very slowly.
    ExpoInOut,
}

named_option! {
    Easing: "easing" {
        Linear => "linear",
        EaseIn => "ease-in",
        EaseOut => "ease-out",
        EaseInOut => "ease-in-out",
        Smooth => "smooth",
        Smoother => "smoother",
        ExpoIn => "expo-in",
        ExpoOut => "expo-out",
        ExpoInOut => "expo-in-out",
    }
}

impl Easing {
    /// The distance gone at time `time`, both from 0 to 1; a time outside
    /// is taken as the nearer end.
    #[must_use]
    pub fn apply(self, time: f64) -> f64 {
        let t = if time.is_nan() { 0.0 } else { time.clamp(0.0, 1.0) };
        match self {
            Self::Linear => t,
            Self::EaseIn => t * t * t,
            Self::EaseOut => 1.0 - (1.0 - t).powi(3),
            Self::EaseInOut => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
                }
            }
            Self::Smooth => t * t * (3.0 - 2.0 * t),
            Self::Smoother => t * t * t * (t * (6.0 * t - 15.0) + 10.0),
            Self::ExpoIn => {
                if t == 0.0 {
                    0.0
                } else {
                    (2f64.powf(10.0 * t - 10.0) - 2f64.powf(-10.0)) / (1.0 - 2f64.powf(-10.0))
                }
            }
            Self::ExpoOut => 1.0 - Self::ExpoIn.apply(1.0 - t),
            Self::ExpoInOut => {
                if t < 0.5 {
                    Self::ExpoIn.apply(2.0 * t) / 2.0
                } else {
                    0.5 + Self::ExpoOut.apply(2.0 * t - 1.0) / 2.0
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_easing_starts_at_nought_ends_at_one_and_never_goes_back() {
        for easing in Easing::ALL {
            assert!(easing.apply(0.0).abs() < 1e-12, "{easing} at 0");
            assert!((easing.apply(1.0) - 1.0).abs() < 1e-12, "{easing} at 1");
            let mut before = 0.0;
            for step in 1..=1000 {
                let now = easing.apply(f64::from(step) / 1000.0);
                assert!(now + 1e-12 >= before, "{easing} goes back at {step}");
                before = now;
            }
        }
    }

    #[test]
    fn times_outside_are_held_at_the_ends() {
        for easing in Easing::ALL {
            assert_eq!(easing.apply(-3.0), easing.apply(0.0));
            assert_eq!(easing.apply(7.0), easing.apply(1.0));
            assert_eq!(easing.apply(f64::NAN), easing.apply(0.0));
        }
    }

    #[test]
    fn easings_are_named_options() {
        assert_eq!("ease-in-out".parse(), Ok(Easing::EaseInOut));
        assert!("bouncy".parse::<Easing>().is_err());
    }
}
