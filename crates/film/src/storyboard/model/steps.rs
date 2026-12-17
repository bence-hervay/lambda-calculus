//! How a layer's reduction is paced and drawn: its beats and steps, its
//! style of motion and its marks.

use lambda_term::option::named_option;

use crate::colour::Rgb;
use crate::time::{Easing, Seconds};

/// Where a layer's reduction is at a time of its shot: between two beats
/// it goes from the one to the other at the pace the later says.
#[derive(Clone, PartialEq, Debug)]
pub struct Beat {
    /// The time, in the shot.
    pub at: Seconds,
    /// Where the reduction is then.
    pub position: BeatPosition,
    /// How it goes there from the beat before.
    pub pace: Pace,
}

/// How a reduction goes from one beat to the next: where it is between
/// them, in beta-steps and a part of the next, from which each step's own
/// motion follows.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pace {
    /// Eased over the time between the two beats.
    Eased(Easing),
    /// Step after step from the beat before, the first taking `first` and
    /// the rate of steps doubling every `double`: slow at first and ever
    /// quicker, so that `n` steps take `double · log2(1 + n · (2^(first /
    /// double) − 1))`. It holds the later beat's place once there, and is
    /// there at that beat's time in any case.
    Exponential {
        /// How long the first step takes.
        first: Seconds,
        /// The time in which the rate of steps doubles.
        double: Seconds,
    },
}

/// A place in a reduction.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum BeatPosition {
    /// So many beta-steps.
    Steps(u64),
    /// Where an application of a run starts: the `nth` of its component,
    /// counted from 1.
    Start {
        /// The component's name.
        component: String,
        /// Which of its applications.
        nth: u32,
    },
    /// Where an application of a run ends.
    End {
        /// The component's name.
        component: String,
        /// Which of its applications.
        nth: u32,
    },
    /// The normal form.
    All,
}

/// How many beta-steps a reduction has gone at each moment of its shot.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum StepsSpec {
    /// One beta-step every so often.
    Each(Seconds),
    /// So many beta-steps a frame.
    PerFrame(u64),
    /// From the first number of beta-steps a frame to the second, eased:
    /// a ramp up or down.
    Ramp {
        /// The beta-steps a frame at the start of the shot.
        from: f64,
        /// At its end.
        to: f64,
        /// How it goes from one to the other.
        easing: Easing,
    },
    /// To the normal form, eased, by the end of the shot or after the time
    /// given, then held there.
    Fill {
        /// How it goes.
        easing: Easing,
        /// How long it takes, if not the whole shot.
        over: Option<Seconds>,
    },
    /// Not at all: the state the shot starts with.
    Hold,
}

/// How a beta-step is shown when it is slow enough to watch.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum StepStyle {
    /// The two states are mixed, as the layer's [`Fade`](super::Fade) says.
    Fade,
    /// The step is a motion: one eased morph from the diagram before to
    /// the diagram after, every line moving, stretching and fading at
    /// once, the copies of the argument fanning out from it.
    Move(Motion),
}

/// A step shown as a motion: its parts lit up while it is held still, one
/// morph, and its parts back at rest while it is held still again.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Motion {
    /// The part of a step it is held still, from 0 to below 1: half of it
    /// before the morph, while the step's parts light up, and half after
    /// it, while they go back to rest. It is the same part of every step,
    /// however long; with none, nothing lights up.
    pub hold: f64,
    /// What colour the copies of the argument take.
    pub copies: CopyTint,
    /// How the morph goes.
    pub easing: Easing,
    /// The colour, if any, of a frame around every line that does more in
    /// a step than move as it is, with its middle drawn along it if its
    /// length changes: a view to check a step by.
    pub outline: Option<Rgb>,
}

impl Motion {
    /// A hold of a quarter of the step, around a smootherstep morph; the
    /// copies landing as a mix of the argument's colour and the
    /// variable's; no line framed.
    pub const DEFAULT: Self =
        Self { hold: 0.25, copies: CopyTint::Mix, easing: Easing::Smoother, outline: None };

    /// The colour lines are framed in by `outline changing` when none is
    /// given: green.
    pub const OUTLINE: Rgb = Rgb { red: 0.0, green: 1.0, blue: 0.0 };
}

/// The colour the copies of a step's argument land in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CopyTint {
    /// Half way by hue from the argument's colour to that of the variable
    /// each replaces, and so on after.
    Mix,
    /// The argument's colour.
    Keep,
}

named_option! {
    CopyTint: "tint of the copies" {
        Mix => "mix",
        Keep => "keep",
    }
}

/// A part of each state that is coloured, and its colour.
#[derive(Clone, PartialEq, Debug)]
pub struct MarkSpec {
    /// Its name, for the camera to look at.
    pub name: String,
    /// Which part.
    pub rule: MarkRule,
    /// Its colour, of a hue at full saturation and value.
    pub colour: Rgb,
}

/// Which part of a state a mark is.
#[derive(Clone, PartialEq, Debug)]
pub enum MarkRule {
    /// The redex the next step contracts: in a step in motion, the
    /// occurrences of its variable, and its binder and link unless marks of
    /// their own colour them.
    Redex,
    /// In a step in motion, the redex's binder: its abstraction's line.
    Binder,
    /// In a step in motion, the redex's link: its application's line
    /// across.
    Link,
    /// The argument of that redex, and, in the state after the step, the
    /// copies of it that the step made.
    Argument,
    /// What the last step's redex became.
    Contractum,
    /// Every occurrence of a term, given in named text with the library's
    /// names.
    Term(String),
    /// In a run's term, the arguments of the application the run is
    /// reducing: its rows of weights, its vectors, its tables.
    Current,
}
