//! Frames of a run drawn as a film draws them: the machine paused, its
//! shared form read back, and the frame's coverage worked out by the
//! layouter, one frame after another.
//!
//! A frame is measured in frames, pixels and segments a second, and the
//! beta-steps between frames and the nodes their shared forms took are
//! counted too.

pub mod run_frames;

use super::Workload;

/// The workloads of the family.
#[must_use]
pub fn workloads() -> Vec<Workload> {
    vec![run_frames::workload()]
}
