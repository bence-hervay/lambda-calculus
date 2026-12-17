//! The tables of the costs in Markdown, as the documentation of the group
//! includes them.

use std::fmt;

use super::POSITIONS;
use super::cost::{Cost, ModelCosts, RecomputeCosts, Scaled, When};

/// A part's applications, as the table gives them.
fn applications_text(applications: u64, when: When) -> String {
    match when {
        When::EveryPosition => format!("{applications} a position"),
        When::Read => format!("{applications} for the scores read"),
    }
}

/// The tables in Markdown: for each model, one application of every part,
/// then the step with the cache against the same position recomputed.
impl fmt::Display for RecomputeCosts {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, model) in self.models.iter().enumerate() {
            if index > 0 {
                writeln!(formatter)?;
            }
            write_model(formatter, model)?;
        }
        Ok(())
    }
}

fn write_model(formatter: &mut fmt::Formatter<'_>, model: &ModelCosts) -> fmt::Result {
    let sizes = &model.sizes;
    writeln!(
        formatter,
        "At the sizes of {} (width {}, hidden {}, {} blocks of {} heads on {} key-value heads, \
         {} tokens), one application of each part, on weights of nine bits drawn as the \
         model's are and activations as its normalisations leave them, on a machine that \
         collects whenever its heap has doubled from 64 objects:\n",
        model.name,
        sizes.width,
        sizes.hidden,
        sizes.layers,
        sizes.heads,
        sizes.key_value_heads,
        sizes.vocabulary,
    )?;
    writeln!(formatter, "| part | applications | beta-steps | instructions | peak survivors |")?;
    writeln!(formatter, "|------|-------------:|-----------:|-------------:|---------------:|")?;
    for part in &model.parts {
        let applications = applications_text(part.applications, part.when);
        let Cost { beta_steps, instructions, peak_survivors } = part.cost;
        match part.scaled {
            None => writeln!(
                formatter,
                "| {} | {applications} | {beta_steps} | {instructions} | {peak_survivors} |",
                part.part
            )?,
            Some(Scaled { rows, of, measured }) => writeln!(
                formatter,
                "| {} | {applications} | {beta_steps}, scaled from {} on {rows} of its {of} rows \
                 | {instructions}, scaled from {} | at least {peak_survivors}, on {rows} rows |",
                part.part, measured.beta_steps, measured.instructions
            )?,
        }
    }
    for part in &model.positional {
        for (position, cost) in POSITIONS.iter().zip(&part.costs) {
            let applications = applications_text(part.applications, When::EveryPosition);
            let Cost { beta_steps, instructions, peak_survivors } = *cost;
            writeln!(
                formatter,
                "| {}, at position {position} | {applications} | {beta_steps} | {instructions} \
                 | {peak_survivors} |",
                part.part
            )?;
        }
    }
    let scaled = model.scaled();
    writeln!(
        formatter,
        "\nA step with the cache, and the same position recomputed from the whole text{}:\n",
        if scaled { " (every figure includes the scaled parts above)" } else { "" }
    )?;
    writeln!(
        formatter,
        "| position | beta-steps, cached | instructions, cached | peak survivors, cached \
         | beta-steps, recomputed | instructions, recomputed | peak survivors, recomputed \
         | recomputed over cached |"
    )?;
    writeln!(formatter, "|---------:|------:|------:|------:|------:|------:|------:|------:|")?;
    for position in POSITIONS {
        let (cached, recomputed) = (model.cached(position), model.recomputed(position));
        let estimated = if position == POSITIONS[0] { "" } else { "≈ " };
        let least = if scaled { "at least " } else { "" };
        let ratio = recomputed.beta_steps as f64 / cached.beta_steps as f64;
        writeln!(
            formatter,
            "| {position} | {} | {} | {least}{} | {estimated}{} | {estimated}{} | {least}{} \
             | {estimated}{ratio:.1} |",
            cached.beta_steps,
            cached.instructions,
            cached.peak_survivors,
            recomputed.beta_steps,
            recomputed.instructions,
            recomputed.peak_survivors,
        )?;
    }
    Ok(())
}
