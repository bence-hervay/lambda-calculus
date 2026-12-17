//! The widths of an integer pass a command is asked for, by name: a base
//! and the widths changed from it, as `llama widths`, `project`, `forms`
//! and `token` take them.

use lambda_emulate::integer::{Fraction, QuantiseOptions};

/// The widths of one row of the table: a base, and any widths changed
/// from it.
#[derive(Clone, Debug)]
pub struct Configuration {
    base: Base,
    /// Each a field of the options and its value, in order.
    changes: Vec<(String, u32)>,
    name: String,
}

/// What a configuration starts from.
#[derive(Clone, Copy, Debug)]
enum Base {
    /// [`QuantiseOptions::DEFAULT`], what a model not measured starts from.
    Default,
    /// [`QuantiseOptions::STORIES_260K`].
    Stories260K,
    /// [`QuantiseOptions::SMOLLM2_135M`].
    SmolLM2_135M,
    /// Every width wide, the softmax's and the rotation's too: how near
    /// the integer definition comes at all.
    Wide,
    /// Weights and activations of chosen widths, every other width the
    /// default's.
    Widths {
        /// The bits of a weight, sign included.
        weights: u32,
        /// The fraction of the activations.
        activations: u32,
    },
}

impl Base {
    /// For [`Widths`](Self::Widths), stories260K's widths with the weights
    /// and activations changed, as [`QuantiseOptions::with_widths`] says.
    fn options(self) -> QuantiseOptions {
        match self {
            Self::Default => QuantiseOptions::DEFAULT,
            Self::Stories260K => QuantiseOptions::STORIES_260K,
            Self::SmolLM2_135M => QuantiseOptions::SMOLLM2_135M,
            Self::Wide => QuantiseOptions {
                multiplier_bits: 24,
                rotary: Fraction(20),
                exponent: Fraction(8),
                power: Fraction(20),
                attention_reciprocal_bits: 24,
                logits: Fraction(12),
                ..Self::Widths { weights: 16, activations: 16 }.options()
            },
            Self::Widths { weights, activations } => {
                QuantiseOptions::STORIES_260K.with_widths(weights, Fraction(activations))
            }
        }
    }
}

/// The names of the widths a configuration may change, as `+name=value`.
const FIELDS: [&str; 18] = [
    "weights",
    "classifier",
    "multiplier",
    "residual",
    "normalised",
    "norm-reciprocal",
    "query",
    "key",
    "value",
    "rotary",
    "exponent",
    "power",
    "attention-reciprocal",
    "attended",
    "gate",
    "up",
    "hidden",
    "logits",
];

impl Configuration {
    pub fn name(&self) -> String {
        self.name.clone()
    }

    pub fn options(&self) -> QuantiseOptions {
        let mut options = self.base.options();
        for (field, value) in &self.changes {
            let value = *value;
            let fraction = Fraction(value);
            match field.as_str() {
                "weights" => options.weight_bits = value,
                "classifier" => options.classifier_bits = value,
                "multiplier" => options.multiplier_bits = value,
                "residual" => options.residual = fraction,
                "normalised" => options.normalised = fraction,
                "norm-reciprocal" => options.norm_reciprocal_bits = value,
                "query" => options.query = fraction,
                "key" => options.key = fraction,
                "value" => options.value = fraction,
                "rotary" => options.rotary = fraction,
                "exponent" => options.exponent = fraction,
                "power" => options.power = fraction,
                "attention-reciprocal" => options.attention_reciprocal_bits = value,
                "attended" => options.attended = fraction,
                "gate" => options.gate = fraction,
                "up" => options.up = fraction,
                "hidden" => options.hidden = fraction,
                "logits" => options.logits = fraction,
                _ => unreachable!("a field is checked when it is read"),
            }
        }
        options
    }
}

impl std::str::FromStr for Configuration {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let mut parts = text.split('+');
        let base = parts.next().unwrap_or_default();
        let invalid = || {
            format!(
                "`{base}` is not `default`, `stories260k`, `smollm2-135m`, `wide` or `wWaA`, \
                 such as `w8a6`, before `+name=value`"
            )
        };
        let base = match base {
            "default" => Base::Default,
            "stories260k" => Base::Stories260K,
            "smollm2-135m" => Base::SmolLM2_135M,
            "wide" => Base::Wide,
            _ => {
                let rest = base.strip_prefix('w').ok_or_else(invalid)?;
                let (weights, activations) = rest.split_once('a').ok_or_else(invalid)?;
                let weights: u32 = weights.parse().map_err(|_| invalid())?;
                let activations: u32 = activations.parse().map_err(|_| invalid())?;
                if !(2..=24).contains(&weights) || !(2..=16).contains(&activations) {
                    return Err(format!(
                        "`{text}`: weights of 2 to 24 bits, activations of 2 to 16"
                    ));
                }
                Base::Widths { weights, activations }
            }
        };
        let changes = parts
            .map(|change| {
                let (field, value) = change
                    .split_once('=')
                    .ok_or_else(|| format!("`{change}` is not `name=value`"))?;
                if !FIELDS.contains(&field) {
                    return Err(format!("`{field}` is not one of {}", FIELDS.join(", ")));
                }
                let value = value.parse().map_err(|_| format!("`{value}` is no width"))?;
                Ok((field.to_owned(), value))
            })
            .collect::<Result<_, String>>()?;
        Ok(Self { base, changes, name: text.to_owned() })
    }
}
