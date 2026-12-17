//! What the measurement of the forms is asked for, read from its options.

use lambda_library::components::integer::accumulator::ProductForm;

use crate::widths::Configuration;

/// The options of the command.
pub struct Request {
    pub prose: String,
    pub window: usize,
    pub configuration: Configuration,
    pub lengths: Vec<usize>,
    pub capture: usize,
    pub layers: Option<Vec<usize>>,
    pub forms: Vec<ProductForm>,
    pub classifier_first: usize,
    pub classifier_sample: usize,
    pub rescale_sample: usize,
    pub attention_rate: f64,
    pub vector_rate: f64,
    pub parallel: usize,
    pub seed: u64,
}

impl Request {
    pub fn parse(options: &[String]) -> Result<Self, String> {
        let mut request = Self {
            prose: String::new(),
            window: 0,
            configuration: "default".parse()?,
            lengths: vec![1, 64, 256],
            capture: 64,
            layers: None,
            forms: vec![ProductForm::Digits, ProductForm::Multipliers, ProductForm::Lookup],
            classifier_first: 2048,
            classifier_sample: 512,
            rescale_sample: 32,
            attention_rate: 0.1,
            vector_rate: 0.2,
            parallel: 1,
            seed: 1,
        };
        let counts = |value: &str| -> Result<Vec<usize>, String> {
            value
                .split(',')
                .map(|count| count.parse().map_err(|_| format!("`{count}` is no count")))
                .collect()
        };
        let mut options = options.iter();
        while let Some(option) = options.next() {
            let value = options.next().ok_or_else(|| format!("`{option}` needs a value"))?;
            let count = || value.parse::<usize>().map_err(|_| format!("`{value}` is no count"));
            let share = || value.parse::<f64>().map_err(|_| format!("`{value}` is no share"));
            match option.as_str() {
                "--prose" => request.prose.clone_from(value),
                "--window" => request.window = count()?,
                "--configuration" => request.configuration = value.parse()?,
                "--lengths" => request.lengths = counts(value)?,
                "--capture" => request.capture = count()?,
                "--layers" => request.layers = Some(counts(value)?),
                "--forms" => {
                    request.forms = value
                        .split(',')
                        .map(|form| form.parse().map_err(|error| format!("{error}")))
                        .collect::<Result<_, String>>()?;
                }
                "--classifier-first" => request.classifier_first = count()?,
                "--classifier-sample" => request.classifier_sample = count()?,
                "--rescale-sample" => request.rescale_sample = count()?,
                "--attention-rate" => request.attention_rate = share()?,
                "--vector-rate" => request.vector_rate = share()?,
                "--parallel" => request.parallel = count()?,
                "--seed" => request.seed = count()? as u64,
                _ => return Err(format!("`{option}` is not an option")),
            }
        }
        if request.prose.is_empty() {
            return Err("--prose FILE".to_owned());
        }
        if request.lengths.contains(&0) || request.capture == 0 {
            return Err("a cache of at least one position".to_owned());
        }
        Ok(request)
    }
}
