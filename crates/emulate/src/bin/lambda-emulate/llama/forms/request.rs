//! What the measurement of the forms is asked for, as clap reads it.

use clap::Args;
use lambda_library::components::integer::accumulator::ProductForm;

use super::super::configuration::Configuration;

/// Measure what a token of a Llama costs, part by part, in each form of
/// product
///
/// Every product of a matrix and a vector is made in a chosen form of the
/// library's accumulator, as a real run is to make it: every row of a
/// weight matrix entered for its application alone and let go after it,
/// and the vector prepared once a product by the form's preparation, the
/// first row forcing what it needs of the preparation and the rest
/// finding it forced.
///
/// The integer model is made into the library's Llama and run natively
/// over the positions of a window of prose. At the positions whose
/// attention is measured, the step runs through a staged evaluator that
/// reduces a share of the heads' attention, with its cache as long as the
/// position, and of the normalisations, rotations, residual sums, gated
/// units and the embedding, each as its term, compared with its native
/// definition; at the last of them, the choice of a token from the logits
/// too. At one position the input of every product is kept.
///
/// Each product of the layers chosen is then made again on its own, once
/// a form, from the matrix's real rows and the vector it had: every row
/// reduced as the form's row on the prepared vector, and a sample of the
/// rescalings after it. The classifier, whose rows are the vocabulary,
/// has its first rows reduced in order (they build what the preparation
/// keeps) and a sample of the rest after them. A product's beta-steps are
/// those of its rows, the preparation's included. The layers not measured
/// are taken at the mean of those measured.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: a Llama's directory and a file of windows of prose (docs/models.md).\n\
                        Example: lambda-emulate llama forms models/SmolLM2-135M --prose prose.tsv \
                        --lengths 1,64 --forms digits,multipliers"
)]
pub struct Request {
    /// The model's directory
    pub directory: String,
    /// A file of windows of prose, one a line: a category, an origin and an
    /// offset, then the ids, separated by tabs
    #[arg(long)]
    pub prose: String,
    /// The window of the file fed, from zero
    #[arg(long, default_value_t = 0)]
    pub window: usize,
    /// The configuration, as `widths` takes it
    #[arg(long, default_value = "default")]
    pub configuration: Configuration,
    /// The lengths of the cache at which attention is measured, between
    /// commas
    #[arg(long, value_delimiter = ',', default_values_t = [1, 64, 256],
          value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
    pub lengths: Vec<usize>,
    /// The position whose products' inputs are kept
    #[arg(long, default_value_t = 64, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
    pub capture: usize,
    /// The layers whose products are measured, between commas; all by
    /// default
    #[arg(long, value_delimiter = ',')]
    pub layers: Option<Vec<usize>>,
    /// The forms of product, between commas
    #[arg(long, value_delimiter = ',',
          default_values_t = [ProductForm::Digits, ProductForm::Multipliers, ProductForm::Lookup])]
    pub forms: Vec<ProductForm>,
    /// How many of the classifier's first rows are reduced in order
    #[arg(long, default_value_t = 2048)]
    pub classifier_first: usize,
    /// How many of the classifier's other rows are reduced
    #[arg(long, default_value_t = 512)]
    pub classifier_sample: usize,
    /// How many rescalings of a product are reduced
    #[arg(long, default_value_t = 32)]
    pub rescale_sample: usize,
    /// The share of the heads' attention reduced
    #[arg(long, default_value_t = 0.1)]
    pub attention_rate: f64,
    /// The share of every other application reduced
    #[arg(long, default_value_t = 0.2)]
    pub vector_rate: f64,
    /// How many products are measured at once
    #[arg(long, default_value_t = 1)]
    pub parallel: usize,
    /// The seed of the samples
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
}
