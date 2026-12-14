//! The constants a run held, by name: what an unpacker builds their terms
//! from, since a journal names them and never copies them in.

use std::collections::HashMap;
use std::convert::Infallible;
use std::fmt;
use std::rc::Rc;

use lambda_library::Library;
use lambda_library::components::control::generate::{HeldShow, PageSink, Sink};
use lambda_library::components::display::text::TextLayout;
use lambda_library::components::model::llama::components::HeldSamplingTable;
use lambda_library::components::model::llama::{
    EmbeddingRows, Gates, ModelWeights, Powers, RescaledRows,
};
use lambda_library::components::text::pipeline::{HeldPipeline, pipeline_term};
use lambda_library::components::text::token::{HeldVocabulary, vocabulary_term};
use lambda_library::evaluation::{Held, HeldName, HeldTerm, Rows};
use lambda_library::typed::{Float32, List, Pair, Signed};
use lambda_library::{Encoding, TaggedRow, TermType};
use lambda_term::{NodeLimit, TermId, TermStore};

use crate::float::HeldFloatModel;

/// Why the term of a held constant could not be built.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum HeldError {
    /// No constant of the table has the name.
    Unknown {
        /// The name.
        name: HeldName,
    },
    /// The constant has no row of the number, or is not held by rows.
    NoRow {
        /// The name.
        name: HeldName,
        /// The row.
        row: usize,
    },
    /// The constant's builder refused.
    Build {
        /// The name.
        name: HeldName,
        /// Why, as the builder said.
        reason: String,
    },
}

impl fmt::Display for HeldError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown { name } => write!(formatter, "no constant is held as `{name}`"),
            Self::NoRow { name, row } => write!(formatter, "`{name}` has no row {row} held"),
            Self::Build { name, reason } => {
                write!(formatter, "building the term of `{name}`: {reason}")
            }
        }
    }
}

impl std::error::Error for HeldError {}

/// How the term of one constant is built.
type Builder<'a> = Box<dyn Fn(&mut TermStore) -> Result<TermId, String> + 'a>;

/// How the term of a row of one constant is built, if it has the row.
type RowBuilder<'a> = Box<dyn Fn(usize, &mut TermStore) -> Option<TermId> + 'a>;

/// The constants of a run by name, each with the way its term is built:
/// its canonical term for a constant passed as an encoding, the builder's
/// for one whose term was built once. It borrows the constants, so that
/// nothing is copied.
#[derive(Default)]
pub struct HeldTable<'a> {
    builders: HashMap<HeldName, Builder<'a>>,
    /// Builders of a row of a constant held by rows, by its name.
    rows: HashMap<HeldName, RowBuilder<'a>>,
}

impl fmt::Debug for HeldTable<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut names: Vec<&HeldName> = self.builders.keys().collect();
        names.sort();
        formatter.debug_struct("HeldTable").field("names", &names).finish()
    }
}

impl<'a> HeldTable<'a> {
    /// A table that holds nothing.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Holds `held`, passed as a constant of the encoding `M`: its term is
    /// the canonical term of its value.
    pub fn constant<M: Encoding>(&mut self, held: &'a Held<M::Value>) {
        let builder = move |store: &mut TermStore| Ok(M::encode(held.value(), store).term());
        self.builders.insert(held.name().clone(), Box::new(builder));
    }

    /// Holds `held`, passed as a constant of the encoding `M`, and each of
    /// its rows, passed alone as a value of the encoding `R`: the subterm
    /// of the constant's term that is the row.
    pub fn constant_with_rows<M: Encoding, R: Encoding>(&mut self, held: &'a Held<M::Value>)
    where
        M::Value: Rows<Row = R::Value>,
    {
        self.constant::<M>(held);
        let rows = move |row: usize, store: &mut TermStore| {
            let value = held.value();
            (row < value.count()).then(|| R::encode(&value.row(row), store).term())
        };
        self.rows.insert(held.name().clone(), Box::new(rows));
    }

    /// Holds `held`, whose term `build` makes again as the run made it
    /// once, or says why it cannot.
    pub fn built<V, T: TermType, E: fmt::Display>(
        &mut self,
        held: &'a HeldTerm<V, T>,
        build: impl Fn(&V, &mut TermStore) -> Result<TermId, E> + 'a,
    ) {
        let builder = move |store: &mut TermStore| {
            build(held.value(), store).map_err(|error| error.to_string())
        };
        self.builders.insert(held.name().clone(), Box::new(builder));
    }

    /// The tokenizer's vocabulary held as `held`, its term built within
    /// `limit` nodes.
    pub fn vocabulary(&mut self, held: &'a HeldVocabulary, limit: NodeLimit) {
        self.built(held, move |vocabulary, store| {
            vocabulary_term(vocabulary, store, limit).map(|term| term.term().term())
        });
    }

    /// The whole tokenizer held as `held`, its term built within `limit`
    /// nodes.
    pub fn pipeline(&mut self, held: &'a HeldPipeline, limit: NodeLimit) {
        self.built(held, move |pipeline, store| {
            pipeline_term(pipeline, store, limit).map(|term| term.term().term())
        });
    }

    /// What a loop that shows its text on the sink `K` holds by name: the
    /// show's vocabulary, its term built within `limit` nodes, the sink's
    /// held value, whose term `build` makes, and the show itself, made as
    /// `library` makes it.
    pub fn show<K: Sink, E: fmt::Display>(
        &mut self,
        show: &'a HeldShow<K>,
        library: &'a Library,
        build: impl Fn(&K::Value, &mut TermStore) -> Result<TermId, E> + 'a,
        limit: NodeLimit,
    ) {
        self.vocabulary(show.vocabulary(), limit);
        self.built(show.held(), build);
        self.built(show.show(), move |(): &(), store: &mut TermStore| {
            Ok::<_, Infallible>(show.term_in(library, store))
        });
    }

    /// What a loop that shows its text on a page of a display holds by
    /// name, as [`show`](Self::show) says: the terminal's term built
    /// within `limit` nodes.
    pub fn page(&mut self, show: &'a HeldShow<PageSink>, library: &'a Library, limit: NodeLimit) {
        let build = move |layout: &Rc<TextLayout>, store: &mut TermStore| {
            layout.term(store, limit).map(|terminal| terminal.term().term())
        };
        self.show(show, library, build, limit);
    }

    /// The sampler's table held as `held`, its term built within `limit`
    /// nodes.
    pub fn sampling(&mut self, held: &'a HeldSamplingTable, limit: NodeLimit) {
        self.built(held, move |table, store| {
            table.term(store, limit).map(|term| term.term().term())
        });
    }

    /// Every constant of the library's Llama `weights`: its embedding, its
    /// matrices, its classifier, its rows of rotary angles and its two
    /// tables.
    #[must_use]
    pub fn llama(weights: &'a ModelWeights) -> Self {
        let mut table = Self::new();
        for layer in weights.layers() {
            for matrix in [
                &layer.query,
                &layer.key,
                &layer.value,
                &layer.output,
                &layer.gate,
                &layer.up,
                &layer.down,
            ] {
                table.constant_with_rows::<RescaledRows, TaggedRow>(matrix);
            }
        }
        table.constant_with_rows::<RescaledRows, TaggedRow>(weights.classifier());
        table.constant_with_rows::<EmbeddingRows, List<Signed>>(weights.embedding_table());
        for position in 0..weights.shape().context() {
            table.constant::<List<Pair<Signed, Signed>>>(weights.rotary_row(position));
        }
        table.constant::<Powers>(weights.powers());
        table.constant::<Gates>(weights.gates());
        table
    }

    /// The table of every constant a float model's pass on the library's
    /// components holds.
    #[must_use]
    pub fn float_llama(held: &'a HeldFloatModel<'_>) -> Self {
        let mut table = Self::new();
        for layer in held.layers() {
            table.constant::<List<Float32>>(&layer.attention_norm);
            table.constant::<List<Float32>>(&layer.feed_forward_norm);
            for matrix in [
                &layer.query,
                &layer.key,
                &layer.value,
                &layer.output,
                &layer.gate,
                &layer.up,
                &layer.down,
            ] {
                table.constant_with_rows::<List<List<Float32>>, List<Float32>>(matrix);
            }
        }
        table.constant::<List<Float32>>(held.final_norm());
        table.constant_with_rows::<List<List<Float32>>, List<Float32>>(held.classifier());
        for turns in held.turns() {
            table.constant::<List<Pair<Float32, Float32>>>(turns);
        }
        table
    }

    /// Whether a constant is held as `name`.
    #[must_use]
    pub fn holds(&self, name: &HeldName) -> bool {
        self.builders.contains_key(name)
    }

    /// The term of row `row` of the constant held as `name`, built in
    /// `store`.
    ///
    /// # Errors
    ///
    /// Fails if no constant has the name, or it is not held by rows, or
    /// has no such row.
    pub fn row_term(
        &self,
        name: &HeldName,
        row: usize,
        store: &mut TermStore,
    ) -> Result<TermId, HeldError> {
        if !self.builders.contains_key(name) {
            return Err(HeldError::Unknown { name: name.clone() });
        }
        let no_row = || HeldError::NoRow { name: name.clone(), row };
        let rows = self.rows.get(name).ok_or_else(no_row)?;
        rows(row, store).ok_or_else(no_row)
    }

    /// The term of the constant held as `name`, built in `store`.
    ///
    /// # Errors
    ///
    /// Fails if no constant has the name, or its builder refuses.
    pub fn term(&self, name: &HeldName, store: &mut TermStore) -> Result<TermId, HeldError> {
        let builder =
            self.builders.get(name).ok_or_else(|| HeldError::Unknown { name: name.clone() })?;
        builder(store).map_err(|reason| HeldError::Build { name: name.clone(), reason })
    }
}
