//! The journal of a run in a rolling window whose tokens are drawn from a
//! seed: the model's log is held by its name and its length, so that the
//! journal grows by what a step adds and not by the whole cache, and a
//! step and a draw from after a roll are rebuilt from it and reduced to
//! their recorded results. A run that shows its text records every
//! token's decoding and append, which are rebuilt and reduced in turn.

use std::convert::Infallible;
use std::rc::Rc;

use lambda_emulate::run::journal::{Argument, Checked, EntryIndex, HeldTable, Journal, Unpacker};
use lambda_library::components::control::generate::{
    GenerateWindowDrawn, GenerateWindowShown, HeldShow, Sink,
};
use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::model::llama::components::Sample;
use lambda_library::components::model::llama::{
    EmbeddingTable, LayerWeights, LlamaGeneration, LlamaModel, ModelWeights, Multiplier, Shape,
    Sizes, Step, WeightMatrix, Widths,
};
use lambda_library::components::text::token::{self, Entry, Rank, Shortcut, Start, Vocabulary};
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::encoding::Encoding;
use lambda_library::evaluation::{
    Application, Built, Component, ComponentIdentity, Evaluator, Held, HeldName, HeldTerm,
    Observer, Output, Passed, Stage, Staged,
};
use lambda_library::number::Natural;
use lambda_library::typed::{Byte, List};
use lambda_library::{Integer, StandardLibrary, TokenId};
use lambda_reduce::{Fuel, MachineOptions};
use lambda_syntax::blc::{self, BitLimit};
use lambda_term::TermStore;

/// Two blocks of width eight, two heads with a key-value head each, a
/// vocabulary of twelve tokens and a context of sixteen positions, its
/// weights of four bits drawn from a fixed seed, every row rescaled by a
/// multiplier of eight bits and a shift of ten.
fn model() -> ModelWeights {
    let sizes = Sizes {
        width: 8,
        hidden: 8,
        layers: 2,
        heads: 2,
        key_value_heads: 2,
        vocabulary: 12,
        context: 16,
    };
    let shape = Shape::new(sizes).expect("sizes that divide each other");
    let mut generator = 0x2026_u64;
    let mut draw = |range: u64| -> i64 {
        generator = generator
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let drawn = (generator >> 33) % (2 * range + 1);
        i64::try_from(drawn).expect("small") - i64::try_from(range).expect("small")
    };
    let mut matrix = |rows: usize, columns: usize| {
        let weights =
            (0..rows).map(|_| (0..columns).map(|_| Integer::from(draw(7))).collect()).collect();
        let multipliers = (0..rows)
            .map(|_| Multiplier {
                multiplier: Natural::from(draw(127).unsigned_abs() + 1),
                shift: 10,
            })
            .collect();
        WeightMatrix::new(weights, multipliers).expect("rows of one length, a multiplier each")
    };
    let (width, hidden, key_value) = (shape.width(), shape.hidden(), shape.key_value_width());
    let layers = (0..shape.layers())
        .map(|_| LayerWeights {
            query: matrix(width, width),
            key: matrix(key_value, width),
            value: matrix(key_value, width),
            output: matrix(width, width),
            gate: matrix(hidden, width),
            up: matrix(hidden, width),
            down: matrix(width, hidden),
        })
        .collect();
    let classifier = matrix(shape.vocabulary(), width);
    let rows: Vec<Vec<Integer>> = (0..shape.vocabulary())
        .map(|_| (0..width).map(|_| Integer::from(draw(2_047))).collect())
        .collect();
    let embedding = EmbeddingTable::new(&rows);
    let epsilon = Natural::from(10_u64);
    ModelWeights::new(shape, Widths::DEFAULT, embedding, layers, classifier, epsilon, 10_000.0)
        .expect("weights that fit")
}

/// A journal, and the bits of values that recording every step added to
/// it, in order.
struct Measured {
    journal: Journal,
    before: u64,
    added: Vec<u64>,
}

impl Observer for Measured {
    fn entered<C: Component>(&mut self, application: &Application, arguments: &Passed<'_, C>) {
        if C::NAME == Step::NAME {
            self.before = self.journal.size().value_bits;
        }
        self.journal.entered::<C>(application, arguments);
    }

    fn finished<C: Component>(&mut self, application: &Application, output: &Output<C>) {
        self.journal.finished::<C>(application, output);
        if C::NAME == Step::NAME {
            self.added.push(self.journal.size().value_bits - self.before);
        }
    }
}

#[test]
fn a_run_in_a_window_journals_what_a_step_adds_and_rebuilds_a_step_after_a_roll() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = Rc::new(model());
    let store = library.store_mut();
    let model = LlamaModel::hold(HeldName::new("model"), Rc::clone(&weights), store);
    let options = TableOptions { temperature: 4.0, ..TableOptions::DEFAULT };
    let table = SamplingTable::exponential(options, LengthLimit::DEFAULT).expect("a table");
    let table = Sample::hold(HeldName::new("sampling"), table, store, DEFAULT_NODE_LIMIT)
        .expect("a table within the limit");
    // Sixteen positions that keep four: after the first window, a roll
    // every twelve tokens.
    let width = 16;
    let (seed, count, end) = (Natural::from(2_026_u64), Natural::from(40_u64), None);
    let size = (Natural::from(width as u64), Natural::from(4_u64));
    let prompt: Vec<TokenId> = [1, 5].map(TokenId::new).into();
    let policy = |component: &ComponentIdentity| match component.name {
        "model_llama_drawn" => Stage::Descend,
        "generate_window_place" | "generate_window_next" => Stage::Reduce,
        _ => Stage::Native,
    };
    let journal = Journal::new(BitLimit::DEFAULT);
    let observer = Measured { journal, before: 0, added: Vec::new() };
    let mut staged = Staged::with_observer(&mut library, policy, observer, Fuel::UNLIMITED);
    let arguments = (&model, &table, &seed, &count, &end, &size, &prompt);
    let tokens = staged.apply::<GenerateWindowDrawn<LlamaGeneration>>(arguments).expect("drawn");
    assert_eq!(tokens.len(), 40);
    let Measured { mut journal, added, .. } = staged.into_observer();
    let named = |journal: &Journal, entry: EntryIndex| {
        journal.component(journal.entry(entry).component).name
    };

    // Every step is passed the log as a kept list, by its name and its
    // length; the log is emptied at every roll.
    let steps: Vec<(EntryIndex, usize)> = (0..journal.len())
        .map(EntryIndex::new)
        .filter(|&entry| named(&journal, entry) == Step::NAME)
        .map(|entry| match journal.arguments(journal.entry(entry))[1] {
            Argument::Kept { length, .. } => (entry, length as usize),
            other => panic!("the log is passed as {other:?}, not kept"),
        })
        .collect();
    assert_eq!(steps.len(), added.len());
    let rolls = steps.iter().filter(|&&(_, length)| length == 0).count() - 1;
    assert_eq!(rolls, 3);

    // What a step adds to the journal does not grow with the log: at the
    // end of a window no more than at its start, though the log there
    // takes several times as much.
    let most = |lengths: std::ops::RangeInclusive<usize>| {
        let at = steps.iter().zip(&added).filter(|((_, length), _)| lengths.contains(length));
        at.map(|(_, &bits)| bits).max().expect("steps at those lengths")
    };
    let (early, late) = (most(0..=1), most(width - 2..=width - 1));
    assert!(
        late * 4 <= early * 5,
        "a step adds {late} bits at the end of a window, {early} at its start"
    );
    let (last, longest) = *steps.iter().max_by_key(|(_, length)| *length).expect("steps");
    let Argument::Kept { list, .. } = journal.arguments(journal.entry(last))[1] else {
        unreachable!("the log is kept")
    };
    let mut store = TermStore::new();
    let log: u64 = journal.kept(list).1[..longest]
        .iter()
        .map(|&value| {
            let term = journal.value(value).term(&mut store);
            blc::encoded_length(&store, term)
        })
        .sum();
    assert!(log >= 4 * late, "the log of {longest} positions takes {log} bits, a step adds {late}");

    // The last step and the last draw, after the third roll, rebuilt from
    // the journal alone and reduced as their terms, reach the results the
    // run recorded; so do the window's pieces, which the run reduced.
    let mut held = HeldTable::new();
    held.built(&model, |weights: &Rc<ModelWeights>, store: &mut TermStore| {
        Ok::<_, Infallible>(LlamaModel::term(weights, store).term())
    });
    held.sampling(&table, DEFAULT_NODE_LIMIT);
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    let draw = (0..journal.len())
        .rev()
        .map(EntryIndex::new)
        .find(|&entry| named(&journal, entry) == Sample::NAME)
        .expect("draws");
    let (step, _) = *steps.last().expect("steps");
    for entry in [step, draw] {
        let checked = unpacker.check(&mut journal, &library, &held, entry, Fuel::UNLIMITED);
        assert!(matches!(checked, Ok(Checked::Agrees(_))), "{checked:?}");
    }
    for index in 0..journal.len() {
        let entry = EntryIndex::new(index);
        if journal.entry(entry).cost_in_run.is_some() {
            let checked = unpacker.check(&mut journal, &library, &held, entry, Fuel::UNLIMITED);
            assert!(matches!(checked, Ok(Checked::Agrees(_))), "entry {index}: {checked:?}");
        }
    }
}

/// The append of a sink of bytes that shows what it holds between the
/// pieces.
struct Separated;

impl Component for Separated {
    const NAME: &'static str = "journal_append";
    type Arguments = (Built<Vec<u8>, List<Byte>>, List<Byte>, List<Byte>);
    type Result = List<Byte>;

    fn native<E: Evaluator>(
        _: &mut E,
        (separator, text, bytes): Passed<'_, Self>,
    ) -> Result<Vec<u8>, E::Error> {
        Ok([text.as_slice(), separator.value(), bytes].concat())
    }
}

/// The sink of [`Separated`].
struct Bytes;

impl Sink for Bytes {
    type Value = Vec<u8>;
    type Held = List<Byte>;
    type State = List<Byte>;
    type Append = Separated;
}

#[test]
fn a_shown_run_journals_every_append_and_rebuilds_one_after_a_roll() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    library
        .define(Separated::NAME, "λseparator text bytes. append text (append separator bytes)")
        .expect("a new name");
    let weights = Rc::new(model());
    let store = library.store_mut();
    let model = LlamaModel::hold(HeldName::new("model"), Rc::clone(&weights), store);
    // A letter a token.
    let entries = (b'a'..b'a' + 12)
        .map(|byte| Entry::Text { bytes: vec![byte], rank: Rank::new(u32::from(byte)) })
        .collect();
    let vocabulary =
        Vocabulary::new(entries, Start::KnownBytes, Shortcut::Never).expect("a vocabulary");
    let vocabulary =
        token::hold(HeldName::new("vocabulary"), Rc::new(vocabulary), store, DEFAULT_NODE_LIMIT)
            .expect("a small vocabulary");
    let separator = b"/".to_vec();
    let term = <List<Byte>>::encode(&separator, store);
    let sink = HeldTerm::new(Held::new(HeldName::new("separator"), separator), term, store);
    let show = HeldShow::<Bytes>::new(HeldName::new("show"), vocabulary, sink, &mut library);
    // Six positions that keep two: a roll every four tokens.
    let (count, end) = (Natural::from(12_u64), None);
    let size = (Natural::from(6_u64), Natural::from(2_u64));
    let prompt: Vec<TokenId> = [1, 5].map(TokenId::new).into();
    let policy = |component: &ComponentIdentity| match component.name {
        "model_llama_shown" => Stage::Descend,
        "generate_window_place" | "generate_window_next" => Stage::Reduce,
        _ => Stage::Native,
    };
    let journal = Journal::new(BitLimit::DEFAULT);
    let mut staged = Staged::with_observer(&mut library, policy, journal, Fuel::UNLIMITED);
    let first = b"bf".to_vec();
    let arguments = (&model, &show, &first, &count, &end, &size, &prompt);
    let (tokens, shown) =
        staged.apply::<GenerateWindowShown<LlamaGeneration, Bytes>>(arguments).expect("shown");
    let mut journal = staged.into_observer();
    assert_eq!(tokens.len(), 12);
    let letters = tokens.iter().map(|token| [b'/', b'a' + token.get() as u8]);
    assert_eq!(shown, [first, letters.flatten().collect()].concat());

    // A decoding and an append a token, in order, the last after the
    // third roll; rebuilt from the journal and reduced, each reaches the
    // result the run recorded.
    let named = |journal: &Journal, entry: EntryIndex| {
        journal.component(journal.entry(entry).component).name
    };
    let entries = |name: &str| -> Vec<EntryIndex> {
        (0..journal.len())
            .map(EntryIndex::new)
            .filter(|&entry| named(&journal, entry) == name)
            .collect()
    };
    let (decodings, appends) = (entries("token_decode"), entries(Separated::NAME));
    assert_eq!((decodings.len(), appends.len()), (12, 12));
    let mut held = HeldTable::new();
    held.built(&model, |weights: &Rc<ModelWeights>, store: &mut TermStore| {
        Ok::<_, Infallible>(LlamaModel::term(weights, store).term())
    });
    held.vocabulary(show.vocabulary(), DEFAULT_NODE_LIMIT);
    held.built(show.held(), |separator: &Vec<u8>, store: &mut TermStore| {
        Ok::<_, Infallible>(<List<Byte>>::encode(separator, store).term())
    });
    held.built(show.show(), |(): &(), store: &mut TermStore| {
        Ok::<_, Infallible>(show.term_in(&library, store))
    });
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    for &entry in [decodings.last(), appends.first(), appends.last()].into_iter().flatten() {
        let checked = unpacker.check(&mut journal, &library, &held, entry, Fuel::UNLIMITED);
        assert!(matches!(checked, Ok(Checked::Agrees(_))), "{checked:?}");
    }
    for index in 0..journal.len() {
        let entry = EntryIndex::new(index);
        if journal.entry(entry).cost_in_run.is_some() {
            let checked = unpacker.check(&mut journal, &library, &held, entry, Fuel::UNLIMITED);
            assert!(matches!(checked, Ok(Checked::Agrees(_))), "entry {index}: {checked:?}");
        }
    }
}
