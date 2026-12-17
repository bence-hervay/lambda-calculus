//! A run of a model the layers show: what it runs, how its window and page
//! are drawn, and the regions of its term.

use std::path::PathBuf;

use lambda_library::components::display::interleaved::Cycles;
use lambda_term::option::named_option;

/// A run of a model the layers can show: the window loop that shows its
/// text on a page, staged in lambda-emulate and journaled, made once
/// before the film is drawn.
#[derive(Clone, PartialEq, Debug)]
pub struct RunSpec {
    /// Its name.
    pub name: String,
    /// The checkpoint, in llama2.c's format.
    pub model: PathBuf,
    /// The tokenizer, in llama2.c's format.
    pub tokenizer: PathBuf,
    /// The text before what it writes.
    pub prompt: String,
    /// The most tokens it writes.
    pub tokens: u64,
    /// The window it runs in.
    pub window: RunWindow,
    /// The cells of the page it writes on.
    pub page: PageCells,
    /// The cycles across a pixel of the display its page is drawn on,
    /// `S`: more make the display's pixels larger in its term, and the
    /// term larger.
    pub cycles: Cycles,
    /// What the run reduces, computes natively or descends into, as
    /// lambda-emulate reads a policy. The term of the run is the same
    /// whatever it says; the policy says how finely the run is journaled.
    pub policy: String,
    /// How it picks a token: drawn, or the first greatest score if none.
    pub drawing: Option<RunDrawing>,
}

/// The rolling window of a run: its positions, and those it keeps when it
/// rolls.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RunWindow {
    /// Its positions.
    pub width: u64,
    /// The positions kept, fewer than the width and more than none.
    pub keep: u64,
}

/// The cells of a page of text.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PageCells {
    /// Across.
    pub columns: u32,
    /// Down.
    pub rows: u32,
}

/// A run's token drawn from its scores.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct RunDrawing {
    /// The temperature, more than none.
    pub temperature: f64,
    /// The generator's first state.
    pub seed: u64,
}

/// The number of a run in its storyboard.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RunIndex(pub usize);

/// What a layer shows of a run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RunView {
    /// The term of the whole run, reduced: every application the run
    /// made, bound one after another, the model's weights among them.
    Term,
    /// The page the run shows, drawn from its term.
    Page,
}

/// A region of a run's term, found in it by its structure: a part of the
/// model it binds, or an application of one kind of component.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RunRegion {
    /// The model's embedding of the tokens.
    Embedding,
    /// The matrices of each layer's attention: queries, keys, values and
    /// output.
    Attention,
    /// The matrices of each layer's feed-forward network.
    Mlp,
    /// The model's classifier.
    Classifier,
    /// The model's tables: of powers, of gates, of angles, and its sizes.
    Tables,
    /// An application of the model's step, its cache with it.
    Step,
    /// An application that samples a token from the logits.
    Sampling,
    /// An application of the loop that moves the window of tokens.
    Loop,
    /// An application that encodes text or decodes a token.
    Tokens,
    /// An application that writes text on the page.
    Page,
}

named_option! {
    RunRegion: "region of a run" {
        Embedding => "embedding",
        Attention => "attention",
        Mlp => "mlp",
        Classifier => "classifier",
        Tables => "tables",
        Step => "step",
        Sampling => "sampling",
        Loop => "loop",
        Tokens => "tokens",
        Page => "page",
    }
}
