//! Prints the tables of measured costs that the documentation of
//! `lambda_library::cost` includes.
//!
//! What the machine does, which is regenerated when the machine changes:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table > crates/library/src/cost/table.md
//! ```
//!
//! What normal order does, which only a change to a definition can move:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table normal-order \
//!     > crates/library/src/cost/normal_order.md
//! ```
//!
//! The closed forms of the laws of growth, which are machine counts and
//! move with the machine as the first table does:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table closed-forms \
//!     > crates/library/src/cost/law/closed_forms.md
//! ```
//!
//! Where the beta-steps of a forward pass go, through the reversal model
//! and through a dense model of width 8, which the
//! documentation of `lambda_library::components::model::transformer`
//! includes and which moves with the machine:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table model-parts \
//!     > crates/library/src/components/model/transformer/parts.md
//! ```
//!
//! What the programs of the control family cost, natively and as terms,
//! which the documentation of `lambda_library::components::control`
//! includes and which moves with the machine and with the arithmetic:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table control-programs \
//!     > crates/library/src/components/control/costs.md
//! ```
//!
//! What writing text costs on an interleaved display and on a text
//! display, on the page of the stories model's film, which the
//! documentation of `lambda_library::components::display::interleaved`
//! includes and which moves with the machine:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table display-text \
//!     > crates/library/src/components/display/interleaved/costs.md
//! ```
//!
//! What a step of a Llama-style model costs with the cache of keys and
//! values, against the same position recomputed from the whole text, at
//! the sizes of two released models, which the documentation of
//! `lambda_library::components::model::llama` includes and which moves
//! with the machine and with the arithmetic:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table llama-cache \
//!     > crates/library/src/components/model/llama/recompute.md
//! ```

use lambda_library::StandardLibrary;
use lambda_library::components::control::ProgramCosts;
use lambda_library::components::display::interleaved::TextCosts;
use lambda_library::components::model::llama::RecomputeCosts;
use lambda_library::components::model::transformer::PassCosts;
use lambda_library::cost::law::ClosedForms;
use lambda_library::cost::{CostColumns, CostTable};

fn main() {
    let argument = std::env::args().nth(1);
    if argument.as_deref() == Some("closed-forms") {
        match ClosedForms::standard() {
            Ok(forms) => print!("{forms}"),
            Err(error) => {
                eprintln!("the closed forms could not be measured: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if argument.as_deref() == Some("model-parts") {
        match PassCosts::documentation() {
            Ok(tables) => print!("{tables}"),
            Err(error) => {
                eprintln!("the forward pass could not be measured: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if argument.as_deref() == Some("control-programs") {
        match ProgramCosts::standard() {
            Ok(costs) => print!("{costs}"),
            Err(error) => {
                eprintln!("the programs could not be measured: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if argument.as_deref() == Some("display-text") {
        match TextCosts::standard() {
            Ok(costs) => print!("{costs}"),
            Err(error) => {
                eprintln!("the appends could not be measured: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if argument.as_deref() == Some("llama-cache") {
        match RecomputeCosts::standard() {
            Ok(costs) => print!("{costs}"),
            Err(error) => {
                eprintln!("the steps could not be measured: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    let columns = match argument {
        None => CostColumns::Machine,
        Some(name) => match name.parse() {
            Ok(columns) => columns,
            Err(error) => {
                eprintln!(
                    "{error} (or `closed-forms`, `model-parts`, `control-programs`, \
                     `display-text` or `llama-cache`)"
                );
                std::process::exit(2);
            }
        },
    };
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    match CostTable::standard(&mut library, &components) {
        Ok(table) => print!("{}", table.documented(columns)),
        Err(error) => {
            eprintln!("the cost table could not be measured: {error}");
            std::process::exit(1);
        }
    }
}
