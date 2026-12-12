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

use lambda_library::StandardLibrary;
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
    let columns = match argument {
        None => CostColumns::Machine,
        Some(name) => match name.parse() {
            Ok(columns) => columns,
            Err(error) => {
                eprintln!("{error} (or `closed-forms`)");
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
