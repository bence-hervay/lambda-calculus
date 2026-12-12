//! How the command is used.

use std::io::{self, Write};

use super::arguments::{OPTIONS, format_names};
use crate::workload::Family;

/// Writes the usage text.
pub(super) fn write(writer: &mut impl Write) -> io::Result<()> {
    writeln!(writer, "Measures how fast the reduction engines run a set of checked workloads.")?;
    writeln!(writer)?;
    writeln!(writer, "Usage: lambda-bench [options]")?;
    writeln!(writer)?;
    writeln!(writer, "Options:")?;
    let width =
        OPTIONS.iter().map(|(option, takes, _)| option.len() + 1 + takes.len()).fold(0, usize::max);
    for (option, takes, does) in OPTIONS {
        let left = format!("{option} {takes}");
        writeln!(writer, "  {left:<width$}  {does}")?;
    }
    writeln!(writer)?;
    writeln!(writer, "Formats: {}.", format_names())?;
    let families: Vec<&str> = Family::ALL.iter().map(|family| family.name()).collect();
    writeln!(writer, "Families of workloads: {}.", families.join(", "))?;
    writeln!(writer)?;
    writeln!(
        writer,
        "Build with --release, and run on a machine that is doing nothing else: the report\n\
         says how far the repetitions were apart, and a spread of more than a few percent\n\
         means the times were disturbed. Where the machine is shared, --quiet waits for\n\
         repetitions that were not. To see what a change did, write a JSON report before it\n\
         and one after it, and compare them with --before and --after. --reference sets the\n\
         machine beside John Tromp's nf, which is not part of this repository: give it the\n\
         path of a compiled one. The exit status is 0 if every workload gave the right\n\
         result (and nf the same normal forms), 1 if one did not, and 2 if the command\n\
         could not be carried out."
    )
}
