//! The journal as a table, one entry a line, for reading or plotting.

use std::io::{self, Write};

use super::Journal;

impl Journal {
    /// Writes every entry onto `writer` as a line of tab-separated
    /// columns, under a line that names them: its index, its component,
    /// its stage, the index of the application that encloses it (`-` for
    /// none) and the beta-steps it took in the run (`-` if it was not
    /// reduced).
    ///
    /// # Errors
    ///
    /// What `writer` fails with.
    pub fn write_list(&self, writer: &mut impl Write) -> io::Result<()> {
        writeln!(writer, "entry\tcomponent\tstage\tparent\tbeta-steps")?;
        for (index, entry) in self.entries().iter().enumerate() {
            let name = self.component(entry.component).name;
            write!(writer, "{index}\t{name}\t{}\t", entry.stage)?;
            match entry.parent {
                Some(parent) => write!(writer, "{}\t", parent.index())?,
                None => write!(writer, "-\t")?,
            }
            match entry.cost_in_run {
                Some(cost) => writeln!(writer, "{}", cost.beta_steps)?,
                None => writeln!(writer, "-")?,
            }
        }
        Ok(())
    }
}
