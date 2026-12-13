//! Running the command in-process and looking at what it did.

use std::path::{Path, PathBuf};

use lambda_cli::ExitStatus;
use lambda_reduce::MachineMetrics;

/// What a run of the command left behind.
pub struct Finished {
    pub status: ExitStatus,
    pub output: Vec<u8>,
    pub error: String,
}

/// Runs `lambda` with the given arguments and nothing on standard input.
pub fn lambda(arguments: &[&str]) -> Finished {
    lambda_reading(arguments, b"")
}

/// Runs `lambda` with the given arguments and `input` on standard input.
pub fn lambda_reading(arguments: &[&str], input: &[u8]) -> Finished {
    let mut input = input;
    let mut output = Vec::new();
    let mut error = Vec::new();
    let status = lambda_cli::run(
        ["lambda"].into_iter().chain(arguments.iter().copied()),
        &mut input,
        &mut output,
        &mut error,
    );
    Finished { status, output, error: String::from_utf8(error).expect("messages are UTF-8") }
}

impl Finished {
    /// The output as text.
    pub fn text(&self) -> &str {
        std::str::from_utf8(&self.output).expect("the output is UTF-8")
    }

    /// The output of a run that succeeded and had nothing else to say.
    pub fn succeeded(self) -> String {
        assert_eq!(self.status, ExitStatus::Success, "{}", self.error);
        assert_eq!(self.error, "", "a run that succeeds says nothing on the error stream");
        String::from_utf8(self.output).expect("the output is UTF-8")
    }

    /// The message of a run that ended with `status` and wrote no output.
    pub fn failed(self, status: ExitStatus) -> String {
        assert_eq!(self.status, status, "{}", self.error);
        assert_eq!(self.text(), "", "a run that fails writes no output");
        self.error
    }
}

/// The output of a run that succeeds.
pub fn output(arguments: &[&str]) -> String {
    lambda(arguments).succeeded()
}

/// The message of a run whose input is refused.
pub fn refusal(arguments: &[&str]) -> String {
    lambda(arguments).failed(ExitStatus::Refused)
}

/// The message of a run whose command line is wrong.
pub fn usage_error(arguments: &[&str]) -> String {
    lambda(arguments).failed(ExitStatus::Usage)
}

/// `report` with the count on every `peak heap objects` line replaced by
/// `…`.
///
/// How many objects the machine's heap held at its fullest is the
/// machine's own figure: `lambda-reduce` measures it and pins it. The
/// command reports it, and the tests here pin the report around it.
pub fn without_peak_heap(report: &str) -> String {
    const LABEL: &str = "peak heap objects  ";
    report
        .lines()
        .map(|line| match line.split_once(LABEL) {
            Some((before, count)) => {
                assert!(count.parse::<u64>().is_ok(), "a count follows the label: {line}");
                format!("{before}{LABEL}…\n")
            }
            None => format!("{line}\n"),
        })
        .collect()
}

/// The lines of a run as a term after its outcome, as the command
/// writes them, with the count of peak heap objects as
/// [`without_peak_heap`] leaves it.
pub fn machine_lines(metrics: MachineMetrics) -> String {
    format!(
        "  beta steps         {}\n  instructions       {}\n  thunks created     {}\n  \
         thunks forced      {}\n  read back steps    {}\n  collections        {}\n  \
         peak survivors     {}\n  peak heap objects  …\n",
        metrics.beta_steps,
        metrics.instructions,
        metrics.thunks_created,
        metrics.thunks_forced,
        metrics.read_back_steps,
        metrics.collections,
        metrics.peak_survivors,
    )
}

/// A directory of its own for one test, under the target directory of the
/// build and empty when the test starts.
pub struct Scratch {
    directory: PathBuf,
}

impl Scratch {
    /// The directory for the test called `name`.
    pub fn new(name: &str) -> Self {
        let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("commands").join(name);
        if directory.exists() {
            std::fs::remove_dir_all(&directory).expect("an old scratch directory can be removed");
        }
        std::fs::create_dir_all(&directory).expect("a scratch directory can be created");
        Self { directory }
    }

    /// The path of `name` inside the directory, as an argument.
    pub fn path(&self, name: &str) -> String {
        self.directory.join(name).to_str().expect("the target directory is Unicode").to_owned()
    }

    /// The names of the files in `name` inside the directory, sorted.
    pub fn files(&self, name: &str) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(self.directory.join(name))
            .expect("the directory exists")
            .map(|entry| entry.expect("the directory is readable").file_name())
            .map(|name| name.into_string().expect("file names are Unicode"))
            .collect();
        names.sort();
        names
    }

    /// The bytes of the file `name` inside the directory.
    pub fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.directory.join(name)).expect("the file was written")
    }

    /// Writes the file `name` inside the directory and returns its path.
    pub fn write(&self, name: &str, bytes: &[u8]) -> String {
        std::fs::write(self.directory.join(name), bytes).expect("the file can be written");
        self.path(name)
    }
}
