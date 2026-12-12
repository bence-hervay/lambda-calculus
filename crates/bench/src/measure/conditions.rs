//! What else was true while the measurements were taken.

use std::fmt;

use super::MeasureOptions;

/// How the benchmark itself was compiled.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Profile {
    /// With optimisations: the only build whose times mean anything.
    Release,
    /// With debug assertions: good for checking that workloads run.
    Debug,
}

impl Profile {
    /// Both profiles.
    pub const ALL: [Self; 2] = [Self::Release, Self::Debug];

    /// The profile this crate was compiled with.
    #[must_use]
    pub const fn current() -> Self {
        if cfg!(debug_assertions) { Self::Debug } else { Self::Release }
    }

    /// A stable, machine-readable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Release => "release",
            Self::Debug => "debug",
        }
    }
}

impl fmt::Display for Profile {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// The system's load averages: the mean number of threads running or
/// waiting to run, over the last one, five and fifteen minutes. On an idle
/// machine a benchmark on one core adds one.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct LoadAverage {
    /// Over the last minute.
    pub one_minute: f64,
    /// Over the last five minutes.
    pub five_minutes: f64,
    /// Over the last fifteen minutes.
    pub fifteen_minutes: f64,
}

impl LoadAverage {
    /// The load right now, where the system says: this reads
    /// `/proc/loadavg`, which only Linux has.
    #[must_use]
    pub fn now() -> Option<Self> {
        Self::parse(&std::fs::read_to_string("/proc/loadavg").ok()?)
    }

    /// Reads the three averages a `loadavg` line starts with.
    fn parse(text: &str) -> Option<Self> {
        let mut fields = text.split_ascii_whitespace().map(str::parse::<f64>);
        let one_minute = fields.next()?.ok()?;
        let five_minutes = fields.next()?.ok()?;
        let fifteen_minutes = fields.next()?.ok()?;
        let all = [one_minute, five_minutes, fifteen_minutes];
        all.iter().all(|load| load.is_finite() && *load >= 0.0).then_some(Self {
            one_minute,
            five_minutes,
            fifteen_minutes,
        })
    }
}

impl fmt::Display for LoadAverage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { one_minute, five_minutes, fifteen_minutes } = self;
        write!(formatter, "{one_minute:.2} {five_minutes:.2} {fifteen_minutes:.2}")
    }
}

/// The conditions of a measurement: what a reader needs to know to judge
/// the times, and to repeat them.
#[derive(Clone, PartialEq, Debug)]
pub struct Conditions {
    /// How the benchmark was compiled.
    pub profile: Profile,
    /// How the workloads were measured.
    pub options: MeasureOptions,
    /// The processor's model name, where the system says.
    pub processor: Option<String>,
    /// How many threads the machine can run at once, whether or not this
    /// process may use them all. The benchmark uses one.
    pub logical_processors: Option<usize>,
    /// The load when the measurements began.
    pub load_before: Option<LoadAverage>,
    /// The load when they ended. `None` until they have.
    pub load_after: Option<LoadAverage>,
}

impl Conditions {
    /// The conditions as measurements with `options` begin.
    #[must_use]
    pub fn observe(options: MeasureOptions) -> Self {
        let description = std::fs::read_to_string("/proc/cpuinfo").ok();
        let description = description.as_deref();
        Self {
            profile: Profile::current(),
            options,
            processor: description.and_then(parse_processor),
            // Failing that, the processors this process may use.
            logical_processors: description
                .and_then(parse_logical_processors)
                .or_else(|| std::thread::available_parallelism().ok().map(usize::from)),
            load_before: LoadAverage::now(),
            load_after: None,
        }
    }

    /// The conditions with the load as the measurements end.
    #[must_use]
    pub fn finished(self) -> Self {
        Self { load_after: LoadAverage::now(), ..self }
    }
}

/// The model name of the first processor in the text of `/proc/cpuinfo`.
fn parse_processor(text: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        (key.trim() == "model name" && !value.trim().is_empty()).then(|| value.trim().to_owned())
    })
}

/// The number of processors the text of `/proc/cpuinfo` describes, if any.
fn parse_logical_processors(text: &str) -> Option<usize> {
    let described =
        |line: &&str| line.split_once(':').is_some_and(|(key, _)| key.trim() == "processor");
    Some(text.lines().filter(described).count()).filter(|&count| count > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_load_line_starts_with_the_three_averages() {
        let load = LoadAverage::parse("1.33 1.09 1.27 1/389 3989392\n").unwrap();
        assert_eq!(
            load,
            LoadAverage { one_minute: 1.33, five_minutes: 1.09, fifteen_minutes: 1.27 }
        );
        assert_eq!(load.to_string(), "1.33 1.09 1.27");
    }

    #[test]
    fn a_malformed_load_line_is_no_answer() {
        for text in ["", "1.0 2.0", "one two three", "1.0 -2.0 3.0", "1.0 NaN 3.0", "inf 1 1"] {
            assert_eq!(LoadAverage::parse(text), None, "{text:?}");
        }
    }

    #[test]
    fn the_processor_is_the_first_model_name() {
        let text = "processor\t: 0\nmodel name\t: Some Processor @ 2.10GHz\nmodel name\t: Other\n";
        assert_eq!(parse_processor(text).as_deref(), Some("Some Processor @ 2.10GHz"));
        assert_eq!(parse_processor("processor : 0\nmodel name :\n"), None);
        assert_eq!(parse_processor(""), None);
    }

    #[test]
    fn every_processor_has_a_paragraph_of_its_own() {
        let text = "processor	: 0
model name	: Some

processor	: 1
model name	: Some
";
        assert_eq!(parse_logical_processors(text), Some(2));
        assert_eq!(
            parse_logical_processors(
                "model name : Some
"
            ),
            None
        );
        assert_eq!(parse_logical_processors(""), None);
    }

    #[test]
    fn the_conditions_record_the_options_and_the_build() {
        let options = MeasureOptions::quick();
        let conditions = Conditions::observe(options);
        assert_eq!(conditions.options, options);
        assert_eq!(conditions.profile, Profile::current());
        assert_eq!(conditions.load_after, None);
        let finished = conditions.clone().finished();
        assert_eq!(finished.load_after.is_some(), conditions.load_before.is_some());
        assert_eq!(Profile::Release.to_string(), "release");
        assert_ne!(Profile::ALL[0].name(), Profile::ALL[1].name());
    }
}
