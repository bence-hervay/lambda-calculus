//! Choosing workloads by name.

use std::fmt;

use crate::workload::Workload;

/// A filter that selects no workload: most likely a misspelt name.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct NoMatch {
    /// The filter.
    pub filter: String,
    /// The names of the workloads there are.
    pub known: Vec<String>,
}

impl fmt::Display for NoMatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "no workload has `{}` in its name; the workloads are:", self.filter)?;
        for name in &self.known {
            write!(formatter, "\n  {name}")?;
        }
        Ok(())
    }
}

impl std::error::Error for NoMatch {}

/// The workloads whose name contains at least one of `filters`, in the
/// order they came in; all of them if there are no filters.
///
/// # Errors
///
/// Fails if one of the filters selects nothing, so that a misspelt name is
/// noticed rather than silently measured as nothing.
pub fn select(workloads: Vec<Workload>, filters: &[String]) -> Result<Vec<Workload>, NoMatch> {
    for filter in filters {
        if !workloads.iter().any(|workload| workload.name.contains(filter.as_str())) {
            return Err(NoMatch {
                filter: filter.clone(),
                known: workloads.into_iter().map(|workload| workload.name).collect(),
            });
        }
    }
    let selected = |workload: &Workload| {
        filters.is_empty() || filters.iter().any(|filter| workload.name.contains(filter.as_str()))
    };
    Ok(workloads.into_iter().filter(selected).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workload;

    fn names(filters: &[&str]) -> Result<Vec<String>, NoMatch> {
        let filters: Vec<String> = filters.iter().map(|&filter| filter.to_owned()).collect();
        let selected = select(workload::all(), &filters)?;
        Ok(selected.into_iter().map(|workload| workload.name).collect())
    }

    #[test]
    fn no_filter_selects_everything_in_order() {
        let all: Vec<String> = workload::all().into_iter().map(|workload| workload.name).collect();
        assert_eq!(names(&[]).unwrap(), all);
    }

    #[test]
    fn a_workload_is_selected_once_if_any_filter_fits() {
        assert_eq!(names(&["church/"]).unwrap(), ["church/fibonacci", "church/factorial"]);
        assert_eq!(
            names(&["scott/list", "church/", "fibonacci"]).unwrap(),
            [
                "church/fibonacci",
                "church/factorial",
                "scott/fibonacci",
                "scott/list-sum",
                "side-by-side/church-fibonacci/machine",
                "side-by-side/church-fibonacci/normal-order",
                "side-by-side/scott-fibonacci/machine",
                "side-by-side/scott-fibonacci/normal-order",
            ]
        );
    }

    #[test]
    fn a_filter_that_fits_nothing_is_an_error_that_lists_the_names() {
        let error = names(&["church/", "chruch"]).unwrap_err();
        assert_eq!(error.filter, "chruch");
        assert_eq!(error.known.len(), workload::all().len());
        let message = error.to_string();
        assert!(message.starts_with("no workload has `chruch` in its name"), "{message}");
        assert!(message.contains("\n  church/fibonacci\n"), "{message}");
    }
}
