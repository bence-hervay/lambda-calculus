//! A watch over a round: which case each test is on, and how many it has
//! done.
//!
//! A case has a budget, but two of the machine's operations, reading a
//! normal form back and decoding a snapshot, have no limit, and the budget
//! is only checked once they return. So a thread of its own looks at every
//! case in progress each few seconds and writes, on the standard error,
//! the recipe of one that has run for a minute and, every five minutes,
//! how many cases each test has done: a round that seems stuck says where
//! it is. Run the campaign with `--nocapture` to see it.

use std::collections::HashMap;
use std::sync::{Mutex, Once};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

/// How long a case runs before the watch reports it.
const LONG: Duration = Duration::from_secs(60);

/// How often the watch says how far the round has come.
const PROGRESS: Duration = Duration::from_secs(300);

/// A case in progress, by the thread that runs it.
struct Case {
    recipe: String,
    started: Instant,
    reported: bool,
}

/// What the watch sees: the case of each thread, and the cases each
/// thread's test has done.
#[derive(Default)]
struct Watched {
    cases: HashMap<ThreadId, Case>,
    done: HashMap<String, u64>,
}

static WATCHED: Mutex<Option<Watched>> = Mutex::new(None);

/// Marks the case of `recipe` as in progress on this thread until the
/// returned guard is dropped.
pub fn watch(recipe: &str) -> Watch {
    static WATCH: Once = Once::new();
    WATCH.call_once(|| {
        thread::Builder::new()
            .name("campaign watch".to_owned())
            .spawn(look)
            .expect("the watch starts");
    });
    let mut watched = WATCHED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let case = Case { recipe: recipe.to_owned(), started: Instant::now(), reported: false };
    watched.get_or_insert_with(Watched::default).cases.insert(thread::current().id(), case);
    Watch
}

/// A case in progress; dropping it marks the case done.
pub struct Watch;

impl Drop for Watch {
    fn drop(&mut self) {
        let mut watched = WATCHED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(watched) = watched.as_mut() {
            watched.cases.remove(&thread::current().id());
            let test = thread::current().name().unwrap_or("a test").to_owned();
            *watched.done.entry(test).or_default() += 1;
        }
    }
}

/// The watch's own loop.
fn look() {
    let start = Instant::now();
    let mut last_progress = Instant::now();
    loop {
        thread::sleep(Duration::from_secs(5));
        let mut watched = WATCHED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(watched) = watched.as_mut() else { continue };
        for case in watched.cases.values_mut() {
            if !case.reported && case.started.elapsed() >= LONG {
                case.reported = true;
                eprintln!("a case has run for a minute: {}", case.recipe);
            }
        }
        if last_progress.elapsed() >= PROGRESS {
            last_progress = Instant::now();
            for (test, done) in &watched.done {
                eprintln!("{test}: {done} cases in {:.0?}", start.elapsed());
            }
        }
    }
}
