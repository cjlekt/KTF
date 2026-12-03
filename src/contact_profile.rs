use std::{cell::RefCell, collections::BTreeMap, time::Instant};

use glam::Vec3;

#[derive(Default)]
pub(crate) struct Trace {
    pub ms: BTreeMap<&'static str, f64>,
    pub snapshots: BTreeMap<&'static str, Vec<Vec3>>,
    capture: bool,
}

thread_local! {
    static ACTIVE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(crate) fn begin(capture: bool) {
    ACTIVE.with_borrow_mut(|slot| {
        *slot = Some(Trace {
            capture,
            ..Trace::default()
        })
    });
}

pub(crate) fn finish() -> Trace {
    ACTIVE.with_borrow_mut(Option::take).unwrap()
}

pub(crate) fn snapshot(name: &'static str, points: &[Vec3]) {
    ACTIVE.with_borrow_mut(|slot| {
        if let Some(trace) = slot.as_mut().filter(|trace| trace.capture) {
            trace.snapshots.insert(name, points.to_vec());
        }
    });
}

pub(crate) struct Timer(&'static str, Option<Instant>);

pub(crate) fn stage(name: &'static str) -> Timer {
    Timer(
        name,
        ACTIVE.with_borrow(|slot| slot.is_some().then(Instant::now)),
    )
}

impl Drop for Timer {
    fn drop(&mut self) {
        if let Some(started) = self.1 {
            let ms = started.elapsed().as_secs_f64() * 1000.0;
            ACTIVE.with_borrow_mut(|slot| {
                if let Some(trace) = slot {
                    *trace.ms.entry(self.0).or_default() += ms;
                }
            });
        }
    }
}
