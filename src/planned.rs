//! The roadmap as code (feature `planned`): every feature gaitkeeper plans, with the API it
//! will have, in the module where it will live. The functions exist so the API can be read,
//! reviewed and compiled against now; calling one panics until it is implemented. As each
//! lands, its panic is replaced by the real thing and it leaves this feature.
//!
//! The plan and its order: `docs/book/src/ch13-roadmap.md`.

/// Panic: `what` is planned but not implemented yet.
#[track_caller]
pub(crate) fn not_yet(what: &str) -> ! {
    panic!(
        "gaitkeeper: {what} is planned but not implemented yet \
         (see the roadmap, docs/book/src/ch13-roadmap.md)"
    )
}

#[cfg(test)]
mod tests {
    #[test]
    #[should_panic(expected = "Model::add_cable is planned but not implemented yet")]
    fn a_planned_call_says_so() {
        let mut model = crate::Model::new(0.002);
        model.add_cable("rope", crate::WORLD, Default::default());
    }
}
