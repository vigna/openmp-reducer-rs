/*
 * SPDX-FileCopyrightText: 2025 Tommaso Fontana
 * SPDX-FileCopyrightText: 2025 Sebastiano Vigna
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

use openmp_reducer::Reducer;
use rayon::prelude::*;
use std::cell::Cell;
use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};

#[test]
fn test_share_and_reduce() {
    let reducer = Reducer::new(3, |global, local| *global += *local);
    {
        let mut shared0 = reducer.share();
        let mut shared1 = shared0.clone();

        *shared0.as_mut() = 5;
        *shared1.as_mut() = 10;
    }

    assert_eq!(reducer.get(), 18);
}

#[test]
fn test_get() {
    let reducer = Reducer::new(3, |global, local| *global += *local);
    {
        let mut shared = reducer.share();
        *shared.as_mut() = 5;
        assert_eq!(*shared.as_ref(), 5);
    }
    assert_eq!(reducer.get(), 8);
}

#[test]
fn test_two_types() {
    let reducer = Reducer::<i64, i32>::new(3, |global, local| *global += i64::from(*local));
    {
        let mut shared = reducer.share();
        *shared.as_mut() = 5;
        assert_eq!(*shared.as_ref(), 5);
    }
    assert_eq!(reducer.get(), 8);
}

#[test]
fn test_non_copy() {
    let reducer = Reducer::<BTreeSet<usize>, Vec<usize>>::new(BTreeSet::new(), |global, local| {
        global.extend(local);
    });
    (0..1000)
        .into_par_iter()
        .for_each_with(reducer.share(), |shared, i| {
            shared.as_mut().push(i % 100);
        });
    assert_eq!(reducer.get(), (0..100).collect());
}

#[test]
fn test_clone_does_not_clone_local() {
    let reducer = Reducer::new(0, |global, local| *global += *local);
    let mut shared = reducer.share();
    *shared.as_mut() = 5;
    let clone = shared.clone();
    assert_eq!(*clone.as_ref(), 0);
    drop(clone);
    drop(shared);
    assert_eq!(reducer.get(), 5);
}

#[test]
fn test_peek() {
    let reducer = Reducer::new(3, |global, local| *global += *local);
    {
        let mut shared = reducer.share();
        *shared.as_mut() = 5;
        assert_eq!(reducer.peek(), 3);
        assert_eq!(shared.peek(), 3);
    }
    assert_eq!(reducer.peek(), 8);
}

#[test]
fn test_concurrent() {
    let reducer = Reducer::<usize>::new(0, |global, local| *global += *local);
    std::thread::scope(|s| {
        for _ in 0..10 {
            let mut shared = reducer.share();
            s.spawn(move || {
                for _ in 0..1000 {
                    *shared.as_mut() += 1;
                }
            });
        }
    });
    assert_eq!(reducer.get(), 10_000);
}

#[test]
fn test_rayon() {
    let reducer = Reducer::<usize>::new(5, |global, local| *global += *local);
    (0..100_000)
        .into_par_iter()
        .for_each_with(reducer.share(), |shared, _| {
            *shared.as_mut() += 1;
        });
    assert_eq!(reducer.get(), 100_005);
}

#[test]
fn test_with_identity_product() {
    let reducer = Reducer::<u64>::with_identity(1, || 1, |global, local| *global *= *local);
    // Unused copies must not change the result
    drop(reducer.share());
    (1..=20_u64)
        .into_par_iter()
        .for_each_with(reducer.share(), |shared, i| {
            *shared.as_mut() *= i;
        });
    assert_eq!(reducer.get(), 2_432_902_008_176_640_000);
}

#[test]
fn test_with_identity_min() {
    let reducer = Reducer::<u64>::with_identity(
        u64::MAX,
        || u64::MAX,
        |global, local| {
            *global = (*global).min(*local);
        },
    );
    drop(reducer.share());
    (10..10_000_u64)
        .into_par_iter()
        .for_each_with(reducer.share(), |shared, i| {
            let local = shared.as_mut();
            *local = (*local).min(i);
        });
    assert_eq!(reducer.get(), 10);
}

#[test]
fn test_with_identity_no_default() {
    struct NoDefault(usize);
    let reducer = Reducer::<usize, NoDefault>::with_identity(
        0,
        || NoDefault(0),
        |global, local| {
            *global += local.0;
        },
    );
    {
        let mut shared = reducer.share();
        shared.as_mut().0 = 5;
        let mut clone = shared.clone();
        clone.as_mut().0 = 10;
    }
    assert_eq!(reducer.get(), 15);
}

#[test]
fn test_poisoned() {
    let reducer = Reducer::<usize>::new(3, |global, local| {
        assert_ne!(*local, 999, "poisoning the mutex");
        *global += *local;
    });
    // A panic in the reduction function during drop poisons the mutex
    let result = catch_unwind(AssertUnwindSafe(|| {
        let mut shared = reducer.share();
        *shared.as_mut() = 999;
    }));
    assert!(result.is_err());
    assert!(reducer.is_poisoned());
    // Drop recovers from poisoning and still reduces
    {
        let mut shared = reducer.share();
        *shared.as_mut() = 5;
    }
    // peek and get recover from poisoning as well
    assert_eq!(reducer.peek(), 8);
    assert_eq!(reducer.get(), 8);
}

#[test]
fn test_no_reduction_when_panicking() {
    let reducer = Reducer::<usize>::new(3, |global, local| *global += *local);
    let result = catch_unwind(AssertUnwindSafe(|| {
        let mut shared = reducer.share();
        *shared.as_mut() = 5;
        panic!("unwinding with a live shared copy");
    }));
    assert!(result.is_err());
    // The partial local value has not been reduced, and the mutex is fine
    assert!(!reducer.is_poisoned());
    assert_eq!(reducer.get(), 3);
}

#[test]
fn test_debug() {
    let reducer = Reducer::<i32>::new(42, |global, local| *global += *local);
    let shared = reducer.share();
    let reducer_debug = format!("{reducer:?}");
    assert!(reducer_debug.contains("Reducer"));
    assert!(reducer_debug.contains("42"));
    let shared_debug = format!("{shared:?}");
    assert!(shared_debug.contains("SharedReducer"));
    assert!(shared_debug.contains("local"));
}

#[test]
fn test_send_sync() {
    const fn assert_send<T: Send>(_: &T) {}
    const fn assert_sync<T: Sync>(_: &T) {}

    // Default reduction function
    let reducer = Reducer::<usize>::new(0, |global, local| *global += *local);
    assert_send(&reducer);
    assert_sync(&reducer);
    let shared = reducer.share();
    assert_send(&shared);
    assert_sync(&shared);
    drop(shared);

    // A reduction function that is Send but not Sync (note that writing
    // Reducer::<usize> would set F to the default fn pointer type, which a
    // capturing closure cannot be coerced to)
    let counter = Cell::new(0);
    let reducer = Reducer::new(0_usize, move |global: &mut usize, local: &usize| {
        counter.set(counter.get() + 1);
        *global += *local;
    });
    assert_send(&reducer);
}
