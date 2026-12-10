/*
 * SPDX-FileCopyrightText: 2025 Tommaso Fontana
 * SPDX-FileCopyrightText: 2025 Sebastiano Vigna
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#![doc = include_str!("../README.md")]

use std::fmt::{self, Debug};
use std::sync::{Mutex, PoisonError};

/// An OpenMP-style reducer that wraps a global value in a [`Mutex`],
/// providing [shareable, cloneable copies with a local value][`share`]; when a
/// copy is dropped, its local value is reduced into the global value.
///
/// The global value can be observed with [`peek`] if `G` is [`Clone`],
/// whereas [`get`] consumes self and returns the global value.
///
/// For convenience, the global value and the local value have distinct type
/// parameters `G` and `L`, respectively; the second type defaults to the first
/// one. The reduction function has type parameter `F`, defaulting to
/// `fn(&mut G, &L)`.
///
/// Note that if you specify some of the type parameters explicitly, as in
/// `Reducer::<usize>::new`, the remaining ones take their default value: in
/// particular, `F` will be `fn(&mut G, &L)`, so you will be able to pass only
/// closures that do not capture their environment, as only those can be
/// coerced to function pointers. To pass a capturing closure, let the compiler
/// infer the type parameters:
///
/// ```rust
/// use openmp_reducer::Reducer;
///
/// let modulus = 7;
/// // Reducer::<usize>::new(...) would not compile here
/// let reducer = Reducer::new(0_usize, move |global, local: &usize| {
///     *global = (*global + *local) % modulus;
/// });
/// {
///     let mut shared = reducer.share();
///     *shared.as_mut() = 10;
/// }
/// assert_eq!(reducer.get(), 3);
/// ```
///
/// Each shared copy has a reference to the [`Reducer`] it was created from, so
/// you cannot call [`get`] if there are still shared copies around. For
/// example, this code will not compile:
///
/// ```compile_fail
/// use openmp_reducer::Reducer;
///
/// let reducer = Reducer::<usize>::new(3, |global, local| *global += *local);
/// let mut shared = reducer.share();
/// // drop(shared); // uncommenting this line would make the code compile
/// assert_eq!(reducer.get(), 3);
/// ```
///
/// # Determinism
///
/// The final global value is deterministic if the following two conditions
/// hold:
///
/// * reducing a sequence of local values into the global value yields the same
///   result regardless of the order of the reductions;
///
/// * reducing the initial value of a local copy (by default,
///   [`L::default()`][`Default::default`]) leaves the global value unchanged,
///   that is, the initial value is an *identity* for the reduction.
///
/// The second condition is necessary because the number of shared copies is
/// in general unspecified (e.g., it depends on how [Rayon] splits the work),
/// and every copy is reduced when dropped, even if it was never updated. The
/// default value is an identity for many common reductions (e.g., addition, or
/// maximum on unsigned types), but not, for example, for multiplication or
/// minimum: in that case, use [`with_identity`] to provide a different initial
/// value.
///
/// These are the same requirements of the [reduction clause] of OpenMP, in
/// which private copies are initialized with the identity of the reduction
/// operator and combined in an unspecified order. If the result of the
/// reductions is only approximately independent of their order, as it happens
/// with floating-point numbers, the global value will be nondeterministic.
///
/// # Panics and Poisoning
///
/// A [`SharedReducer`] dropped while its thread is panicking does not reduce
/// its local value, which is likely to be the result of an incomplete
/// computation (moreover, a panic in the reduction function during unwinding
/// would abort the process). Thus, if you catch a panic, the global value will
/// not contain the contribution of the copies dropped during unwinding. Note
/// that this happens even if the copy is dropped during unwinding for reasons
/// unrelated to its computation (e.g., by the destructor of a guard).
///
/// If the reduction function panics, the [`Mutex`] wrapping the global value
/// is poisoned. Further reductions, [`peek`], and [`get`] will nonetheless
/// proceed using the global value, which however might be in an inconsistent
/// state if the reduction function panicked in the middle of an update; you
/// can use [`is_poisoned`] to detect this situation.
///
/// # Thread Safety
///
/// * [`Reducer`] is [`Send`] if `G: Send` and `F: Send`.
///
/// * [`Reducer`] is [`Sync`] if `G: Send` and `F: Sync`.
///
/// * [`SharedReducer`] is [`Send`] if `G: Send`, `F: Sync`, and `L: Send`.
///
/// * [`SharedReducer`] is [`Sync`] if `G: Send`, `F: Sync`, and `L: Sync`.
///
/// # Examples
///
/// In this example, we manually spawn threads:
///
/// ```rust
/// use openmp_reducer::Reducer;
///
/// let reducer = Reducer::<usize>::new(5, |global, local| *global += *local);
/// std::thread::scope(|s| {
///     for _ in 0..3 {
///         let mut shared = reducer.share();
///         s.spawn(move || {
///             *shared.as_mut() += 10;
///         });
///     }
/// });
///
/// // Initial value plus additional values from shared copies
/// assert_eq!(reducer.get(), 35);
/// ```
///
/// You can obtain the same behavior with [Rayon] using methods such as
/// [`for_each_with`] and [`map_with`]:
///
/// ```rust
/// use openmp_reducer::Reducer;
/// use rayon::prelude::*;
///
/// let reducer = Reducer::<usize>::new(5, |global, local| *global += *local);
/// (0..1_000_000)
///     .into_par_iter()
///     .with_min_len(1000) // optional, might reduce the amount of cloning
///     .for_each_with(reducer.share(), |shared, _i| {
///         *shared.as_mut() += 1;
///     });
///
/// // Initial value plus additional values from clones
/// assert_eq!(reducer.get(), 1_000_005);
/// ```
///
/// Note that you have to pass `reducer.share()`, which can be cloned. Also,
/// since [`for_each_with`] might perform excessive cloning if jobs are too
/// short, you can use [`with_min_len`] to reduce the amount of cloning.
///
/// [`share`]: Reducer::share
/// [`peek`]: Reducer::peek
/// [`get`]: Reducer::get
/// [`is_poisoned`]: Reducer::is_poisoned
/// [`with_identity`]: Reducer::with_identity
/// [Rayon]: https://docs.rs/rayon
/// [reduction clause]: https://www.openmp.org/spec-html/5.0/openmpsu107.html
/// [`for_each_with`]: https://docs.rs/rayon/latest/rayon/iter/trait.ParallelIterator.html#method.for_each_with
/// [`map_with`]: https://docs.rs/rayon/latest/rayon/iter/trait.ParallelIterator.html#method.map_with
/// [`with_min_len`]: https://docs.rs/rayon/latest/rayon/iter/trait.IndexedParallelIterator.html#method.with_min_len
pub struct Reducer<G, L = G, F = fn(&mut G, &L)> {
    reduce: F,
    identity: fn() -> L,
    global: Mutex<G>,
}

impl<G: Debug, L, F> Debug for Reducer<G, L, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Reducer")
            .field("global", &self.global)
            .finish_non_exhaustive()
    }
}

impl<G, L: Default, F: Fn(&mut G, &L)> Reducer<G, L, F> {
    /// Creates a new reducer with a given initial global value and reduction
    /// function; the local value of shared copies will be initialized with
    /// [`L::default()`][`Default::default`].
    ///
    /// The function must reduce the local value (second argument) into the
    /// global value (first argument). See the [type-level
    /// documentation][`Reducer`] for the conditions that make the final global
    /// value deterministic; in particular, if reducing the default value of `L`
    /// changes the global value, use [`with_identity`] instead.
    ///
    /// [`with_identity`]: Reducer::with_identity
    pub const fn new(init: G, reduce: F) -> Self {
        Self::with_identity(init, L::default, reduce)
    }
}

impl<G, L, F: Fn(&mut G, &L)> Reducer<G, L, F> {
    /// Creates a new reducer with a given initial global value, a function
    /// returning the initial local value of shared copies, and a reduction
    /// function.
    ///
    /// The initial local value should be an identity for the reduction
    /// function, that is, reducing it should leave the global value unchanged.
    /// This constructor is the analogue of the `initializer` clause of OpenMP
    /// user-defined reductions, and it is necessary when
    /// [`L::default()`][`Default::default`] is not an identity, or when `L`
    /// does not implement [`Default`].
    ///
    /// # Examples
    ///
    /// The default value of `u64` (zero) is not an identity for multiplication:
    ///
    /// ```rust
    /// use openmp_reducer::Reducer;
    /// use rayon::prelude::*;
    ///
    /// let reducer = Reducer::<u64>::with_identity(1, || 1, |global, local| *global *= *local);
    /// (1..=20_u64)
    ///     .into_par_iter()
    ///     .for_each_with(reducer.share(), |shared, i| {
    ///         *shared.as_mut() *= i;
    ///     });
    ///
    /// assert_eq!(reducer.get(), 2_432_902_008_176_640_000);
    /// ```
    pub const fn with_identity(init: G, identity: fn() -> L, reduce: F) -> Self {
        Self {
            reduce,
            identity,
            global: Mutex::new(init),
        }
    }

    /// Returns a [`SharedReducer`] referencing this [`Reducer`].
    ///
    /// The local value of the [`SharedReducer`] will be initialized with
    /// [`L::default()`][`Default::default`] if this reducer was created with
    /// [`new`], or with the identity provided to [`with_identity`].
    ///
    /// [`new`]: Reducer::new
    /// [`with_identity`]: Reducer::with_identity
    pub fn share(&self) -> SharedReducer<'_, G, L, F> {
        SharedReducer {
            reducer: self,
            local: (self.identity)(),
        }
    }
}

impl<G, L, F> Reducer<G, L, F> {
    /// Consumes self and returns the global value.
    ///
    /// Note that you cannot call this method if there are still [shared
    /// copies][`share`] that have not been dropped.
    ///
    /// If you just need to access the global value without consuming self, and
    /// `G` is [`Clone`], use [`peek`].
    ///
    /// If the mutex is poisoned (e.g., due to a panic in the reduction
    /// function), the global value is recovered and returned anyway, mirroring
    /// the behavior of the [`Drop`] implementation of [`SharedReducer`]; see
    /// [`is_poisoned`].
    ///
    /// [`share`]: Reducer::share
    /// [`peek`]: Reducer::peek
    /// [`is_poisoned`]: Reducer::is_poisoned
    pub fn get(self) -> G {
        self.global
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Returns whether the mutex wrapping the global value is poisoned.
    ///
    /// This happens if a panic occurred while the mutex was locked, usually
    /// in the reduction function: in this case, the global value might be in
    /// an inconsistent state.
    pub fn is_poisoned(&self) -> bool {
        self.global.is_poisoned()
    }
}

impl<G: Clone, L, F> Reducer<G, L, F> {
    /// Returns the current global value.
    ///
    /// Note that this method does not guarantee that all shared copies have
    /// been dropped. If you need that guarantee, use [`get`].
    ///
    /// If the mutex is poisoned (e.g., due to a panic in the reduction
    /// function), the global value is recovered and returned anyway, mirroring
    /// the behavior of the [`Drop`] implementation of [`SharedReducer`]; see
    /// [`is_poisoned`].
    ///
    /// [`get`]: Reducer::get
    /// [`is_poisoned`]: Reducer::is_poisoned
    pub fn peek(&self) -> G {
        self.global
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// A shareable copy of a [`Reducer`] containing a local value and implementing
/// [`Clone`].
///
/// The local value can be accessed with the [`AsRef`] and [`AsMut`]
/// implementations.
///
/// When a [`SharedReducer`] is dropped, the local value is reduced into the
/// global value, unless the current thread is panicking. If the mutex is
/// poisoned (e.g., due to a panic in the reduction function in another
/// thread), the reduction is performed on the recovered value. See the
/// [`Reducer`] documentation for more details.
pub struct SharedReducer<'a, G, L = G, F: Fn(&mut G, &L) = fn(&mut G, &L)> {
    reducer: &'a Reducer<G, L, F>,
    local: L,
}

impl<G: Debug, L: Debug, F: Fn(&mut G, &L)> Debug for SharedReducer<'_, G, L, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedReducer")
            .field("reducer", &self.reducer)
            .field("local", &self.local)
            .finish()
    }
}

impl<G, L, F: Fn(&mut G, &L)> Clone for SharedReducer<'_, G, L, F> {
    /// Returns a copy sharing the same global value, with local value
    /// initialized as in [`Reducer::share`].
    ///
    /// Note that the local value is *not* cloned.
    fn clone(&self) -> Self {
        self.reducer.share()
    }
}

impl<G: Clone, L, F: Fn(&mut G, &L)> SharedReducer<'_, G, L, F> {
    /// Returns the current global value.
    ///
    /// This method delegates to [`Reducer::peek`].
    pub fn peek(&self) -> G {
        self.reducer.peek()
    }
}

impl<G, L, F: Fn(&mut G, &L)> Drop for SharedReducer<'_, G, L, F> {
    /// Reduces the local value into the global value, unless the current
    /// thread is panicking.
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        let mut global = self
            .reducer
            .global
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        (self.reducer.reduce)(&mut *global, &self.local);
    }
}

impl<G, L, F: Fn(&mut G, &L)> AsRef<L> for SharedReducer<'_, G, L, F> {
    /// Returns a reference to the local value.
    fn as_ref(&self) -> &L {
        &self.local
    }
}

impl<G, L, F: Fn(&mut G, &L)> AsMut<L> for SharedReducer<'_, G, L, F> {
    /// Returns a mutable reference to the local value.
    fn as_mut(&mut self) -> &mut L {
        &mut self.local
    }
}
