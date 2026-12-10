# Change Log

## [0.3.0] - 2026-12-10

### New

* `Reducer::with_identity` makes it possible to specify the initial value of
  local copies, which must be an identity for the reduction function. This is
  necessary when `L::default()` is not an identity (e.g., for multiplication or
  minimum), or when `L` does not implement `Default`.

* `Reducer::is_poisoned` makes it possible to detect a panic in the reduction
  function.

### Changed

* A `SharedReducer` dropped while its thread is panicking no longer reduces
  its local value into the global value.

* `Reducer::new` now requires `L: Default`; `Reducer::share` and
  `SharedReducer::clone` no longer do.

### Improved

* The documentation now explains that the initial local value must be an
  identity for the reduction function for the result to be deterministic.

* The documentation now states the exact thread-safety bounds.

* The documentation now explains that specifying some type parameters
  explicitly (e.g., `Reducer::<usize>::new`) makes `F` a function pointer,
  which rules out capturing closures.

### Fixed

* The description of Cilk reducer hyperobjects in `README.md` was inaccurate.

## [0.2.6] - 2026-07-23

### Changed

* License is now MIT or Apache.

## [0.2.5] - 2026-07-13

### Improved

* `get` and `peek` now recover gracefully from mutex poisoning, mirroring the
  behavior of the `Drop` implementation of `SharedReducer`; they no longer
  panic.

### Fixed

* Typos in the API documentation and in `README.md`.

## [0.2.4] - 2026-02-15

### New

* A few `Debug` impls.

### Changed

* 2024 edition, Rust 1.85.

### Improved

* `Reducer` now can take a closure.

* Mutex poisoning is now handled gracefully in `Drop` impl.

## [0.2.3] - 2025-04-15

### New

* Global and local values have different type parameters.

### Changed

* Renamed crate from `buf-mutex` to `openmp-reducer`.

## [0.2.2] - 2025-04-11

### Changed

* Added references to OpenMP and Cilk.

## [0.2.1] - 2025-02-05

### Fixed

* Fixed API docs.

## [0.2.0] - 2025-02-05

### Improved

* Better APIs and compile-time check for shared copies.

## [0.1.0] - 2025-02-04

### New

* First release.
