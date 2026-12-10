# OpenMP-Style Reducers

[![crates.io](https://img.shields.io/crates/v/openmp-reducer.svg)](https://crates.io/crates/openmp-reducer)
[![docs.rs](https://docs.rs/openmp-reducer/badge.svg)](https://docs.rs/openmp-reducer)
[![rustc](https://img.shields.io/badge/rustc-1.85+-red.svg)](https://rust-lang.github.io/rfcs/2495-min-rust-version.html)
[![CI](https://github.com/vigna/openmp-reducer-rs/actions/workflows/rust.yml/badge.svg)](https://github.com/vigna/openmp-reducer-rs/actions)
![license](https://img.shields.io/crates/l/openmp-reducer)
[![downloads](https://img.shields.io/crates/d/openmp-reducer)](https://crates.io/crates/openmp-reducer)

Sometimes, multiple threads need to update a shared value so frequently that the
overhead of an [atomic] or a [`Mutex`] becomes a bottleneck. If, however, only
the cumulative result of the update is important, then it is possible to use a
*reducer*. This (quite natural) idea comes from the [reduction clause] of
[OpenMP]: a reducer offers a local value to each thread (or, with [Rayon]'s
methods such as [`for_each_with`] and [`map_with`], to each job), and has a
reduction function that merges a local value into the global value.

The final global value is deterministic as long as the result of multiple
reductions is independent of their order, and reducing the initial local value
leaves the global value unchanged (i.e., the initial local value is an
*identity* for the reduction). The second condition is necessary because the
number of local copies is in general unspecified, and every copy is reduced,
even if it was never updated. By default, local values are initialized with
[`Default::default`], which is an identity for many common reductions (e.g.,
addition), but not, for example, for multiplication or minimum: in that case,
you can provide a different initial value with [`Reducer::with_identity`].
These are the same requirements of OpenMP, in which private copies are
initialized with the identity of the reduction operator and combined in an
unspecified order.

Local updates can be arbitrary: it is the responsibility of the caller that
they are compatible with the reduction function. Moreover, in some cases the
global result is just “mostly” independent of the order of the reductions
(e.g., with floating-point numbers), and the programmer is responsible for
keeping the differences due to nondeterminism within acceptable limits.

Note that [Cilk] has [*reducer hyperobjects*][hyperobjects], which are more
general, as they require only an associative reduction operation with an
identity, not a commutative one, and they guarantee the same result as a serial
execution. [Rayon] does not expose such objects, but its functional (or *pull*)
interface (e.g., the [`fold`] and [`reduce`] methods) is based on the same
algebraic requirements. If you need an imperative (or *push*) interface (e.g.,
direct mutation methods) and your reduction function satisfies the constraints
above you can use a [`Reducer`] instead.

## Acknowledgments

This software has been partially supported by project SERICS (PE00000014) under
the NRRP MUR program funded by the EU - NGEU. Views and opinions expressed are
however those of the authors only and do not necessarily reflect those of the
European Union or the Italian MUR. Neither the European Union nor the Italian
MUR can be held responsible for them.

[`for_each_with`]: <https://docs.rs/rayon/latest/rayon/iter/trait.ParallelIterator.html#method.for_each_with>
[`map_with`]: <https://docs.rs/rayon/latest/rayon/iter/trait.ParallelIterator.html#method.map_with>
[`Mutex`]: <https://doc.rust-lang.org/std/sync/struct.Mutex.html>
[`Reducer`]: <https://docs.rs/openmp-reducer/latest/openmp_reducer/struct.Reducer.html>
[`Reducer::with_identity`]: <https://docs.rs/openmp-reducer/latest/openmp_reducer/struct.Reducer.html#method.with_identity>
[`Default::default`]: <https://doc.rust-lang.org/std/default/trait.Default.html#tymethod.default>
[atomic]: <https://doc.rust-lang.org/std/sync/atomic/>
[Rayon]: <https://docs.rs/rayon/latest/rayon/>
[Cilk]: <https://www.opencilk.org/>
[hyperobjects]: <https://doi.org/10.1145/1583991.1584017>
[reduction clause]: <https://www.openmp.org/spec-html/5.0/openmpsu107.html>
[`fold`]: <https://docs.rs/rayon/latest/rayon/iter/trait.ParallelIterator.html#method.fold>
[`reduce`]: <https://docs.rs/rayon/latest/rayon/iter/trait.ParallelIterator.html#method.reduce>
[OpenMP]: <https://www.openmp.org/>
