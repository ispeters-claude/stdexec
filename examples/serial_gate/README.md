# `serial_gate` with releases in bounded stack space

A prototype of P4366R0's `serial_gate` whose release runs in constant
machine-stack space, however many waiters' critical sections complete
synchronously. It is built on a handle-returning variant of the
sender/receiver protocol: `start()` and the completion functions return an
*operation handle* naming what should run next, instead of running it.

## The problem

Releasing a gate that has waiters admits the next waiter. With today's
`void`-returning `set_value`, admitting means calling into the waiter's
critical section; if that completes synchronously, its release admits the
next waiter from inside the first release, and so on. The stack grows with
the number of waiters.

Returning a handle instead of calling fixes that only partly: a release has
two things to run, the next waiter's critical section (H_w) and whatever
follows the releaser's own critical section (H_r), and a handle names one.

## The design

A release with waiters returns a *fork*: a `fork_node`, stored in the exit
operation, holding H_w as `first` and H_r as `then`. Its erased form is
`{&fork_node::step, node}`, so it runs under any driver without the driver
knowing about forks. `fork_node::step` runs `first` until it stops returning
work, then the `then` of each fork it adopted, then its own `then`.

The next waiter's release returns its own fork from inside the first one's
`first` branch. `step` recognizes it by its function pointer and adopts it:
the inner node goes on the outer node's pending list (a circular list whose
tail is `pending`, so appending and popping are constant time) and the inner
`first` continues in the same loop. Nothing nests, so the stack stays flat.

The order that results: every queued critical section runs back to back, so
the gate is never held idle while something unrelated runs; then the
continuations after them. The uncontended paths stay typed: an acquire
admitted immediately returns the waiter's handle directly, and a release with
no waiters returns `choice<H_r, fork>` holding H_r.

The pending list is touched only by the `step` that owns it, so it needs no
atomics. The gate's waiter queue is the only shared state, guarded by a mutex.

## Results

Stack used below the release, when N waiters queue behind a holder and are
released; measured by `example.serial_gate` (x86-64 Linux). "nested" is the
same gate with a release that runs the next waiter's chain to completion
before returning, as today's protocol forces.

| N | GCC 13.3 `-O2` fork | nested | Clang 18.1 `-O2` fork | nested | GCC `-O0` ASan+UBSan fork | nested |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 400 | 400 | 416 | 400 | 3,392 | 3,728 |
| 10 | 400 | 1,120 | 416 | 1,120 | 3,392 | 20,720 |
| 100 | 400 | 8,320 | 416 | 8,320 | 3,392 | 190,640 |
| 1,000 | 400 | 80,320 | 416 | 80,320 | 3,392 | 1,889,840 |
| 10,000 | 400 | 800,320 | 416 | 800,320 | 3,392 | not run |
| 100,000 | 400 | not run | 416 | not run | 3,392 | not run |

With every seventh critical section suspending until fired from outside, the
fork stays at the same depth and the nested gate is bounded by the longest
run of synchronous critical sections. Every scenario checks that each
critical section and each continuation runs exactly once, that the gate is
empty at the end, and, without suspensions, that every critical section runs
before any continuation.

## Files

| File | What |
|---|---|
| `operation_handle.hpp` | `operation_handle<>` (erased), `operation_handle<Op>` (start), `operation_handle<R, Tag()>` (deferred nullary completion), `no_operation`, `choice`, `settle`, `run` |
| `handle_senders.hpp` | The protocol's entry points, and handle-aware `just`, `then` and `within` |
| `serial_gate.hpp` | `fork_node`, `fork`, and `basic_serial_gate` with the fork and nested release policies |
| `serial_gate.cpp` | The measurements and checks |

`within` is a handle-aware copy of Robert Leahy's `exec::within` (this
branch's base, `async_object` on RobertLeahy/stdexec): the same states and
the same storage for the body's completion, with each receiver member
returning the next handle. It requires a body that connects without throwing,
and reads the exit scope sender type straight from the scope's completions.

## What this doesn't show

- **Only nullary completions can be deferred as handles.** Values travel as
  function arguments, as in C++26, and an erased handle is two words with no
  room for them. Scope senders need nothing more; general algorithms would
  need somewhere to put values first.
- **The handle-aware senders aren't stdexec senders at run time.** stdexec's
  `start` and completion CPOs require `void` returns, so these senders
  describe their completions to stdexec but are connected and started with
  `example::connect` and `example::start`.
- **Threads.** The gate's queue is synchronized, but every scenario runs on
  one thread.
- **Fork identity across shared libraries.** `step` is recognized by its
  address. Two copies of it (say, in two DLLs) would not recognize each
  other's forks; the result is still correct but nests one level per
  unrecognized fork.
- **Starvation.** With no scheduler, the thread that releases runs every
  synchronously completing waiter, and the first releaser's continuation runs
  last.

## Building

```sh
cmake -S . -B build -G Ninja -DSTDEXEC_BUILD_EXAMPLES=ON
ninja -C build example.serial_gate
./build/examples/example.serial_gate [max N for the nested gate, default 10000]
```

or directly:

```sh
g++ -std=c++20 -O2 -Iinclude examples/serial_gate/serial_gate.cpp -o serial_gate
```
