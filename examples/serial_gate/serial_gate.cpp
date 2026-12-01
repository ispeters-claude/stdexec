/*
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */

// Measures the machine stack used when a serial_gate is released to N
// waiters whose critical sections all complete synchronously, for a release
// that forks (example::serial_gate) and one that runs the next waiter nested
// (example::nested_serial_gate, what a void-returning set_value does today).
//
// Usage: example.serial_gate [max N for the nested gate, default 10000]

#include "serial_gate.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace
{

  using namespace example;

  ///////////////////////////////////////////////////////////////////////////////
  // Measuring

  char*       g_base      = nullptr;
  std::size_t g_max_depth = 0;

  [[gnu::noinline]]
  void probe() noexcept
  {
    auto* sp    = static_cast<char*>(__builtin_frame_address(0));
    g_max_depth = std::max(g_max_depth, static_cast<std::size_t>(g_base - sp));
  }

  struct event
  {
    bool critical;  // a critical section ran (else: a continuation after one)
    int  id;
  };

  std::vector<event> g_events;

  ///////////////////////////////////////////////////////////////////////////////
  // A receiver at the end of each chain, and a body that completes only when
  // told to (standing in for asynchronous work).

  struct root_receiver
  {
    using receiver_concept = stdexec::receiver_t;

    int id;

    template <class... As>
    no_operation set_value(As&&...) && noexcept
    {
      probe();
      g_events.push_back({false, id});
      return {};
    }

    template <class E>
    no_operation set_error(E&&) && noexcept
    {
      std::terminate();
    }

    no_operation set_stopped() && noexcept
    {
      std::terminate();
    }

    stdexec::env<> get_env() const noexcept
    {
      return {};
    }
  };

  struct trigger
  {
    erased_handle armed;

    // Completes the waiting body, driving whatever follows from here, as an
    // I/O callback would.
    bool fire() noexcept
    {
      if (!armed)
      {
        return false;
      }
      run(std::exchange(armed, {}));
      return true;
    }
  };

  struct trigger_sender
  {
    using sender_concept = stdexec::sender_tag;

    template <class, class...>
    static consteval auto get_completion_signatures()
    {
      return stdexec::completion_signatures<stdexec::set_value_t()>{};
    }

    template <class R>
    struct op
    {
      trigger* t_;
      R        r_;

      no_operation start() & noexcept
      {
        t_->armed = operation_handle<R, set_value_t()>(&r_);
        return {};
      }
    };

    template <class R>
    op<R> connect(R r) && noexcept
    {
      return {t_, std::move(r)};
    }

    trigger* t_;
  };

  template <class F>
  auto make_op(F f)
  {
    using op_t = decltype(f());
    return std::unique_ptr<op_t>(new op_t(f()));
  }

  ///////////////////////////////////////////////////////////////////////////////
  // The scenario

  struct result
  {
    std::size_t depth;
    bool        ok;
  };

  // A holder takes the gate and waits; n waiters queue up behind it; every
  // suspend_every-th waiter's critical section waits for its own trigger
  // (0: none do). Then the holder is released and every trigger fired until
  // nothing is left.
  template <class Gate>
  result scenario(int n, int suspend_every)
  {
    g_events.clear();
    g_max_depth = 0;
    bool ok     = true;
    {
      Gate    gate;
      trigger holder_trigger;
      auto    holder = make_op(
        [&]
        {
          return example::connect(within(gate.acquire(), trigger_sender{&holder_trigger}),
                                  root_receiver{-1});
        });
      run(example::start(*holder));

      auto body = [](int i)
      {
        return then(just(),
                    [i]() noexcept
                    {
                      probe();
                      g_events.push_back({true, i});
                    });
      };
      using inline_op  = decltype(example::connect(within(gate.acquire(), body(0)),
                                                  root_receiver{0}));
      using suspend_op = decltype(example::connect(within(gate.acquire(), trigger_sender{nullptr}),
                                                   root_receiver{0}));

      std::vector<std::unique_ptr<inline_op>>  inline_ops;
      std::vector<std::unique_ptr<suspend_op>> suspend_ops;
      std::vector<std::unique_ptr<trigger>>    triggers;
      for (int i = 0; i < n; ++i)
      {
        if (suspend_every && i % suspend_every == suspend_every - 1)
        {
          auto& t  = triggers.emplace_back(std::make_unique<trigger>());
          auto& op = suspend_ops.emplace_back(make_op(
            [&] {
              return example::connect(within(gate.acquire(), trigger_sender{t.get()}),
                                      root_receiver{i});
            }));
          run(example::start(*op));
        }
        else
        {
          auto& op = inline_ops.emplace_back(make_op(
            [&] { return example::connect(within(gate.acquire(), body(i)), root_receiver{i}); }));
          run(example::start(*op));
        }
      }
      ok = ok && g_events.empty();  // everyone is queued behind the holder

      g_base = static_cast<char*>(__builtin_frame_address(0));
      holder_trigger.fire();
      for (bool fired = true; fired;)
      {
        fired = false;
        for (auto& t: triggers)
        {
          fired = t->fire() || fired;
        }
      }

      // Every critical section ran once, every chain completed once.
      std::size_t criticals     = 0;
      std::size_t continuations = 0;
      for (auto e: g_events)
      {
        (e.critical ? criticals : continuations) += 1;
      }
      std::size_t suspended = triggers.size();
      ok                    = ok && criticals == static_cast<std::size_t>(n) - suspended;
      ok                    = ok && continuations == static_cast<std::size_t>(n) + 1;

      // With no suspensions, every critical section runs before any
      // continuation: the gate is handed on before anything else runs.
      if (suspend_every == 0)
      {
        auto first_continuation = std::find_if(g_events.begin(),
                                               g_events.end(),
                                               [](event e) { return !e.critical; });
        ok                      = ok
          && std::all_of(first_continuation, g_events.end(), [](event e) { return !e.critical; });
      }
    }  // ~Gate terminates if anything is outstanding
    return {g_max_depth, ok};
  }

}  // namespace

int main(int argc, char** argv)
{
  int  nested_max = argc > 1 ? std::atoi(argv[1]) : 10000;
  bool ok         = true;

  std::printf("Stack used below the release, in bytes, when N waiters complete synchronously\n\n");
  std::printf("%8s  %12s  %12s\n", "N", "fork", "nested");
  for (int n: {1, 10, 100, 1000, 10000, 100000})
  {
    auto f = scenario<serial_gate>(n, 0);
    ok     = ok && f.ok;
    if (n <= nested_max)
    {
      auto s = scenario<nested_serial_gate>(n, 0);
      ok     = ok && s.ok;
      std::printf("%8d  %12zu  %12zu\n", n, f.depth, s.depth);
    }
    else
    {
      std::printf("%8d  %12zu  %12s\n", n, f.depth, "(skipped)");
    }
  }

  std::printf("\nThe same, with every 7th critical section suspending until fired\n\n");
  std::printf("%8s  %12s  %12s\n", "N", "fork", "nested");
  for (int n: {10, 1000, 100000})
  {
    auto f = scenario<serial_gate>(n, 7);
    ok     = ok && f.ok;
    if (n <= nested_max)
    {
      auto s = scenario<nested_serial_gate>(n, 7);
      ok     = ok && s.ok;
      std::printf("%8d  %12zu  %12zu\n", n, f.depth, s.depth);
    }
    else
    {
      std::printf("%8d  %12zu  %12s\n", n, f.depth, "(skipped)");
    }
  }

  std::printf("\n%s\n", ok ? "all checks passed" : "CHECK FAILED");
  return ok ? 0 : 1;
}
