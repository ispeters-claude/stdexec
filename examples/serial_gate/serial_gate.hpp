/*
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */

// serial_gate (P4366R0) with releases that run in bounded stack space.
//
// Releasing a gate that has waiters is a fork: the next waiter's critical
// section must run (H_w), and so must whatever follows the releaser's own
// critical section (H_r). A handle can name only one of them. fork_node
// carries both: a release returns a fork whose first branch admits the
// waiter, keeping the gate busy, and whose second branch is the releaser's
// continuation.
//
// The fork's erased form is {&fork_node::step, node}, so it runs under any
// driver unchanged. step runs the first branch until it stops returning
// work, then each adopted fork's second branch, then its own. A fork returned
// from inside the first branch, which is how the next waiter's release shows
// up, is adopted into the outer fork's pending list rather than run nested,
// so the machine stack stays flat however many waiters complete
// synchronously. The pending list is touched only by the step that owns it,
// so it needs no synchronization; the gate's waiter queue is the only shared
// state.
#pragma once

#include "handle_senders.hpp"

#include <exception>
#include <mutex>

namespace example
{

  ///////////////////////////////////////////////////////////////////////////////
  // fork_node and fork

  struct fork_node
  {
    erased_handle first;              // runs first, until it stops returning work
    erased_handle then;               // runs last
    fork_node*    pending = nullptr;  // adopted forks: tail of a circular list
    fork_node*    link    = nullptr;  // this node's place in another's list

    // The fork's erased entry. One function, so its address identifies forks.
    static erased_handle step(void* p) noexcept
    {
      auto*         self = static_cast<fork_node*>(p);
      erased_handle h    = self->first;
      for (;;)
      {
        // A fork returned from our first branch: adopt it rather than nest.
        while (h.function() == &step)
        {
          auto* inner = static_cast<fork_node*>(h.data());
          STDEXEC_ASSERT(inner->pending == nullptr);
          self->append_(inner);
          h = inner->first;
        }
        if (h)
        {
          h = h();
          continue;
        }
        if (self->pending)
        {
          h = self->pop_()->then;
          continue;
        }
        return self->then;  // last use of *self
      }
    }

   private:
    // pending is the tail; pending->link is the head.
    void append_(fork_node* n) noexcept
    {
      if (!pending)
      {
        n->link = n;
      }
      else
      {
        n->link       = pending->link;
        pending->link = n;
      }
      pending = n;
    }

    fork_node* pop_() noexcept
    {
      fork_node* head = pending->link;
      if (head == pending)
      {
        pending = nullptr;
      }
      else
      {
        pending->link = head->link;
      }
      return head;
    }
  };

  // The typed fork handle.
  class fork
  {
   public:
    explicit fork(fork_node* n) noexcept
      : n_(n)
    {}

    explicit operator bool() const noexcept
    {
      return true;
    }

    erased_handle operator()() const noexcept
    {
      return fork_node::step(n_);
    }

    operator erased_handle() const noexcept
    {
      return {&fork_node::step, n_};
    }

   private:
    fork_node* n_;
  };

  ///////////////////////////////////////////////////////////////////////////////
  // basic_serial_gate<Release>
  //
  // release_policy::fork is the design above. release_policy::nested is the
  // baseline: a release runs the next waiter's chain to completion before
  // returning, which is what a release does with today's void-returning
  // set_value, so the stack grows with every waiter that completes
  // synchronously.

  enum class release_policy
  {
    fork,
    nested
  };

  template <release_policy Release>
  class basic_serial_gate
  {
    struct waiter
    {
      waiter*       next = nullptr;
      erased_handle admit;  // completes the acquire operation: the gate is ours
    };

   public:
    basic_serial_gate()                    = default;
    basic_serial_gate(basic_serial_gate&&) = delete;

    ~basic_serial_gate()
    {
      if (held_ || head_)
      {
        std::terminate();  // P4366R0 6.1: destroyed with work outstanding
      }
    }

    // Completes with set_value_t(exit_sender).
    struct acquire_sender;

    // Completes with set_value_t() after releasing the gate.
    struct exit_sender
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
        basic_serial_gate* gate_;
        R                  r_;
        fork_node          node_{};

        op(basic_serial_gate* gate, R r) noexcept
          : gate_(gate)
          , r_(std::move(r))
        {}

        op(op&&) = delete;

        auto start() & noexcept
        {
          using done_t = operation_handle<R, set_value_t()>;
          waiter* w    = gate_->leave_or_pop_();
          if constexpr (Release == release_policy::fork)
          {
            if (!w)
            {
              return choice<done_t, fork>(done_t(&r_));  // uncontended: stays typed
            }
            node_.first = w->admit;     // H_w: the gate passes to w
            node_.then  = done_t(&r_);  // H_r: our continuation, deferred
            return choice<done_t, fork>(fork(&node_));
          }
          else
          {
            if (w)
            {
              run(w->admit);  // nested: the next waiter's whole chain runs here
            }
            return done_t(&r_);
          }
        }
      };

      template <class R>
      op<R> connect(R r) && noexcept
      {
        return {gate_, std::move(r)};
      }

      basic_serial_gate* gate_;
    };

    struct acquire_sender
    {
      using sender_concept = stdexec::sender_tag;

      template <class, class...>
      static consteval auto get_completion_signatures()
      {
        return stdexec::completion_signatures<stdexec::set_value_t(exit_sender)>{};
      }

      template <class R>
      struct op : waiter
      {
        basic_serial_gate* gate_;
        R                  r_;

        op(basic_serial_gate* gate, R r) noexcept
          : gate_(gate)
          , r_(std::move(r))
        {
          this->admit = erased_handle(&admit_, this);
        }

        op(op&&) = delete;

        auto start() & noexcept
        {
          using admitted_t = decltype(admit_now_());
          using result_t   = either<admitted_t, no_operation>;
          if (gate_->enter_or_enqueue_(this))
          {
            return result_t(admit_now_());  // uncontended: admitted inline
          }
          return result_t(no_operation{});
        }

       private:
        auto admit_now_() noexcept
        {
          return example::set_value(std::move(r_), exit_sender{gate_});
        }

        static erased_handle admit_(void* p) noexcept
        {
          return settle(static_cast<op*>(p)->admit_now_());
        }
      };

      template <class R>
      op<R> connect(R r) && noexcept
      {
        return {gate_, std::move(r)};
      }

      basic_serial_gate* gate_;
    };

    acquire_sender acquire() noexcept
    {
      return {this};
    }

   private:
    // Returns true if w now holds the gate; otherwise queues it.
    bool enter_or_enqueue_(waiter* w) noexcept
    {
      std::lock_guard lock(mutex_);
      if (!held_)
      {
        held_ = true;
        return true;
      }
      w->next = nullptr;
      if (tail_)
      {
        tail_->next = w;
      }
      else
      {
        head_ = w;
      }
      tail_ = w;
      return false;
    }

    // Releases the gate, or passes it to the next waiter and returns it.
    waiter* leave_or_pop_() noexcept
    {
      std::lock_guard lock(mutex_);
      waiter*         w = head_;
      if (!w)
      {
        held_ = false;
        return nullptr;
      }
      head_ = w->next;
      if (!head_)
      {
        tail_ = nullptr;
      }
      return w;
    }

    std::mutex mutex_;
    bool       held_ = false;
    waiter*    head_ = nullptr;  // FIFO; P4366R0 doesn't require fairness
    waiter*    tail_ = nullptr;
  };

  using serial_gate        = basic_serial_gate<release_policy::fork>;
  using nested_serial_gate = basic_serial_gate<release_policy::nested>;

}  // namespace example
