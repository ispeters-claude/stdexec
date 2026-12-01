/*
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */

// Operation handles: a transfer of control, deferred.
//
// In this example's protocol an operation's start() and a receiver's
// set_value(), set_error() and set_stopped() return a handle instead of
// returning void. The handle names what should run next; the caller, or
// whoever is at the bottom of the machine stack, runs it. Returning a handle
// instead of calling it is what lets a chain of operations that complete
// synchronously run in constant stack space.
//
//   operation_handle<>               erased: two words, {function, data}
//   operation_handle<Op>             typed: start Op
//   operation_handle<R, Tag()>       typed: complete the receiver *R with
//                                    Tag() (nullary completions only; see
//                                    below)
//   no_operation                     typed: nothing to run
//   choice<Hs...>                    typed: one of several typed handles
//
// A typed handle's type names the code it runs, so a chain of direct calls
// returning typed handles can be inlined. Where different handles meet, the
// common type is a choice of the alternatives, and anything that must be
// stored or passed through code that can't know the type is erased.
//
// This example doesn't assume anything else from the protocol it was taken
// from: no async stack and no result destinations. Values travel as function
// arguments, as in C++26, so a completion can be deferred as a handle only if
// it carries no values (operation_handle<R, Tag()>). That is enough for scope
// senders, whose exit senders complete with set_value_t() alone.
#pragma once

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <variant>

namespace example
{

  template <class... Ts>
  class operation_handle;

  // The erased handle: returned in two registers on x86-64 and AArch64.
  template <>
  class operation_handle<>
  {
   public:
    using fn_t = operation_handle (*)(void*) noexcept;

    constexpr operation_handle() noexcept = default;

    constexpr operation_handle(fn_t fn, void* data) noexcept
      : fn_(fn)
      , data_(data)
    {}

    constexpr explicit operator bool() const noexcept
    {
      return fn_ != nullptr;
    }

    // Runs the transfer and returns what should run next.
    operation_handle operator()() const noexcept
    {
      return fn_(data_);
    }

    constexpr fn_t function() const noexcept
    {
      return fn_;
    }

    constexpr void* data() const noexcept
    {
      return data_;
    }

    friend constexpr bool operator==(operation_handle, operation_handle) = default;

   private:
    fn_t  fn_   = nullptr;
    void* data_ = nullptr;
  };

  using erased_handle = operation_handle<>;

  // Nothing to run: the operation suspended, or the chain ended.
  struct no_operation
  {
    constexpr explicit operator bool() const noexcept
    {
      return false;
    }

    constexpr operator erased_handle() const noexcept
    {
      return {};
    }
  };

  template <class H>
  erased_handle settle(H h) noexcept;

  // Start *op.
  template <class Op>
  class operation_handle<Op>
  {
   public:
    constexpr explicit operation_handle(Op* op) noexcept
      : op_(op)
    {}

    constexpr explicit operator bool() const noexcept
    {
      return true;
    }

    decltype(auto) operator()() const noexcept
    {
      return op_->start();
    }

    operator erased_handle() const noexcept
    {
      return {&thunk_, static_cast<void*>(op_)};
    }

   private:
    static erased_handle thunk_(void* data) noexcept
    {
      return settle(static_cast<Op*>(data)->start());
    }

    Op* op_;
  };

  // Complete the receiver *rcvr with Tag(). The receiver lives in some
  // operation state, which outlives the handle until the handle runs.
  template <class R, class Tag>
  class operation_handle<R, Tag()>
  {
   public:
    constexpr explicit operation_handle(R* rcvr) noexcept
      : rcvr_(rcvr)
    {}

    constexpr explicit operator bool() const noexcept
    {
      return true;
    }

    decltype(auto) operator()() const noexcept
    {
      return Tag{}(std::move(*rcvr_));
    }

    operator erased_handle() const noexcept
    {
      return {&thunk_, static_cast<void*>(rcvr_)};
    }

   private:
    static erased_handle thunk_(void* data) noexcept
    {
      return settle(Tag{}(std::move(*static_cast<R*>(data))));
    }

    R* rcvr_;
  };

  // One of several typed handles. Running it, or erasing it, settles whichever
  // alternative is active.
  template <class... Hs>
  class choice
  {
   public:
    template <class H>
      requires(std::same_as<H, Hs> || ...)
    constexpr choice(H h) noexcept
      : h_(std::in_place_type<H>, h)
    {}

    constexpr explicit operator bool() const noexcept
    {
      return std::visit([](auto h) noexcept { return static_cast<bool>(h); }, h_);
    }

    erased_handle operator()() const noexcept
    {
      return std::visit([](auto h) noexcept { return settle(h()); }, h_);
    }

    operator erased_handle() const noexcept
    {
      return std::visit([](auto h) noexcept { return settle(h); }, h_);
    }

   private:
    std::variant<Hs...> h_;
  };

  // settle(h): the erased form of any handle, without running it.
  template <class H>
  erased_handle settle(H h) noexcept
  {
    return static_cast<erased_handle>(h);
  }

  // The driver: whoever is at the bottom of the machine stack runs what comes
  // back until there is nothing left.
  template <class H>
  void run(H h) noexcept
  {
    erased_handle e = settle(h);
    while (e)
    {
      e = e();
    }
  }

}  // namespace example
