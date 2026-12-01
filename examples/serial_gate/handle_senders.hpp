/*
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */

// A handle-aware subset of sender algorithms: just, then and within.
//
// stdexec's start, set_value, set_error and set_stopped CPOs require void
// returns (they static_assert it), so this example has its own: they call the
// same members and return whatever handle the member returns. Senders here
// still describe themselves to stdexec (sender_concept and
// get_completion_signatures), so stdexec's completion-signature machinery
// works on them; but they must be connected and started with example::connect
// and example::start, not stdexec's.
#pragma once

#include "operation_handle.hpp"

#include <exec/completion_signatures.hpp>
#include <exec/elide.hpp>
#include <exec/storage_for_completion_signatures.hpp>
#include <stdexec/execution.hpp>

#include <concepts>
#include <exception>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

namespace example
{

  ///////////////////////////////////////////////////////////////////////////////
  // The protocol's entry points.

  inline constexpr struct connect_t
  {
    template <class S, class R>
    decltype(auto) operator()(S&& s, R r) const
      noexcept(noexcept(static_cast<S&&>(s).connect(static_cast<R&&>(r))))
    {
      return static_cast<S&&>(s).connect(static_cast<R&&>(r));
    }
  } connect{};

  template <class S, class R>
  using connect_result_t = decltype(connect(std::declval<S>(), std::declval<R>()));

  inline constexpr struct start_t
  {
    template <class Op>
    decltype(auto) operator()(Op& op) const noexcept
    {
      static_assert(noexcept(op.start()));
      return op.start();
    }
  } start{};

#define EXAMPLE_COMPLETION_CPO(NAME)                                                  \
  inline constexpr struct NAME##_t {                                               \
    template <class R, class... As>                                                \
    decltype(auto) operator()(R&& r, As&&... as) const noexcept {                  \
      static_assert(!std::is_lvalue_reference_v<R>, #NAME " needs an rvalue");     \
      static_assert(noexcept(static_cast<R&&>(r).NAME(static_cast<As&&>(as)...))); \
      return static_cast<R&&>(r).NAME(static_cast<As&&>(as)...);                   \
    }                                                                              \
  } NAME{};

  EXAMPLE_COMPLETION_CPO(set_value)
  EXAMPLE_COMPLETION_CPO(set_error)
  EXAMPLE_COMPLETION_CPO(set_stopped)
#undef EXAMPLE_COMPLETION_CPO

  // stdexec's tags name completions in completion signatures; these name the
  // calls that deliver them.
  template <class StdexecTag>
  constexpr auto example_tag(StdexecTag) noexcept
  {
    if constexpr (std::same_as<StdexecTag, stdexec::set_value_t>)
    {
      return set_value;
    }
    else if constexpr (std::same_as<StdexecTag, stdexec::set_error_t>)
    {
      return set_error;
    }
    else
    {
      static_assert(std::same_as<StdexecTag, stdexec::set_stopped_t>);
      return set_stopped;
    }
  }

  // The common type of two handles: the handle itself if they're the same,
  // otherwise a choice of the two.
  template <class A, class B>
  struct either_
  {
    using type = choice<A, B>;
  };

  template <class A>
  struct either_<A, A>
  {
    using type = A;
  };

  template <class A, class B>
  using either = typename either_<A, B>::type;

  ///////////////////////////////////////////////////////////////////////////////
  // just(vs...)

  template <class... Vs>
  struct just_sender
  {
    using sender_concept = stdexec::sender_tag;

    template <class, class...>
    static consteval auto get_completion_signatures()
    {
      return stdexec::completion_signatures<stdexec::set_value_t(Vs...)>{};
    }

    template <class R>
    struct op
    {
      std::tuple<Vs...> vs_;
      R                 r_;

      auto start() & noexcept
      {
        return std::apply([this](Vs&... vs) noexcept
                          { return set_value(std::move(r_), std::move(vs)...); },
                          vs_);
      }
    };

    template <class R>
    op<R> connect(R r) && noexcept
    {
      return {std::move(vs_), std::move(r)};
    }

    std::tuple<Vs...> vs_;
  };

  template <class... Vs>
  just_sender<std::decay_t<Vs>...> just(Vs&&... vs)
  {
    return {{static_cast<Vs&&>(vs)...}};
  }

  ///////////////////////////////////////////////////////////////////////////////
  // then(s, f), for nothrow f

  template <class S, class F>
  struct then_sender
  {
    using sender_concept = stdexec::sender_tag;

    template <class Self, class... Env>
    static consteval auto get_completion_signatures()
    {
      return exec::transform_completion_signatures(
        stdexec::get_completion_signatures<S, Env...>(),
        []<class... As>()
        {
          static_assert(std::is_nothrow_invocable_v<F&, As...>,
                        "this example's then needs a nothrow function");
          using result = std::invoke_result_t<F&, As...>;
          if constexpr (std::is_void_v<result>)
          {
            return stdexec::completion_signatures<stdexec::set_value_t()>{};
          }
          else
          {
            return stdexec::completion_signatures<stdexec::set_value_t(result)>{};
          }
        });
    }

    template <class R>
    struct receiver
    {
      using receiver_concept = stdexec::receiver_t;

      F* f_;
      R* r_;

      template <class... As>
      auto set_value(As&&... as) && noexcept
      {
        if constexpr (std::is_void_v<std::invoke_result_t<F&, As...>>)
        {
          (*f_)(static_cast<As&&>(as)...);
          return example::set_value(std::move(*r_));
        }
        else
        {
          return example::set_value(std::move(*r_), (*f_)(static_cast<As&&>(as)...));
        }
      }

      template <class E>
      auto set_error(E&& e) && noexcept
      {
        return example::set_error(std::move(*r_), static_cast<E&&>(e));
      }

      auto set_stopped() && noexcept
      {
        return example::set_stopped(std::move(*r_));
      }

      decltype(auto) get_env() const noexcept
      {
        return stdexec::get_env(*r_);
      }
    };

    template <class R>
    struct op
    {
      F                                f_;
      R                                r_;
      connect_result_t<S, receiver<R>> child_;

      op(S&& s, F&& f, R&& r) noexcept
        : f_(std::move(f))
        , r_(std::move(r))
        , child_(example::connect(std::move(s), receiver<R>{&f_, &r_}))
      {}

      op(op&&) = delete;

      auto start() & noexcept
      {
        return example::start(child_);
      }
    };

    template <class R>
    op<R> connect(R r) && noexcept
    {
      return {std::move(s_), std::move(f_), std::move(r)};
    }

    S s_;
    F f_;
  };

  template <class S, class F>
  then_sender<std::decay_t<S>, std::decay_t<F>> then(S&& s, F&& f)
  {
    return {static_cast<S&&>(s), static_cast<F&&>(f)};
  }

  ///////////////////////////////////////////////////////////////////////////////
  // within(scope, sender)
  //
  // A handle-aware copy of Robert Leahy's exec::within (RobertLeahy/stdexec,
  // branch async_object, 40a9d18): the same states (entering the scope, running
  // the body, exiting the scope) and the same storage for the body's completion,
  // with every receiver member returning the handle of what runs next instead
  // of running it. Two simplifications: the body must connect without
  // throwing, so there's no exception_ptr path out of connect; and the exit
  // scope sender type is read straight from the scope's set_value completion.

  namespace within_detail
  {

    template <class Scope, class Env>
    using exit_sender_t =
      stdexec::value_types_of_t<Scope, Env, std::type_identity_t, std::type_identity_t>;

    template <class Sender, class Env>
    consteval auto body_completion_signatures()
    {
      return stdexec::get_completion_signatures<Sender, Env>();
    }

    template <class Sender, class Env>
    using body_storage_t =
      exec::storage_for_completion_signatures<decltype(body_completion_signatures<Sender, Env>())>;

    template <class Scope, class Sender, class Env>
    consteval auto completion_signatures()
    {
      auto stored = body_storage_t<Sender, Env>::get_completion_signatures();
      auto scope =
        exec::transform_completion_signatures(stdexec::get_completion_signatures<Scope, Env>(),
                                              exec::ignore_completion{},
                                              exec::keep_completion<stdexec::set_error_t>{},
                                              exec::keep_completion<stdexec::set_stopped_t>{});
      return exec::transform_completion_signatures(stored,
                                                   exec::keep_completion<stdexec::set_value_t>{},
                                                   exec::keep_completion<stdexec::set_error_t>{},
                                                   exec::keep_completion<stdexec::set_stopped_t>{},
                                                   scope);
    }

    template <class Scope, class Sender, class Receiver>
    class state
    {
      using env_type_               = stdexec::env_of_t<Receiver>;
      using exit_scope_sender_type_ = exit_sender_t<Scope, env_type_>;

      struct receiver_base_
      {
        using receiver_concept = stdexec::receiver_t;

        env_type_ get_env() const noexcept
        {
          return stdexec::get_env(self_.r_);
        }

        state& self_;
      };

      struct enter_receiver_type_ : receiver_base_
      {
        using receiver_base_::self_;

        // The scope is entered: run the body.
        auto set_value(exit_scope_sender_type_ exit) && noexcept
        {
          auto& self = self_;  // we're about to destroy *this
          auto* ptr  = std::get_if<enter_state_type_>(&self.state_);
          STDEXEC_ASSERT(ptr);
          auto  sender = static_cast<Sender&&>(ptr->s);
          auto& st     = self.state_.template emplace<state_type_>(exec::elide(
            [&]() noexcept
            {
              return state_type_{example::connect(static_cast<Sender&&>(sender),
                                                  receiver_type_{{self}}),
                                 std::move(exit)};
            }));
          return example::start(st.op);
        }

        template <class E>
        auto set_error(E&& e) && noexcept
        {
          return example::set_error(std::move(self_.r_), static_cast<E&&>(e));
        }

        auto set_stopped() && noexcept
        {
          return example::set_stopped(std::move(self_.r_));
        }
      };

      using enter_operation_state_type_ = connect_result_t<Scope, enter_receiver_type_>;

      // The scope is exited: deliver the body's completion.
      struct exit_receiver_type_ : receiver_base_
      {
        using receiver_base_::self_;

        erased_handle set_value() && noexcept
        {
          return self_.deliver_();
        }
      };

      using exit_operation_state_type_ =
        connect_result_t<exit_scope_sender_type_, exit_receiver_type_>;

      // The body completed: store how, and exit the scope.
      struct receiver_type_ : receiver_base_
      {
        using receiver_base_::self_;

        template <class... As>
        auto set_value(As&&... as) && noexcept
        {
          return self_.complete_(stdexec::set_value, static_cast<As&&>(as)...);
        }

        template <class... As>
        auto set_error(As&&... as) && noexcept
        {
          return self_.complete_(stdexec::set_error, static_cast<As&&>(as)...);
        }

        auto set_stopped() && noexcept
        {
          return self_.complete_(stdexec::set_stopped);
        }
      };

      static_assert(noexcept(example::connect(std::declval<Sender>(),
                                              std::declval<receiver_type_>())),
                    "this example's within needs a body that connects without throwing");

      using operation_state_type_ = connect_result_t<Sender, receiver_type_>;

      struct enter_state_type_
      {
        enter_operation_state_type_ op;
        Sender                      s;
      };

      struct state_type_
      {
        operation_state_type_   op;
        exit_scope_sender_type_ s;
      };

      Receiver                                                                 r_;
      body_storage_t<Sender, env_type_>                                        storage_;
      std::variant<enter_state_type_, state_type_, exit_operation_state_type_> state_;

      template <class Tag, class... As>
      auto complete_(Tag t, As&&... as) noexcept
      {
        storage_.arrive(t, static_cast<As&&>(as)...);
        auto* ptr = std::get_if<state_type_>(&state_);
        STDEXEC_ASSERT(ptr);
        auto  exit = std::move(ptr->s);
        auto& op   = state_.template emplace<exit_operation_state_type_>(
          exec::elide([&]() noexcept
                      { return example::connect(std::move(exit), exit_receiver_type_{{*this}}); }));
        return example::start(op);
      }

      erased_handle deliver_() noexcept
      {
        return exec::visit_stored_completion<erased_handle>(
          [&]<class... C>(C&&... c) noexcept -> erased_handle
          {
            if constexpr (sizeof...(C) == 0)
            {
              STDEXEC_ASSERT(false);
              return {};
            }
            else
            {
              return deliver_one_(static_cast<C&&>(c)...);
            }
          },
          std::move(storage_));
      }

      template <class C>
      erased_handle deliver_one_(C&& stored) noexcept
      {
        // Completing may end our lifetime, so move the values onto the stack
        // first, as exec::within does.
        auto completion = std::remove_cvref_t<C>(static_cast<C&&>(stored));
        return std::apply(
          [this]<class... As>(As&&... as) noexcept
          {
            return settle(
              example_tag(std::remove_cvref_t<C>::tag())(std::move(r_), static_cast<As&&>(as)...));
          },
          std::move(completion).forward_arguments());
      }

     public:
      template <class S>
      state(Scope&& scope, S&& sender, Receiver r) noexcept
        : r_(std::move(r))
        , state_(std::in_place_type<enter_state_type_>,
                 exec::elide(
                   [&]() noexcept
                   {
                     return enter_state_type_{example::connect(static_cast<Scope&&>(scope),
                                                               enter_receiver_type_{{*this}}),
                                              static_cast<S&&>(sender)};
                   }))
      {}

      state(state&&) = delete;

      auto start() & noexcept
      {
        auto* ptr = std::get_if<enter_state_type_>(&state_);
        STDEXEC_ASSERT(ptr);
        return example::start(ptr->op);
      }
    };

  }  // namespace within_detail

  template <class Scope, class Sender>
  struct within_sender
  {
    using sender_concept = stdexec::sender_tag;

    template <class, class Env>
    static consteval auto get_completion_signatures()
    {
      return within_detail::completion_signatures<Scope, Sender, Env>();
    }

    template <class R>
    within_detail::state<Scope, Sender, R> connect(R r) && noexcept
    {
      return {std::move(scope_), std::move(sender_), std::move(r)};
    }

    Scope  scope_;
    Sender sender_;
  };

  template <class Scope, class Sender>
  within_sender<std::decay_t<Scope>, std::decay_t<Sender>> within(Scope&& scope, Sender&& sender)
  {
    return {static_cast<Scope&&>(scope), static_cast<Sender&&>(sender)};
  }

}  // namespace example
