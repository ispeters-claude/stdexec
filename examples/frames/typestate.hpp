/*
 * Exploration: operation states as explicit sequences of phases.
 *
 * An algorithm's operation state holds one phase at a time in storage sized
 * for the largest phase. Each phase's child completes through a receiver
 * whose *type* names the phase, so every completion handler knows statically
 * what the storage holds. (One byte records the live phase too, for the
 * destructor and for exception paths, which have no receiver to tell them.)
 *
 * A transition happens inside the live phase's completion:
 *
 *   1. gather what the next phase needs while the live phase is still alive,
 *   2. destroy the live phase,
 *   3. construct the next phase in the same storage and start it.
 *
 * This relies on an operation never touching its own state after it has
 * signalled completion, which stdexec's own let_value relies on too.
 *
 * How an operation ends is a policy:
 *
 *   - eager_teardown destroys the last phase before completing the parent
 *     receiver, so an operation holds nothing live once it has completed.
 *     Results may refer into the last phase, so they're moved onto the stack
 *     first.
 *   - forward_results completes the parent receiver from inside the last
 *     phase, with the results as they came, as stdexec's algorithms do. The
 *     phase is destroyed with the operation state.
 *
 * This header holds that machinery; the algorithms written against it are
 * in just.hpp, then.hpp, let_value.hpp, sequence.hpp, repeat_n.hpp,
 * when_all.hpp, finally.hpp and associate.hpp.
 *
 * Prototype simplifications: a sender connected as an lvalue is copied and
 * then only read, as when it's bound without consuming; a child's connect
 * is assumed to be able to throw, so an algorithm declares
 * set_error_t(std::exception_ptr) wherever one would be reported that way
 * (see start_enters); and let_value doesn't add a completion scheduler to
 * its second phase's environment.
 */
#pragma once

#include "bind.hpp"
#include "product.hpp"

#include <exec/completion_signatures.hpp>
#include <stdexec/execution.hpp>

#include <algorithm>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#if defined(__SANITIZE_ADDRESS__)
#  define FRAMES_ASAN 1
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer)
#    define FRAMES_ASAN 1
#  endif
#endif
#if !defined(FRAMES_ASAN)
#  define FRAMES_ASAN 0
#endif
#if FRAMES_ASAN
#  include <sanitizer/asan_interface.h>
#endif

// Rebuilding a receiver from where its operation is takes offsetof and
// stepping outward from a member (see detail::before). Everything here is
// standard-layout if what it's given is, but the senders, functions, values
// and receivers it's given needn't be. offsetof is then only conditionally
// supported; GCC and Clang support it.
#if defined(__GNUC__)
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Winvalid-offsetof"
#endif

namespace frames::typestate
{
  namespace ex = stdexec;

  // How an operation ends; see above.
  struct eager_teardown
  {};

  struct forward_results
  {};

  // When an operation's first phase is entered: by connect, or by start.
  // Either way, connect stores the sender and binds the operation to it.
  struct connect_entry
  {};

  struct start_entry
  {};

  // Where values one phase hands to the next are kept: let_value's values.
  struct carried_layout  // beside the phases, for the whole operation, as stdexec does
  {};

  struct scoped_layout  // beside the phases, for as long as the phase that uses it
  {};

  // Where a sender's data lives once it's connected: in the sender, stored
  // once at the root, which every operation below binds to; or split among
  // the operations by connect, each moving in the parts it uses.
  struct stored_sender
  {};

  struct split_sender
  {};

  // Element I of the product that Member points to, as one of a sender's
  // parts.
  template <auto Member, std::size_t I>
  struct element
  {
    auto operator==(element const &) const noexcept -> bool = default;
  };

  // The parts of a sender that its operation uses, as pointers to members,
  // or as an element of one.
  template <auto... Members>
  struct parts
  {};

  // The four policies, chosen together for a tree of operations.
  template <class Ending, class Layout, class Entry, class Data>
  struct policies
  {
    using ending = Ending;
    using layout = Layout;
    using entry  = Entry;
    using data   = Data;
  };

  using default_policies = policies<eager_teardown, carried_layout, connect_entry, stored_sender>;

  // What an operation asks its receiver's environment for its policies. It's
  // a forwarding query, so the operations in a tree all see the policies
  // asked for at its top, unless something in between asks for others.
  struct get_policies_t
  {
    template <class Env>
      requires requires(Env const & env, get_policies_t const & tag) { env.query(tag); }
    constexpr auto operator()(Env const & env) const noexcept
    {
      return env.query(*this);
    }

    static constexpr auto query(ex::forwarding_query_t) noexcept -> bool
    {
      return true;
    }
  };

  inline constexpr get_policies_t get_policies{};

  // The policies Env asks for, or default_policies.
  template <class Env>
  struct policies_of
  {
    using type = default_policies;
  };

  template <class Env>
    requires std::invocable<get_policies_t const &, Env const &>
  struct policies_of<Env>
  {
    using type = std::decay_t<std::invoke_result_t<get_policies_t const &, Env const &>>;
  };

  template <class Env>
  using policies_of_t = typename policies_of<Env>::type;

  template <class... Env>
  struct ending_of;

  template <class Env>
  struct ending_of<Env>
  {
    using type = typename policies_of_t<Env>::ending;
  };

  // The Ending policy Env asks for, for completion signatures.
  template <class... Env>
  using ending_of_t = typename ending_of<Env...>::type;

  // An environment asking for the policies P.
  template <class P>
  struct policies_env
  {
    constexpr auto query(get_policies_t) const noexcept -> P
    {
      return {};
    }
  };

  //////////////////////////////////////////////////////////////////////////////
  // Completion signatures, computed with the helpers in
  // <exec/completion_signatures.hpp>.

  namespace detail
  {
    template <class... Ts>
    struct type_list
    {};

    template <class T, class... Ts>
    consteval auto index_of() -> unsigned char
    {
      constexpr bool same[] = {std::is_same_v<T, Ts>...};
      for (unsigned char i = 0; i < sizeof...(Ts); ++i)
      {
        if (same[i])
        {
          return i;
        }
      }
      return 0xff;
    }

    // Whether T is one of List's types.
    template <class List, class T>
    inline constexpr bool in_list = false;

    template <class... Ts, class T>
    inline constexpr bool in_list<type_list<Ts...>, T> = (std::is_same_v<Ts, T> || ...);

    using eptr_completion = ex::completion_signatures<ex::set_error_t(std::exception_ptr)>;

    // Passes Tag's completions through with their arguments decayed.
    template <class Tag>
    using decayed = exec::transform_arguments<Tag, std::decay_t>;

    // type_list<As...>, and type_list<Tag, As...>, for a Tag(As...).
    template <class Sig>
    struct sig_lists;

    template <class Tag, class... As>
    struct sig_lists<Tag(As...)>
    {
      using args = type_list<As...>;
      using all  = type_list<Tag, As...>;
    };

    template <class... Sigs>
    auto args_lists(ex::completion_signatures<Sigs...>)
      -> type_list<typename sig_lists<Sigs>::args...>;

    template <class... Sigs>
    auto
      all_lists(ex::completion_signatures<Sigs...>) -> type_list<typename sig_lists<Sigs>::all...>;

    template <class... Es>
    auto error_types(ex::completion_signatures<ex::set_error_t(Es)...>) -> type_list<Es...>;

    // type_list<type_list<decay_t<As>...>...>, one per distinct decayed
    // set_value_t(As...) in Sigs.
    template <class Sigs>
    using value_lists_t = decltype(args_lists(
      exec::transform_completion_signatures(Sigs(),
                                            decayed<ex::set_value_t>(),
                                            exec::ignore_completion(),
                                            exec::ignore_completion())));

    // type_list<decay_t<Es>...>, one per distinct decayed set_error_t(E) in
    // Sigs.
    template <class Sigs>
    using error_list_t = decltype(error_types(
      exec::transform_completion_signatures(Sigs(),
                                            exec::ignore_completion(),
                                            decayed<ex::set_error_t>(),
                                            exec::ignore_completion())));

    // type_list<Tag, decay_t<As>...> for each Tag(As...) in Sigs, once each.
    template <class Sigs>
    using completion_lists_t = decltype(all_lists(
      exec::transform_completion_signatures(Sigs(),
                                            decayed<ex::set_value_t>(),
                                            decayed<ex::set_error_t>())));

    // set_value_t(decay_t<R>), or set_value_t() for void.
    template <class R>
    consteval auto value_of()
    {
      if constexpr (std::is_void_v<R>)
      {
        return ex::completion_signatures<ex::set_value_t()>();
      }
      else
      {
        return ex::completion_signatures<ex::set_value_t(std::decay_t<R>)>();
      }
    }
  }  // namespace detail

  // Sigs as an operation sends copies of them, made while the phase they
  // come from is still alive: decayed, and copying may throw.
  template <class Sigs>
  consteval auto sent_as_copies(Sigs sigs)
  {
    return exec::transform_completion_signatures(sigs,
                                                 exec::decay_arguments<ex::set_value_t>(),
                                                 exec::decay_arguments<ex::set_error_t>());
  }

  // How an operation sends a completion with Tag when a phase finishes with
  // it under Ending, as a transform for exec::transform_completion_signatures:
  // as it came under forward_results; under eager_teardown, as a copy.
  template <class Ending, class Tag>
  using sent_as_fn = std::conditional_t<std::is_same_v<Ending, eager_teardown>,
                                        exec::decay_arguments<Tag>,
                                        exec::keep_completion<Tag>>;

  // Sigs as an operation sends them when a phase finishes with them under
  // Ending.
  template <class Ending, class Sigs>
  consteval auto sent_as(Sigs sigs)
  {
    if constexpr (std::is_same_v<Ending, eager_teardown>)
    {
      return sent_as_copies(sigs);
    }
    else
    {
      return sigs;
    }
  }

  // Sigs with each set_value_t(As...) replaced by what
  // value_fn.template operator()<As...>() returns, as sent under Ending.
  template <class Ending, class Sigs, class ValueFn>
  consteval auto map_values(Sigs sigs, ValueFn value_fn)
  {
    return sent_as<Ending>(exec::transform_completion_signatures(sigs, value_fn));
  }

  // set_error_t(std::exception_ptr) if May: how an operation reports a
  // failure of its own.
  template <bool May>
  consteval auto eptr_if()
  {
    if constexpr (May)
    {
      return detail::eptr_completion();
    }
    else
    {
      return ex::completion_signatures<>();
    }
  }

  // Whether start enters the first phase (start_entry), and so reports with
  // set_error whatever entering it throws: connecting its children, say.
  // Whether a child's connect can throw isn't worked out here, so an
  // algorithm whose first phase connects one assumes it can, under
  // start_entry; under connect_entry, connect throws it. The same goes for
  // a phase entered by a transition that connects a child: the transition
  // reports it.
  template <class... Env>
  inline constexpr bool start_enters =
    (std::is_same_v<typename policies_of_t<Env>::entry, start_entry> || ...);

  // Whether decayed copies of As... may throw.
  template <class... As>
  inline constexpr bool copy_may_throw = !(std::is_nothrow_constructible_v<std::decay_t<As>, As>
                                           && ...);

  namespace detail
  {
    template <template <class...> class Pred, class Sig>
    struct sig_args_satisfy;

    template <template <class...> class Pred, class Tag, class... As>
    struct sig_args_satisfy<Pred, Tag(As...)> : Pred<As...>
    {};

    template <class... As>
    using copy_may_throw_t = std::bool_constant<copy_may_throw<As...>>;
  }  // namespace detail

  // Whether copying the arguments of a completion in Sigs may throw.
  template <class... Sigs>
  consteval auto any_copy_may_throw(ex::completion_signatures<Sigs...>) -> bool
  {
    return (detail::sig_args_satisfy<detail::copy_may_throw_t, Sigs>::value || ...);
  }

  namespace detail
  {
    // Bytes that AddressSanitizer reports any access to until they're
    // unpoisoned, and that are unpoisoned again when this is destroyed.
    template <std::size_t Size, std::size_t Align>
    struct guarded_bytes
    {
      guarded_bytes() noexcept
      {
        poison(Size);
      }

      guarded_bytes(guarded_bytes&&) = delete;

#if FRAMES_ASAN
      ~guarded_bytes()
      {
        unpoison(Size);
      }
#endif

      void poison([[maybe_unused]] std::size_t size) noexcept
      {
#if FRAMES_ASAN
        __asan_poison_memory_region(bytes, size);
#endif
      }

      void unpoison([[maybe_unused]] std::size_t size) noexcept
      {
#if FRAMES_ASAN
        __asan_unpoison_memory_region(bytes, size);
#endif
      }

      alignas(Align) std::byte bytes[Size];
    };

    // One of Ts, or none of them yet. Unlike an object made in an array of
    // bytes, each is a subobject of this, whose address it shares: they're
    // pointer-interconvertible, however deeply rest nests, so a pointer to one
    // converts to a pointer to this.
    template <class T, class... Ts>
    union one_of
    {
      one_of() noexcept {}

      one_of(one_of&&) = delete;

      ~one_of()
        requires(std::is_trivially_destructible_v<T> && ... && std::is_trivially_destructible_v<Ts>)
      = default;

      // Whoever constructed the one that's live destroys it.
      ~one_of() {}

      T             first;
      one_of<Ts...> rest;
    };

    template <class T>
    union one_of<T>
    {
      one_of() noexcept {}

      one_of(one_of&&) = delete;

      ~one_of()
        requires std::is_trivially_destructible_v<T>
      = default;

      ~one_of() {}

      T first;
    };

    // Constructs the one at index I, starting the lifetimes of the unions
    // that hold it on the way.
    template <std::size_t I, class T, class... Ts, class... Args>
    auto construct_in(one_of<T, Ts...>& u, Args&&... args) -> auto&
    {
      if constexpr (I == 0)
      {
        return *::new (static_cast<void*>(std::addressof(u.first))) T(static_cast<Args&&>(args)...);
      }
      else
      {
        auto* rest = ::new (static_cast<void*>(std::addressof(u.rest))) one_of<Ts...>();
        return detail::construct_in<I - 1>(*rest, static_cast<Args&&>(args)...);
      }
    }

    template <std::size_t I, class T, class... Ts>
    auto get_in(one_of<T, Ts...>& u) noexcept -> auto&
    {
      if constexpr (I == 0)
      {
        return u.first;
      }
      else
      {
        return detail::get_in<I - 1>(u.rest);
      }
    }

    // A one_of whose bytes AddressSanitizer guards, as guarded_bytes does.
    template <class... Ts>
    struct guarded_union
    {
      using union_t = one_of<Ts...>;

      guarded_union() noexcept
      {
        poison(sizeof(union_t));
      }

      guarded_union(guarded_union&&) = delete;

#if FRAMES_ASAN
      ~guarded_union()
      {
        unpoison(sizeof(union_t));
      }
#endif

      void poison([[maybe_unused]] std::size_t size) noexcept
      {
#if FRAMES_ASAN
        __asan_poison_memory_region(std::addressof(u), size);
#endif
      }

      void unpoison([[maybe_unused]] std::size_t size) noexcept
      {
#if FRAMES_ASAN
        __asan_unpoison_memory_region(std::addressof(u), size);
#endif
      }

      union_t u;
    };

    // The To that holds what's at member, offset bytes into it. The standard
    // doesn't define walking outward like this, whatever offsetof says. The
    // launder is for a GCC bug (12 to 17, at least) that isn't about that: if
    // a function that isn't inlined returns an object with a pointer into its
    // own middle, GCC takes the pointer to point to the object's start.
    // Stepping back from it then seems to leave the object, and a write made
    // through the result can be lost.
    template <class To, class Member>
    auto before(Member* member, std::size_t offset) noexcept -> To*
    {
      return std::launder(reinterpret_cast<To*>(reinterpret_cast<std::byte*>(member) - offset));
    }

    // What Op holds instead of something it doesn't need, Which. Two empty
    // subobjects of one type can't share an address, and Op's child is a
    // subobject of Op, at the same address: so that neither needs padding on
    // the other's account, each has empty types of its own. Constructible from
    // anything, which it ignores.
    template <class Op, auto Which>
    struct absent
    {
      absent() = default;

      template <class... Args>
      constexpr explicit absent(Args&&...) noexcept
      {}
    };

    enum class region
    {
      carried,
      parts,
      live,
      slot_live,
      received,
      scoped,
      active,
      slot
    };

    template <class Op, class Slot>
    struct slot_region
    {
      using type = guarded_union<Slot>;
    };

    template <class Op>
    struct slot_region<Op, void>
    {
      using type = absent<Op, region::slot>;
    };

    // What a phase receives: Phase::received_t if it names one, otherwise
    // void.
    template <class Phase>
    struct received_of
    {
      using type = void;
    };

    template <class Phase>
      requires requires { typename Phase::received_t; }
    struct received_of<Phase>
    {
      using type = typename Phase::received_t;
    };

    // What a phase holds only while it runs: Phase::active_t if it names
    // one, otherwise void.
    template <class Phase>
    struct active_of
    {
      using type = void;
    };

    template <class Phase>
      requires requires { typename Phase::active_t; }
    struct active_of<Phase>
    {
      using type = typename Phase::active_t;
    };

    // What a first phase enters just before itself and keeps until the
    // operation completes: Phase::slot_t if it names one, otherwise void.
    template <class Phase>
    struct slot_of
    {
      using type = void;
    };

    template <class Phase>
      requires requires { typename Phase::slot_t; }
    struct slot_of<Phase>
    {
      using type = typename Phase::slot_t;
    };

    template <class T>
    struct or_monostate
    {
      using type = T;
    };

    template <>
    struct or_monostate<void>
    {
      using type = std::monostate;
    };

    template <class Member>
    struct member_of;

    template <class T, class C>
    struct member_of<T C::*>
    {
      using type = T;
    };

    template <auto Member, std::size_t I>
    struct member_of<element<Member, I>>
    {
      using product_t = typename member_of<std::remove_cv_t<decltype(Member)>>::type;
      using type = std::remove_reference_t<decltype(frames::get<I>(std::declval<product_t&>()))>;
    };

    // No member: what phase_receiver's Part is for a child made at run time.
    template <>
    struct member_of<std::nullptr_t>
    {
      using type = void;
    };

    // The type of the member M points to.
    template <auto M>
    using member_type_t = typename member_of<std::remove_cv_t<decltype(M)>>::type;

    template <class S, class T, class C>
    constexpr auto part_of(S& sndr, T C::* member) noexcept -> auto&
    {
      return sndr.*member;
    }

    template <class S, auto Member, std::size_t I>
    constexpr auto part_of(S& sndr, element<Member, I>) noexcept -> auto&
    {
      return frames::get<I>(sndr.*Member);
    }

    // Whether an operation was bound through a const reference: every
    // phase-based operation is Sndr::opstate<Rcvr, Const> (see
    // phased_sender). Op may be incomplete. Any other Op is a mistake, so
    // there's no answer for it.
    template <class Op>
    struct bound_const;

    template <template <class, bool> class Op, class Rcvr, bool Const>
    struct bound_const<Op<Rcvr, Const>> : std::bool_constant<Const>
    {};

    template <auto A, auto B>
    consteval auto same_member() -> bool
    {
      if constexpr (std::is_same_v<decltype(A), decltype(B)>)
      {
        return A == B;
      }
      else
      {
        return false;
      }
    }

    // Whether `Connects`, what a phase names as `connects`, names the part
    // M points to: Connects is one pointer to a member, or parts<Ms...>
    // for a phase whose children connect several.
    template <class Connects>
    struct connects_of
    {
      template <auto M, auto C>
      static constexpr bool names = same_member<M, C>();
    };

    template <auto... Ms>
    struct connects_of<parts<Ms...>>
    {
      template <auto M, auto>
      static constexpr bool names = (same_member<M, Ms>() || ...);
    };

    template <auto M, auto Connects>
    inline constexpr bool connects_names =
      connects_of<std::remove_cv_t<decltype(Connects)>>::template names<M, Connects>;

    template <class T>
    inline constexpr std::size_t size_of = sizeof(T);

    template <>
    inline constexpr std::size_t size_of<void> = 0;

    template <class T>
    inline constexpr std::size_t align_of = alignof(T);

    template <>
    inline constexpr std::size_t align_of<void> = 1;
  }  // namespace detail

  // What prepare returns to hand values to the phase it prepares (see
  // phased). The values may refer into the dying phase.
  template <class... As>
  struct handover
  {
    std::tuple<As&&...> values;
  };

  template <class... As>
  auto hand_over(As&&... as) noexcept -> handover<As...>
  {
    return {std::forward_as_tuple(static_cast<As&&>(as)...)};
  }

  // Nothing to carry.
  struct nothing
  {};

  // T, const if Const.
  template <bool Const, class T>
  using maybe_const = std::conditional_t<Const, T const, T>;

  // Whether Rcvr is the receiver of an operation held by a phase or a root,
  // rather than by something this header knows nothing about.
  template <class Rcvr>
  concept within_phases = requires { typename Rcvr::within_phases_t; };

  // Env, with Query answered by a value of its own instead: what a phase
  // gives its children to add or replace one query of the operation's
  // environment.
  template <class Query, class Value, class Env>
  struct env_with
  {
    [[nodiscard]]
    auto query(Query) const noexcept -> Value const &
    {
      return value;
    }

    template <class Q, class... As>
      requires(!std::is_same_v<Q, Query>)
           && requires(Env const & env, Q q, As&&... as) { env.query(q, static_cast<As&&>(as)...); }
    [[nodiscard]]
    auto query(Q q, As&&... as) const
      noexcept(noexcept(std::declval<Env const &>().query(q, static_cast<As&&>(as)...)))
        -> decltype(auto)
    {
      return env.query(q, static_cast<As&&>(as)...);
    }

    Value value;
    Env   env;
  };

  // A receiver that names Sndr, the sender it's bound to, made from one that
  // doesn't: Rcvr, and where the sender is. The operation it's given to has
  // been bound, so it and whatever it makes from its sender's parts leave
  // them where they are, whatever Rcvr's environment says to do with a sender
  // that's connected: this one's asks for stored_sender.
  template <class Sndr, class Rcvr>
  struct naming_receiver
  {
    using receiver_concept = ex::receiver_t;

    auto operator==(naming_receiver const &) const noexcept -> bool = default;

    template <class... As>
    void set_value(As&&... as) && noexcept
    {
      ex::set_value(static_cast<Rcvr&&>(rcvr), static_cast<As&&>(as)...);
    }

    template <class E>
    void set_error(E&& e) && noexcept
    {
      ex::set_error(static_cast<Rcvr&&>(rcvr), static_cast<E&&>(e));
    }

    void set_stopped() && noexcept
    {
      ex::set_stopped(static_cast<Rcvr&&>(rcvr));
    }

    [[nodiscard]]
    auto get_env() const noexcept -> decltype(auto)
    {
      using policies_t = policies_of_t<ex::env_of_t<Rcvr>>;
      if constexpr (std::is_same_v<typename policies_t::data, stored_sender>)
      {
        return ex::get_env(rcvr);
      }
      else
      {
        using stored_t = policies<typename policies_t::ending,
                                  typename policies_t::layout,
                                  typename policies_t::entry,
                                  stored_sender>;
        return env_with<get_policies_t, stored_t, ex::env_of_t<Rcvr>>{{}, ex::get_env(rcvr)};
      }
    }

    [[nodiscard]]
    auto bound_sender() const noexcept -> Sndr&
    {
      return *sndr;
    }

    STDEXEC_ATTRIBUTE(no_unique_address) Rcvr rcvr;
    Sndr* sndr;
  };

  // What an operation of type Op stores of its receiver, and how it gets it
  // back: nothing, if the receiver can be rebuilt from where the operation
  // is. get(op) is then a receiver equal to the one it was given, or else a
  // reference to it.
  template <class Op, class Rcvr>
  struct receiver_store
  {
    static constexpr bool rebuilds = false;

    explicit receiver_store(Rcvr& r)
      : rcvr(static_cast<Rcvr&&>(r))
    {}

    auto get(Op*) noexcept -> Rcvr&
    {
      return rcvr;
    }

    // To complete it.
    auto take(Op*) noexcept -> Rcvr&&
    {
      return static_cast<Rcvr&&>(rcvr);
    }

    STDEXEC_ATTRIBUTE(no_unique_address) Rcvr rcvr;
  };

  template <class Op, class Rcvr>
    requires ex::inlinable_receiver<Rcvr, Op>
  struct receiver_store<Op, Rcvr>
  {
    static constexpr bool rebuilds = true;

    explicit receiver_store(Rcvr&) noexcept {}

    auto get(Op* op) noexcept -> Rcvr
    {
      return Rcvr::make_receiver_for(op);
    }

    auto take(Op* op) noexcept -> Rcvr
    {
      return Rcvr::make_receiver_for(op);
    }
  };

  // Of a naming_receiver whose own receiver can be rebuilt, where the sender
  // is.
  template <class Op, class Sndr, class Rcvr>
    requires ex::inlinable_receiver<Rcvr, Op>
  struct receiver_store<Op, naming_receiver<Sndr, Rcvr>>
  {
    static constexpr bool rebuilds = true;

    explicit receiver_store(naming_receiver<Sndr, Rcvr>& r) noexcept
      : sndr(r.sndr)
    {}

    auto get(Op* op) noexcept -> naming_receiver<Sndr, Rcvr>
    {
      return {Rcvr::make_receiver_for(op), sndr};
    }

    auto take(Op* op) noexcept -> naming_receiver<Sndr, Rcvr>
    {
      return get(op);
    }

    Sndr* sndr;
  };

  // Whether Rcvr's environment asks for stored_sender.
  template <class Rcvr>
  inline constexpr bool asks_for_stored_sender =
    std::is_same_v<typename policies_of_t<ex::env_of_t<Rcvr>>::data, stored_sender>;

  // Whether an operation made from a sender used as Self only reads the
  // sender: when it's bound without consuming (Self is const), or connected
  // as an lvalue, which copies it and reads the copy.
  template <class Self>
  inline constexpr bool reads_only = std::is_lvalue_reference_v<Self>
                                  || std::is_const_v<std::remove_reference_t<Self>>;

  // How a sender's member is used when the sender is used as Self: as an
  // rvalue, or as a const lvalue when the operation only reads the sender.
  template <class Self, class T>
  using member_t = std::conditional_t<reads_only<Self>, T const &, T>;

  // Starts a phase's child: what most algorithms do on entering a phase.
  inline constexpr auto start_child = [](auto& phase) noexcept
  {
    ex::start(phase.child);
  };

  //////////////////////////////////////////////////////////////////////////////
  // use_part: makes a child from sndr, a part of an operation's sender, the
  // way the Data policy asks: under stored_sender the part stays where it
  // is, so the child is bound to it (see bind.hpp); under split_sender the
  // child is connected. Either way it consumes the part unless it's const.

  namespace detail
  {
    template <class Sndr, class Rcvr>
    struct part_child
    {
      using type = frames::detail::connect_in_place_t<Sndr, Rcvr>;
    };

    template <class Sndr, class Rcvr>
      requires asks_for_stored_sender<Rcvr>
    struct part_child<Sndr, Rcvr>
    {
      using type = bind_result_t<Sndr, Rcvr>;
    };
  }  // namespace detail

  // Sndr may be const, for a child that only reads it.
  template <class Sndr, class Rcvr>
  using part_child_t = typename detail::part_child<Sndr, Rcvr>::type;

  template <class Sndr, class Rcvr>
  auto use_part(Sndr& sndr, Rcvr rcvr) -> part_child_t<Sndr, Rcvr>
  {
    if constexpr (asks_for_stored_sender<Rcvr>)
    {
      return frames::bind(sndr, static_cast<Rcvr&&>(rcvr));
    }
    else
    {
      return bind_t::connect_in_place(sndr, static_cast<Rcvr&&>(rcvr));
    }
  }

  namespace detail
  {
    // Whether Op is the operation that a Sndr's member connect, or bind,
    // returns for a Rcvr. For Op's receiver to ask while Op is incomplete,
    // which rules out stdexec::connect: it checks whether connecting throws,
    // so it needs Op to be complete.
    template <class Op, class Sndr, class Rcvr>
    concept connected_from =
      std::same_as<Op, decltype(std::declval<Sndr>().connect(std::declval<Rcvr>()))>;

    template <class Op, class Sndr, class Rcvr>
    concept bound_to = std::same_as<Op, frames::detail::member_bind_t<Sndr, Rcvr>>;
  }  // namespace detail

  // How a phase makes the child that completes through a phase_receiver: with
  // use_part from a Sndr, or by connecting a Sndr. made says whether Op is
  // that child, never wrongly saying that it is unless a domain has replaced
  // Sndr with something that connects Sndr to the very same receiver; op_of
  // then doesn't compile.
  template <class Sndr>
  struct child_used
  {
    template <class Rcvr>
    using type = part_child_t<Sndr, Rcvr>;

    template <class Op, class Rcvr>
    static constexpr bool made = (asks_for_stored_sender<Rcvr> && detail::bound_to<Op, Sndr, Rcvr>)
                              || detail::connected_from<Op, Sndr, Rcvr>
                              || detail::connected_from<Op, Sndr&, Rcvr>
                              || detail::connected_from<Op, std::remove_const_t<Sndr>, Rcvr>;
  };

  template <class Sndr>
  struct child_connected
  {
    template <class Rcvr>
    using type = ex::connect_result_t<Sndr, Rcvr>;

    template <class Op, class Rcvr>
    static constexpr bool made = detail::connected_from<Op, Sndr, Rcvr>;
  };

  //////////////////////////////////////////////////////////////////////////////
  // phased: an operation's receiver, a carried region that lives as long as
  // the operation, and storage for whichever phase is live. Its policies are
  // whatever its receiver's environment asks for (get_policies), or
  // default_policies.
  //
  // Algorithms never construct or destroy phases themselves. They call:
  //
  //   the constructor, phased(rcvr, carried, incoming...)
  //       under connect_entry, enters First once everything else is set up,
  //       constructed from the operation, and from the incoming sender too
  //       if the phase connects a part (below). If that throws, no operation
  //       was made, so its destructor needn't consider it. An operation
  //       whose first step depends on what it learns at connect defines
  //       enter_on_connect(incoming...), which the constructor calls
  //       instead.
  //
  //   on_connect<Phase>(incoming...)
  //       from enter_on_connect: enters Phase under connect_entry, and does
  //       nothing under start_entry (associate, refused by its scope, enters
  //       a phase that has no child). Nothing after it may throw: the phase
  //       it entered would never end.
  //
  //   part<M>()
  //       the part of the operation's sender that M points to.
  //
  //   live<Phase>()
  //       Phase, while it's live. A phase whose children see an environment
  //       of its own (see phase_receiver) builds it from what this returns.
  //
  //   connect_part<M>(rcvr, incoming...)
  //       from a phase's constructor: the phase's child, made from the part
  //       M points to. The phase names M as `connects`, or names parts<M,
  //       ...> when it has a child for each of several parts.
  //
  //   begin<Phase = First>(then, args...)
  //       from start: under start_entry, enters Phase, constructed from
  //       args...; then calls then(Phase&), e.g. start_child. Under
  //       connect_entry Phase was entered by the constructor and args...
  //       are ignored.
  //
  //   transition<From, To>(prepare, extra...)
  //       from inside From's completion. `prepare(From&)` runs while From and
  //       the completion's arguments are still alive; it may store into the
  //       carried region, and returns a tuple of what To's constructor needs.
  //       Then From is destroyed, To is constructed from that tuple and
  //       `extra...`, and To's `child` is started. `extra...` must not refer
  //       into From. If To receives values (below), prepare returns
  //       hand_over(vs...) instead, and To is constructed from `extra...`.
  //
  //   finish<Phase>(tag, as...)
  //       from inside Phase's completion: completes the operation with
  //       tag(as...).
  //
  //   finish_copies<Phase>(tag, as...)
  //       like finish, but sends copies of as..., which the operation may
  //       only read (it was bound without consuming).
  //
  //   finish_with<Phase>(fn, as...)
  //       from inside Phase's set_value: completes the operation with
  //       set_value(fn(as...)), or set_value() if fn returns void. Under
  //       eager_teardown, fn is called after Phase ends, with copies of
  //       as... in the value categories they arrived in, so the same
  //       overload of fn runs under either ending.
  //
  //   finish_from_slot<Phase>(tag, as...)
  //       like finish, from inside the completion of a child the slot holds
  //       (below), while Phase is live: as... may refer into the slot, which
  //       ends before the receiver is completed, so the operation completes
  //       with rvalue copies, made first.
  //
  //   slot()
  //       the slot, while it's live.
  //
  //   visit_live(fn)
  //       calls fn(Phase&) with the live phase, which must be one fn
  //       accepts: for a completion that doesn't say which phase is live,
  //       such as that of a child the slot holds, connected before anyone
  //       knew which phase would start it.
  //
  // A phase may hold something only while it runs, nested inside it: it names
  // its type as `active_t`, constructible without throwing from the phase and
  // the receiver's environment; a phase that is what active_t needs, as
  // when_all's is a join_scope, hands it over as itself. phased enters it
  // just before the phase starts, by begin or by a transition, and ends it
  // first thing in whichever of transition, finish, finish_copies or
  // finish_with the phase ends with, under either Ending: a completed
  // operation is never running, whatever it still holds. when_all's stop
  // forwarding is one: a callback on the receiver's stop token, which must
  // not outlive the operation's run. An operation is never destroyed while it
  // runs, so nothing records whether one is live.
  //
  // A first phase may also name a `slot_t`: something set up as the
  // operation is entered and kept until it completes, whichever phase is
  // live then, such as the operation of a child connected up front but
  // started by a later phase. phased enters it just before the first phase,
  // constructed from what that phase is, and ends it as the operation
  // completes, under either Ending, after ending the phase if that goes too:
  // a completed operation never holds one, so a third party waiting on
  // something the slot holds isn't left waiting on the operation's
  // destruction. Something that must last until the operation is destroyed
  // belongs in the carried region instead. One byte records whether the
  // slot is live, for the destructor (under connect_entry, an operation
  // destroyed before it starts still holds it) and for failures, which can
  // come before or after it's entered. A child the slot holds completes
  // through a receiver chosen when the slot was entered, so it doesn't know
  // which phase is live then; the byte recording the live phase does, so
  // phased keeps it whenever there's a slot.
  //
  // An exception from any of these completes the operation with
  // set_error(std::current_exception()); under eager_teardown it ends the
  // live phase first. Each exception path knows statically which phase, if
  // any, is live.
  //
  // An operation is in one of three states: connected, from connect until
  // start; running, one phase at a time, from start until its receiver is
  // completed; and completed, until it's destroyed. It's destroyed only
  // when connected or completed, and two policies say what those states
  // hold. Under connect_entry, being connected holds the first phase,
  // entered but not yet started; under start_entry, nothing. Under
  // forward_results, being completed holds the phase the operation
  // completed from; under eager_teardown, nothing, so whatever the receiver
  // gets is copied out of that phase before it ends. When neither state
  // holds a phase (eager_teardown with start_entry) and there's no slot
  // (below), phased keeps no record of the live phase and its destructor
  // destroys only the receiver and the carried region. When both hold it and
  // the operation only ever has the one phase (connect_entry with
  // forward_results), that phase is live for as long as the operation, and
  // there's nothing to record either; a lone phase that transitions to
  // itself says so by defining `reentered`, since entering it again may
  // throw and leave none. Nor is there when no phase has anything to destroy,
  // as is common under stored_sender, where the data is all in the root: the
  // operation is then trivially destructible if everything else it holds is,
  // and so in turn may be the phase that holds it. Otherwise one byte
  // records the live phase, for the destructor and for visit_live.
  // (Under AddressSanitizer the destructor has bytes to unpoison, so no
  // operation is trivially destructible and more of them keep the byte.)
  //
  // A phase may receive values from the phase before it, built from that
  // phase's results while it's still alive, since they may refer into it:
  // let_value's second phase receives the first phase's values. The phase
  // names their type as `received_t` and reads them through received<Phase>.
  // Where they live is the Layout policy's choice, not the algorithm's:
  //
  //   carried_layout
  //       beside the phases, in a variant that lives as long as the
  //       operation state; they're constructed in place.
  //   scoped_layout
  //       beside the phases, in a region entered just before the phase and
  //       ended just after it; they're constructed in place. One region
  //       holds one phase's values at a time, so consecutive phases can't
  //       both receive any.
  //
  // Scoped, the values end with the phase that receives them.
  //
  // Where the operation's sender is kept is the Data policy's choice:
  //
  //   stored_sender
  //       in the root, where connect stored it; part<M>() refers into it,
  //       and connect_part<M> binds the part.
  //   split_sender
  //       nowhere: connect hands the sender to phased, which moves into its
  //       own storage each of the parts the operation uses (Parts), for as
  //       long as the operation, except the parts a first phase connects
  //       as it's entered by connect, which go straight from the incoming
  //       sender into connect, as stdexec's algorithms do. An operation
  //       that only reads its sender (Parts is const) copies the parts
  //       instead, reads them only, and connects its children from them as
  //       const lvalues.
  //
  // Under AddressSanitizer, storage no phase occupies is poisoned, so
  // touching a phase after it has ended (a child that touches its own state
  // after completing, say) is reported. Bytes the next phase reuses are
  // live again, so this catches what eager teardown leaves dead. The same
  // goes for values received under scoped_layout.

  // Op is the operation whose member `phases_` this is. An operation stores
  // no receiver that can be rebuilt from where the operation is
  // (stdexec::inlinable_receiver): receiver() rebuilds it on demand. That
  // takes the algorithm's help, since only it knows which child completes
  // through which receiver: from_child(Tag, child) returns the operation
  // that holds child, most often as
  //
  //   op_of<Phase>(child)
  //       the operation whose phase Phase holds child as `child`.
  //
  //   op_of_slot(child)
  //       the operation whose slot holds child as `child`.
  //
  //   op_of_phase(phase)
  //       the operation that holds phase.
  //
  // They compute addresses and read nothing, so child may still be under
  // construction.
  //
  // All of it relies on an operation being constructed where it stays, as
  // guaranteed elision promises, and on the compiler knowing that. GCC (9 to
  // 17, at least) doesn't, for a trivially destructible class whose copy and
  // move constructors are only implicitly deleted: returning one, it assumes
  // that nothing else can point to it, so it can miss a write made through a
  // receiver, or decide that a rebuilt receiver differs from the original.
  // So every Op deletes its move constructor itself, rather than leave it to
  // phases_, and only an operation within another's phases, or under a root,
  // is trivially destructible: an operation somebody else holds has a
  // destructor, so that its holder, who can't be expected to know this,
  // isn't either.

  template <class Op, class Rcvr, class Parts, class Carried, class First, class... Rest>
  class phased
  {
    using policies_t = policies_of_t<ex::env_of_t<Rcvr>>;
    using Ending     = typename policies_t::ending;
    using Layout     = typename policies_t::layout;
    using Entry      = typename policies_t::entry;
    using Data       = typename policies_t::data;

    static constexpr unsigned char none = 0xff;

    using store_t = receiver_store<Op, Rcvr>;

    // What the connected and completed states hold (see above).
    static constexpr bool connected_holds_phase = std::is_same_v<Entry, connect_entry>;
    static constexpr bool completed_holds_phase = std::is_same_v<Ending, forward_results>;
    static constexpr bool slotted = !std::is_void_v<typename detail::slot_of<First>::type>;
    // Whether First is live from when the constructor returns until the
    // destructor runs.
    static constexpr bool always_live = connected_holds_phase && completed_holds_phase
                                     && sizeof...(Rest) == 0 && !slotted
                                     && !requires { typename First::reentered; };
    static constexpr bool scoped = std::is_same_v<Layout, scoped_layout>;

    // Whether ending Phase, and the values it received if they end with it,
    // does anything.
    template <class Phase>
    static consteval auto ends_trivially() -> bool
    {
      if constexpr (!std::is_trivially_destructible_v<Phase>)
      {
        return false;
      }
      else if constexpr (!scoped || !receives<Phase>)
      {
        return true;
      }
      else
      {
        return std::is_trivially_destructible_v<received_t<Phase>>;
      }
    }

    // Whether the destructor may find a phase, or a slot, that it must end.
    static constexpr bool destructor_ends_phase = (connected_holds_phase || completed_holds_phase)
                                               && !(ends_trivially<First>() && ...
                                                    && ends_trivially<Rest>());
    // A slot's child may complete whichever phase is live (see visit_live).
    static constexpr bool track_live = slotted || (destructor_ends_phase && !always_live);

    template <class Phase>
    static constexpr unsigned char index_of = detail::index_of<Phase, First, Rest...>();

    template <class Phase>
    using received_t = typename detail::received_of<Phase>::type;

    template <class Phase>
    static constexpr bool receives = !std::is_void_v<received_t<Phase>>;

    template <class Phase>
    using active_t = typename detail::active_of<Phase>::type;

    // Whether Phase may be entered first: it receives nothing, since no
    // phase came before it, and only First has a slot. Under split_sender,
    // the parts First connects on entry go straight from the incoming
    // sender into connect, so any other phase entered first must not
    // connect any of them.
    template <auto... Ms>
    static consteval auto any_connected_on_entry(parts<Ms...>) -> bool
    {
      return (connected_on_entry<Ms> || ...);
    }

    template <class Phase>
    static consteval auto connects_entry_part() -> bool
    {
      if constexpr (!requires { Phase::connects; })
      {
        return false;
      }
      else if constexpr (requires { any_connected_on_entry(Phase::connects); })
      {
        return any_connected_on_entry(Phase::connects);
      }
      else
      {
        return connected_on_entry<Phase::connects>;
      }
    }

    template <class Phase>
    static consteval auto check_entry() -> bool
    {
      static_assert(index_of<Phase> != none, "not one of this operation's phases");
      static_assert(!receives<Phase>,
                    "a phase entered first follows no phase, so it receives nothing");
      static_assert(std::is_same_v<Phase, First> || !has_slot,
                    "an operation whose first phase has a slot always enters that phase first");
      static_assert(std::is_same_v<Phase, First> || !connects_entry_part<Phase>(),
                    "a part the first phase connects on entry isn't kept for another phase");
      return true;
    }

    using live_t =
      std::conditional_t<track_live, unsigned char, detail::absent<Op, detail::region::live>>;

    static constexpr bool split = std::is_same_v<Data, split_sender>;

    // Whether the operation only reads its sender, so that under
    // split_sender its parts are copied, and part<M>() gives them out as
    // const.
    static constexpr bool read_only = std::is_const_v<Parts>;

    // What the first phase enters just before itself, if anything.
    using slot_t = typename detail::slot_of<First>::type;

    static constexpr bool has_slot = !std::is_void_v<slot_t>;

    // Whether T, the first phase or its slot, names M as a part it connects.
    template <class T, auto M>
    static constexpr bool connects_on_entry = []
    {
      if constexpr (requires { T::connects; })
      {
        return detail::connects_names<M, T::connects>;
      }
      else
      {
        return false;
      }
    }();

    // Whether M is a part the first phase or its slot connects as they're
    // entered by connect, straight from the incoming sender.
    template <auto M>
    static constexpr bool connected_on_entry = []
    {
      if constexpr (split && connected_holds_phase)
      {
        return connects_on_entry<First, M> || connects_on_entry<slot_t, M>;
      }
      else
      {
        return false;
      }
    }();

    // Where split_sender keeps the parts: one element per part, empty for
    // a part connected on entry.
    template <class P>
    struct split_parts;

    template <auto... Ms>
    struct split_parts<parts<Ms...>>
    {
      using product_t = product<std::conditional_t<connected_on_entry<Ms>,
                                                   detail::absent<Op, Ms>,
                                                   detail::member_type_t<Ms>>...>;

      // Takes the parts straight from the sender: a function returning a
      // product_t might not have its result elided into parts_, which is
      // [[no_unique_address]].
      struct type : product_t
      {
        template <class S>
        explicit type(S& sndr)
          : product_t(take<Ms>(sndr)...)
        {}
      };

      template <auto M>
      static constexpr std::size_t index = []
      {
        std::size_t i     = 0;
        std::size_t found = sizeof...(Ms);
        ((found = detail::same_member<M, Ms>() ? i : found, ++i), ...);
        return found;
      }();

      template <auto M, class S>
      static auto take(S& sndr) noexcept -> decltype(auto)
      {
        if constexpr (connected_on_entry<M>)
        {
          return detail::absent<Op, M>();
        }
        else if constexpr (read_only)
        {
          return (std::as_const(detail::part_of(sndr, M)));
        }
        else
        {
          return static_cast<detail::member_type_t<M>&&>(detail::part_of(sndr, M));
        }
      }
    };

    using parts_t = std::conditional_t<split, split_parts<std::remove_const_t<Parts>>, void>;
    using parts_storage_t =
      std::conditional_t<split,
                         typename split_parts<std::remove_const_t<Parts>>::type,
                         detail::absent<Op, detail::region::parts>>;

   public:
    // Under split_sender, `incoming` is the sender being connected; the
    // parts the operation uses are moved out of it, or copied if the
    // operation only reads it.
    template <class CarriedInit, class... Incoming>
    phased(Rcvr rcvr, CarriedInit&& carried, Incoming&... incoming)
      : rcvr_(rcvr)
      , carried_(static_cast<CarriedInit&&>(carried))
      , parts_(incoming...)
    {
      static_assert(sizeof...(Incoming) == (split ? 1 : 0),
                    "split_sender connects from the incoming sender, and stored_sender binds to "
                    "the stored one");
      if constexpr (store_t::rebuilds && std::equality_comparable<Rcvr>)
      {
        // Whatever holds the operation must have it where from_child says.
        STDEXEC_ASSERT(receiver() == rcvr);
      }
      // Reached through this, not through the operation's own idea of where
      // it is: nothing else may lead to an object under construction.
      [[maybe_unused]]
      Op* op = op_of_phased(this);
      if constexpr (requires { op->enter_on_connect(incoming...); })
      {
        op->enter_on_connect(incoming...);
      }
      else
      {
        on_connect<First>(incoming...);
      }
    }

    phased(phased&&) = delete;

    ~phased()
      requires(!destructor_ends_phase && !slotted && within_phases<Rcvr>)
    = default;

    ~phased()
    {
      if constexpr (track_live)
      {
        destroy_live();
      }
      else if constexpr (always_live)
      {
        leave<First>();
      }
      end_slot();
    }

    auto carried() noexcept -> Carried&
    {
      return carried_;
    }

    // The operation's receiver: a reference to it, or if it isn't stored, a
    // receiver equal to it.
    auto receiver() noexcept -> decltype(auto)
    {
      return rcvr_.get(op_of_phased(this));
    }

    template <class Phase>
    static auto op_of_phase(Phase* phase) noexcept -> Op*
    {
      static_assert(index_of<Phase> != none, "not one of this operation's phases");
      return op_of_phased(phased_of<&phased::storage_>(phase, offsetof(phased, storage_)));
    }

    template <class Phase, class Child>
    static auto op_of(Child* child) noexcept -> Op*
    {
      static_assert(std::is_same_v<Child, decltype(Phase::child)>,
                    "a receiver can only be rebuilt from the operation it was connected to");
      return op_of_phase(detail::before<Phase>(child, offsetof(Phase, child)));
    }

    template <class Child, class Slot = slot_t>
    static auto op_of_slot(Child* child) noexcept -> Op*
    {
      static_assert(std::is_same_v<Child, decltype(Slot::child)>,
                    "a receiver can only be rebuilt from the operation it was connected to");
      return op_of_phased(
        phased_of<&phased::slot_>(detail::before<Slot>(child, offsetof(Slot, child)),
                                  offsetof(phased, slot_)));
    }

    // Phase, while it's live: for its children's environments and its
    // completions, which can only happen while it is.
    template <class Phase>
    auto live() noexcept -> Phase&
    {
      return get<Phase>();
    }

    template <class Slot = slot_t>
      requires has_slot
    auto slot() noexcept -> Slot&
    {
      return detail::get_in<0>(slot_.u);
    }

    // Nothing may touch the operation once fn has returned, if fn finished
    // it, so live_ isn't read again after fn is called.
    template <class Fn>
      requires track_live
    void visit_live(Fn fn) noexcept
    {
      bool const visited = [&]<std::size_t... Is>(std::index_sequence<Is...>)
      {
        return (visit_if<std::tuple_element_t<Is, std::tuple<First, Rest...>>>(fn) || ...);
      }(std::index_sequence_for<First, Rest...>());
      STDEXEC_ASSERT(visited);
      (void) visited;
    }

    // The values Phase received, from just before Phase is entered until
    // just after it ends, or under carried_layout until the operation state
    // is destroyed.
    template <class Phase>
      requires receives<Phase>
    auto received() noexcept -> received_t<Phase>&
    {
      if constexpr (scoped)
      {
        return *std::launder(reinterpret_cast<received_t<Phase>*>(scoped_.bytes));
      }
      else
      {
        return std::get<index_of<Phase> + 1>(received_);
      }
    }

    // Called from the constructor's body, once every member is initialized:
    // the first phase's children find their senders through the operation. If
    // this throws, the destructor won't run, so end what was entered.
    template <class Phase, class... Incoming>
    void on_connect([[maybe_unused]] Incoming&... incoming)
    {
      static_assert(check_entry<Phase>());
      if constexpr (connected_holds_phase)
      {
        Op* op = op_of_phased(this);
        if constexpr (requires { slot_t::connects; })
        {
          enter_slot(op, incoming...);
        }
        else
        {
          enter_slot(op);
        }
        STDEXEC_TRY
        {
          if constexpr (requires { Phase::connects; })
          {
            enter<Phase>(op, incoming...);
          }
          else
          {
            enter<Phase>(op);
          }
        }
        STDEXEC_CATCH_ALL
        {
          end_slot();
          STDEXEC_THROW();
        }
      }
    }

    template <auto M>
    auto part() noexcept -> decltype(auto)
    {
      if constexpr (split && read_only)
      {
        static_assert(!connected_on_entry<M>, "the first phase connected this part on entry");
        return std::as_const(frames::get<parts_t::template index<M>>(parts_));
      }
      else if constexpr (split)
      {
        static_assert(!connected_on_entry<M>, "the first phase connected this part on entry");
        return (frames::get<parts_t::template index<M>>(parts_));
      }
      else
      {
        return (detail::part_of(sender(), M));
      }
    }

    template <auto M, class R, class... Incoming>
    auto connect_part(R rcvr, [[maybe_unused]] Incoming&... incoming)
    {
      if constexpr (!split)
      {
        return typestate::use_part(detail::part_of(sender(), M), static_cast<R&&>(rcvr));
      }
      else if constexpr (connected_on_entry<M>)
      {
        static_assert(sizeof...(Incoming) == 1, "a part connected on entry comes from the sender");
        return typestate::use_part(detail::part_of(incoming, M)..., static_cast<R&&>(rcvr));
      }
      else
      {
        return typestate::use_part(part<M>(), static_cast<R&&>(rcvr));
      }
    }

    // Leaves the connected state for the running one: Phase, entered now
    // unless being connected holds it, starts.
    template <class Phase = First, class Then, class... Args>
    void begin(Then then, [[maybe_unused]] Args&&... args) noexcept
    {
      static_assert(check_entry<Phase>());
      if constexpr (connected_holds_phase)
      {
        activate<Phase>();
        then(get<Phase>());
      }
      else
      {
        STDEXEC_TRY
        {
          enter_slot(args...);
          Phase& phase = enter<Phase>(static_cast<Args&&>(args)...);
          activate<Phase>();
          then(phase);
        }
        STDEXEC_CATCH_ALL
        {
          fail();  // no phase was entered; fail ends the slot if it was
        }
      }
    }

    template <class From, class To, class Prepare, class... Extra>
    void transition(Prepare prepare, Extra... extra) noexcept
    {
      static_assert(!always_live, "a phase that transitions to itself must define `reentered`");
      static_assert(!(scoped && receives<From> && receives<To>),
                    "under scoped_layout, consecutive phases can't both receive values");
      deactivate<From>();
      STDEXEC_TRY
      {
        auto bundle = prepare(get<From>());
        if constexpr (receives<To>)
        {
          // Built while From and the completion's arguments are alive.
          receive<To>(std::move(bundle.values));
          leave<From>();
          STDEXEC_TRY
          {
            To& to = enter<To>(extra...);
            activate<To>();
            ex::start(to.child);
          }
          STDEXEC_CATCH_ALL
          {
            leave_received<To>();
            fail();  // no phase is live
          }
        }
        else
        {
          leave<From>();
          STDEXEC_TRY
          {
            To& to = std::apply([&](auto&... parts) -> To&
                                { return enter<To>(std::move(parts)..., extra...); },
                                bundle);
            activate<To>();
            ex::start(to.child);
          }
          STDEXEC_CATCH_ALL
          {
            fail();  // no phase is live
          }
        }
      }
      STDEXEC_CATCH_ALL
      {
        settle<From>();  // prepare or receiving the values threw: From is live
        fail();
      }
    }

    template <class Phase, class Tag, class... As>
    void finish(Tag, As&&... as) noexcept
    {
      complete<Phase, false>([this](auto&&... rs)
                             { Tag()(take_receiver(), static_cast<decltype(rs)&&>(rs)...); },
                             static_cast<As&&>(as)...);
    }

    template <class Phase, class Tag, class... As>
    void finish_copies(Tag, As const &... as) noexcept
    {
      complete<Phase, true>([this](auto&&... cs)
                            { Tag()(take_receiver(), static_cast<decltype(cs)&&>(cs)...); },
                            as...);
    }

    template <class Phase, class Fn, class... As>
    void finish_with(Fn& fn, As&&... as) noexcept
    {
      complete<Phase, false>(
        [&](auto&&... args)
        { complete_with([&]() -> decltype(auto) { return fn(static_cast<As&&>(args)...); }); },
        static_cast<As&&>(as)...);
    }

    template <class Phase, class Tag, class... As>
      requires has_slot
    void finish_from_slot(Tag, As&&... as) noexcept
    {
      complete<Phase, true>([this](auto&&... cs)
                            { Tag()(take_receiver(), static_cast<decltype(cs)&&>(cs)...); },
                            static_cast<As&&>(as)...);
    }

   private:
    // The sender the operation is bound to: const if it only reads it,
    // whether or not its receiver says so.
    auto sender() noexcept -> decltype(auto)
    {
      using sndr_t = std::remove_reference_t<decltype(receiver().bound_sender())>;
      return static_cast<maybe_const<read_only, sndr_t>&>(receiver().bound_sender());
    }

    // The operation's phases, from one of the members of the guarded union
    // that Region points to, which starts offset bytes into them.
    template <auto Region, class Member>
    static auto phased_of(Member* member, std::size_t offset) noexcept -> phased*
    {
      using region_t = detail::member_type_t<Region>;
      using union_t  = typename region_t::union_t;
      // Pointer-interconvertible ([basic.compound]).
      auto* u = reinterpret_cast<union_t*>(member);
      return detail::before<phased>(u, offset + offsetof(region_t, u));
    }

    static auto op_of_phased(phased* self) noexcept -> Op*
    {
      return detail::before<Op>(self, offsetof(Op, phases_));
    }

    // The receiver, to complete it.
    auto take_receiver() noexcept -> decltype(auto)
    {
      return rcvr_.take(op_of_phased(this));
    }

    template <class Call>
    void complete_with(Call call)
    {
      if constexpr (std::is_void_v<decltype(call())>)
      {
        call();
        ex::set_value(take_receiver());
      }
      else
      {
        std::decay_t<decltype(call())> result = call();
        ex::set_value(take_receiver(), std::move(result));
      }
    }

    template <class Phase>
    auto get() noexcept -> Phase&
    {
      return detail::get_in<index_of<Phase>>(storage_.u);
    }

    template <class Phase, class... Args>
    auto enter(Args&&... args) -> Phase&
    {
      static_assert(index_of<Phase> != none, "not one of this operation's phases");
      storage_.unpoison(sizeof(Phase));
      Phase& phase = detail::construct_in<index_of<Phase>>(storage_.u,
                                                           static_cast<Args&&>(args)...);
      if constexpr (track_live)
      {
        live_ = index_of<Phase>;
      }
      return phase;
    }

    template <class Phase>
    void leave() noexcept
    {
      std::destroy_at(&get<Phase>());
      if constexpr (track_live)
      {
        live_ = none;
      }
      if constexpr (receives<Phase>)
      {
        leave_received<Phase>();
      }
      storage_.poison(sizeof(Phase));
    }

    template <class Phase, class Fn>
    auto visit_if(Fn& fn) noexcept -> bool
    {
      if constexpr (std::is_invocable_v<Fn&, Phase&>)
      {
        if (live_ == index_of<Phase>)
        {
          fn(get<Phase>());
          return true;
        }
      }
      return false;
    }

    // Enters the first phase's slot, if it names one.
    template <class... Args>
    void enter_slot([[maybe_unused]] Args&... args)
    {
      if constexpr (has_slot)
      {
        slot_.unpoison(sizeof(slot_t));
        STDEXEC_TRY
        {
          detail::construct_in<0>(slot_.u, args...);
        }
        STDEXEC_CATCH_ALL
        {
          slot_.poison(sizeof(slot_t));
          STDEXEC_THROW();
        }
        slot_live_ = true;
      }
    }

    // Ends the slot, if it's live.
    void end_slot() noexcept
    {
      if constexpr (has_slot)
      {
        if (slot_live_)
        {
          slot_live_ = false;
          std::destroy_at(&slot());
          slot_.poison(sizeof(slot_t));
        }
      }
    }

    // Enters what Phase holds while it runs, if anything.
    template <class Phase>
    void activate() noexcept
    {
      if constexpr (!std::is_void_v<active_t<Phase>>)
      {
        static_assert(std::is_nothrow_constructible_v<active_t<Phase>, Phase&, env_t const &>,
                      "what a phase holds while it runs is entered without throwing");
        active_.unpoison(sizeof(active_t<Phase>));
        ::new (static_cast<void*>(active_.bytes))
          active_t<Phase>(get<Phase>(), ex::get_env(receiver()));
      }
    }

    template <class Phase>
    void deactivate() noexcept
    {
      if constexpr (!std::is_void_v<active_t<Phase>>)
      {
        std::destroy_at(std::launder(reinterpret_cast<active_t<Phase>*>(active_.bytes)));
        active_.poison(sizeof(active_t<Phase>));
      }
    }

    // While the dying phase is alive: constructs the values Phase receives in
    // place.
    template <class Phase, class Values>
    void receive(Values&& values)
    {
      if constexpr (scoped)
      {
        using values_t = received_t<Phase>;
        scoped_.unpoison(sizeof(values_t));
        STDEXEC_TRY
        {
          std::apply(
            [this](auto&&... as)
            {
              ::new (static_cast<void*>(scoped_.bytes))
                values_t(static_cast<decltype(as)&&>(as)...);
            },
            static_cast<Values&&>(values));
        }
        STDEXEC_CATCH_ALL
        {
          scoped_.poison(sizeof(values_t));
          STDEXEC_THROW();
        }
      }
      else
      {
        std::apply(
          [this](auto&&... as)
          { received_.template emplace<index_of<Phase> + 1>(static_cast<decltype(as)&&>(as)...); },
          static_cast<Values&&>(values));
      }
    }

    // Ends the values Phase received, unless they're carried.
    template <class Phase>
    void leave_received() noexcept
    {
      if constexpr (scoped)
      {
        std::destroy_at(&received<Phase>());
        scoped_.poison(sizeof(received_t<Phase>));
      }
    }

    // Enters the completed state from Phase: ends Phase, unless being
    // completed holds it, in which case the destructor will.
    template <class Phase>
    void settle() noexcept
    {
      if constexpr (!completed_holds_phase)
      {
        leave<Phase>();
      }
    }

    // From inside Phase's completion, completes the operation: Phase stops
    // running, the operation settles, the slot ends, and deliver completes
    // the receiver.
    // If Phase ends as the operation settles, or Copy asks for copies,
    // deliver gets rvalue copies of as..., made while Phase is alive;
    // otherwise as... themselves. Whatever deliver throws completes the
    // receiver with set_error.
    template <class Phase, bool Copy, class Deliver, class... As>
    void complete(Deliver deliver, As&&... as) noexcept
    {
      deactivate<Phase>();
      if constexpr (Copy || !completed_holds_phase)
      {
        STDEXEC_TRY
        {
          std::tuple<std::decay_t<As>...> copies(static_cast<As&&>(as)...);
          settle<Phase>();
          end_slot();
          deliver_or_fail(deliver, std::move(copies));
        }
        STDEXEC_CATCH_ALL
        {
          settle<Phase>();  // only copying can throw here: Phase is live
          fail();
        }
      }
      else
      {
        end_slot();
        deliver_or_fail(deliver, std::forward_as_tuple(static_cast<As&&>(as)...));
      }
    }

    template <class Deliver, class Args>
    void deliver_or_fail(Deliver& deliver, Args&& args) noexcept
    {
      STDEXEC_TRY
      {
        std::apply(deliver, static_cast<Args&&>(args));
      }
      STDEXEC_CATCH_ALL
      {
        fail();
      }
    }

    void destroy_live() noexcept
    {
      [this]<std::size_t... Is>(std::index_sequence<Is...>)
      {
        ((live_ == Is ? leave<std::tuple_element_t<Is, std::tuple<First, Rest...>>>() : void()),
         ...);
      }(std::index_sequence_for<First, Rest...>());
    }

    // Completes the operation with the exception being handled. The live
    // phase, if any, has ended or settled already.
    void fail() noexcept
    {
      end_slot();
      ex::set_error(take_receiver(), std::current_exception());
    }

    using carried_t = std::conditional_t<std::is_same_v<Carried, nothing>,
                                         detail::absent<Op, detail::region::carried>,
                                         Carried>;

    static constexpr bool any_receive = (receives<Rest> || ...);

    static constexpr std::size_t scoped_size = std::max(
      {detail::size_of<received_t<Rest>>..., std::size_t(0)});
    static constexpr std::size_t scoped_align = std::max(
      {detail::align_of<received_t<Rest>>..., std::size_t(1)});

    using carried_values_t =
      std::conditional_t<!scoped && any_receive,
                         std::variant<std::monostate,
                                      typename detail::or_monostate<received_t<First>>::type,
                                      typename detail::or_monostate<received_t<Rest>>::type...>,
                         detail::absent<Op, detail::region::received>>;

    using scoped_region_t = std::conditional_t<scoped && any_receive,
                                               detail::guarded_bytes<scoped_size, scoped_align>,
                                               detail::absent<Op, detail::region::scoped>>;

    using env_t = ex::env_of_t<Rcvr>;

    static constexpr std::size_t active_size = std::max(
      {detail::size_of<active_t<First>>, detail::size_of<active_t<Rest>>...});
    static constexpr std::size_t active_align = std::max(
      {detail::align_of<active_t<First>>, detail::align_of<active_t<Rest>>...});

    using active_region_t = std::conditional_t<active_size != 0,
                                               detail::guarded_bytes<active_size, active_align>,
                                               detail::absent<Op, detail::region::active>>;

    using slot_region_t = typename detail::slot_region<Op, slot_t>::type;
    using slot_flag_t =
      std::conditional_t<has_slot, bool, detail::absent<Op, detail::region::slot_live>>;

    STDEXEC_ATTRIBUTE(no_unique_address) store_t rcvr_;
    STDEXEC_ATTRIBUTE(no_unique_address) carried_t carried_;
    STDEXEC_ATTRIBUTE(no_unique_address) parts_storage_t parts_;
    STDEXEC_ATTRIBUTE(no_unique_address) live_t live_ { none_or_empty() };
    STDEXEC_ATTRIBUTE(no_unique_address) slot_flag_t slot_live_ {};
    STDEXEC_ATTRIBUTE(no_unique_address) carried_values_t received_;
    STDEXEC_ATTRIBUTE(no_unique_address) scoped_region_t scoped_;
    STDEXEC_ATTRIBUTE(no_unique_address) active_region_t active_;
    STDEXEC_ATTRIBUTE(no_unique_address) slot_region_t slot_;
    detail::guarded_union<First, Rest...> storage_;

    static constexpr auto none_or_empty() noexcept -> live_t
    {
      if constexpr (track_live)
      {
        return none;
      }
      else
      {
        return {};
      }
    }
  };

  // phased<Op, Rcvr, Parts, Carried, First, Next<Ts...>...>, one Next per
  // type_list<Ts...>.
  template <class Op,
            class Rcvr,
            class Parts,
            class Carried,
            class First,
            template <class...> class Next,
            class Lists>
  struct phased_with;

  template <class Op,
            class Rcvr,
            class Parts,
            class Carried,
            class First,
            template <class...> class Next,
            class... Lists>
  struct phased_with<Op, Rcvr, Parts, Carried, First, Next, detail::type_list<Lists...>>
  {
    template <class List>
    struct apply;

    template <class... Ts>
    struct apply<detail::type_list<Ts...>>
    {
      using type = Next<Ts...>;
    };

    using type = phased<Op, Rcvr, Parts, Carried, First, typename apply<Lists>::type...>;
  };

  // Children of one phase that run at once: a count of those still
  // running, as a member of the phase. Each child's completion arrives
  // once, with arrive(); the one that returns true is the last, and nothing
  // else will touch the phase, so the operation may end it.
  class join_count
  {
   public:
    explicit join_count(std::size_t count) noexcept
      : count_(count)
    {}

    join_count(join_count&&) = delete;

    [[nodiscard]]
    auto arrive() noexcept -> bool
    {
      return count_.fetch_sub(1, std::memory_order_acq_rel) == 1;
    }

   private:
    std::atomic<std::size_t> count_;
  };

  // Children of one phase that run at once and stop together: a join_count
  // and a stop source of their own. It's a member of the phase, set up before
  // its children, whose environments carry token(). A child's
  // completion may arrive with stop_and_arrive() instead, to stop the others
  // first.
  //
  // The phase names forwarding<Env> as its active_t (see phased), so that
  // while it runs, stop requests from the operation's environment reach it
  // too; phased ends it before the operation completes, waiting for a request
  // being forwarded on another thread. A stop request from the environment
  // can make the last child complete inside this scope's request_stop, and so
  // end the scope there; stdexec's inplace_stop_source allows its own
  // callbacks to destroy it.
  class join_scope
  {
    struct forward_stop
    {
      ex::inplace_stop_source* source;

      void operator()() const noexcept
      {
        source->request_stop();
      }
    };

   public:
    // Forwards Env's stop requests to a scope for as long as it lives.
    template <class Env>
    class forwarding
    {
      using callback_t = ex::stop_callback_for_t<ex::stop_token_of_t<Env const &>, forward_stop>;

     public:
      forwarding(join_scope& scope, Env const & env) noexcept
        : callback_(ex::get_stop_token(env), forward_stop{&scope.source_})
      {}

     private:
      callback_t callback_;
    };

    explicit join_scope(std::size_t count) noexcept
      : count_(count)
    {}

    [[nodiscard]]
    auto arrive() noexcept -> bool
    {
      return count_.arrive();
    }

    [[nodiscard]]
    auto token() const noexcept -> ex::inplace_stop_token
    {
      return source_.get_token();
    }

    // A child that arrives this way never ends the scope during its own
    // request_stop: until it arrives, the count includes it.
    [[nodiscard]]
    auto stop_and_arrive() noexcept -> bool
    {
      source_.request_stop();
      return arrive();
    }

   private:
    // A member rather than a base, to be standard-layout.
    join_count              count_;
    ex::inplace_stop_source source_;
  };

  // Calls fn(), returning what it threw, if anything.
  template <class Fn>
  auto attempt(Fn fn) noexcept -> std::exception_ptr
  {
    STDEXEC_TRY
    {
      fn();
      return nullptr;
    }
    STDEXEC_CATCH_ALL
    {
      return std::current_exception();
    }
  }

  namespace detail
  {
    // How a phase_receiver's child is made, if it doesn't say.
    template <class Makes, class Op, auto Part>
    struct makes_of
    {
      using type = Makes;
    };

    template <class Op, auto Part>
    struct makes_of<void, Op, Part>
    {
      using type = child_used<maybe_const<bound_const<Op>::value, member_type_t<Part>>>;
    };

    template <class Makes, class Op, auto Part>
    using makes_of_t = typename makes_of<Makes, Op, Part>::type;
  }  // namespace detail

  // The receiver a phase's child completes through. `Tag` names the phase,
  // or the child when a phase runs several; `Part`, if not null, points to
  // the part of the operation's sender the child is made from, which the
  // child binds to under stored_sender.
  //
  // `Env`, if not void, is the environment the child sees instead of the
  // operation's receiver's: the operation's env(Tag()) returns it, built
  // from what the phase holds (its own stop source, say). Its type is named
  // up front because the operation is incomplete while its phases' children
  // are declared. It should carry over the receiver's environment, policies
  // included, adding or replacing what it must; env_with does that.
  //
  // `Makes`, if not void, says how the phase makes the child (child_used or
  // child_connected); otherwise it's made from Part with use_part. It's how
  // the receiver knows its own child, the only operation it can be rebuilt
  // from: a child that hands it on, as it is, to an operation inside its own
  // gets an operation that stores it.
  template <class Op,
            class Rcvr,
            class Tag,
            auto Part   = nullptr,
            class Env   = void,
            class Makes = void>
  struct phase_receiver
  {
    using receiver_concept = ex::receiver_t;
    using within_phases_t  = void;

    // Op is still incomplete when its child asks, so this can't ask Op.
    template <class ChildOp>
      requires(detail::makes_of_t<Makes, Op, Part>::template made<ChildOp, phase_receiver>)
    static auto make_receiver_for(ChildOp* child) noexcept -> phase_receiver
    {
      return {Op::from_child(Tag(), child)};
    }

    auto operator==(phase_receiver const &) const noexcept -> bool = default;

    template <class... As>
    void set_value(As&&... as) && noexcept
    {
      op->complete(Tag(), ex::set_value, static_cast<As&&>(as)...);
    }

    template <class E>
    void set_error(E&& e) && noexcept
    {
      op->complete(Tag(), ex::set_error, static_cast<E&&>(e));
    }

    void set_stopped() && noexcept
    {
      op->complete(Tag(), ex::set_stopped);
    }

    using env_t = std::conditional_t<std::is_void_v<Env>, ex::env_of_t<Rcvr>, Env>;

    [[nodiscard]]
    auto get_env() const noexcept -> env_t
    {
      if constexpr (std::is_void_v<Env>)
      {
        return ex::get_env(op->phases_.receiver());
      }
      else
      {
        return op->env(Tag());
      }
    }

    // The child sender this phase binds, for a child that binds rather than
    // connects: const if the operation was bound without consuming, so the
    // child is bound the same way.
    [[nodiscard]]
    auto bound_sender() const noexcept -> std::add_lvalue_reference_t<
      maybe_const<detail::bound_const<Op>::value, detail::member_type_t<Part>>>
      requires(!std::is_null_pointer_v<decltype(Part)>)
    {
      return op->phases_.template part<Part>();
    }

    Op* op;
  };

  // What a phase-based sender's bind returns (see bind_sender).
  template <class Sndr, class Rcvr>
  inline constexpr bool finds_sender = names_sender<Rcvr, Sndr> && asks_for_stored_sender<Rcvr>;

  // A class, so that a sender's own base can name it before the sender is
  // complete.
  template <class Sndr, class Rcvr>
  struct bound
  {
    using type = typename std::remove_const_t<Sndr>::template opstate<
      std::conditional_t<finds_sender<Sndr, Rcvr>, Rcvr, naming_receiver<Sndr, Rcvr>>,
      std::is_const_v<Sndr>>;
  };

  template <class Sndr, class Rcvr>
  using bound_t = typename bound<Sndr, Rcvr>::type;

  // The receiver the root binds its sender with: the caller's receiver, plus
  // where the stored sender is. Every bound operation below finds its own
  // sender through its receiver, and rebuilds that receiver from its own
  // address, so the tree holds no pointer to a sender. Sndr is const if the
  // root binds it without consuming.
  template <class Root, class Sndr, class Rcvr>
  struct root_receiver
  {
    using receiver_concept = ex::receiver_t;
    using within_phases_t  = void;

    template <class ChildOp>
      requires detail::bound_to<ChildOp, Sndr, root_receiver>
    static auto make_receiver_for(ChildOp* child) noexcept -> root_receiver
    {
      return {Root::from_child(child)};
    }

    auto operator==(root_receiver const &) const noexcept -> bool = default;

    template <class... As>
    void set_value(As&&... as) && noexcept
    {
      ex::set_value(root->take_receiver(), static_cast<As&&>(as)...);
    }

    template <class E>
    void set_error(E&& e) && noexcept
    {
      ex::set_error(root->take_receiver(), static_cast<E&&>(e));
    }

    void set_stopped() && noexcept
    {
      ex::set_stopped(root->take_receiver());
    }

    [[nodiscard]]
    auto get_env() const noexcept -> ex::env_of_t<Rcvr>
    {
      return ex::get_env(root->receiver());
    }

    [[nodiscard]]
    auto bound_sender() const noexcept -> Sndr&
    {
      return root->stored;
    }

    Root* root;
  };

  // What every typestate sender's connect returns under stored_sender: the
  // sender, stored once, and the operation bound to it. The stored sender is
  // the operation's carried state, all the way down; nothing below it copies
  // the data again. Connected as an rvalue, the sender is moved in and bound
  // through a non-const reference, so the operation may consume it;
  // connected as an lvalue, it's copied in and bound through a const one, so
  // the operation only reads the copy (Const).
  template <class Sndr, class Rcvr, bool Const = false>
  struct root
  {
    using rcvr_t = root_receiver<root, maybe_const<Const, Sndr>, Rcvr>;
    using op_t   = frames::detail::member_bind_t<maybe_const<Const, Sndr>, rcvr_t>;

    using store_t = receiver_store<root, Rcvr>;

    template <class S>
    root(S&& sndr, Rcvr rcvr)
      : rcvr_(rcvr)
      , stored(static_cast<S&&>(sndr))
      , op(stored_ref().bind(rcvr_t{this}))
    {}

    root(root&&) = delete;

    ~root()
      requires within_phases<Rcvr>
    = default;

    // Not trivial, for the sake of whatever holds this (see phased).
    ~root() {}

    static auto from_child(op_t* op) noexcept -> root*
    {
      return detail::before<root>(op, offsetof(root, op));
    }

    auto receiver() noexcept -> decltype(auto)
    {
      return rcvr_.get(this);
    }

    auto take_receiver() noexcept -> decltype(auto)
    {
      return rcvr_.take(this);
    }

    void start() & noexcept
    {
      ex::start(op);
    }

    auto stored_ref() noexcept -> maybe_const<Const, Sndr>&
    {
      return stored;
    }

    STDEXEC_ATTRIBUTE(no_unique_address) store_t rcvr_;
    Sndr stored;
    op_t op;
  };

  // What a phase-based sender's connect returns: under stored_sender, a root
  // storing the sender; under split_sender, the operation itself, which
  // moves the sender's parts out of it, or copies them from a sender
  // connected as an lvalue.
  template <class Sndr, class Rcvr>
  struct connected
  {
    using type = typename std::remove_const_t<Sndr>::template opstate<Rcvr, std::is_const_v<Sndr>>;
  };

  template <class Sndr, class Rcvr>
    requires asks_for_stored_sender<Rcvr>
  struct connected<Sndr, Rcvr>
  {
    using type = root<std::remove_const_t<Sndr>, Rcvr, std::is_const_v<Sndr>>;
  };

  template <class Sndr, class Rcvr>
  using connected_t = typename connected<Sndr, Rcvr>::type;

  template <class Sndr, class Rcvr>
  auto connect_sender(Sndr& sndr, Rcvr rcvr) -> connected_t<Sndr, Rcvr>
  {
    using op_t = connected_t<Sndr, Rcvr>;
    if constexpr (asks_for_stored_sender<Rcvr>)
    {
      return op_t(static_cast<Sndr&&>(sndr), static_cast<Rcvr&&>(rcvr));
    }
    else
    {
      return op_t(static_cast<Rcvr&&>(rcvr), sndr);
    }
  }

  // What a phase-based sender's bind returns, under any policies: an
  // operation that finds the sender through its receiver, which keeps a
  // pointer to the sender if it couldn't name it already.
  template <class Sndr, class Rcvr>
  auto bind_sender(Sndr& sndr, Rcvr rcvr) -> bound_t<Sndr, Rcvr>
  {
    using op_t = bound_t<Sndr, Rcvr>;
    if constexpr (finds_sender<Sndr, Rcvr>)
    {
      STDEXEC_ASSERT(std::addressof(rcvr.bound_sender()) == std::addressof(sndr));
      return op_t(static_cast<Rcvr&&>(rcvr));
    }
    else
    {
      return op_t(naming_receiver<Sndr, Rcvr>{static_cast<Rcvr&&>(rcvr), std::addressof(sndr)});
    }
  }

  // How a phase-based sender's stored sender may be bound: may_consume binds
  // through a non-const reference when it can, so the operation may move
  // from the sender, as connecting an rvalue may; read_only always binds
  // through a const reference, so the stored sender can be bound again.
  struct may_consume
  {};

  struct read_only
  {};

  // The base of every phase-based sender, Derived, whose operations are
  // Derived::opstate<Rcvr, Const>: Const when the operation only reads its
  // sender, bound through a const reference or connected as an lvalue. It
  // connects, under either Data policy, and binds to a stored sender. The
  // base comes first, so Derived is initialized as {{}, ...}.
  //
  // These name their return types rather than deduce them, so that the type
  // of a phase's child is known before the child's class is instantiated,
  // which is when the child asks its receiver whether it's inlinable.
  template <class Derived, class Binding = may_consume>
  struct phased_sender
  {
    using sender_concept = ex::sender_t;

    template <class Rcvr>
    auto connect(Rcvr rcvr) && -> connected_t<Derived, Rcvr>
    {
      return connect_sender(static_cast<Derived&>(*this), static_cast<Rcvr&&>(rcvr));
    }

    // Connected as an lvalue, the operation copies what it uses of the
    // sender and only reads the copy, as when it's bound without consuming.
    template <class Rcvr>
      requires std::copy_constructible<Derived>
    auto connect(Rcvr rcvr) const & -> connected_t<Derived const, Rcvr>
    {
      return connect_sender(static_cast<Derived const &>(*this), static_cast<Rcvr&&>(rcvr));
    }

    template <class Rcvr>
      requires std::is_same_v<Binding, may_consume>
    auto bind(Rcvr rcvr) & -> bound_t<Derived, Rcvr>
    {
      return bind_sender(static_cast<Derived&>(*this), static_cast<Rcvr&&>(rcvr));
    }

    template <class Rcvr>
    auto bind(Rcvr rcvr) const & -> bound_t<Derived const, Rcvr>
    {
      return bind_sender(static_cast<Derived const &>(*this), static_cast<Rcvr&&>(rcvr));
    }
  };

  // From an operation's constructor: the part M points to of the sender
  // being connected, under split_sender, or else of the stored sender.
  template <auto M, class Rcvr, class... Incoming>
  auto peek(Rcvr const & rcvr, Incoming&... incoming) -> decltype(auto)
  {
    if constexpr (sizeof...(Incoming) == 1)
    {
      return (detail::part_of(incoming, M), ...);
    }
    else
    {
      return (detail::part_of(rcvr.bound_sender(), M));
    }
  }

  // sndr, with its operations asking for the policies P.
  template <class P, class Sndr>
  auto with_policies(Sndr&& sndr)
  {
    return ex::write_env(static_cast<Sndr&&>(sndr), policies_env<P>());
  }
}  // namespace frames::typestate

#if defined(__GNUC__)
#  pragma GCC diagnostic pop
#endif
