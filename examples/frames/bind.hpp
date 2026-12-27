/*
 * Exploration: bind, connect for a sender that somebody else keeps.
 *
 * connect(sndr, rcvr) returns an operation that owns whatever it needs of
 * sndr. bind(sndr, rcvr) returns one that may refer into sndr instead, so
 * the caller keeps sndr alive and in place until the operation has been
 * destroyed. That saves moving a sender's data into an operation that ends
 * before the sender does, or that's made again and again from one sender.
 *
 *   bind(sndr, rcvr)  with sndr a non-const lvalue
 *       consumes: the operation may move from sndr, as connecting an rvalue
 *       may, so sndr can't be used again.
 *
 *   bind(sndr, rcvr)  with sndr a const lvalue
 *       only reads sndr, which can be bound again, even while this operation
 *       exists if sndr allows it.
 *
 * A sender opts in with a member bind(rcvr), & or const & or both. Any other
 * sender is connected: moved from, or if const, connected as an lvalue or
 * copied. So bind works with every sender. The reverse, a connect made from
 * bind, is the sender's to provide (typestate::root is one), so neither is
 * defined in terms of the other for the same sender.
 *
 * The operation needs nothing from its receiver to find its sender: it can
 * keep the reference. A receiver may offer to save it that, with
 *
 *   rcvr.bound_sender()
 *       a reference to the sender this receiver is bound to: that one, not
 *       some sender that a receiver further out was bound to. It's a member
 *       of the receiver rather than a query of its environment, because
 *       environments get forwarded to operations bound to other senders.
 *
 * With a receiver that's also inlinable (stdexec::inlinable_receiver), the
 * operation then need store neither. An inlinable receiver is only for the
 * operation that its own parent holds: a sender whose bind or connect passes
 * its receiver on, as it is, to an operation it holds must wrap it first.
 *
 * Bind the senders you already have, and connect the ones you've just made:
 * binding one of those means storing it first.
 */
#pragma once

#include <stdexec/execution.hpp>

#include <concepts>
#include <type_traits>
#include <utility>

namespace frames
{
  namespace ex = stdexec;

  // Whether Rcvr offers a reference to the sender it's bound to that can be
  // used as a Sndr& (Sndr is const to only read it).
  template <class Rcvr, class Sndr>
  concept names_sender = requires(Rcvr const & rcvr) {
    { rcvr.bound_sender() } -> std::convertible_to<Sndr&>;
    requires std::is_lvalue_reference_v<decltype(rcvr.bound_sender())>;
    requires std::same_as<std::remove_cvref_t<decltype(rcvr.bound_sender())>,
                          std::remove_const_t<Sndr>>;
  };

  struct bind_t
  {
    template <class Sndr, class Rcvr>
      requires ex::sender<std::remove_const_t<Sndr>> && ex::receiver<Rcvr>
    auto operator()(Sndr& sndr, Rcvr rcvr) const
    {
      if constexpr (requires { sndr.bind(static_cast<Rcvr&&>(rcvr)); })
      {
        return sndr.bind(static_cast<Rcvr&&>(rcvr));
      }
      else
      {
        return connect_in_place(sndr, static_cast<Rcvr&&>(rcvr));
      }
    }

    // The operation would outlive the sender.
    template <class Sndr, class Rcvr>
      requires(!std::is_lvalue_reference_v<Sndr>)
    auto operator()(Sndr&& sndr, Rcvr rcvr) const = delete;

    // What bind does for a sender that can't be bound: connects it, moving
    // from it only if it isn't const.
    template <class Sndr, class Rcvr>
    static auto connect_in_place(Sndr& sndr, Rcvr rcvr)
    {
      if constexpr (!std::is_const_v<Sndr>)
      {
        return ex::connect(static_cast<Sndr&&>(sndr), static_cast<Rcvr&&>(rcvr));
      }
      else if constexpr (requires { ex::connect(sndr, static_cast<Rcvr&&>(rcvr)); })
      {
        return ex::connect(sndr, static_cast<Rcvr&&>(rcvr));
      }
      else
      {
        return ex::connect(std::remove_const_t<Sndr>(sndr), static_cast<Rcvr&&>(rcvr));
      }
    }
  };

  inline constexpr bind_t bind{};

  // Sndr may be const, to name the bind that only reads.
  template <class Sndr, class Rcvr>
  using bind_result_t = decltype(frames::bind(std::declval<Sndr&>(), std::declval<Rcvr>()));
}  // namespace frames
