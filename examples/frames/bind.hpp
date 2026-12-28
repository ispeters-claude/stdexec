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
 * operation then need store neither. An inlinable receiver should be so only
 * for the operation that its own parent holds, since a sender's bind or
 * connect may pass its receiver on, as it is, to an operation inside its own.
 * A receiver can tell by asking the sender what its bind or connect returns,
 * while the operation that wants to know is still incomplete. So bind and
 * connect should name their return types: deducing one instantiates the
 * operation, so the answer isn't known yet when the operation asks, and it
 * stores its receiver.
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

  namespace detail
  {
    // This names the operation's type and no more: an expression that made an
    // operation would need its class to be complete, which it isn't while it
    // asks its receiver whether it's inlinable.
    template <class Sndr, class Rcvr>
    using member_bind_t = decltype(std::declval<Sndr&>().bind(std::declval<Rcvr>()));

    template <class Sndr, class Rcvr>
    concept has_bind = requires { typename member_bind_t<Sndr, Rcvr>; };

    // What connecting a Sndr that stays where it is gives connect: an rvalue
    // of it, or if it's const, an lvalue if that can be connected and
    // otherwise a copy.
    template <class Sndr, class Rcvr>
    struct in_place
    {
      using type = Sndr&&;
    };

    template <class Sndr, class Rcvr>
    struct in_place<Sndr const, Rcvr>
    {
      using type = Sndr;
    };

    template <class Sndr, class Rcvr>
      requires requires { typename ex::connect_result_t<Sndr const &, Rcvr>; }
    struct in_place<Sndr const, Rcvr>
    {
      using type = Sndr const &;
    };

    template <class Sndr, class Rcvr>
    using in_place_t = typename in_place<Sndr, Rcvr>::type;

    template <class Sndr, class Rcvr>
    using connect_in_place_t = ex::connect_result_t<in_place_t<Sndr, Rcvr>, Rcvr>;

    // What bind returns. The type it doesn't return is never named: naming
    // what connect returns may instantiate an operation too soon, as above.
    template <class Sndr, class Rcvr>
    struct bind_result
    {
      using type = connect_in_place_t<Sndr, Rcvr>;
    };

    template <class Sndr, class Rcvr>
      requires has_bind<Sndr, Rcvr>
    struct bind_result<Sndr, Rcvr>
    {
      using type = member_bind_t<Sndr, Rcvr>;
    };
  }  // namespace detail

  struct bind_t
  {
    template <class Sndr, class Rcvr>
      requires ex::sender<std::remove_const_t<Sndr>> && ex::receiver<Rcvr>
    auto operator()(Sndr& sndr, Rcvr rcvr) const -> typename detail::bind_result<Sndr, Rcvr>::type
    {
      if constexpr (detail::has_bind<Sndr, Rcvr>)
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
    static auto connect_in_place(Sndr& sndr, Rcvr rcvr) -> detail::connect_in_place_t<Sndr, Rcvr>
    {
      return ex::connect(static_cast<detail::in_place_t<Sndr, Rcvr>>(sndr),
                         static_cast<Rcvr&&>(rcvr));
    }
  };

  inline constexpr bind_t bind{};

  // Sndr may be const, to name the bind that only reads.
  template <class Sndr, class Rcvr>
  using bind_result_t = decltype(frames::bind(std::declval<Sndr&>(), std::declval<Rcvr>()));
}  // namespace frames
