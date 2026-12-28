#pragma once

#include <stdexec/execution.hpp>

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

// product<Ts...>: a tuple that's standard-layout whenever every element is,
// which std::tuple isn't: its implementations spread the elements over base
// classes. An operation's members have to be standard-layout for offsetof on
// the operation to be more than conditionally supported, and rebuilding a
// receiver relies on that (see typestate.hpp).
//
// stdexec's own __tuple has the same purpose, but it's only standard-layout
// up to eight elements, and with some compilers its empty elements take up
// space. This one keeps four elements side by side and nests the rest, so
// past four it may need more padding than std::tuple.

#if defined(__GNUC__)
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Winvalid-offsetof"
#endif

namespace frames
{
  // Constructs every element of a product from the same arguments, in place,
  // for elements that can't be moved.
  struct each_from_t
  {};

  inline constexpr each_from_t each_from{};

  template <class... Ts>
  struct product;

  template <>
  struct product<>
  {
    static constexpr std::size_t size = 0;

    product() = default;

    template <class... Args>
    explicit product(each_from_t, Args&...) noexcept
    {}
  };

  template <class T0>
  struct product<T0>
  {
    static constexpr std::size_t size = 1;

    product() = default;

    template <class U0>
      requires(!std::same_as<std::remove_cvref_t<U0>, product>)
    explicit product(U0&& u0) noexcept(std::is_nothrow_constructible_v<T0, U0>)
      : v0(static_cast<U0&&>(u0))
    {}

    template <class... Args>
    explicit product(each_from_t, Args&... args)
      : v0(args...)
    {}

    STDEXEC_ATTRIBUTE(no_unique_address) T0 v0;
  };

  template <class T0, class T1>
  struct product<T0, T1>
  {
    static constexpr std::size_t size = 2;

    product() = default;

    template <class U0, class U1>
      requires(!std::same_as<std::remove_cvref_t<U0>, each_from_t>)
    explicit product(U0&& u0, U1&& u1)
      noexcept(std::is_nothrow_constructible_v<T0, U0> && std::is_nothrow_constructible_v<T1, U1>)
      : v0(static_cast<U0&&>(u0))
      , v1(static_cast<U1&&>(u1))
    {}

    template <class... Args>
    explicit product(each_from_t, Args&... args)
      : v0(args...)
      , v1(args...)
    {}

    STDEXEC_ATTRIBUTE(no_unique_address) T0 v0;
    STDEXEC_ATTRIBUTE(no_unique_address) T1 v1;
  };

  template <class T0, class T1, class T2>
  struct product<T0, T1, T2>
  {
    static constexpr std::size_t size = 3;

    product() = default;

    template <class U0, class U1, class U2>
      requires(!std::same_as<std::remove_cvref_t<U0>, each_from_t>)
    explicit product(U0&& u0, U1&& u1, U2&& u2)
      noexcept(std::is_nothrow_constructible_v<T0, U0> && std::is_nothrow_constructible_v<T1, U1>
               && std::is_nothrow_constructible_v<T2, U2>)
      : v0(static_cast<U0&&>(u0))
      , v1(static_cast<U1&&>(u1))
      , v2(static_cast<U2&&>(u2))
    {}

    template <class... Args>
    explicit product(each_from_t, Args&... args)
      : v0(args...)
      , v1(args...)
      , v2(args...)
    {}

    STDEXEC_ATTRIBUTE(no_unique_address) T0 v0;
    STDEXEC_ATTRIBUTE(no_unique_address) T1 v1;
    STDEXEC_ATTRIBUTE(no_unique_address) T2 v2;
  };

  template <class T0, class T1, class T2, class T3, class... Rest>
  struct product<T0, T1, T2, T3, Rest...>
  {
    static constexpr std::size_t size = 4 + sizeof...(Rest);

    product() = default;

    template <class U0, class U1, class U2, class U3, class... Us>
      requires(sizeof...(Us) == sizeof...(Rest)
               && !std::same_as<std::remove_cvref_t<U0>, each_from_t>)
    explicit product(U0&& u0, U1&& u1, U2&& u2, U3&& u3, Us&&... us)
      noexcept(std::is_nothrow_constructible_v<T0, U0> && std::is_nothrow_constructible_v<T1, U1>
               && std::is_nothrow_constructible_v<T2, U2> && std::is_nothrow_constructible_v<T3, U3>
               && (std::is_nothrow_constructible_v<Rest, Us> && ...))
      : v0(static_cast<U0&&>(u0))
      , v1(static_cast<U1&&>(u1))
      , v2(static_cast<U2&&>(u2))
      , v3(static_cast<U3&&>(u3))
      , rest(static_cast<Us&&>(us)...)
    {}

    template <class... Args>
    explicit product(each_from_t, Args&... args)
      : v0(args...)
      , v1(args...)
      , v2(args...)
      , v3(args...)
      , rest(each_from, args...)
    {}

    STDEXEC_ATTRIBUTE(no_unique_address) T0 v0;
    STDEXEC_ATTRIBUTE(no_unique_address) T1 v1;
    STDEXEC_ATTRIBUTE(no_unique_address) T2 v2;
    STDEXEC_ATTRIBUTE(no_unique_address) T3 v3;
    STDEXEC_ATTRIBUTE(no_unique_address) product<Rest...> rest;
  };

  // Element I of p, as an lvalue, const if p is.
  template <std::size_t I, class Product>
  constexpr auto get(Product& p) noexcept -> auto&
  {
    static_assert(I < Product::size, "no such element");
    if constexpr (I == 0)
    {
      return p.v0;
    }
    else if constexpr (I == 1)
    {
      return p.v1;
    }
    else if constexpr (I == 2)
    {
      return p.v2;
    }
    else if constexpr (I == 3)
    {
      return p.v3;
    }
    else
    {
      return frames::get<I - 4>(p.rest);
    }
  }

  // Where element I of Product starts.
  template <class Product, std::size_t I>
  constexpr auto product_offset() noexcept -> std::size_t
  {
    static_assert(I < Product::size, "no such element");
    if constexpr (I == 0)
    {
      return offsetof(Product, v0);
    }
    else if constexpr (I == 1)
    {
      return offsetof(Product, v1);
    }
    else if constexpr (I == 2)
    {
      return offsetof(Product, v2);
    }
    else if constexpr (I == 3)
    {
      return offsetof(Product, v3);
    }
    else
    {
      return offsetof(Product, rest) + frames::product_offset<decltype(Product::rest), I - 4>();
    }
  }

  // Calls fn with p's elements, as lvalues.
  template <class Fn, class Product>
  constexpr auto apply(Fn&& fn, Product& p) -> decltype(auto)
  {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) -> decltype(auto)
    {
      return static_cast<Fn&&>(fn)(frames::get<Is>(p)...);
    }(std::make_index_sequence<Product::size>());
  }
}  // namespace frames

#if defined(__GNUC__)
#  pragma GCC diagnostic pop
#endif
