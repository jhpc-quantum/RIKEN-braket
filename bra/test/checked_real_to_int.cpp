// Compile with BRA_NO_MPI and the desired BRA_REAL_TYPE, including -Ofast.
#include <cmath>
#include <limits>
#include <stdexcept>

#include <bra/types.hpp>
#include <bra/utility/checked_real_to_int.hpp>

namespace
{
  void expect_value(bra::real_type const input, bra::int_type const expected)
  {
    if (bra::utility::checked_real_to_int(input) != expected)
      throw std::runtime_error{"unexpected REAL-to-INT result"};
  }

  void expect_error(bra::real_type const input)
  {
    auto caught = false;
    try { static_cast<void>(bra::utility::checked_real_to_int(input)); }
    catch (std::out_of_range const&) { caught = true; }
    if (not caught) throw std::runtime_error{"invalid REAL-to-INT value was accepted"};
  }
}

int main()
{
  using real = bra::real_type;
  auto const limit = std::ldexp(real{1}, std::numeric_limits<bra::int_type>::digits);
  auto const infinity = std::numeric_limits<real>::infinity();
  auto const below_upper = std::nextafter(limit, -infinity);
  auto const below_lower = std::nextafter(-limit, -infinity);
  auto const above_lower = std::nextafter(-limit, infinity);
  expect_value(real{0}, 0);
  expect_value(-real{0}, 0);
  expect_value(static_cast<real>(3.9), 3);
  expect_value(static_cast<real>(-3.9), -3);
  expect_value(-limit, std::numeric_limits<bra::int_type>::min());
  expect_value(below_upper, static_cast<bra::int_type>(std::trunc(below_upper)));
  expect_value(above_lower, static_cast<bra::int_type>(std::trunc(above_lower)));
  if (std::trunc(below_lower) >= -limit)
    expect_value(below_lower, std::numeric_limits<bra::int_type>::min());
  else
    expect_error(below_lower);
  expect_error(limit);
  expect_error(infinity);
  expect_error(-infinity);
  expect_error(std::numeric_limits<real>::quiet_NaN());
}
