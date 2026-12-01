#ifndef BRA_UTILITY_CHECKED_REAL_TO_INT_HPP
# define BRA_UTILITY_CHECKED_REAL_TO_INT_HPP

# include <cmath>
# include <limits>
# include <stdexcept>

# include <boost/math/special_functions/fpclassify.hpp>

# include <bra/types.hpp>


namespace bra
{
  namespace utility
  {
    inline auto checked_real_to_int(::bra::real_type const value) -> ::bra::int_type
    {
      // Boost's representation-based classification is also used by the
      // existing APPLY path to handle nonfinite values under fast-math builds.
      if (not boost::math::isfinite(value))
        throw std::out_of_range{"REAL to INT conversion out of range"};
      auto const truncated = std::trunc(value);
      // Both bounds are exactly representable powers of two, unlike INT_MAX
      // when real_type has fewer significand bits than INT.
      auto const limit = std::ldexp(::bra::real_type{1}, std::numeric_limits< ::bra::int_type >::digits);
      if (truncated < -limit or truncated >= limit)
        throw std::out_of_range{"REAL to INT conversion out of range"};
      return static_cast< ::bra::int_type >(truncated);
    }
  } // namespace utility
} // namespace bra


#endif // BRA_UTILITY_CHECKED_REAL_TO_INT_HPP
