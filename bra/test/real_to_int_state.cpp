// Link with non-MPI bra objects, excluding bra.o (which defines main).
#include <stdexcept>
#include <string>
#include <vector>

#include <bra/classical_function.hpp>
#include <bra/classical_function_call.hpp>
#include <bra/nompi_state.hpp>
#include <bra/state.hpp>

int main()
{
  using operation = bra::assign_operation_type;
  using comparison = bra::compare_operation_type;
  auto state = bra::nompi_state{0u, 0u, 1u, 16u, 1u, false, 0.0, 0.0, 0.0, false, 0u, 0};
  state.generate_new_variable("N", bra::variable_type::integer, 2);
  state.generate_new_variable("I", bra::variable_type::integer, 1);
  state.generate_new_variable("R", bra::variable_type::real, 2);
  state.generate_new_variable("ZERO", bra::variable_type::real, 1);
  state.generate_new_variable("Z", bra::variable_type::complex_, 1);
  state.generate_new_variable("E", bra::variable_type::real, 1);
  state.invoke_assign_operation("I", operation::assign, "1");
  state.invoke_assign_operation("N:0", operation::assign, "17");
  state.invoke_assign_operation("N:1", operation::assign, "42");
  state.invoke_assign_operation("E", operation::assign, "2.0");
  state.invoke_jump_operation("PENDING");

  auto expect_failure = [&](std::string const& operand)
  {
    auto caught = false;
    try { state.invoke_assign_operation("N:I", operation::assign, operand); }
    catch (std::out_of_range const& error)
    {
      caught = true;
      if (std::string{error.what()} != "REAL to INT conversion out of range")
        throw std::runtime_error{"unexpected REAL-to-INT diagnostic"};
    }
    if (not caught) throw std::runtime_error{"invalid REAL-to-INT conversion accepted"};
    state.invoke_assert_operation("N:0", comparison::equal_to, "17");
    state.invoke_assert_operation("N:1", comparison::equal_to, "42");
    state.invoke_assert_operation("I", comparison::equal_to, "1");
    if (not state.maybe_label() or *state.maybe_label() != "PENDING")
      throw std::runtime_error{"failed conversion changed pending jump"};
  };

  expect_failure(":INT:1e100");
  state.invoke_assign_operation("R:1", operation::assign, "1e100");
  state.invoke_assign_operation("Z", operation::assign, ":COMPLEX:R:1");
  for (auto const& operand: {":INT:R:I", ":INT::REAL:R:I", ":INT:Z", ":INT::COMPLEX:Z"})
    expect_failure(operand);
  auto bad_index = false;
  try { state.invoke_assign_operation("N::INT:R:I", operation::assign, "3"); }
  catch (std::out_of_range const&) { bad_index = true; }
  if (not bad_index) throw std::runtime_error{"invalid destination index conversion accepted"};
  state.invoke_assert_operation("N:0", comparison::equal_to, "17");
  state.invoke_assert_operation("N:1", comparison::equal_to, "42");

  // Real division produces nonfinite values; test the general path rather
  // than assuming the command-line parser accepts any particular NaN spelling.
  for (auto const& numerator: {"1.0", "-1.0", "0.0"})
  {
    state.invoke_assign_operation("R:1", operation::assign, numerator);
    state.invoke_assign_operation("R:1", operation::divides_assign, "ZERO");
    state.invoke_assign_operation("Z", operation::assign, ":COMPLEX:R:1");
    expect_failure(":INT:R:I");
    expect_failure(":INT:Z");
  }

  auto caught = false;
  try { state.invoke_apply_operation({"E"}, bra::classical_function_id::exp, {":REAL::INT:R:I"}); }
  catch (bra::apply_error const& error)
  {
    caught = true;
    if (std::string{error.what()}.find("REAL to INT conversion out of range") == std::string::npos)
      throw std::runtime_error{"unexpected APPLY conversion diagnostic"};
  }
  if (not caught) throw std::runtime_error{"APPLY accepted invalid REAL-to-INT conversion"};
  state.invoke_assert_operation("E", comparison::equal_to, "2.0");
  state.invoke_assert_operation("N:1", comparison::equal_to, "42");
}
