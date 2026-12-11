#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <iterator>
#include <algorithm>
#include <utility>
#include <random>
#include <chrono>
#include <memory>
#include <limits>

#include <cxxopts.hpp>

#ifndef BRA_NO_MPI
# include <yampi/environment.hpp>
# include <yampi/thread_support.hpp>
# include <yampi/communicator.hpp>
# include <yampi/rank.hpp>
# include <yampi/scatter.hpp>
# include <yampi/wall_clock.hpp>
#endif

#include <ket/utility/integer_exp2.hpp>
#include <ket/utility/integer_log2.hpp>

#include <bra/interpreter.hpp>
#include <bra/state.hpp>
#ifndef BRA_NO_MPI
# include <bra/make_simple_mpi_state.hpp>
# include <bra/make_unit_mpi_state.hpp>
#else
# include <bra/nompi_state.hpp>
#endif


int main(int argc, char* argv[])
{
  std::ios::sync_with_stdio(false);

  using rng_type = std::mt19937_64;
  using seed_type = rng_type::result_type;

#ifdef KET_DEFAULT_NUM_ON_CACHE_QUBITS
  constexpr auto default_num_on_cache_qubits = static_cast<unsigned int>(KET_DEFAULT_NUM_ON_CACHE_QUBITS);
#else // KET_DEFAULT_NUM_ON_CACHE_QUBITS
  constexpr auto default_num_on_cache_qubits = 16u;
#endif // KET_DEFAULT_NUM_ON_CACHE_QUBITS

#ifndef BRA_NO_MPI
  yampi::environment environment{argc, argv, yampi::thread_support::funneled};
  auto const world_communicator = yampi::communicator{yampi::tags::world_communicator};
  auto const world_rank = world_communicator.rank(environment);
  auto const num_processes = world_communicator.size(environment);
  using namespace yampi::literals::rank_literals;
  auto const is_io_root_rank = world_rank == 0_r and yampi::is_io_process(0_r, environment);

  if (environment.thread_support() == yampi::thread_support::single)
  {
    if (is_io_root_rank)
      std::cerr << "multithread environment is required" << std::endl;
    return EXIT_FAILURE;
  }
#endif // BRA_NO_MPI

#ifndef BRA_NO_MPI
  auto options = cxxopts::Options{"bra", "Massively parallel full-state simulator of quantum circuits"};
  options.add_options()
    ("m,mode", "set mode, \"simple\" or \"unit\"", cxxopts::value<std::string>()->default_value("simple"))
    ("f,file", "set the name of input qcx file, or read from standard input if this option is unspecified", cxxopts::value<std::string>())
#ifdef BRAKET_ENABLE_MULTIPLE_USES_OF_BUFFER_FOR_ONE_DATA_TRANSFER_IF_NO_PAGE_EXISTS
    ("buffer-size", "set the number of complex numbers in buffer (meaningful only if the value of page-qubits is 0)", cxxopts::value<unsigned int>()->default_value("65536"))
#endif // BRAKET_ENABLE_MULTIPLE_USES_OF_BUFFER_FOR_ONE_DATA_TRANSFER_IF_NO_PAGE_EXISTS
    ("unit-qubits", "set the number of unit qubits (meaningful only for unit mode)", cxxopts::value<unsigned int>())
    ("unit-processes", "set the number of MPI processes for each unit (meaningful only for unit mode)", cxxopts::value<unsigned int>())
    ("threads", "set the number of threads per process", cxxopts::value<unsigned int>()->default_value("1"))
    ("num-cache-qubits", "set the number of qubits represented by the cache used in gate fusion", cxxopts::value<unsigned int>()->default_value(std::to_string(default_num_on_cache_qubits)))
    ("page-qubits", "set the number of page qubits", cxxopts::value<unsigned int>()->default_value("2"))
    ("seed", "set seed of random number generator", cxxopts::value<seed_type>()->default_value("1"))
    ("h,help", "print this information")
    ;
#else // BRA_NO_MPI
  auto options = cxxopts::Options{"bra", "Full-state simulator of quantum circuits (single-process ver.)"};
  options.add_options()
    ("f,file", "set the name of input qcx file, or read from standard input if this option is unspecified", cxxopts::value<std::string>())
    ("threads", "set the number of threads", cxxopts::value<unsigned int>()->default_value("1"))
    ("num-cache-qubits", "set the number of qubits represented by the cache used in gate fusion", cxxopts::value<unsigned int>()->default_value(std::to_string(default_num_on_cache_qubits)))
    ("seed", "set seed of random number generator", cxxopts::value<seed_type>()->default_value("1"))
    ("h,help", "print this information")
    ;
#endif // BRA_NO_MPI

  auto parse_result = options.parse(argc, argv);

  if (parse_result.count("help"))
  {
#ifndef BRA_NO_MPI
    if (is_io_root_rank)
      std::cout << options.help() << std::endl;
#else // BRA_NO_MPI
    std::cout << options.help() << std::endl;
#endif // BRA_NO_MPI
    return EXIT_SUCCESS;
  }

#ifndef BRA_NO_MPI
  auto const mpi_mode = parse_result["mode"].as<std::string>();
  auto const is_simple = mpi_mode == "simple";
  auto const is_unit = mpi_mode == "unit";
  if (is_unit and ((not parse_result.count("unit-qubits")) or (not parse_result.count("unit-processes"))))
  {
    if (is_io_root_rank)
      std::cerr << "Error: unit-qubits and unit-processes should be specified\n" << options.help() << std::endl;
    return EXIT_FAILURE;
  }

  auto const num_page_qubits = parse_result["page-qubits"].as<unsigned int>();
#ifdef BRAKET_ENABLE_MULTIPLE_USES_OF_BUFFER_FOR_ONE_DATA_TRANSFER_IF_NO_PAGE_EXISTS
  auto const num_elements_in_buffer = parse_result["buffer-size"].as<unsigned int>();

  if (num_elements_in_buffer == 0u)
  {
    if (is_io_root_rank)
      std::cerr << "Error: buffer-size should be greater than 0\n" << options.help() << std::flush;
    return EXIT_FAILURE;
  }
#endif // BRAKET_ENABLE_MULTIPLE_USES_OF_BUFFER_FOR_ONE_DATA_TRANSFER_IF_NO_PAGE_EXISTS

  auto num_unit_qubits = 0u;
  auto num_processes_per_unit = 1u;

  if (is_unit)
  {
    num_unit_qubits = parse_result["unit-qubits"].as<unsigned int>();
    num_processes_per_unit = parse_result["unit-processes"].as<unsigned int>();

    if (num_processes_per_unit == 0u)
    {
      if (is_io_root_rank)
        std::cerr << "Error: unit-processes should be greater than 0\n" << options.help() << std::flush;
      return EXIT_FAILURE;
    }
  }
  else if (not is_simple)
  {
    if (is_io_root_rank)
      std::cerr << "Error: mode should be specified as \"simple\" or \"unit\"\n" << options.help() << std::flush;
    return EXIT_FAILURE;
  }
#endif // BRA_NO_MPI

  auto const num_threads_per_process = parse_result["threads"].as<unsigned int>();
  auto const num_on_cache_qubits = parse_result["num-cache-qubits"].as<unsigned int>();
  auto const given_seed = parse_result["seed"].as<seed_type>();

  if (num_on_cache_qubits >= std::numeric_limits< ::bra::state_integer_type >::digits)
  {
#ifndef BRA_NO_MPI
    if (is_io_root_rank)
#endif // BRA_NO_MPI
      std::cerr << "Error: num-cache-qubits should be less than " << std::numeric_limits< ::bra::state_integer_type >::digits << '\n' << options.help() << std::flush;
    return EXIT_FAILURE;
  }

  std::ifstream possible_input_stream;
  if (parse_result.count("file"))
  {
    auto const filename = parse_result["file"].as<std::string>();
    if (not filename.empty())
    {
      possible_input_stream.open(filename);
      if (not possible_input_stream)
      {
#ifndef BRA_NO_MPI
        if (is_io_root_rank)
          std::cerr << "ERROR: cannot open an input file " << filename << '\n' << options.help() << std::endl;
#else // BRA_NO_MPI
        std::cerr << "ERROR: cannot open an input file " << filename << '\n' << options.help() << std::endl;
#endif // BRA_NO_MPI
        return EXIT_FAILURE;
      }
    }
  }


#ifndef BRA_NO_MPI
  auto interpreter = bra::interpreter{parse_result.count("file") ? possible_input_stream : std::cin, num_unit_qubits, num_processes_per_unit, environment, 0_r, world_communicator};
  if (num_page_qubits != 0u and num_page_qubits >= interpreter.num_lqubits())
  {
    if (is_io_root_rank)
      std::cerr << "Error: the number of page qubits " << num_page_qubits << " must be less than the number of local qubits " << interpreter.num_lqubits() << '\n' << options.help() << std::flush;
    return EXIT_FAILURE;
  }
  if (interpreter.largest_num_operated_qubits() > interpreter.num_lqubits() - num_page_qubits)
  {
    if (is_io_root_rank)
      std::cerr << "Error: the largest number of operated qubits " << interpreter.largest_num_operated_qubits() << " must not exceed the number of non-page qubits " << (interpreter.num_lqubits() - num_page_qubits) << '\n' << options.help() << std::flush;
    return EXIT_FAILURE;
  }

  auto const num_circuits = interpreter.num_circuits();
  if (num_processes % num_circuits != 0u)
  {
    if (is_io_root_rank)
      std::cerr << "Error: the number of MPI processes should be proportional to the number of simulated quantum circuits\n" << options.help() << std::flush;
    return EXIT_FAILURE;
  }
  auto const num_processes_per_circuit = num_processes / num_circuits;

  auto const circuit_index = static_cast<int>(world_rank) / static_cast<int>(num_processes_per_circuit);
  auto const intercircuit_index = static_cast<int>(world_rank) % static_cast<int>(num_processes_per_circuit);
  auto const circuit_communicator
    = yampi::communicator{world_communicator, yampi::color{circuit_index}, intercircuit_index, environment};
  auto const intercircuit_communicator
    = yampi::communicator{world_communicator, yampi::color{intercircuit_index}, circuit_index, environment};

  auto intercommunicators = std::vector<yampi::intercommunicator>{};
  intercommunicators.reserve(num_circuits - decltype(num_circuits){1});
  for (auto remote_circuit_index = 0; remote_circuit_index < static_cast<int>(num_circuits); ++remote_circuit_index)
  {
    if (remote_circuit_index == circuit_index)
      continue;

    auto const remote_leader = yampi::rank{static_cast<int>(num_processes_per_circuit) * remote_circuit_index};
    auto const tag
      = circuit_index > remote_circuit_index
        ? yampi::tag{circuit_index * static_cast<int>(num_circuits) + remote_circuit_index}
        : yampi::tag{remote_circuit_index * static_cast<int>(num_circuits) + circuit_index};
    intercommunicators.emplace_back(circuit_communicator, 0_r, world_communicator, remote_leader, tag, environment);
  }

  auto seed = seed_type{};
  using namespace yampi::literals::rank_literals;
  if (intercircuit_communicator.rank(environment) == 0_r)
  {
    auto seeds = std::vector<seed_type>{};
    seeds.reserve(num_circuits);
    seeds.push_back(given_seed);

    auto seed_generator = rng_type{given_seed};

    std::generate_n(std::back_inserter(seeds), num_circuits - 1u, [&seed_generator]() { return seed_generator(); });
    yampi::scatter(yampi::in_place, yampi::range_to_buffer(seeds), 0_r, intercircuit_communicator, environment);

    seed = seeds.front();
  }
  else
    yampi::scatter(yampi::make_buffer(seed), 0_r, intercircuit_communicator, environment);

  auto depolarizing_seed = seed_type{};
  if (interpreter.is_depolarizing_channel())
  {
    if (intercircuit_communicator.rank(environment) == 0_r)
    {
      auto seeds = std::vector<seed_type>{};
      seeds.reserve(num_circuits);
      seeds.push_back(static_cast<seed_type>(interpreter.depolarizing_seed()));

      auto rng = rng_type{static_cast<seed_type>(interpreter.depolarizing_seed())};
      auto depolarizing_seed_generator
        = [&interpreter, &rng]()
          {
            if (interpreter.depolarizing_seed() <= 0)
              return static_cast<seed_type>(interpreter.depolarizing_seed());

            auto result = rng();
            while (result == seed_type{0})
              result = rng();

            return result;
          };

      std::generate_n(std::back_inserter(seeds), num_circuits - 1u, [&depolarizing_seed_generator]() { return depolarizing_seed_generator(); });
      yampi::scatter(yampi::in_place, yampi::range_to_buffer(seeds), 0_r, intercircuit_communicator, environment);

      depolarizing_seed = seeds.front();
    }
    else
      yampi::scatter(yampi::make_buffer(depolarizing_seed), 0_r, intercircuit_communicator, environment);
  }

# ifndef BRAKET_ENABLE_MULTIPLE_USES_OF_BUFFER_FOR_ONE_DATA_TRANSFER_IF_NO_PAGE_EXISTS
  auto state_ptr
    = is_unit
      ? bra::make_unit_mpi_state(
          num_page_qubits, interpreter.initial_state_value(), interpreter.num_lqubits(), num_unit_qubits, interpreter.initial_permutation(),
          num_threads_per_process, num_on_cache_qubits, num_processes_per_unit, seed,
          interpreter.is_depolarizing_channel(), interpreter.depolarizing_px(), interpreter.depolarizing_py(), interpreter.depolarizing_pz(), interpreter.depolarizing_seed() > 0, depolarizing_seed,
          circuit_communicator, intercircuit_communicator, circuit_index, intercommunicators, environment)
      : bra::make_simple_mpi_state(
          num_page_qubits, interpreter.initial_state_value(), interpreter.num_lqubits(), interpreter.initial_permutation(),
          num_threads_per_process, num_on_cache_qubits, seed,
          interpreter.is_depolarizing_channel(), interpreter.depolarizing_px(), interpreter.depolarizing_py(), interpreter.depolarizing_pz(), interpreter.depolarizing_seed() > 0, depolarizing_seed,
          circuit_communicator, intercircuit_communicator, circuit_index, intercommunicators, environment);
# else // BRAKET_ENABLE_MULTIPLE_USES_OF_BUFFER_FOR_ONE_DATA_TRANSFER_IF_NO_PAGE_EXISTS
  auto state_ptr
    = is_unit
      ? bra::make_unit_mpi_state(
          num_page_qubits, interpreter.initial_state_value(), interpreter.num_lqubits(), num_unit_qubits, interpreter.initial_permutation(),
          num_threads_per_process, num_on_cache_qubits, num_processes_per_unit, seed,
          interpreter.is_depolarizing_channel(), interpreter.depolarizing_px(), interpreter.depolarizing_py(), interpreter.depolarizing_pz(), interpreter.depolarizing_seed() > 0, depolarizing_seed,
          num_elements_in_buffer, circuit_communicator, intercircuit_communicator, circuit_index, intercommunicators, environment)
      : bra::make_simple_mpi_state(
          num_page_qubits, interpreter.initial_state_value(), interpreter.num_lqubits(), interpreter.initial_permutation(),
          num_threads_per_process, num_on_cache_qubits, seed,
          interpreter.is_depolarizing_channel(), interpreter.depolarizing_px(), interpreter.depolarizing_py(), interpreter.depolarizing_pz(), interpreter.depolarizing_seed() > 0, depolarizing_seed,
          num_elements_in_buffer, circuit_communicator, intercircuit_communicator, circuit_index, intercommunicators, environment);
# endif // BRAKET_ENABLE_MULTIPLE_USES_OF_BUFFER_FOR_ONE_DATA_TRANSFER_IF_NO_PAGE_EXISTS

  interpreter.apply_circuit(*state_ptr, circuit_index);

  if (not is_io_root_rank)
    return EXIT_SUCCESS;
#else // BRA_NO_MPI
  auto interpreter = bra::interpreter{parse_result.count("file") ? possible_input_stream : std::cin};
  if (interpreter.largest_num_operated_qubits() > interpreter.num_qubits())
  {
    std::cerr << "Error: the largest number of operated qubits " << interpreter.largest_num_operated_qubits() << " should be less than the number of qubits " << interpreter.num_qubits() << '\n' << options.help() << std::flush;
    return EXIT_FAILURE;
  }

  auto const num_circuits = interpreter.num_circuits();
  auto seed_generator = rng_type{given_seed};
  auto rng = rng_type{static_cast<seed_type>(interpreter.depolarizing_seed())};
  auto depolarizing_seed_generator
    = [&interpreter, &rng]()
      {
        if (interpreter.depolarizing_seed() <= 0)
          return static_cast<seed_type>(interpreter.depolarizing_seed());

        auto result = rng();
        while (result == seed_type{0})
          result = rng();

        return result;
      };

  auto nompi_states = std::vector< ::bra::nompi_state >{};
  nompi_states.reserve(num_circuits);
  nompi_states.emplace_back(
    interpreter.initial_state_value(), interpreter.num_qubits(), num_threads_per_process, num_on_cache_qubits, given_seed,
    interpreter.is_depolarizing_channel(), interpreter.depolarizing_px(), interpreter.depolarizing_py(), interpreter.depolarizing_pz(), interpreter.depolarizing_seed() > 0, static_cast<seed_type>(interpreter.depolarizing_seed()),
    0);
  for (auto circuit_index = 1; circuit_index < static_cast<int>(num_circuits); ++circuit_index)
    nompi_states.emplace_back(
      interpreter.initial_state_value(), interpreter.num_qubits(), num_threads_per_process, num_on_cache_qubits, seed_generator(),
      interpreter.is_depolarizing_channel(), interpreter.depolarizing_px(), interpreter.depolarizing_py(), interpreter.depolarizing_pz(), interpreter.depolarizing_seed() > 0, depolarizing_seed_generator(),
      circuit_index);

  while (true)
  {
    for (auto circuit_index = 0; circuit_index < static_cast<int>(num_circuits); ++circuit_index)
      if (not nompi_states[circuit_index].is_waiting())
        interpreter.apply_circuit(nompi_states[circuit_index], circuit_index);

    using std::begin;
    using std::end;
    if (std::none_of(begin(nompi_states), end(nompi_states), [](::bra::nompi_state const& state) { return state.is_waiting(); }))
      break;

    auto is_inner_product_all = true;
    auto is_inner_product_all_op = true;
    auto is_fidelity_all = true;
    auto is_fidelity_all_op = true;
    auto is_broadcast_real_variable = true;
    auto is_broadcast_complex_variable = true;
    auto is_broadcast_int_variable = true;
    auto is_gather_real_variable = true;
    auto is_gather_complex_variable = true;
    auto is_gather_int_variable = true;
    auto is_scatter_real_variable = true;
    auto is_scatter_complex_variable = true;
    auto is_scatter_int_variable = true;
    for (auto circuit_index = 0; circuit_index < static_cast<int>(num_circuits); ++circuit_index)
    {
      if (not nompi_states[circuit_index].is_waiting())
      {
        is_inner_product_all = false;
        is_inner_product_all_op = false;
        is_fidelity_all = false;
        is_fidelity_all_op = false;
        is_broadcast_real_variable = false;
        is_broadcast_complex_variable = false;
        is_broadcast_int_variable = false;
        is_gather_real_variable = false;
        is_gather_complex_variable = false;
        is_gather_int_variable = false;
        is_scatter_real_variable = false;
        is_scatter_complex_variable = false;
        is_scatter_int_variable = false;
        continue;
      }

      if (nompi_states[circuit_index].wait_reason().is_inner_product_all())
      {
        is_inner_product_all_op = false;
        is_fidelity_all = false;
        is_fidelity_all_op = false;
        is_broadcast_real_variable = false;
        is_broadcast_complex_variable = false;
        is_broadcast_int_variable = false;
        is_gather_real_variable = false;
        is_gather_complex_variable = false;
        is_gather_int_variable = false;
        is_scatter_real_variable = false;
        is_scatter_complex_variable = false;
        is_scatter_int_variable = false;
        continue;
      }
      else if (nompi_states[circuit_index].wait_reason().is_inner_product_all_op())
      {
        is_inner_product_all = false;
        is_fidelity_all = false;
        is_fidelity_all_op = false;
        is_broadcast_real_variable = false;
        is_broadcast_complex_variable = false;
        is_broadcast_int_variable = false;
        is_gather_real_variable = false;
        is_gather_complex_variable = false;
        is_gather_int_variable = false;
        is_scatter_real_variable = false;
        is_scatter_complex_variable = false;
        is_scatter_int_variable = false;
        continue;
      }
      else if (nompi_states[circuit_index].wait_reason().is_fidelity_all())
      {
        is_inner_product_all = false;
        is_inner_product_all_op = false;
        is_fidelity_all_op = false;
        is_broadcast_real_variable = false;
        is_broadcast_complex_variable = false;
        is_broadcast_int_variable = false;
        is_gather_real_variable = false;
        is_gather_complex_variable = false;
        is_gather_int_variable = false;
        is_scatter_real_variable = false;
        is_scatter_complex_variable = false;
        is_scatter_int_variable = false;
        continue;
      }
      else if (nompi_states[circuit_index].wait_reason().is_fidelity_all_op())
      {
        is_inner_product_all = false;
        is_inner_product_all_op = false;
        is_fidelity_all = false;
        is_broadcast_real_variable = false;
        is_broadcast_complex_variable = false;
        is_broadcast_int_variable = false;
        is_gather_real_variable = false;
        is_gather_complex_variable = false;
        is_gather_int_variable = false;
        is_scatter_real_variable = false;
        is_scatter_complex_variable = false;
        is_scatter_int_variable = false;
        continue;
      }
      else if (nompi_states[circuit_index].wait_reason().is_broadcast_real_variable())
      {
        is_inner_product_all = false;
        is_inner_product_all_op = false;
        is_fidelity_all = false;
        is_fidelity_all_op = false;
        is_broadcast_complex_variable = false;
        is_broadcast_int_variable = false;
        is_gather_real_variable = false;
        is_gather_complex_variable = false;
        is_gather_int_variable = false;
        is_scatter_real_variable = false;
        is_scatter_complex_variable = false;
        is_scatter_int_variable = false;
        continue;
      }
      else if (nompi_states[circuit_index].wait_reason().is_broadcast_complex_variable())
      {
        is_inner_product_all = false;
        is_inner_product_all_op = false;
        is_fidelity_all = false;
        is_fidelity_all_op = false;
        is_broadcast_real_variable = false;
        is_broadcast_int_variable = false;
        is_gather_real_variable = false;
        is_gather_complex_variable = false;
        is_gather_int_variable = false;
        is_scatter_real_variable = false;
        is_scatter_complex_variable = false;
        is_scatter_int_variable = false;
        continue;
      }
      else if (nompi_states[circuit_index].wait_reason().is_broadcast_int_variable())
      {
        is_inner_product_all = false;
        is_inner_product_all_op = false;
        is_fidelity_all = false;
        is_fidelity_all_op = false;
        is_broadcast_real_variable = false;
        is_broadcast_complex_variable = false;
        is_gather_real_variable = false;
        is_gather_complex_variable = false;
        is_gather_int_variable = false;
        is_scatter_real_variable = false;
        is_scatter_complex_variable = false;
        is_scatter_int_variable = false;
        continue;
      }
      else if (nompi_states[circuit_index].wait_reason().is_gather_real_variable())
      {
        is_inner_product_all = false;
        is_inner_product_all_op = false;
        is_fidelity_all = false;
        is_fidelity_all_op = false;
        is_broadcast_real_variable = false;
        is_broadcast_complex_variable = false;
        is_broadcast_int_variable = false;
        is_gather_complex_variable = false;
        is_gather_int_variable = false;
        is_scatter_real_variable = false;
        is_scatter_complex_variable = false;
        is_scatter_int_variable = false;
        continue;
      }
      else if (nompi_states[circuit_index].wait_reason().is_gather_complex_variable())
      {
        is_inner_product_all = false;
        is_inner_product_all_op = false;
        is_fidelity_all = false;
        is_fidelity_all_op = false;
        is_broadcast_real_variable = false;
        is_broadcast_complex_variable = false;
        is_broadcast_int_variable = false;
        is_gather_real_variable = false;
        is_gather_int_variable = false;
        is_scatter_real_variable = false;
        is_scatter_complex_variable = false;
        is_scatter_int_variable = false;
        continue;
      }
      else if (nompi_states[circuit_index].wait_reason().is_gather_int_variable())
      {
        is_inner_product_all = false;
        is_inner_product_all_op = false;
        is_fidelity_all = false;
        is_fidelity_all_op = false;
        is_broadcast_real_variable = false;
        is_broadcast_complex_variable = false;
        is_broadcast_int_variable = false;
        is_gather_real_variable = false;
        is_gather_complex_variable = false;
        is_scatter_real_variable = false;
        is_scatter_complex_variable = false;
        is_scatter_int_variable = false;
        continue;
      }
      else if (nompi_states[circuit_index].wait_reason().is_scatter_real_variable())
      {
        is_inner_product_all = false;
        is_inner_product_all_op = false;
        is_fidelity_all = false;
        is_fidelity_all_op = false;
        is_broadcast_real_variable = false;
        is_broadcast_complex_variable = false;
        is_broadcast_int_variable = false;
        is_gather_real_variable = false;
        is_gather_complex_variable = false;
        is_gather_int_variable = false;
        is_scatter_complex_variable = false;
        is_scatter_int_variable = false;
        continue;
      }
      else if (nompi_states[circuit_index].wait_reason().is_scatter_complex_variable())
      {
        is_inner_product_all = false;
        is_inner_product_all_op = false;
        is_fidelity_all = false;
        is_fidelity_all_op = false;
        is_broadcast_real_variable = false;
        is_broadcast_complex_variable = false;
        is_broadcast_int_variable = false;
        is_gather_real_variable = false;
        is_gather_complex_variable = false;
        is_gather_int_variable = false;
        is_scatter_real_variable = false;
        is_scatter_int_variable = false;
        continue;
      }
      else if (nompi_states[circuit_index].wait_reason().is_scatter_int_variable())
      {
        is_inner_product_all = false;
        is_inner_product_all_op = false;
        is_fidelity_all = false;
        is_fidelity_all_op = false;
        is_broadcast_real_variable = false;
        is_broadcast_complex_variable = false;
        is_broadcast_int_variable = false;
        is_gather_real_variable = false;
        is_gather_complex_variable = false;
        is_gather_int_variable = false;
        is_scatter_real_variable = false;
        is_scatter_complex_variable = false;
        continue;
      }

      is_inner_product_all = false;
      is_inner_product_all_op = false;
      is_fidelity_all = false;
      is_fidelity_all_op = false;
      is_broadcast_real_variable = false;
      is_broadcast_complex_variable = false;
      is_broadcast_int_variable = false;
      is_gather_real_variable = false;
      is_gather_complex_variable = false;
      is_gather_int_variable = false;
      is_scatter_real_variable = false;
      is_scatter_complex_variable = false;
      is_scatter_int_variable = false;

      if (nompi_states[circuit_index].wait_reason().is_inner_product())
      {
        auto const other_circuit_index = nompi_states[circuit_index].wait_reason().other_circuit_index();
        if (not nompi_states[other_circuit_index].is_waiting())
          continue;

        if (nompi_states[other_circuit_index].wait_reason().is_inner_product() and nompi_states[other_circuit_index].wait_reason().other_circuit_index() == circuit_index)
        {
          ::bra::inner_product(nompi_states[circuit_index], nompi_states[other_circuit_index]);

          nompi_states[circuit_index].cancel_waiting();
          nompi_states[other_circuit_index].cancel_waiting();

          continue;
        }
      }
      else if (nompi_states[circuit_index].wait_reason().is_inner_product_op())
      {
        auto const other_circuit_index = nompi_states[circuit_index].wait_reason().other_circuit_index();
        if (not nompi_states[other_circuit_index].is_waiting())
          continue;

        if (nompi_states[other_circuit_index].wait_reason().is_inner_product_op() and nompi_states[other_circuit_index].wait_reason().other_circuit_index() == circuit_index)
        {
          ::bra::inner_product_op(
            nompi_states[circuit_index], nompi_states[other_circuit_index],
            nompi_states[circuit_index].wait_reason().operator_literal_or_variable_name(),
            nompi_states[circuit_index].wait_reason().operated_qubits());

          nompi_states[circuit_index].cancel_waiting();
          nompi_states[other_circuit_index].cancel_waiting();

          continue;
        }
      }
      else if (nompi_states[circuit_index].wait_reason().is_fidelity())
      {
        auto const other_circuit_index = nompi_states[circuit_index].wait_reason().other_circuit_index();
        if (not nompi_states[other_circuit_index].is_waiting())
          continue;

        if (nompi_states[other_circuit_index].wait_reason().is_fidelity() and nompi_states[other_circuit_index].wait_reason().other_circuit_index() == circuit_index)
        {
          ::bra::fidelity(nompi_states[circuit_index], nompi_states[other_circuit_index]);

          nompi_states[circuit_index].cancel_waiting();
          nompi_states[other_circuit_index].cancel_waiting();

          continue;
        }
      }
      else if (nompi_states[circuit_index].wait_reason().is_fidelity_op())
      {
        auto const other_circuit_index = nompi_states[circuit_index].wait_reason().other_circuit_index();
        if (not nompi_states[other_circuit_index].is_waiting())
          continue;

        if (nompi_states[other_circuit_index].wait_reason().is_fidelity_op() and nompi_states[other_circuit_index].wait_reason().other_circuit_index() == circuit_index)
        {
          ::bra::fidelity_op(
            nompi_states[circuit_index], nompi_states[other_circuit_index],
            nompi_states[circuit_index].wait_reason().operator_literal_or_variable_name(),
            nompi_states[circuit_index].wait_reason().operated_qubits());

          nompi_states[circuit_index].cancel_waiting();
          nompi_states[other_circuit_index].cancel_waiting();

          continue;
        }
      }
      else if (nompi_states[circuit_index].wait_reason().is_send_real_variable())
      {
        auto const other_circuit_index = nompi_states[circuit_index].wait_reason().other_circuit_index();
        if (not nompi_states[other_circuit_index].is_waiting())
          continue;

        auto const num_elements = nompi_states[circuit_index].wait_reason().num_elements();
        if (nompi_states[other_circuit_index].wait_reason().is_receive_real_variable()
            and nompi_states[other_circuit_index].wait_reason().other_circuit_index() == circuit_index
            and nompi_states[other_circuit_index].wait_reason().num_elements() == num_elements)
        {
          ::bra::send_real_variable(
            nompi_states[circuit_index], nompi_states[circuit_index].wait_reason().variable_name(),
            nompi_states[other_circuit_index], nompi_states[other_circuit_index].wait_reason().variable_name(),
            num_elements);

          nompi_states[circuit_index].cancel_waiting();
          nompi_states[other_circuit_index].cancel_waiting();

          continue;
        }
      }
      else if (nompi_states[circuit_index].wait_reason().is_send_complex_variable())
      {
        auto const other_circuit_index = nompi_states[circuit_index].wait_reason().other_circuit_index();
        if (not nompi_states[other_circuit_index].is_waiting())
          continue;

        auto const num_elements = nompi_states[circuit_index].wait_reason().num_elements();
        if (nompi_states[other_circuit_index].wait_reason().is_receive_complex_variable()
            and nompi_states[other_circuit_index].wait_reason().other_circuit_index() == circuit_index
            and nompi_states[other_circuit_index].wait_reason().num_elements() == num_elements)
        {
          ::bra::send_complex_variable(
            nompi_states[circuit_index], nompi_states[circuit_index].wait_reason().variable_name(),
            nompi_states[other_circuit_index], nompi_states[other_circuit_index].wait_reason().variable_name(),
            num_elements);

          nompi_states[circuit_index].cancel_waiting();
          nompi_states[other_circuit_index].cancel_waiting();

          continue;
        }
      }
      else if (nompi_states[circuit_index].wait_reason().is_send_int_variable())
      {
        auto const other_circuit_index = nompi_states[circuit_index].wait_reason().other_circuit_index();
        if (not nompi_states[other_circuit_index].is_waiting())
          continue;

        auto const num_elements = nompi_states[circuit_index].wait_reason().num_elements();
        if (nompi_states[other_circuit_index].wait_reason().is_receive_int_variable()
            and nompi_states[other_circuit_index].wait_reason().other_circuit_index() == circuit_index
            and nompi_states[other_circuit_index].wait_reason().num_elements() == num_elements)
        {
          ::bra::send_int_variable(
            nompi_states[circuit_index], nompi_states[circuit_index].wait_reason().variable_name(),
            nompi_states[other_circuit_index], nompi_states[other_circuit_index].wait_reason().variable_name(),
            num_elements);

          nompi_states[circuit_index].cancel_waiting();
          nompi_states[other_circuit_index].cancel_waiting();

          continue;
        }
      }
      else if (nompi_states[circuit_index].wait_reason().is_send_uint_variable())
      {
        auto const other_circuit_index = nompi_states[circuit_index].wait_reason().other_circuit_index();
        if (not nompi_states.at(other_circuit_index).is_waiting())
          continue;

        auto const num_elements = nompi_states[circuit_index].wait_reason().num_elements();
        if (nompi_states[other_circuit_index].wait_reason().is_receive_uint_variable()
            and nompi_states[other_circuit_index].wait_reason().other_circuit_index() == circuit_index
            and nompi_states[other_circuit_index].wait_reason().num_elements() == num_elements)
        {
          ::bra::send_uint_variable(
            nompi_states[circuit_index], nompi_states[circuit_index].wait_reason().variable_name(),
            nompi_states[other_circuit_index], nompi_states[other_circuit_index].wait_reason().variable_name(),
            num_elements);

          nompi_states[circuit_index].cancel_waiting();
          nompi_states[other_circuit_index].cancel_waiting();

          continue;
        }
      }
    }

    auto const is_broadcast_uint_variable = std::all_of(
      begin(nompi_states), end(nompi_states),
      [](::bra::nompi_state const& state)
      { return state.is_waiting() and state.wait_reason().is_broadcast_uint_variable(); });
    auto const is_gather_uint_variable = std::all_of(
      begin(nompi_states), end(nompi_states),
      [](::bra::nompi_state const& state)
      { return state.is_waiting() and state.wait_reason().is_gather_uint_variable(); });
    auto const is_scatter_uint_variable = std::all_of(
      begin(nompi_states), end(nompi_states),
      [](::bra::nompi_state const& state)
      { return state.is_waiting() and state.wait_reason().is_scatter_uint_variable(); });

    if (is_inner_product_all)
    {
      ::bra::inner_product_all(nompi_states);

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
    else if (is_inner_product_all_op)
    {
      ::bra::inner_product_all_op(
        nompi_states,
        nompi_states.front().wait_reason().operator_literal_or_variable_name(),
        nompi_states.front().wait_reason().operated_qubits());

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
    else if (is_fidelity_all)
    {
      ::bra::fidelity_all(nompi_states);

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
    else if (is_fidelity_all_op)
    {
      ::bra::fidelity_all_op(
        nompi_states,
        nompi_states.front().wait_reason().operator_literal_or_variable_name(),
        nompi_states.front().wait_reason().operated_qubits());

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
    else if (is_broadcast_real_variable)
    {
      auto variable_names = std::vector<std::string>{};
      variable_names.reserve(num_circuits);
      std::transform(
        begin(nompi_states), end(nompi_states), std::back_inserter(variable_names),
        [](::bra::nompi_state const& state) { return state.wait_reason().variable_name(); });

      ::bra::broadcast_real_variable(
        nompi_states, variable_names,
        nompi_states.front().wait_reason().root_circuit_index(),
        nompi_states.front().wait_reason().num_elements());

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
    else if (is_broadcast_complex_variable)
    {
      auto variable_names = std::vector<std::string>{};
      variable_names.reserve(num_circuits);
      std::transform(
        begin(nompi_states), end(nompi_states), std::back_inserter(variable_names),
        [](::bra::nompi_state const& state) { return state.wait_reason().variable_name(); });

      ::bra::broadcast_complex_variable(
        nompi_states, variable_names,
        nompi_states.front().wait_reason().root_circuit_index(),
        nompi_states.front().wait_reason().num_elements());

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
    else if (is_broadcast_int_variable)
    {
      auto variable_names = std::vector<std::string>{};
      variable_names.reserve(num_circuits);
      std::transform(
        begin(nompi_states), end(nompi_states), std::back_inserter(variable_names),
        [](::bra::nompi_state const& state) { return state.wait_reason().variable_name(); });

      ::bra::broadcast_int_variable(
        nompi_states, variable_names,
        nompi_states.front().wait_reason().root_circuit_index(),
        nompi_states.front().wait_reason().num_elements());

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
    else if (is_broadcast_uint_variable)
    {
      auto variable_names = std::vector<std::string>{};
      variable_names.reserve(num_circuits);
      std::transform(
        begin(nompi_states), end(nompi_states), std::back_inserter(variable_names),
        [](::bra::nompi_state const& state) { return state.wait_reason().variable_name(); });

      ::bra::broadcast_uint_variable(
        nompi_states, variable_names,
        nompi_states.front().wait_reason().root_circuit_index(),
        nompi_states.front().wait_reason().num_elements());

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
    else if (is_gather_real_variable)
    {
      auto variable_names = std::vector<std::string>{};
      variable_names.reserve(num_circuits);
      std::transform(
        begin(nompi_states), end(nompi_states), std::back_inserter(variable_names),
        [](::bra::nompi_state const& state) { return state.wait_reason().variable_name(); });

      auto const root_circuit_index = nompi_states.front().wait_reason().root_circuit_index();
      auto const num_elements = nompi_states[root_circuit_index].wait_reason().num_elements();
      auto const destination_variable_name = nompi_states[root_circuit_index].wait_reason().other_variable_name();

      ::bra::gather_real_variable(
        nompi_states, variable_names,
        destination_variable_name, root_circuit_index, num_elements);

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
    else if (is_gather_complex_variable)
    {
      auto variable_names = std::vector<std::string>{};
      variable_names.reserve(num_circuits);
      std::transform(
        begin(nompi_states), end(nompi_states), std::back_inserter(variable_names),
        [](::bra::nompi_state const& state) { return state.wait_reason().variable_name(); });

      auto const root_circuit_index = nompi_states.front().wait_reason().root_circuit_index();
      auto const num_elements = nompi_states[root_circuit_index].wait_reason().num_elements();
      auto const destination_variable_name = nompi_states[root_circuit_index].wait_reason().other_variable_name();

      ::bra::gather_complex_variable(
        nompi_states, variable_names,
        destination_variable_name, root_circuit_index, num_elements);

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
    else if (is_gather_int_variable)
    {
      auto variable_names = std::vector<std::string>{};
      variable_names.reserve(num_circuits);
      std::transform(
        begin(nompi_states), end(nompi_states), std::back_inserter(variable_names),
        [](::bra::nompi_state const& state) { return state.wait_reason().variable_name(); });

      auto const root_circuit_index = nompi_states.front().wait_reason().root_circuit_index();
      auto const num_elements = nompi_states[root_circuit_index].wait_reason().num_elements();
      auto const destination_variable_name = nompi_states[root_circuit_index].wait_reason().other_variable_name();

      ::bra::gather_int_variable(
        nompi_states, variable_names,
        destination_variable_name, root_circuit_index, num_elements);

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
    else if (is_gather_uint_variable)
    {
      auto variable_names = std::vector<std::string>{};
      variable_names.reserve(num_circuits);
      std::transform(
        begin(nompi_states), end(nompi_states), std::back_inserter(variable_names),
        [](::bra::nompi_state const& state) { return state.wait_reason().variable_name(); });

      auto const root_circuit_index = nompi_states.front().wait_reason().root_circuit_index();
      auto const num_elements = nompi_states.at(root_circuit_index).wait_reason().num_elements();
      auto const destination_variable_name = nompi_states.at(root_circuit_index).wait_reason().other_variable_name();

      ::bra::gather_uint_variable(
        nompi_states, variable_names,
        destination_variable_name, root_circuit_index, num_elements);

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
    else if (is_scatter_real_variable)
    {
      auto variable_names = std::vector<std::string>{};
      variable_names.reserve(num_circuits);
      std::transform(
        begin(nompi_states), end(nompi_states), std::back_inserter(variable_names),
        [](::bra::nompi_state const& state) { return state.wait_reason().variable_name(); });

      auto const root_circuit_index = nompi_states.front().wait_reason().root_circuit_index();
      auto const num_elements = nompi_states[root_circuit_index].wait_reason().num_elements();
      auto const source_variable_name = nompi_states[root_circuit_index].wait_reason().other_variable_name();

      ::bra::scatter_real_variable(
        nompi_states, variable_names,
        source_variable_name, root_circuit_index, num_elements);

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
    else if (is_scatter_complex_variable)
    {
      auto variable_names = std::vector<std::string>{};
      variable_names.reserve(num_circuits);
      std::transform(
        begin(nompi_states), end(nompi_states), std::back_inserter(variable_names),
        [](::bra::nompi_state const& state) { return state.wait_reason().variable_name(); });

      auto const root_circuit_index = nompi_states.front().wait_reason().root_circuit_index();
      auto const num_elements = nompi_states[root_circuit_index].wait_reason().num_elements();
      auto const source_variable_name = nompi_states[root_circuit_index].wait_reason().other_variable_name();

      ::bra::scatter_complex_variable(
        nompi_states, variable_names,
        source_variable_name, root_circuit_index, num_elements);

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
    else if (is_scatter_int_variable)
    {
      auto variable_names = std::vector<std::string>{};
      variable_names.reserve(num_circuits);
      std::transform(
        begin(nompi_states), end(nompi_states), std::back_inserter(variable_names),
        [](::bra::nompi_state const& state) { return state.wait_reason().variable_name(); });

      auto const root_circuit_index = nompi_states.front().wait_reason().root_circuit_index();
      auto const num_elements = nompi_states[root_circuit_index].wait_reason().num_elements();
      auto const source_variable_name = nompi_states[root_circuit_index].wait_reason().other_variable_name();

      ::bra::scatter_int_variable(
        nompi_states, variable_names,
        source_variable_name, root_circuit_index, num_elements);

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
    else if (is_scatter_uint_variable)
    {
      auto variable_names = std::vector<std::string>{};
      variable_names.reserve(num_circuits);
      std::transform(
        begin(nompi_states), end(nompi_states), std::back_inserter(variable_names),
        [](::bra::nompi_state const& state) { return state.wait_reason().variable_name(); });

      auto const root_circuit_index = nompi_states.front().wait_reason().root_circuit_index();
      auto const num_elements = nompi_states.at(root_circuit_index).wait_reason().num_elements();
      auto const source_variable_name = nompi_states.at(root_circuit_index).wait_reason().other_variable_name();

      ::bra::scatter_uint_variable(
        nompi_states, variable_names,
        source_variable_name, root_circuit_index, num_elements);

      for (auto& state: nompi_states)
        state.cancel_waiting();

      continue;
    }
  }
#endif // BRA_NO_MPI
}
