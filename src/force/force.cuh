/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

#pragma once

#include "model/box.cuh"
#include "model/group.cuh"
#include "potential.cuh"
#ifdef GPUMD_WPE_ENABLED
#include "wpe_stage.cuh"
#endif
#include "utilities/common.cuh"
#include <memory>
#include <stdio.h>
#include <string>
#include <vector>

class RunInput;
class Spin_Runtime;
class Atom;
class NEP_Charge;

class Force
{
public:
  Force(void);
  ~Force();

  void parse_potential(
    const std::vector<std::string>& tokens, const Box& box, Atom& atom, const RunInput& run_input);

  // `bec_model <file1> [<file2> ...]` (DR-012): BEC from separate qNEP charge_transfer model(s)
  void parse_bec_model(
    const std::vector<std::string>& tokens, const Box& box, Atom& atom, const RunInput& run_input);

  bool has_bec_models() const { return !bec_models_.empty(); }

  // Input error if run.in has a BEC consumer (add_efield bec, compute_dpdt, dump_xyz/dump_netcdf bec)
  // before its bec_model line. Does nothing when run.in has no bec_model.
  static void check_bec_model_order(const RunInput& run_input, const std::string& first_potential);

  // BEC used by add_efield, compute_dpdt and the bec dumps: the mean of the bec_model models if
  // any, else the BEC of the first potential. Layout bec[atom + N * (3 * beta + alpha)].
  GPU_Vector<float>& get_bec_source();

  void compute(
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& type,
    const std::vector<Group>& group,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom);

  void compute(
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& type,
    const std::vector<Group>& group,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& velocity_per_atom,
    GPU_Vector<double>& mass_per_atom,
    int* position_image = nullptr);

  void compute(Box& box, Atom& atom, const std::vector<Group>& group);

  // Zeroes the given arrays and evaluates one potential alone into them. The positions and the
  // float box are read as they are.
  void compute_one_potential(
    const int potential_index,
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& type,
    const std::vector<Group>& group,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom);

#ifdef GPUMD_WPE_ENABLED
  void wpe_process_command(const std::vector<std::string>& tokens, int current_number_of_atoms);
#endif

  void finalize();

  int get_number_of_types(FILE* fid_potential);
  void set_multiple_potentials_mode(std::string mode);
  void set_temperature_range(
    const double temperature1, const double temperature2, const int number_of_steps);
  void advance_temperature();
  int get_number_of_potentials() const;
  Potential& get_potential(const int index);
  // true if at least one potential is defined and all of them are NEP-type (dftd2 capable)
  bool all_potentials_are_nep() const
  {
#ifdef GPUMD_WPE_ENABLED
    return false;
#else
    return !potentials.empty() && !has_non_nep;
#endif
  }
  bool has_any_potential() const { return !potentials.empty(); }

private:
#ifdef GPUMD_WPE_ENABLED
  WpeGpumdStageState wpe_stage_state_;
#endif
  std::unique_ptr<Potential> create_potential(
    const std::vector<std::string>& tokens,
    FILE* fid_potential,
    char* potential_name,
    const int num_types,
    const Box& box,
    const Atom& atom,
    const RunInput& run_input,
    bool& is_nep);

  double temperature = 0;
  double delta_T;
  std::vector<std::unique_ptr<Potential>> potentials;
  std::unique_ptr<Spin_Runtime> spin_runtime_;
  bool is_fcp = false;
  bool has_non_nep = false;
  std::string multiple_potentials_mode_ = "observe"; // "observe" or "average"
  std::string atom_types[NUM_ELEMENTS];

  // bec_model (DR-012): models used only for their BEC. They are not entries of `potentials`;
  // their energy, force and virial go to scratch buffers that nothing reads.
  std::vector<std::unique_ptr<NEP_Charge>> bec_models_;
  GPU_Vector<float> bec_mean_;
  GPU_Vector<double> bec_scratch_potential_;
  GPU_Vector<double> bec_scratch_force_;
  GPU_Vector<double> bec_scratch_virial_;
  bool force_computed_ = false; // bec_model must precede the first force evaluation
  void compute_bec_models(
    const int number_of_atoms,
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& type,
    const std::vector<Group>& group);

  void check_types(const std::string& file_potential);
  void prepare_compute(
    const int number_of_atoms,
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    int* position_image);
  void compute_potentials(
    const int number_of_atoms,
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& type,
    const std::vector<Group>& group,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom);
  void compute_single_potential(
    Potential& potential,
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& type,
    const std::vector<Group>& group,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom);
};
