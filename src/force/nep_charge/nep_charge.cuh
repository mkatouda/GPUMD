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
#include "force/dftd2.cuh"
#include "force/dftd3/dftd3.cuh"
#include "force/ewald.cuh"
#include "force/neighbor.cuh"
#include "force/potential.cuh"
#include "force/pppm.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_vector.cuh"

class RunInput;

struct NEP_Charge_Data {
  GPU_Vector<float> f12x; // 3-body or manybody partial forces
  GPU_Vector<float> f12y; // 3-body or manybody partial forces
  GPU_Vector<float> f12z; // 3-body or manybody partial forces
  GPU_Vector<float> Fp;
  GPU_Vector<float> sum_fxyz;
  GPU_Vector<double> energy_reference;
  GPU_Vector<int> NN_radial;    // radial neighbor list
  GPU_Vector<int> NL_radial;    // radial neighbor list
  GPU_Vector<int> NN_angular;   // angular neighbor list
  GPU_Vector<int> NL_angular;   // angular neighbor list
  GPU_Vector<float> parameters; // parameters to be optimized
  std::vector<int> cpu_NN_radial;
  std::vector<int> cpu_NN_angular;
  GPU_Vector<float> kx;
  GPU_Vector<float> ky;
  GPU_Vector<float> kz;
  GPU_Vector<float> G;
  GPU_Vector<float> S_real;
  GPU_Vector<float> S_imag;
  GPU_Vector<float> D_real;
  GPU_Vector<float> charge;
  GPU_Vector<float> charge_derivative;
  GPU_Vector<float> bec;               // BEC
  GPU_Vector<float> phi_parameters;    // charge_transfer phi coefficients (DR-005), may be empty
  GPU_Vector<float> ct_h;              // charge_transfer: network output h (q lives in `charge`)
  GPU_Vector<float> ct_Dt;             // charge_transfer: Dt_a = dE/dh_a (force weight)
  GPU_Vector<float> ct_V;              // charge_transfer: V_a = sum_b phi_ab (r_a - r_b), 3 N
};

class NEP_Charge : public Potential
{
public:
  using Potential::compute;

  NEP_Charge_Data nep_data;

  struct ParaMB {
    int charge_mode = 0;
    bool use_typewise_cutoff_zbl = false;
    float typewise_cutoff_zbl_factor = 0.0f;
    float rc_radial = 0.0f;     // radial cutoff
    float rc_angular = 0.0f;    // angular cutoff
    float rcinv_radial = 0.0f;  // inverse of the radial cutoff
    float rcinv_angular = 0.0f; // inverse of the angular cutoff
    int MN_radial = 200;
    int MN_angular = 100;
    int n_max_radial = 0;  // n_radial = 0, 1, 2, ..., n_max_radial
    int n_max_angular = 0; // n_angular = 0, 1, 2, ..., n_max_angular
    int L_max = 0;         // l = 0, 1, 2, ..., L_max
    int dim_angular;
    int has_q_222 = 0;
    int has_q_1111 = 0;
    int has_q_112 = 0;
    int has_q_123 = 0;
    int has_q_233 = 0;
    int has_q_134 = 0;
    int num_L;
    int basis_size_radial = 8;
    int basis_size_angular = 8;
    int num_types_sq = 0;
    int num_c_radial = 0;
    int num_types = 0;
    // charge_transfer (DR-005 / ADR-0006); off unless nep.txt has the charge_transfer line
    bool charge_transfer = false;
    float rc_phi = 0.0f;      // cutoff of phi
    int num_phi_pairs = 0;    // num_types * (num_types + 1) / 2 symmetric type pairs
    int num_phi_per_pair = 0; // basis_size_radial + 1 coefficients per pair
  };

  struct ANN {
    int dim = 0;                   // dimension of the descriptor
    int num_neurons1 = 0;          // number of neurons in the 1st hidden layer
    int num_para = 0;              // number of parameters
    int num_para_ann = 0;          // number of parameters for the ANN part
    const float* w0[NUM_ELEMENTS]; // weight from the input layer to the hidden layer
    const float* b0[NUM_ELEMENTS]; // bias for the hidden layer
    const float* w1[NUM_ELEMENTS]; // weight from the hidden layer to the output layer
    const float* sqrt_epsilon_inf; // sqrt(epsilon_inf) related to BEC
    const float* b1;               // bias for the output layer
    const float* c_type_pair;
    const float* q_scaler;
    const double* energy_reference = nullptr;
    const float* phi_coeff = nullptr; // [pair * num_phi_per_pair + k], pair = upper-triangle index
  };

  struct ZBL {
    bool enabled = false;
    bool flexible = false; // DR-007: per-pair parameters (zbl 0 0 + zbl_parameters)
    float rc_inner = 1.0f;
    float rc_outer = 2.0f;
    float para[550] = {};
    int atomic_numbers[NUM_ELEMENTS];
    int num_types = 0;
  };

  struct ExpandedBox {
    int num_cells[3];
    float h[18];
  };

  struct Small_Box_Data {
    GPU_Vector<int> NN_radial;
    GPU_Vector<int> NL_radial;
    GPU_Vector<int> NN_angular;
    GPU_Vector<int> NL_angular;
    GPU_Vector<float> r12;
  } small_box_data;

  struct Charge_Para {
    int num_kpoints_max = 1;
    float alpha = 0.5f; // 1 / (2 Angstrom)
    float two_alpha_over_sqrt_pi = 0.564189583547756f;
    float A;
    float B;
  };

  // bec_only: BEC-only model (a `bec_model` model of Force, DR-012). The BEC is always filled, by
  // the same kernels as in the full path; the force, energy, virial, Ewald/PPPM and D3/D2 work is
  // skipped, and the model does not read the run.in D3/D2 lines.
  NEP_Charge(
    const char* file_potential,
    const int num_atoms,
    const RunInput& run_input,
    const bool bec_only = false);
  virtual ~NEP_Charge(void);
  virtual void compute(
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial);

  const GPU_Vector<int>& get_NN_radial_ptr();

  const GPU_Vector<int>& get_NL_radial_ptr();

  GPU_Vector<float>& get_charge_reference();

  GPU_Vector<float>& get_bec_reference();

private:
  ParaMB paramb;
  ANN annmb;
  ZBL zbl;
  ExpandedBox ebox;
  DFTD3 dftd3;
  DFTD2 dftd2;
  Charge_Para charge_para;
  Ewald ewald;
  PPPM pppm;
  NeighborManager neighbor_manager;
  std::vector<float> phi_coeff_host; // host copy of the phi coefficients (charge_transfer only)

  void update_potential(float* parameters, ANN& ann);

  void compute_small_box(
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial);

  void compute_large_box(
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial);

  void find_k_and_G(const double* box);

  bool need_bec = false;
  bool bec_only_ = false;
  void check_need_bec(const RunInput& run_input);
  bool use_pppm = true; // use PPPM by default
  double pppm_spacing;
  void check_ewald_pppm(const RunInput& run_input);
  bool has_dftd3 = false;
  bool has_dftd2 = false;
  void initialize_dftd3(const RunInput& run_input);
  void initialize_dftd2(const RunInput& run_input);
};
