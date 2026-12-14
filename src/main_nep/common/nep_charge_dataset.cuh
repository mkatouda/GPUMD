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
#include "nep_batch_data.cuh"
#include <string>
#include <utility>

class NEP_Charge_Parameters;

// The marks bec_pair=<id> and bec_pair_sign=+|- of a structure, read when lambda_dz > 0.
struct Bec_Pair_Mark {
  std::string id;      // empty without the marks
  int sign = 0;        // +1 or -1; 0 without the marks
  int line_number = 0; // line of the comment line in the xyz file
};

struct NEP_Charge_Labels {
  float charge = 0.0f;
  bool has_bec = false;
  std::vector<float> bec;
  Bec_Pair_Mark pair;
};

class NEP_Charge_Dataset
{
public:
  GPU_Vector<float> charge;          // calculated charge in GPU
  GPU_Vector<float> charge_shifted;  // shifted charge in GPU
  GPU_Vector<float> bec;             // Born effective charge in GPU
  std::vector<float> charge_cpu;     // calculated charge in CPU
  std::vector<float> bec_cpu;        // calculated BEC in CPU
  GPU_Vector<float> bec_exp;         // explicit-term BEC in GPU (output_bec_terms only)
  std::vector<float> bec_exp_cpu;    // explicit-term BEC in CPU (output_bec_terms only)
  GPU_Vector<float> charge_ref_gpu;  // reference charge in GPU
  GPU_Vector<float> bec_ref_gpu;     // reference BEC in GPU
  std::vector<float> charge_ref_cpu; // reference charge in CPU
  std::vector<float> bec_ref_cpu;    // reference BEC in CPU

  std::vector<bool> has_bec;

  void construct(
    const Dataset& dataset, const std::vector<NEP_Charge_Labels>& labels, bool bec_terms = false);
  std::vector<float> get_rmse_charge(NEP_Charge_Parameters& para, Dataset& dataset, int device_id);
  std::vector<float> get_rmse_bec(NEP_Charge_Parameters& para, Dataset& dataset, int device_id);
  // RMSE of the BEC deviation from the per-structure, per-element mean (lambda_z_dev)
  std::vector<float> get_rmse_bec_dev(NEP_Charge_Parameters& para, Dataset& dataset, int device_id);
};

void copy_nep_charge_predictions(NEP_Charge_Dataset& data, bool has_bec, bool bec_terms = false);
void write_nep_charge_predictions(
  const std::string& label,
  const std::vector<std::pair<Dataset*, int>>& structures,
  NEP_Batch_Data<NEP_Charge_Dataset>& charge_data,
  bool has_bec,
  bool bec_terms = false);
