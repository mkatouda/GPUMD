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
#include "main_nep/dataset.cuh"
#include "nep_batch_data.cuh"
#include "nep_charge_dataset.cuh"
#include "utilities/gpu_vector.cuh"
#include <set>
#include <string>
#include <vector>

struct Structure;

// The loss term over the pairs of structures of train.xyz or test.xyz that carry the marks
// bec_pair=<id> and bec_pair_sign=+|-, which the keyword lambda_dz activates. For a pair the
// difference dZ = [Z(+) - Z(-)] / 2 of the BEC with the acoustic sum rule applied to each
// structure is compared with its reference.
class BecDifference
{
public:
  // Keeps the structures of each training pair in one batch, which revises the batches, and
  // resolves the training pairs. labels hold the marks of the structures of train.xyz, which are
  // in file order. batch_size is the batch size of nep.in, and num_batches and batch_sizes
  // describe the batches.
  void read_train(
    std::vector<Structure>& structures_train,
    const std::vector<NEP_Charge_Labels>& labels,
    const int batch_size,
    int& num_batches,
    std::vector<int>& batch_sizes);
  // Resolves the test pairs, which must not share an id with a training pair.
  void read_test(
    const std::vector<Structure>& structures_test,
    const std::vector<NEP_Charge_Labels>& labels,
    const bool has_test_set);
  // Stores the pairs of the batch of the data set on the device of the data set.
  void prepare_dataset(const Dataset& dataset);
  // RMSE of the pairs of the data set, per element slice like NEP_Charge_Dataset::get_rmse_bec.
  std::vector<float> get_rmse(
    Dataset& dataset, NEP_Charge_Dataset& charge_dataset, const int num_types, const int device_id);

private:
  // A pair of one data set, with the batch and the indices of the two structures in the batch.
  struct Pair {
    int batch;
    int plus;
    int minus;
  };
  struct Device_Pairs {
    std::vector<int> plus_cpu;
    std::vector<int> minus_cpu;
    GPU_Vector<int> plus_gpu;
    GPU_Vector<int> minus_gpu;
  };

  std::vector<Pair> pairs_train;
  std::vector<Pair> pairs_test;
  std::set<std::string> ids_train;
  NEP_Batch_Data<Device_Pairs> device_pairs;
};
