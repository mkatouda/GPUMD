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
#include "bec_difference.cuh"
#include "nep_charge_dataset.cuh"
#include "nep_charge_parameters.cuh"
#include "nep_energy_reader.cuh"

class NEP_Charge_Reader : public NEP_Energy_Reader
{
public:
  NEP_Charge_Reader(
    NEP_Charge_Parameters& para,
    EnergyDifference& energy_difference,
    NEP_Batch_Data<NEP_Charge_Dataset>& charge_data,
    BecDifference& bec_difference);
  bool uses_grouped_batches() const override;
  void prepare_train(
    std::vector<Structure>& structures,
    int batch_size,
    int& num_batches,
    std::vector<int>& batch_sizes) override;
  void prepare_test(const std::vector<Structure>& structures, bool has_test_set) override;
  void prepare_dataset(Dataset& dataset) override;
  const char* energy_difference_conflict(const Structure& a, const Structure& b) const override;

private:
  NEP_Charge_Parameters& charge_parameters;
  NEP_Batch_Data<NEP_Charge_Dataset>& charge_data;
  BecDifference& bec_difference;
  std::vector<NEP_Charge_Labels> labels;
  // The pair marks are read in training mode when lambda_dz is set.
  bool uses_bec_pairs() const;
  void begin_reading() override { labels.clear(); }
  void read_structure(const XYZ_Record& record, Structure& structure) override;
  void print_summary(const std::vector<Structure>& structures) const override;
};
