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

/*----------------------------------------------------------------------------80
Major contributors:
  Zheyong Fan: Initial implementation.
  Michio Katouda: BEC pair marks and the lambda_dz hooks (reader, batch grouping).
------------------------------------------------------------------------------*/

#include "main_nep/xyz_reader.cuh"
#include "nep_charge_parameters.cuh"
#include "nep_charge_reader.cuh"
#include "utilities/error.cuh"
#include <cmath>

NEP_Charge_Reader::NEP_Charge_Reader(
  NEP_Charge_Parameters& para,
  EnergyDifference& energy_difference,
  NEP_Batch_Data<NEP_Charge_Dataset>& charge_data,
  BecDifference& bec_difference)
  : NEP_Energy_Reader(para, energy_difference),
    charge_parameters(para),
    charge_data(charge_data),
    bec_difference(bec_difference)
{
  if (uses_bec_pairs() && para.lambda_d > 0.0f) {
    PRINT_INPUT_ERROR("lambda_dz > 0 cannot be used together with lambda_d > 0.");
  }
}

bool NEP_Charge_Reader::uses_bec_pairs() const
{
  return charge_parameters.prediction == 0 && charge_parameters.lambda_dz > 0.0f;
}

// Reads the marks bec_pair=<id> and bec_pair_sign=+|- of the comment line.
static Bec_Pair_Mark read_bec_pair_mark(const XYZ_Record& record)
{
  const std::string id_key = "bec_pair=";
  const std::string sign_key = "bec_pair_sign=";
  const std::string where =
    record.filename + " line " + std::to_string(record.comment_line_number) + ": ";
  Bec_Pair_Mark mark;
  mark.line_number = record.comment_line_number;
  bool has_id = false;
  bool has_sign = false;
  for (const auto& token : record.tokens) {
    if (token.compare(0, id_key.length(), id_key) == 0) {
      if (has_id) {
        const std::string message = where + "more than one bec_pair= field (lambda_dz).";
        PRINT_INPUT_ERROR(message.c_str());
      }
      has_id = true;
      mark.id = token.substr(id_key.length());
      if (mark.id.empty()) {
        const std::string message = where + "bec_pair= has no id (lambda_dz).";
        PRINT_INPUT_ERROR(message.c_str());
      }
    } else if (token.compare(0, sign_key.length(), sign_key) == 0) {
      if (has_sign) {
        const std::string message = where + "more than one bec_pair_sign= field (lambda_dz).";
        PRINT_INPUT_ERROR(message.c_str());
      }
      has_sign = true;
      const std::string value = token.substr(sign_key.length());
      if (value == "+") {
        mark.sign = 1;
      } else if (value == "-") {
        mark.sign = -1;
      } else {
        const std::string message =
          where + "bec_pair_sign must be + or -, but it is '" + value + "' (lambda_dz).";
        PRINT_INPUT_ERROR(message.c_str());
      }
    }
  }
  if (has_id != has_sign) {
    const std::string message =
      where + "bec_pair= and bec_pair_sign= must be given together (lambda_dz).";
    PRINT_INPUT_ERROR(message.c_str());
  }
  return mark;
}

void NEP_Charge_Reader::read_structure(const XYZ_Record& record, Structure& structure)
{
  read_nep_boundaries(record, structure);
  NEP_Energy_Reader::read_structure(record, structure);
  labels.emplace_back();
  auto& label = labels.back();
  const auto& tokens = record.tokens;
  const auto& xyz_filename = record.filename;
  int line_number = record.comment_line_number;
  // get total charge (optional; default is 0)
  for (const auto& token : tokens) {
    const std::string charge_string = "charge=";
    if (token.substr(0, charge_string.length()) == charge_string) {
      label.charge = get_double_from_token(
        token.substr(charge_string.length(), token.length()), xyz_filename.c_str(), line_number);
    }
  }
  if (charge_parameters.rc_phi > 0.0f && std::abs(label.charge) > 1.0e-6) {
    // a charge_transfer model is neutral by construction: the charge loss would be a constant
    PRINT_INPUT_ERROR(
      "charge_transfer models are neutral by construction, but a structure has a non-zero "
      "charge= label.");
  }

  int bec_offset = record.get_property_offset("bec", 'R', 9);
  label.has_bec = bec_offset >= 0;
  label.bec.resize(structure.num_atom * 9);
  if (label.has_bec) {
    charge_parameters.has_bec = true;
    for (int na = 0; na < structure.num_atom; ++na) {
      for (int d = 0; d < 9; ++d) {
        label.bec[na * 9 + d] = get_double_from_token(
          record.atoms[na][d + bec_offset], xyz_filename.c_str(), line_number + na + 1);
      }
    }
  }
  if (uses_bec_pairs()) {
    label.pair = read_bec_pair_mark(record);
    if (label.pair.sign != 0 && !label.has_bec) {
      const std::string message = xyz_filename + " line " + std::to_string(line_number) +
                                  ": a structure with bec_pair marks has no bec property, which "
                                  "lambda_dz requires.";
      PRINT_INPUT_ERROR(message.c_str());
    }
  }
}

bool NEP_Charge_Reader::uses_grouped_batches() const
{
  return NEP_Energy_Reader::uses_grouped_batches() || uses_bec_pairs();
}

void NEP_Charge_Reader::prepare_train(
  std::vector<Structure>& structures,
  int batch_size,
  int& num_batches,
  std::vector<int>& batch_sizes)
{
  NEP_Energy_Reader::prepare_train(structures, batch_size, num_batches, batch_sizes);
  if (uses_bec_pairs()) {
    bec_difference.read_train(structures, labels, batch_size, num_batches, batch_sizes);
  }
}

void NEP_Charge_Reader::prepare_test(const std::vector<Structure>& structures, bool has_test_set)
{
  NEP_Energy_Reader::prepare_test(structures, has_test_set);
  if (uses_bec_pairs()) {
    bec_difference.read_test(structures, labels, has_test_set);
  }
}

void NEP_Charge_Reader::print_summary(const std::vector<Structure>& structures) const
{
  print_nep_boundaries(structures);
}

const char*
NEP_Charge_Reader::energy_difference_conflict(const Structure& a, const Structure& b) const
{
  const char* conflict = NEP_Energy_Reader::energy_difference_conflict(a, b);
  if (conflict && labels[a.index_in_file].charge != labels[b.index_in_file].charge) {
    return "differ only in charge=, for which a qNEP model predicts no meaningful energy "
           "difference.";
  }
  return conflict;
}

void NEP_Charge_Reader::prepare_dataset(Dataset& dataset)
{
  NEP_Energy_Reader::prepare_dataset(dataset);
  charge_data.create(dataset).construct(dataset, labels, charge_parameters.output_bec_terms != 0);
  if (uses_bec_pairs()) {
    bec_difference.prepare_dataset(dataset);
  }
}
