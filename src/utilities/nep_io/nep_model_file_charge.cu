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
------------------------------------------------------------------------------*/

#include "nep_model_file.cuh"

bool NEP_Model_File::read_charge(
  const NEP_File& document,
  std::vector<std::string>& fields,
  std::vector<std::string>& blocks,
  std::string& error)
{
  if (!read_descriptor(document, fields, error) || !read_ann(document, fields, error)) {
    return false;
  }
  if (num_neurons2 != 0) {
    return fail(error, name + " supports only one hidden layer.", document.find_field("ann")->line);
  }
  if (has_multiple_cutoffs) {
    return fail(
      error, name + " supports only uniform cutoffs.", document.find_field("cutoff")->line);
  }
  calculate_layout(0, 1, 2, 1);
  if (
    !read_reference(document, fields, error) || !read_zbl(document, fields, blocks, error) ||
    !read_parameters(document, blocks, error)) {
    return false;
  }
  // optional charge_transfer (DR-005 / ADR-0006): field with rc_phi and a block of phi coefficients
  const NEP_File::Field* ct = document.find_field("charge_transfer");
  if (ct == nullptr) {
    return true;
  }
  if (name == "qnep1") {
    return fail(error, "charge_transfer requires qnep2 or qnep3.", ct->line);
  }
  ct = require_field(document, "charge_transfer", 1, 1, fields, error);
  if (ct == nullptr || !read_float(*ct, 0, rc_phi, error)) {
    return false;
  }
  if (rc_phi <= 0.0f || rc_phi > rc_radial[0]) {
    return fail(error, "charge_transfer requires 0 < rc_phi <= the radial cutoff.", ct->line);
  }
  const int num_pairs = num_types * (num_types + 1) / 2;
  return read_block(
    document, "phi_parameters", num_pairs * (basis_size_radial + 1), phi_parameters, blocks, error);
}
