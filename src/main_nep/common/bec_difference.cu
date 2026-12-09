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
  Michio Katouda: Initial implementation (BEC pair-difference loss, lambda_dz).
  Zheyong Fan: The grouping of structures into batches follows energy_difference.cu.
------------------------------------------------------------------------------*/

#include "bec_difference.cuh"
#include "main_nep/structure.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_map>

static std::string location(const char* xyz_filename, const int line_number)
{
  return std::string(xyz_filename) + " line " + std::to_string(line_number);
}

// A pair of structure positions in a vector of structures: plus and minus.
struct Position_Pair {
  int plus;
  int minus;
};

// Returns the pairs of the structures by their positions, in the order of the first member in the
// file. Stops with an input error that names the file and the line for a pair without a partner,
// with a repeated sign, with more than two members, or with different atoms in the two members.
static std::vector<Position_Pair> find_pairs(
  const std::vector<Structure>& structures,
  const std::vector<NEP_Charge_Labels>& labels,
  const char* xyz_filename)
{
  std::vector<Position_Pair> pairs;
  std::vector<std::string> ids;
  std::unordered_map<std::string, int> id_to_pair;
  for (int n = 0; n < (int)structures.size(); ++n) {
    const Bec_Pair_Mark& mark = labels[structures[n].index_in_file].pair;
    if (mark.sign == 0) {
      continue;
    }
    if (id_to_pair.count(mark.id) == 0) {
      id_to_pair[mark.id] = pairs.size();
      pairs.push_back({-1, -1});
      ids.push_back(mark.id);
    }
    Position_Pair& pair = pairs[id_to_pair[mark.id]];
    int& member = mark.sign > 0 ? pair.plus : pair.minus;
    if (member >= 0) {
      const std::string message =
        location(xyz_filename, mark.line_number) + ": the pair bec_pair=" + mark.id +
        " has more than one structure with bec_pair_sign=" + (mark.sign > 0 ? "+" : "-") +
        "; a pair has exactly one + and one - structure (lambda_dz).";
      PRINT_INPUT_ERROR(message.c_str());
    }
    member = n;
  }
  for (int k = 0; k < (int)pairs.size(); ++k) {
    const Position_Pair& pair = pairs[k];
    if (pair.plus < 0 || pair.minus < 0) {
      const int present = pair.plus >= 0 ? pair.plus : pair.minus;
      const std::string message =
        location(xyz_filename, labels[structures[present].index_in_file].pair.line_number) +
        ": the pair bec_pair=" + ids[k] +
        " has no structure with bec_pair_sign=" + (pair.plus >= 0 ? "-" : "+") +
        " in the same file (lambda_dz).";
      PRINT_INPUT_ERROR(message.c_str());
    }
    const Structure& a = structures[pair.plus];
    const Structure& b = structures[pair.minus];
    if (a.num_atom != b.num_atom || a.type != b.type) {
      const std::string message =
        location(xyz_filename, labels[b.index_in_file].pair.line_number) +
        ": the structures of the pair bec_pair=" + ids[k] + " (line " +
        std::to_string(labels[a.index_in_file].pair.line_number) +
        " and this line) must have the same number of atoms and the same types in the same order "
        "(lambda_dz).";
      PRINT_INPUT_ERROR(message.c_str());
    }
  }
  return pairs;
}

// Returns the groups of structures that the pairs link, each group in the order of the structures:
// the two structures of each pair, and every other structure alone.
static std::vector<std::vector<int>>
make_groups(const std::vector<Position_Pair>& pairs, const int n_total)
{
  std::vector<int> partner(n_total, -1);
  for (const auto& pair : pairs) {
    partner[pair.plus] = pair.minus;
    partner[pair.minus] = pair.plus;
  }
  std::vector<std::vector<int>> groups;
  for (int n = 0; n < n_total; ++n) {
    if (partner[n] < 0) {
      groups.push_back({n});
    } else if (n < partner[n]) {
      groups.push_back({n, partner[n]});
    }
  }
  return groups;
}

/*----------------------------------------------------------------------------80
Reorders the training structures into num_batches batches that keep each group together, and
returns the batch sizes. The groups, the larger ones first and those of one size by their energy
per structure, go one by one to the batch with the fewest structures, which for groups of one
structure gives the same batches as energy-based reordering.
Batches left empty are dropped, so num_batches can decrease.
------------------------------------------------------------------------------*/
static std::vector<int> place_groups_in_batches(
  const std::vector<std::vector<int>>& groups,
  std::vector<Structure>& structures,
  const int batch_size,
  int& num_batches)
{
  const int n_total = structures.size();
  std::vector<double> group_energy(groups.size(), 0.0);
  for (int g = 0; g < (int)groups.size(); ++g) {
    for (const int n : groups[g]) {
      group_energy[g] += structures[n].energy;
    }
    group_energy[g] /= groups[g].size();
  }
  std::vector<int> group_order(groups.size());
  std::iota(group_order.begin(), group_order.end(), 0);
  std::stable_sort(
    group_order.begin(), group_order.end(), [&groups, &group_energy](int g1, int g2) {
      if (groups[g1].size() != groups[g2].size()) {
        return groups[g1].size() > groups[g2].size();
      }
      return group_energy[g1] < group_energy[g2];
    });

  std::vector<std::vector<int>> batches(num_batches);
  for (const int g : group_order) {
    auto smallest = std::min_element(
      batches.begin(), batches.end(), [](const std::vector<int>& b1, const std::vector<int>& b2) {
        return b1.size() < b2.size();
      });
    smallest->insert(smallest->end(), groups[g].begin(), groups[g].end());
  }
  batches.erase(
    std::remove_if(
      batches.begin(), batches.end(), [](const std::vector<int>& batch) { return batch.empty(); }),
    batches.end());
  if ((int)batches.size() < num_batches) {
    num_batches = batches.size();
    printf("Number of batches reduced to %d, since bec_pair marks link structures.\n", num_batches);
  }
  const int largest_batch =
    std::max_element(
      batches.begin(),
      batches.end(),
      [](const std::vector<int>& b1, const std::vector<int>& b2) { return b1.size() < b2.size(); })
      ->size();
  if (largest_batch > batch_size) {
    printf(
      "Warning: the structures that bec_pair marks link make a batch of %d structures, which "
      "exceeds the batch size %d.\n",
      largest_batch,
      batch_size);
  }

  std::vector<Structure> structures_grouped;
  structures_grouped.reserve(n_total);
  std::vector<int> batch_sizes;
  for (const auto& batch : batches) {
    for (const int n : batch) {
      structures_grouped.push_back(structures[n]);
    }
    batch_sizes.push_back(batch.size());
  }
  structures.swap(structures_grouped);
  return batch_sizes;
}

// The pairs of a set of structures, split into batches of the given sizes.
static std::vector<std::vector<int>> resolve_pairs(
  const std::vector<Position_Pair>& pairs, const std::vector<int>& batch_sizes, const int n_total)
{
  std::vector<int> index_to_batch(n_total);
  std::vector<int> index_to_local(n_total);
  int count = 0;
  for (int batch_id = 0; batch_id < (int)batch_sizes.size(); ++batch_id) {
    for (int local = 0; local < batch_sizes[batch_id]; ++local) {
      index_to_batch[count + local] = batch_id;
      index_to_local[count + local] = local;
    }
    count += batch_sizes[batch_id];
  }
  std::vector<std::vector<int>> resolved;
  for (const auto& pair : pairs) {
    resolved.push_back(
      {index_to_batch[pair.plus], index_to_local[pair.plus], index_to_local[pair.minus]});
    if (index_to_batch[pair.plus] != index_to_batch[pair.minus]) {
      PRINT_INPUT_ERROR("A bec_pair pair is split over two batches. This is a bug.");
    }
  }
  return resolved;
}

void BecDifference::read_train(
  std::vector<Structure>& structures_train,
  const std::vector<NEP_Charge_Labels>& labels,
  const int batch_size,
  int& num_batches,
  std::vector<int>& batch_sizes)
{
  // read_structures leaves train.xyz in file order for this grouping
  auto pairs = find_pairs(structures_train, labels, "train.xyz");
  if (pairs.empty()) {
    PRINT_INPUT_ERROR(
      "lambda_dz requires pairs of structures with bec_pair=<id> and bec_pair_sign=+|- in "
      "train.xyz, but there is none.");
  }
  if (num_batches > 1) {
    const auto groups = make_groups(pairs, structures_train.size());
    batch_sizes = place_groups_in_batches(groups, structures_train, batch_size, num_batches);
    pairs = find_pairs(structures_train, labels, "train.xyz");
  }
  pairs_train.clear();
  for (const auto& r : resolve_pairs(pairs, batch_sizes, structures_train.size())) {
    pairs_train.push_back({r[0], r[1], r[2]});
  }
  for (const auto& pair : pairs) {
    ids_train.insert(labels[structures_train[pair.plus].index_in_file].pair.id);
  }
  printf("bec_pair: %d pairs in train.xyz.\n", (int)pairs_train.size());
}

void BecDifference::read_test(
  const std::vector<Structure>& structures_test,
  const std::vector<NEP_Charge_Labels>& labels,
  const bool has_test_set)
{
  pairs_test.clear();
  if (!has_test_set) {
    return;
  }
  const auto pairs = find_pairs(structures_test, labels, "test.xyz");
  for (const auto& pair : pairs) {
    const Bec_Pair_Mark& mark = labels[structures_test[pair.plus].index_in_file].pair;
    if (ids_train.count(mark.id) > 0) {
      const std::string message =
        location("test.xyz", mark.line_number) + ": the pair bec_pair=" + mark.id +
        " also occurs in train.xyz; a pair must lie in one file (lambda_dz).";
      PRINT_INPUT_ERROR(message.c_str());
    }
  }
  for (const auto& r :
       resolve_pairs(pairs, {(int)structures_test.size()}, structures_test.size())) {
    pairs_test.push_back({r[0], r[1], r[2]});
  }
  printf("bec_pair: %d pairs in test.xyz.\n", (int)pairs_test.size());
  if (pairs_test.empty()) {
    printf("Warning: no pair of bec_pair marks lies in test.xyz, so rmse_dz_test is 0.\n");
  }
}

void BecDifference::prepare_dataset(const Dataset& dataset)
{
  auto& device = device_pairs.create(dataset);
  const auto& pairs = dataset.batch_index < 0 ? pairs_test : pairs_train;
  for (const auto& pair : pairs) {
    if (dataset.batch_index < 0 || pair.batch == dataset.batch_index) {
      device.plus_cpu.push_back(pair.plus);
      device.minus_cpu.push_back(pair.minus);
    }
  }
  if (!device.plus_cpu.empty()) {
    device.plus_gpu.resize(device.plus_cpu.size());
    device.minus_gpu.resize(device.minus_cpu.size());
    device.plus_gpu.copy_from_host(device.plus_cpu.data());
    device.minus_gpu.copy_from_host(device.minus_cpu.data());
  }
}

// One block per pair. The error is the sum over the atoms and the 9 components of the squared
// difference between the predicted and the reference dZ = [Z~(+) - Z~(-)] / 2, where Z~ is the BEC
// minus its mean over the atoms of the structure (per component). Sums are in double.
static __global__ void gpu_sum_bec_pair_error(
  const int N,
  const int* g_Na,
  const int* g_Na_sum,
  const int* g_plus,
  const int* g_minus,
  const float* g_bec,
  const float* g_bec_ref,
  float* error_gpu)
{
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int plus = g_plus[bid];
  const int minus = g_minus[bid];
  const int Na = g_Na[plus];
  const int N_plus = g_Na_sum[plus];
  const int N_minus = g_Na_sum[minus];
  __shared__ double s_mean[36]; // prediction +, prediction -, reference +, reference -; 9 each
  __shared__ double s_error[256];

  for (int i = tid; i < 36; i += blockDim.x) {
    const int which = i / 9;
    const int d = i % 9;
    const int first = (which & 1) ? N_minus : N_plus;
    const float* g_array = which < 2 ? g_bec : g_bec_ref;
    double sum = 0.0;
    for (int n = 0; n < Na; ++n) {
      sum += g_array[first + n + N * d];
    }
    s_mean[i] = sum / Na;
  }
  __syncthreads();

  s_error[tid] = 0.0;
  for (int n = tid; n < Na; n += blockDim.x) {
    double diff_square = 0.0;
    for (int d = 0; d < 9; ++d) {
      const double dz_pred = 0.5 * ((g_bec[N_plus + n + N * d] - s_mean[d]) -
                                    (g_bec[N_minus + n + N * d] - s_mean[9 + d]));
      const double dz_ref = 0.5 * ((g_bec_ref[N_plus + n + N * d] - s_mean[18 + d]) -
                                   (g_bec_ref[N_minus + n + N * d] - s_mean[27 + d]));
      const double diff = dz_pred - dz_ref;
      diff_square += diff * diff;
    }
    s_error[tid] += diff_square;
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_error[tid] += s_error[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    error_gpu[bid] = s_error[0];
  }
}

std::vector<float> BecDifference::get_rmse(
  Dataset& dataset, NEP_Charge_Dataset& charge_dataset, const int num_types, const int device_id)
{
  std::vector<float> rmse_array(num_types + 1, 0.0f);
  const auto& device = device_pairs.get(dataset);
  const int num_pairs = device.plus_cpu.size();
  if (num_pairs == 0) {
    return rmse_array;
  }

  CHECK(gpuSetDevice(device_id));

  const int block_size = 256; // gpu_sum_bec_pair_error has a shared array of this size
  gpu_sum_bec_pair_error<<<num_pairs, block_size>>>(
    dataset.N,
    dataset.Na.data(),
    dataset.Na_sum.data(),
    device.plus_gpu.data(),
    device.minus_gpu.data(),
    charge_dataset.bec.data(),
    charge_dataset.bec_ref_gpu.data(),
    dataset.error_gpu.data());
  GPU_CHECK_KERNEL
  CHECK(gpuMemcpy(
    dataset.error_cpu.data(),
    dataset.error_gpu.data(),
    sizeof(float) * num_pairs,
    gpuMemcpyDeviceToHost));

  std::vector<double> sum_array(num_types + 1, 0.0);
  std::vector<int> count_array(num_types + 1, 0);
  for (int p = 0; p < num_pairs; ++p) {
    const int plus = device.plus_cpu[p];
    for (int t = 0; t <= num_types; ++t) {
      if (dataset.has_type[t * dataset.Nc + plus]) {
        sum_array[t] += double(dataset.error_cpu[p]) / dataset.Na_cpu[plus];
        count_array[t] += 9;
      }
    }
  }
  for (int t = 0; t <= num_types; ++t) {
    if (count_array[t] > 0) {
      rmse_array[t] = sqrt(sum_array[t] / count_array[t]);
    }
  }
  return rmse_array;
}
