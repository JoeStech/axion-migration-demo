#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <vector>

namespace {

constexpr std::size_t kElementCount = 1u << 16;
constexpr int kIterations = 180;

uint32_t float_bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

uint64_t hash_vector(const std::vector<float>& values) {
  uint64_t hash = 1469598103934665603ull;
  for (float value : values) {
    hash ^= static_cast<uint64_t>(float_bits(value));
    hash *= 1099511628211ull;
  }
  return hash;
}

float preprocess(const std::vector<float>& input, std::vector<float>& output) {
  std::vector<float> scratch(input.size());
  float checksum = 0.0f;

  for (std::size_t i = 0; i < input.size(); ++i) {
    float value = input[i];

    for (int pass = 0; pass < 18; ++pass) {
      const std::size_t mirror = (input.size() - 1u - ((i + static_cast<std::size_t>(pass)) % input.size()));
      const float neighbor = input[mirror];
      value += neighbor * 0.00031f;
      value = value * 1.00017f - 0.00011f;
      if ((pass & 1) == 0) {
        value += std::sqrt(std::fabs(value)) * 0.0021f;
      } else {
        value -= std::sqrt(std::fabs(neighbor)) * 0.0013f;
      }
    }

    scratch[i] = value;
  }

  for (std::size_t i = 0; i < scratch.size(); ++i) {
    const std::size_t left = (i + scratch.size() - 1u) % scratch.size();
    const std::size_t right = (i + 1u) % scratch.size();
    output[i] = (scratch[left] + scratch[i] * 2.0f + scratch[right]) * 0.25f;
    checksum += output[i];
  }

  return checksum;
}

float simd_dot_product(const std::vector<float>& a, const std::vector<float>& b) {
  const float* pa = a.data();
  const float* pb = b.data();
  const std::size_t size = std::min(a.size(), b.size());

  __m128 acc = _mm_setzero_ps();
  std::size_t i = 0;
  for (; i + 4 <= size; i += 4) {
    const __m128 va = _mm_loadu_ps(pa + i);
    const __m128 vb = _mm_loadu_ps(pb + i);
    acc = _mm_add_ps(acc, _mm_mul_ps(va, vb));
  }

  alignas(16) float lanes[4];
  _mm_store_ps(lanes, acc);
  float result = lanes[0] + lanes[1] + lanes[2] + lanes[3];

  for (; i < size; ++i) {
    result += pa[i] * pb[i];
  }

  return result;
}

}  // namespace

int main() {
  std::vector<float> input(kElementCount);
  std::vector<float> weights(kElementCount);
  std::vector<float> processed(kElementCount, 0.0f);

  for (std::size_t i = 0; i < kElementCount; ++i) {
    input[i] = std::sin(static_cast<float>(i) * 0.013f) + std::cos(static_cast<float>(i) * 0.007f);
    weights[i] = 0.5f + std::sin(static_cast<float>(i) * 0.003f) * 0.25f;
  }

  float aggregate = 0.0f;
  const auto start = std::chrono::steady_clock::now();

  for (int iteration = 0; iteration < kIterations; ++iteration) {
    aggregate += preprocess(input, processed);
    aggregate += simd_dot_product(processed, weights);
    std::rotate(input.begin(), input.begin() + 1, input.end());
  }

  const auto end = std::chrono::steady_clock::now();
  const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "result=" << aggregate << '\n';
  std::cout << "elapsed_ms=" << elapsed.count() << '\n';
  std::cout << std::defaultfloat << std::setprecision(std::numeric_limits<float>::max_digits10);
  std::cout << "result_exact=" << aggregate << '\n';
  std::cout << std::hex << std::showbase;
  std::cout << "result_bits=" << float_bits(aggregate) << '\n';
  std::cout << "processed_hash=" << hash_vector(processed) << '\n';
  std::cout << "input_hash=" << hash_vector(input) << '\n';
  std::cout << "weights_hash=" << hash_vector(weights) << '\n';
  return 0;
}
