#include <cmath>
#include <cstddef>
#include <vector>

float dot_product_f32(const float* a, const float* b, std::size_t dim) {
    float acc = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

void l2_normalize(std::vector<float>& vec) {
    float norm_sq = dot_product_f32(vec.data(), vec.data(), vec.size());
    float norm = std::sqrt(norm_sq);
    if (norm <= 0.0f) {
        return;
    }
    for (float& value : vec) {
        value /= norm;
    }
}
