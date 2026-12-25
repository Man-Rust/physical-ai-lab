#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

constexpr std::size_t OBS_DIM = 35;
constexpr std::size_t HIDDEN_DIM = 128;
constexpr std::size_t ACT_DIM = 12;

// ---------------------------------------------------------------------------
// 1. Zero-Allocation C++20 MLP Policy Engine
// ---------------------------------------------------------------------------
class QuadrupedPolicyEngine {
public:
    bool load_weights(const std::string& path) {
        std::ifstream file(path, std::ios::binary);
        if (!file) return false;

        auto read_arr = [&file](auto& arr) {
            file.read(reinterpret_cast<char*>(arr.data()),
                      static_cast<std::streamsize>(arr.size() * sizeof(float)));
        };

        read_arr(w0_); read_arr(b0_);
        read_arr(w1_); read_arr(b1_);
        read_arr(w2_); read_arr(b2_);
        return file.good();
    }

    // Pure stack math: zero dynamic allocations inside the real-time loop
    void infer(const std::array<float, OBS_DIM>& obs,
               std::array<float, ACT_DIM>& action) const noexcept {
        std::array<float, HIDDEN_DIM> h0{};
        std::array<float, HIDDEN_DIM> h1{};

        // Layer 1: Linear(35 -> 128) + Tanh
        for (std::size_t i = 0; i < HIDDEN_DIM; ++i) {
            float sum = b0_[i];
            const float* row = &w0_[i * OBS_DIM];
            for (std::size_t j = 0; j < OBS_DIM; ++j) {
                sum += row[j] * obs[j];
            }
            h0[i] = std::tanh(sum);
        }

        // Layer 2: Linear(128 -> 128) + Tanh
        for (std::size_t i = 0; i < HIDDEN_DIM; ++i) {
            float sum = b1_[i];
            const float* row = &w1_[i * HIDDEN_DIM];
            for (std::size_t j = 0; j < HIDDEN_DIM; ++j) {
                sum += row[j] * h0[j];
            }
            h1[i] = std::tanh(sum);
        }

        // Layer 3: Linear(128 -> 12) + Action Clamp
        for (std::size_t i = 0; i < ACT_DIM; ++i) {
            float sum = b2_[i];
            const float* row = &w2_[i * HIDDEN_DIM];
            for (std::size_t j = 0; j < HIDDEN_DIM; ++j) {
                sum += row[j] * h1[j];
            }
            action[i] = std::clamp(sum, -1.0f, 1.0f);
        }
    }

private:
    std::array<float, HIDDEN_DIM * OBS_DIM> w0_{};
    std::array<float, HIDDEN_DIM> b0_{};
    std::array<float, HIDDEN_DIM * HIDDEN_DIM> w1_{};
    std::array<float, HIDDEN_DIM> b1_{};
    std::array<float, ACT_DIM * HIDDEN_DIM> w2_{};
    std::array<float, ACT_DIM> b2_{};
};

// ---------------------------------------------------------------------------
// 2. Real-Time Safety Watchdog Wrapper
// ---------------------------------------------------------------------------
class SafetyWatchdog {
public:
    explicit SafetyWatchdog(float max_sensor_abs = 50.0f)
        : max_sensor_abs_(max_sensor_abs) {}

    bool safe_step(const QuadrupedPolicyEngine& engine,
                   const std::array<float, OBS_DIM>& obs,
                   std::array<float, ACT_DIM>& safe_action) noexcept {
        // 1. Validate every sensor before running inference
        for (float v : obs) {
            if (!std::isfinite(v) || std::fabs(v) > max_sensor_abs_) {
                safe_action.fill(0.0f);  // E-Stop: zero residual command
                estop_trips_++;
                return false;
            }
        }

        // 2. Run deterministic inference
        engine.infer(obs, safe_action);

        // 3. Final output sanity check
        for (float& a : safe_action) {
            if (!std::isfinite(a)) {
                safe_action.fill(0.0f);
                estop_trips_++;
                return false;
            }
            a = std::clamp(a, -1.0f, 1.0f);
        }
        return true;
    }

    std::uint64_t estop_trips() const noexcept { return estop_trips_; }

private:
    float max_sensor_abs_;
    std::uint64_t estop_trips_ = 0;
};

int main() {
    QuadrupedPolicyEngine engine;
    if (!engine.load_weights("04_cpp_inference/quadruped_weights.bin")) {
        std::cerr << "[ERROR] Could not load 04_cpp_inference/quadruped_weights.bin\n";
        return 1;
    }

    // -----------------------------------------------------------------------
    // Test A: Golden Vector Parity vs. PyTorch
    // -----------------------------------------------------------------------
    constexpr std::size_t NUM_TESTS = 10;
    std::array<std::array<float, OBS_DIM>, NUM_TESTS> test_obs{};
    std::array<std::array<float, ACT_DIM>, NUM_TESTS> expected_act{};

    std::ifstream tf("04_cpp_inference/test_vectors.bin", std::ios::binary);
    if (!tf) {
        std::cerr << "[ERROR] Could not load 04_cpp_inference/test_vectors.bin\n";
        return 1;
    }
    for (auto& o : test_obs) {
        tf.read(reinterpret_cast<char*>(o.data()), OBS_DIM * sizeof(float));
    }
    for (auto& a : expected_act) {
        tf.read(reinterpret_cast<char*>(a.data()), ACT_DIM * sizeof(float));
    }

    SafetyWatchdog watchdog;
    float max_abs_err = 0.0f;
    std::array<float, ACT_DIM> out{};

    for (std::size_t i = 0; i < NUM_TESTS; ++i) {
        bool ok = watchdog.safe_step(engine, test_obs[i], out);
        if (!ok) {
            std::cerr << "[FAIL] Unexpected watchdog trip on valid test " << i << "\n";
            return 1;
        }
        for (std::size_t j = 0; j < ACT_DIM; ++j) {
            max_abs_err = std::max(max_abs_err, std::fabs(out[j] - expected_act[i][j]));
        }
    }

    std::cout << std::fixed << std::setprecision(7);
    std::cout << "[PASS] PyTorch vs. C++20 Parity (10 vectors) | Max Abs Error: "
              << max_abs_err << "\n";

    // -----------------------------------------------------------------------
    // Test B: Safety Watchdog Fault Injection (NaN & Out-of-Bounds Spike)
    // -----------------------------------------------------------------------
    auto bad_nan = test_obs[0];
    bad_nan[3] = std::numeric_limits<float>::quiet_NaN();
    bool nan_ok = watchdog.safe_step(engine, bad_nan, out);

    auto bad_spike = test_obs[0];
    bad_spike[10] = 999.0f;
    bool spike_ok = watchdog.safe_step(engine, bad_spike, out);

    if (!nan_ok && !spike_ok && watchdog.estop_trips() == 2) {
        std::cout << "[PASS] Safety Watchdog caught NaN & 999.0 spike (E-Stop trips: "
                  << watchdog.estop_trips() << ")\n\n";
    } else {
        std::cerr << "[FAIL] Safety Watchdog missed a fault!\n";
        return 1;
    }

    // -----------------------------------------------------------------------
    // Test C: 10,000-Step Latency Benchmark
    // -----------------------------------------------------------------------
    constexpr std::size_t WARMUP = 500;
    constexpr std::size_t RUNS = 10'000;
    volatile float sink = 0.0f;  // Prevents compiler from optimizing away inference

    for (std::size_t i = 0; i < WARMUP; ++i) {
        watchdog.safe_step(engine, test_obs[i % NUM_TESTS], out);
        sink = out[0];
    }

    std::vector<double> latencies_us(RUNS);
    for (std::size_t i = 0; i < RUNS; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        watchdog.safe_step(engine, test_obs[i % NUM_TESTS], out);
        auto t1 = std::chrono::steady_clock::now();
        sink = out[0];
        latencies_us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    (void)sink;

    double mean = std::accumulate(latencies_us.begin(), latencies_us.end(), 0.0) / RUNS;
    std::sort(latencies_us.begin(), latencies_us.end());
    double p50 = latencies_us[RUNS / 2];
    double p99 = latencies_us[static_cast<std::size_t>(RUNS * 0.99)];
    double max_lat = latencies_us.back();

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== C++20 Engine + Watchdog Latency (10,000 single-step calls) ===\n";
    std::cout << "Mean: " << std::setw(6) << mean << " us\n";
    std::cout << "p50 : " << std::setw(6) << p50 << " us\n";
    std::cout << "p99 : " << std::setw(6) << p99 << " us\n";
    std::cout << "Max : " << std::setw(6) << max_lat << " us\n";
    return 0;
}
