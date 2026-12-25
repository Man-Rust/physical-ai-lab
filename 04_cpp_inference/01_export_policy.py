import time
import numpy as np
import torch
import torch.nn as nn
import onnx

WEIGHTS_PATH = "02_rl_locomotion/ppo_quadruped.pt"
ONNX_PATH = "04_cpp_inference/quadruped_policy.onnx"
BIN_PATH = "04_cpp_inference/quadruped_weights.bin"
TEST_PATH = "04_cpp_inference/test_vectors.bin"


class QuadrupedPolicy(nn.Module):
    def __init__(self, obs_dim=35, act_dim=12):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.5))


if __name__ == "__main__":
    # 1. Load only the trained Actor (the pilot — we don't need the Critic at runtime!)
    net = QuadrupedPolicy()
    net.load_state_dict(torch.load(WEIGHTS_PATH, weights_only=True))
    actor = net.actor.eval()

    # 2. Export to standard ONNX format and verify it
    dummy_obs = torch.zeros(1, 35, dtype=torch.float32)
    torch.onnx.export(
        actor,
        (dummy_obs,),
        ONNX_PATH,
        input_names=["obs"],
        output_names=["action"],
        opset_version=18,
    )
    onnx_model = onnx.load(ONNX_PATH)
    onnx.checker.check_model(onnx_model)
    print(f"[OK] Exported & verified ONNX model -> {ONNX_PATH}")

    # 3. Export raw float32 weights for our zero-dependency C++20 engine
    # Layer order: W0(128x35), b0(128), W1(128x128), b1(128), W2(12x128), b2(12)
    layers = [actor[0], actor[2], actor[4]]
    with open(BIN_PATH, "wb") as f:
        for layer in layers:
            layer.weight.detach().cpu().numpy().astype(np.float32).tofile(f)
            layer.bias.detach().cpu().numpy().astype(np.float32).tofile(f)
    total_params = sum(p.numel() for p in actor.parameters())
    print(f"[OK] Exported {total_params:,} float32 weights -> {BIN_PATH}")

    # 4. Generate 10 golden test vectors (inputs + exact PyTorch outputs)
    rng = np.random.default_rng(42)
    test_obs = rng.uniform(-1.0, 1.0, size=(10, 35)).astype(np.float32)
    with torch.no_grad():
        test_act = np.clip(actor(torch.from_numpy(test_obs)).numpy(), -1.0, 1.0).astype(np.float32)
    with open(TEST_PATH, "wb") as f:
        test_obs.tofile(f)
        test_act.tofile(f)
    print(f"[OK] Saved 10 golden verification vectors -> {TEST_PATH}\n")

    # 5. Benchmark Python / PyTorch single-step inference latency (10,000 runs)
    sample = torch.from_numpy(test_obs[0:1])
    with torch.no_grad():
        # Warm up CPU caches
        for _ in range(500):
            _ = actor(sample)

        latencies_us = np.empty(10_000, dtype=np.float64)
        for i in range(10_000):
            t0 = time.perf_counter_ns()
            _ = actor(sample)
            t1 = time.perf_counter_ns()
            latencies_us[i] = (t1 - t0) / 1_000.0

    print("=== Python / PyTorch Baseline Latency (10,000 single-step calls) ===")
    print(f"Mean: {np.mean(latencies_us):6.2f} us")
    print(f"p50 : {np.percentile(latencies_us, 50):6.2f} us")
    print(f"p99 : {np.percentile(latencies_us, 99):6.2f} us")
    print(f"Max : {np.max(latencies_us):6.2f} us")
