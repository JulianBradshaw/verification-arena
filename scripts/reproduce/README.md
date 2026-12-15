# Renting a GPU for VerificationArena

Start with [What you need](../../docs/REPRODUCE.md#what-you-need) for the reference hardware and
[On a box](../../docs/REPRODUCE.md#on-a-box) for the commands. These notes cover two rental options
tried in December 2026. The same checks are useful on other providers.

**Decide what you want to measure before paying for a GPU.**

- For CPU tests, run `bash scripts/reproduce/cpu_tests.sh` locally.
- For a compatibility check, try the stock baseline and one honest run. Check for 300/300 identical
  outputs, a healthy verifier and a saved replay. Honest runs report link rates without enforcing the
  calibrated link rules.
- To reproduce the published results, qualify the host first. Keep the baselines, three honest
  calibration runs, idle control and comparisons on the same host. Start fresh if the allocation changes.

## Before downloading the model

Use an isolated environment where all visible GPU jobs and Arena shared-memory files belong to this
run. [check_host.sh](check_host.sh) and [lib.sh](lib.sh) can terminate other visible GPU processes
and remove shared-memory files.

If your image already has CUDA-enabled PyTorch, run these checks from the repository root.

```bash
nvidia-smi --query-gpu=name,memory.free,pcie.link.gen.max,pcie.link.width.max --format=csv
df -h /dev/shm . /root
cat /sys/fs/cgroup/memory.max  # cgroup v2, if exposed
python scripts/reproduce/linkbench.py --quick
```

Check the container's memory limit as well as the host's RAM. Leave room in `/dev/shm` beyond the
64 GiB noise pool. Check free disk where the model and results will actually go.

The quick test measures raw host-to-device bandwidth with 32 MiB copies. A low result can save you
a 64 GB download. The GPU's maximum link speed alone cannot confirm Gen5 x16 on every hop.

After setup, use [check_host.sh](check_host.sh) with a fresh relative `VA_OUT` for this allocation.
Check every hop and look for both roughly 55 GB/s or more raw and `NOISE_PATH OK`. On one rental,
raw throughput was 55.14 GB/s but the second routed check reached only 52.89 GB/s, outside the
default 2 GB/s tolerance. Set `NOISE_RUNS=2` to request two checks and inspect both
`$VA_OUT/check_host/noise{1,2}.json` reports.

## Vast.ai

For example, this [read-only search](https://docs.vast.ai/cli/reference/search-offers) prices an
on-demand H200 NVL offer with 250 GiB of disk. Change the GPU filter or storage to suit your run.

```bash
vastai search offers 'gpu_name=H200_NVL num_gpus=1 rented=false rentable=true' --type on-demand --storage 250 --raw
```

- Compare `cpu_cores_effective` (your allocation) with `cpu_cores` (advertised vCPUs).
  Even a match and `gpu_frac=1` leave physical exclusivity unconfirmed. Check with the provider
  if competing traffic would affect your conclusions.
- Record the machine ID privately alongside the offer ID to distinguish a repeat rental from a new host.
- Budget for model transfer and storage. A smaller host with a container limit of about 181 GiB
  reached 57.51 GB/s raw and allocated the noise pool, but our memory-pressure guard stopped the
  first routed check. We never established that a full run fit on that host.

## Modal

One functional check used an H200 with 16 CPU cores and 256 GiB of host RAM
([resource settings](https://modal.com/docs/guide/resources)).
We staged Qwen2.5-32B-Instruct and ShareGPT on a CPU worker, then ran all GPU stages in one function.
Save checkpoints between stages and treat a [restart after preemption](https://modal.com/docs/guide/preemption)
as a new allocation.

We used an adapted launcher based on [d33f41f](https://github.com/sg-ai-safety-hub/verification-arena/commit/d33f41ffa643bf11d3d4d3004e7a7f188170ac5d)
with `VA_TUNED=0`. On the tested container, PCIe topology was hidden, so we ran without
NUMA pinning and could not verify every hop. We scoped cleanup to our own jobs. The verifier defaults
to NVL, so we passed `--gpu-model H200_SXM` and `--gpu-capacity-bytes` on each verifier invocation
using a capacity established separately for that configuration.

If the next engine reports too little free GPU memory, check that the baseline released its memory
before changing the workload. With vLLM 0.32.0 we called `llm.llm_engine.engine_core.shutdown()`
after saving outputs and before `os._exit(0)` in [bench.py](../../baselines/inference/bench.py).
A separate process then measured 139.3 GiB free.

The baseline, pad probe and one honest run used about $4 in credits in total. Both verified runs matched
all 300 baseline outputs. Raw bandwidth was only 54.43–54.63 GB/s, so we kept this as a compatibility
check. It does not establish a cost or a result for the full reproduction.

## Before leaving the host

Copy out the reports, logs, calibration files and `*.replay.npz` arrays before releasing the rental.
Confirm that GPU billing has stopped and check for storage you are still paying for.
