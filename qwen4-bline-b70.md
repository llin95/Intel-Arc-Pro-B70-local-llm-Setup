# Intel Arc Pro B70 + B-Line (Xenithium): Qwen4-35B-A3B Current Working Setup

Related guides: [llama.cpp SYCL setup](https://github.com/llin95/-Intel-Arc-Pro-B70-llama.cpp-SYCL-Setup), [vLLM XPU + Qwen3.8-27B](https://github.com/llin95/-Intel-Arc-Pro-B70-llama.cpp-SYCL-Setup/blob/main/qwen38-vllm-xpu-b70.md)

Date: 2026-12-17

GPU: Intel Arc Pro B70, Battlemage / Xe2 (BMG-G31), 32 GB VRAM — connected over a Thunderbolt 3 eGPU (`PCIe 3.0 x4`, ~2.4 GB/s H2D)

Primary workload: B-Line (Xenithium fork) SYCL/ESIMD AOT serving of Qwen4-35B-A3B 4-bit with speculative drafting

This is my current field-tested setup for running B-Line on an Intel Arc Pro B70. It is not a generic tuning guide. It is a record of what is currently working well on one B70 system, what I have measured, and which tempting settings turned out to be traps. B-Line is an unofficial Qwen4 port of Niluthon's Xenithium engine (`nxtlvlyt/b-line`); the upstream cookbook is the reference for the mechanics, this note is what runs on my machine.

The short version:

- Use **B-Line `v1.0.0`** (Xenithium fork, commit `4c00f5b`). It is my validated production baseline; `main` is only a few commits ahead (single-card `moe_rows` blk32) with no new tag.
- Run on the **isolated NEO `26.44.40734.8`** GPU runtime (unpacked into `~/neo-26.44.40734.8`, not installed system-wide). Do **not** serve on Ubuntu's own `26.05` runtime — odd-length prompts come out as garbage on it.
- Serve the **pre-baked 4-bit model** (`~/models/qwen4-35b-a3b-w4`, ~45 GB) with the **DBlaze-FT** drafter as the default; DFlash2 is the drop-in alternative.
- Use `int8-v4` KV, native **1M context**, **16 slots**, and **`XEN_RESERVE=1.6`** (required on one card once vision is on).
- Serve through `~/AI_scripts/run-qwen4-bline.sh`: Web UI + live SVG Metrics + OpenAI API all on `http://127.0.0.1:8080` (engine on `:8081`).
- Do not chase a recompile for the small `moe_rows` win while the KV pool is parked full — prefix-cache / kv-lend tuning is the bigger lever (see Traps).

## Hardware And Runtime

Tested hardware and software baseline:

| Component | Current baseline |
|---|---|
| GPU | Intel Arc Pro B70, 32 GB VRAM (BMG-G31, `0000:09:00.0`) |
| Connection | Thunderbolt 3 eGPU, Titan Ridge JHL7540, `PCIe 3.0 x4` (~2.4 GB/s H2D) |
| Host | Intel Core i7-12700H (14C/20T), 62 GiB RAM, Swap `0 B` |
| OS / kernel | Ubuntu 24.04.5 LTS, kernel `7.0.0-44-generic` (`xe` driver, GuC `v70.83.0`) |
| GPU runtime | **isolated** `libze-intel-gpu1` / `intel-opencl-icd` / `intel-ocloc` `26.44.40734.8` (unpacked, `LD_LIBRARY_PATH` only) |
| IGC | `2.43.9` (from the same unpacked NEO folder) |
| Level Zero loader | `1.34.0` (optional `~/ze-loader-1.34.0`; system loader works otherwise) |
| oneAPI | `2026.2` (DPC++/C++ `icpx`, oneDNN `3.13`) |
| Engine | B-Line `v1.0.0` (`4c00f5b`) at `~/b-line` |
| Backend | SYCL / ESIMD ahead-of-time build for Battlemage |

The isolated runtime is deliberate. `scripts/b70/env-neo.sh` puts the unpacked `26.44` libraries first and points the Level Zero loader at the unpacked driver only, so the server uses `26.44` while the rest of the machine (XeStrata, Strata, the system `kobuk` PPA) stays untouched. Build with the same `26.44` `ocloc` you run on; mixing a `26.05` runtime with a `26.44` AOT build is what produces the odd-row garbage output.

TB3 note: because all 10,240 MoE experts and the KV cache fit in B70 VRAM, the Thunderbolt link barely affects inference throughput. It mainly shows up in cold weight load and in RAM conversation-cache transfers, not in decode speed. A desktop `PCIe` slot would match or slightly beat these numbers.

## Environment

The build and serve both source two scripts from the repo root. Keep the NEO folder exported in every shell that builds or serves:

```bash
cd ~/b-line
export NEO_DIR=~/neo-26.44.40734.8     # export it, a bare NEO_DIR=... line is not seen by child scripts
source scripts/oneapi-env.sh           # oneAPI 2026.2 (icpx, SYCL, oneDNN)
source scripts/b70/env-neo.sh          # unpacked 26.44 runtime first, Level Zero pinned to it
export LD_LIBRARY_PATH=~/b-line/build:${LD_LIBRARY_PATH}
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
```

Notes:

- `env-neo.sh` stops and names `NEO_DIR` if the folder has no unpacked driver; it is what keeps the server off the system runtime.
- `ZE_FLAT_DEVICE_HIERARCHY=FLAT` is what `xenithium-probe` and the serve scripts expect for flat Level Zero indices.
- The run script raises `ulimit -l unlimited` for the `mlock()`-ed engram table. For a persistent user hard limit, add `* soft memlock unlimited` / `* hard memlock unlimited` to `/etc/security/limits.d/` and log out/in.
- Card selection: on a TB3 laptop the Level Zero index is not stable across boots, so `run-qwen4-bline.sh` probes `ZE_AFFINITY_MASK=i` against `xenithium-probe devices` to map `GPU_PCI=0000:09:00.0` to the right `CARD`. Do not hardcode the index.

## Build

```bash
git clone https://github.com/nxtlvlyt/b-line ~/b-line && cd ~/b-line
scripts/install-deps.sh                     # oneAPI 2026.2, oneDNN, Level Zero, cmake, ninja (pins runtime 26.35; we override to 26.44 next)
scripts/b70/get-neo-26.44.sh                # 6 .debs -> ~/neo-26.44.40734.8, sha256-checked, unpacked
scripts/b70/build-ze-loader.sh              # optional: Level Zero 1.34.0 loader -> ~/ze-loader-1.34.0

NEO_DIR=~/neo-26.44.40734.8 JOBS=12 scripts/b70/build.sh
```

`build.sh` is Xenithium's normal recipe (`icpx`, Release, Ninja, AOT for Battlemage) with one change: a small `ocloc` wrapper puts the `26.44` compiler first on `PATH`, so device code is AOT-compiled by the same runtime the server uses. Incremental rebuild after a `git checkout` is ~9 minutes on this host. Lower `JOBS` if the build runs out of memory on a smaller host.

To move to a new tag or `main`:

```bash
git fetch --depth 1 origin tag v1.0.0 && git checkout v1.0.0   # or: git fetch --depth 1 origin main && git checkout FETCH_HEAD
NEO_DIR=~/neo-26.44.40734.8 JOBS=12 scripts/b70/build.sh
```

## Model And Drafter

Main model: the pre-baked 4-bit checkpoint (no re-quantization needed):

```bash
hf download nxtlvltech/Qwen4-35B-A3B-B-Line-int4 --revision d22d73d8 \
  --local-dir ~/models/qwen4-35b-a3b-w4        # ~45 GB; verify with scripts/data/qwen4-35b-a3b-bline-int4.sha256
```

(Alternative: `scripts/install.sh --from-source` pulls the ~106 GB BF16 original and runs `scripts/b70/bake.sh`, which needs ~190 GB of disk. I use the pre-baked download.)

Drafter: default is the agent/tool-tuned retrain; the RadixArk original is a drop-in:

```bash
# default (DRAFTER_PRESET=dblaze)
hf download nxtlvltech/DBlaze-FT-Qwen4-35B-A3B --revision e51eddfd \
  --local-dir ~/models/DBlaze-FT-Qwen4-35B-A3B
# alternative (DRAFTER_PRESET=dflash2)
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21 \
  --local-dir ~/models/Qwen4-35B-A3B-Dflash2
```

`--drafter-feat-tap 1` is required for DBlaze-FT (the serve scripts pass it). Switching drafters needs no rebuild — only `DRAFTER_PRESET` / `DRAFTER_MODEL` change.

## Current Production Profile

`~/AI_scripts/run-qwen4-bline.sh` is the launcher I actually use. It wraps `scripts/b70/serve-1card.sh`, adds the v1.0.0 Web UI + SVG Metrics proxy, and coexists with the XeStrata/Strata scripts without touching the system driver. Effective settings:

| Setting | Value | Why |
|---|---|---|
| `XEN_Q38_TP` | `1` | single card |
| `XEN_CONTEXT` | `1048576` | native 1M context (trained to it; QSA cap is the same) |
| `XEN_KV` | `int8-v4` | int8 keys + int4 values (model trained with FP4 fake-quant K/V on QSA layers) |
| `XEN_KV_POOL_TOKENS` | `auto` | all VRAM the weights leave (~750K–800K tokens, all experts resident) |
| `XEN_SLOTS` | `16` | concurrent conversations (matches official 1-card setting) |
| `XEN_RESERVE` | `1.6` | GiB kept free — **required on one card with vision on** |
| `XEN_VISION` | `1` | vision tower on (~0.9 GB); set `0` to reclaim VRAM instead of raising RESERVE |
| `XEN_PLE_RESIDENT` | `1` | 21 GB int8 engram/PLE table `mlock()`-ed in host RAM |
| `XEN_PREFIX_CACHE_GIB` | `4` | host-RAM prefix cache |
| `XEN_PREFILL_CHUNK` | `4096` | prefill chunk size |
| `XEN_THINKING_BUDGET` | `8192` | reasoning-block cap |
| `XEN_EFFORT_RAISE` | `1` | high/unset effort thinks at `xhigh` |
| `XEN_DRAFTER_CUT` | `0` | check every draft token (faster than skipping low-confidence ones) |
| extra args | `--step-rows 32 --decode-wire bf16 --drafter-feat-tap 1` | draft/verify and cross-card wiring |

Launch:

```bash
~/AI_scripts/run-qwen4-bline.sh
# Web UI + SVG Metrics: http://127.0.0.1:8080/ui   OpenAI API: http://127.0.0.1:8080/v1
# engine backend: 127.0.0.1:8081   served model id: qwen4-35b-a3b-ud-q4_k_m
```

Useful overrides: `DRAFTER=0` (no draft), `DRAFTER_PRESET=dflash2`, `CTX_SIZE=262144`, `VISION=0`, `PORT=...`, `UI=0` (direct engine, no UI proxy).

Validated behavior on this host (single card, `v1.0.0` + DBlaze-FT):

| Test | Result |
|---|---:|
| 3-prompt suite median decode (`temp=0`, 300 tok) | about `242.0 tok/s` |
| Single-user decode (DBlaze-FT drafting) | about `309 tok/s` |
| Prefill, ~50K prompt | about `5,718 tok/s` |
| Prefill with KV pool parked full (~750K/1M snapshots) | about `3,800 tok/s` (`−33%`) |

Upstream reference (2× B70 on EPYC, DFlash2, from the cookbook): 1 card `334 tok/s` single-user, 2 cards `439–443 tok/s`, 16 users `773 / 1,122 tok/s`. My single-card TB3 numbers are the same class; the gap to the cookbook is drafter and host, not the engine.

## Traps

- **`XEN_RESERVE=1.6` is not optional on one card with vision.** With the default `0.25` GiB kept free, KV + experts + vision tower leave `0.04` GiB and the first 64K-token prompt crashes the server. `1.6` GiB ran the whole bench and three 192K prompts at the same speed. The other way out is `XEN_VISION=0`.
- **Serve on the unpacked `26.44`, never the system `26.05`.** The AOT build is compiled by `26.44` `ocloc`; on `26.05` the odd-row kernels return wrong results (odd-length prompts become garbage, perplexity ~2,264 instead of ~1.95). `env-neo.sh` enforces this — source it everywhere.
- **Keep the runtime isolated.** Unpacking into `~/neo-*` and using `LD_LIBRARY_PATH` means XeStrata/Strata and the system `kobuk` PPA keep their own drivers. Do not `dpkg -i` the NEO `.deb`s system-wide unless the box is yours alone.
- **The parked-KV prefill cliff is a tuning problem, not a build problem.** With ~750K/1M tokens parked as prefix-cache snapshots, prefill drops ~33% (5,718 → ~3,800 tok/s). That is far bigger than the +4–5% from the single-card `moe_rows` blk32 commit on `main`, so tune prefix-cache / kv-lend first; only then consider checking out `main` and rebuilding.
- **Draft tokens: `XEN_DRAFTER_CUT=0` beats skipping.** Checking every draft token measured faster than skipping low-confidence ones (`411` vs `386 tok/s` upstream). Keep `0` unless a workload says otherwise.
- **Multi-card / newer kernels:** on kernel `7.3.7` with runtime `26.35`/`26.44`, 2-card servers can crash ~30 s in (driver compresses the peer mailboxes used for cross-card sums). The fork's fix is `XEN_UNCOMPRESSED=peer` (the default). On kernel `7.0` single card this is a no-op, so I do not set it.
- **Don't blindly copy llama.cpp/vLLM KV advice.** The `int8-v4` KV here is the engine's own format tied to the QSA QAT training; the `q8_0/q4_1` or f16 KV recommendations from the other B70 guides do not map onto B-Line.

## References

- B-Line repo + cookbook: `https://github.com/nxtlvlyt/b-line` (`docs/b70-cookbook.md`, `docs/qwen4-35b-a3b.md`, `docs/server-env.md`, `docs/drafting.md`)
- Upstream engine: Niluthon/Xenithium (`Apache-2.0`)
- Model: `nxtlvltech/Qwen4-35B-A3B-B-Line-int4`; drafter: `nxtlvltech/DBlaze-FT-Qwen4-35B-A3B` (default) or `RadixArk/Qwen4-35B-A3B-Dflash2`
- Local launcher: `~/AI_scripts/run-qwen4-bline.sh`; release tracking: `~/agy/b70-release-watch.md`