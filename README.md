# Resource-Compatible Semantic Probe Construction Elision

This artifact contains the implementation, inputs, measurements and analysis for
semantic probe construction elision in JSON-constrained decoding. At an eligible
open-string state, the decoder certifies that a candidate emits no semantic event,
preserves the native resource checks and capacity effects, and skips temporary
value construction. Committed tokens use native advance.

MaskForge and OC-Sidememory are third-party Apache-2.0 engines. The patches add
active-value-builder elision, its resource-compatible path, traversal controls and
measurement interfaces. Generic parsing, rollback, semantic constraints and
upstream optimizations belong to the original engines. Source revisions and
patch hashes are specified in `data/environment.json`.

## Inspect and reproduce the reported numbers

Python 3.10+ suffices for integrity and output checks. Numerical confidence
intervals additionally use NumPy. These commands require no model or GPU:

```sh
python3 -m pip install numpy psutil
python3 reproduce.py verify
python3 reproduce.py results
```

`verify` checks the release hashes, input sizes, correctness-report totals,
all 1,025 off/on pairs (2,050 generations), identical token IDs/output text and task-quality flags. Incorrect
task answers remain included. `results` recomputes component medians, paired
request effects, source-cluster intervals, throughput, capture/import effects,
mechanism totals, specialization costs, negative controls and per-state time
shares, then checks the complete numeric ledger in `data/expected.json`.

The CPU cost breakdown divides each request's accumulated mask and forward times
by its generated-token count, including EOS, then takes the median over 240
requests per arm. EOS requires a mask but no forward pass; prefill is separate.
The ledger also gives forward cost per actual forward call. Mask-time shares are
medians of requestwise fractions; pooled time shares are reported separately.

The primary component panel contains 24 fields from 12 repositories; 12 additional
controls/projections remain separate. For each instance the fastest warmed
traversal baseline is the minimum warm median over the declared traversal controls. CPU and Metal request
effects use same-configuration off/on comparisons. Capture uses five records from
two SDK clusters; import uses eight records from four project clusters in one BOM
example collection. The capture SDK estimates describe this panel. Confidence
intervals use 10,000 cluster bootstrap draws with fixed seeds and explicit sorted
cluster names; released array order fixes the within-cluster resampling order.

## Build and check the implementation

Requires Rust/Cargo, a C toolchain, `patch`, and network access for pinned upstream
sources and Cargo dependencies. The setup downloads source code only. Generated
sources, expanded inputs and binaries stay in `.build/`.

```sh
python3 reproduce.py prepare
python3 reproduce.py build
python3 reproduce.py replay maskforge qwen p02 audit
```

Use a separate paired-hash build for OC correctness comparisons involving retained
capacity. This feature supplies matching native hash states to the paired guides:

```sh
python3 reproduce.py build --features paired
python3 reproduce.py api-checks
python3 reproduce.py replay oc qwen p02 check
python3 reproduce.py replay relations qwen capture_py_call_1 check
python3 reproduce.py replay relations qwen capture_py_call_1 negative
```

All arms compare complete vocabulary masks. Native/compatible comparisons also
check retained observations, errors and rollback behavior. Ordinary traversal
controls have their own capacity behavior; their comparison contract is mask
equivalence. MaskForge's `audit` performs the corresponding qualified comparison.

The archived reports in `data/measurements.json.gz` contain 144 per-instance
results under `checks.components` (36 records × two engines × two tokenizers)
and 945 exact API comparisons over 13 small-vocabulary fixtures under
`checks.small_vocabulary`. `python3 reproduce.py verify` validates these records
and their ledger totals. `python3 reproduce.py api-checks` reruns the 945-check
suite, including resource budgets and retained-capacity boundaries, using the
fixtures embedded in `code/api_checks.rs` and the paired correctness build.

Counter instrumentation is a separate build:

```sh
python3 reproduce.py build --features diagnostics
python3 reproduce.py replay relations qwen capture_py_call_1 profile --round 3
```

Rebuild with **no features** before timing. This disables both paired hash states
and counters. Run one case and one round per command, retaining every scheduled
round rather than selecting a fast run:

```sh
python3 reproduce.py build
python3 reproduce.py replay maskforge qwen p02 time --round 0
python3 reproduce.py replay oc smollm2 p02 time --round 0
python3 reproduce.py replay relations qwen capture_py_call_1 time --round 0
python3 reproduce.py state-cost 0 3
```

Component and primary request experiments use rounds 0–9; capture/import request
experiments use rounds 0–4. The state-cost diagnostic uses rounds 0–4 and modes
0, 2 and 3. Mode 2 in MaskForge is unchecked elision: it is a diagnostic arm with
a different resource contract. It is excluded from the fastest warmed traversal baseline.
Known-input `functional` specialization changes prefix pruning and its resource
contract; its setup/first/warm cost comparison is reported separately.

Replay/model jobs have a 106-second watchdog. Cargo builds have no wall-clock
deadline. All launched jobs retain a 12-GiB own-process-tree RSS cap and, on
macOS, a minimum of 30% free memory pressure. Run jobs serially.

## Actual CPU and Metal generation

The measured machine was an Apple M5 Pro with 24 GiB unified memory. The drivers
target macOS and `llama-cpp-python==0.3.36`; Metal requires that package built with
its Metal backend. If its shared libraries are external, set `LLAMA_CPP_LIB_PATH`
to their directory. Python package/runtime and model weights are external assets.

Set `ELISION_MODEL` to the GGUF specified by filename, byte size and SHA256 in
`data/environment.json`. The runner verifies the file before generation. CPU uses
four threads and zero GPU layers. Metal uses full layer offload, host sampling,
and serial or overlapped host mask work. Sampling, prompts, seeds and context caps
are in the released inputs.

```sh
python3 reproduce.py build
export ELISION_MODEL=/path/to/qwen2.5-coder-3b-instruct-q4_k_m.gguf
python3 reproduce.py requests time p02 --round 0
python3 reproduce.py relations time capture_py_call_1 0
python3 reproduce.py metal time metal_serial_B1 p02 --round 0
python3 reproduce.py metal time metal_overlap_B1 p02 --round 0
python3 reproduce.py metal time metal_overlap_B4 0 --round 0
```

B4 selection is a cohort index (0–5); B1 selection is a case name. Reruns print
JSON records to standard output; redirect them to new files inside `.build/`.
The archived measurements retain all scheduled requests and quality failures.
Their timings reflect the declared machine and runtime.

## Files

| File | Content |
|---|---|
| `code/*.patch` | Complete additions relative to the two pinned upstream engines |
| `code/*.rs` | Component, relation, per-state and C ABI drivers |
| `code/*.py` | CPU and Metal generation drivers |
| `data/inputs.json.gz` | Exact schemas, token traces, imports, prompts and public source provenance |
| `data/vocabularies.json.gz` | One copy of each tokenizer's byte vocabulary; width includes special IDs |
| `data/measurements.json.gz` | Per-round timings, generated tokens/text, quality flags, counters and state costs |
| `data/expected.json` | Full-precision result ledger |
| `data/environment.json` | Source pins, model identity, runtime settings and resource limits |
| `Cargo.toml`, `Cargo.lock` | Locked Rust build |
| `MANIFEST.json` | SHA256 hashes of all release files except the manifest itself |

Source-derived inputs retain their originating project licenses and provenance.
See `LICENSE` and `NOTICE` for code licensing and upstream attribution.
