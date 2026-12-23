# MUSA GPU slice evidence

This note records the bounded port from commit `c6a3b56db1c77c2f375ae0833a65a7b6d2272269`.

## Selected production path

The selected operation is the element-wise probability threshold used by the
production `AddScoresStageBase` API:

```
AddScoresStageBase::on_data
  (python/morpheus/morpheus/_lib/src/stages/add_scores_stage_base.cpp:55-104)
    -> MatxUtil::threshold (lines 76-83)
       (python/morpheus/morpheus/_lib/src/utilities/matx_util.cu:450-495)
```

`on_data` obtains the model's `probs` tensor, preserves its two-dimensional
shape/stride, and requests a boolean tensor for every element.  This is a
repository-owned GPU operation: `MatxUtil__MatxThreshold` constructs MatX
tensors and executes the comparison on the supplied stream.  It is not a
forwarding wrapper around cuDF, CuPy, or TensorRT.  The existing CUDA build
does, however, dispatch types through cuDF and links `matx::matx` and
`cudf::cudf` (`python/morpheus/morpheus/_lib/cmake/libmorpheus.cmake:80-93`).

## MUSA boundary and build

The port adds a narrow, dependency-free backend:

- `python/morpheus/morpheus/_lib/include/morpheus/utilities/musa_threshold.hpp`
  exposes `morpheus::musa::threshold_f32` with an opaque stream handle.
- `python/morpheus/morpheus/_lib/src/utilities/musa_threshold.cu` owns the
  MUSA kernel, validates dimensions/stride/pointers, launches on the caller's
  stream, and returns an explicit status.  It uses only `musa_runtime.h`; no
  cuDF, CuPy, TensorRT, MatX, RMM, or host fallback is involved.
- `MORPHEUS_BUILD_MUSA_THRESHOLD` in
  `python/morpheus/morpheus/_lib/CMakeLists.txt:16-34` exposes the backend and
  focused test without changing the default CUDA/RAPIDS target.  When that
  option is enabled, `libmorpheus.cmake` defines `MORPHEUS_MUSA_THRESHOLD` and
  links the backend; the `MatxUtil::threshold` implementation then dispatches
  float32 element-wise calls to `threshold_f32` while retaining the existing
  CUDA/cuDF path by default.

The exact compiler invocation (MUSA 5.3) was:

```
/usr/local/musa/bin/mcc -mtgpu --musa-path=/usr/local/musa -std=c++17 \
  -Ipython/morpheus/morpheus/_lib/include \
  python/morpheus/morpheus/_lib/src/utilities/musa_threshold.cu \
  python/morpheus/morpheus/_lib/tests/test_musa_threshold.cu \
  -L/usr/local/musa/lib -lmusart -o /outputs/morpheus_musa_threshold_test
```

The raw compiler transcript is `/outputs/mcc_compile.log` (exit status 0).
The test was run on the inherited logical `musa:0` with
`LD_LIBRARY_PATH=/usr/local/musa/lib`; no device selector variable was read or
set.  Raw output is `/outputs/musa_test.log`:

```
musa_device logical=0 name=MTT S5000 cpu_fallback=0
PASS nominal rows=2 cols=3 stride=3
PASS empty_rows rows=0 cols=3 stride=3
PASS zero_columns rows=3 cols=0 stride=2
PASS odd_tail rows=3 cols=257 stride=261
PASS invalid_inputs
MUSA_THRESHOLD_RESULT PASS
```

For completeness, compiling the original production translation unit with
the MUSA dispatch macro was attempted separately.  It stops at the first
unavailable RAPIDS header, `cudf/types.hpp`; the exact command and diagnostic
are in `/outputs/matx_util_musa_compile.log` (exit status 1).  This is the
intentional dependency boundary, not a hidden CPU fallback.

The test uses explicit device input/output allocations and a non-default
stream, synchronizes before every host read, compares each result to an
independent CPU `>=` oracle, checks output canaries and input immutability,
and repeats the launch to verify determinism.  Invalid null pointers, bad
stride, negative rows, and null stream are required to return
`kInvalidInput`.

## 0527 bounded revalidation receipt

- Exact parent: `dbd6ecd6ece8095eed07dfb2f0ac2256c4820afc`; production path is the pre-existing `AddScoresStageBase::on_data → MatxUtil::threshold`, with one `morpheus::musa::threshold_f32` call in `src/utilities/matx_util.cu`.
- Target: `morpheus_musa_threshold_test`, built by MUSA `mcc` (rc 0; build log 0 B, SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`).
- Inherited logical `musa:0`: S5000 banner, `cpu_fallback=0`; nominal, empty-row, zero-column, odd-tail boundary, invalid-input, CPU-oracle parity, device-residency, and stream-synchronization gates passed (rc 0; runtime log 7 events/256 B, SHA-256 `fd1aeff17d3437a72136f2a6c20c442a33e52f87240686f7f4a0ad44ffbe4153`).
- Contract: dynamic GPU, workspace-only, no CPU fallback, substantive validation; persisted output is within 2,000 events/150 KiB. Result: PASS.

## Supported cases and exclusions

Supported by this slice: float32, non-negative row/column counts, a stride at
least as large as the column count, contiguous boolean output, zero-sized
matrices, and arbitrary thresholds (including exact-boundary values).  The
odd/tail case exercises 771 elements, so the kernel's bounds guard is covered.

Excluded: full Morpheus Python/C++ packaging, cuDF/RMM/MatX integration,
non-float32 dispatch, row-reduction (`by_row=true`), and DOCA/Triton paths.
Those components remain RAPIDS/CUDA-specific and cannot be established in
this image without pretending those dependencies exist.  The result is
therefore a bounded MUSA backend for the selected production operation, not a
claim that the entire Morpheus stack has been ported.
