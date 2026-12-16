# Dynamic template comparison (research only)

An additive, non-production experiment for DQ9 AT v7. No existing decoder, native
DAG code or tracked weights are changed. It answers whether a shared comparator
can take new locally rendered model/texture data without storing the shape in the
model. Do not enable this as recognition evidence in the v7 live path.

## Input contract and fit

Supply rendered views from a locally owned JPN ROM, or extract your own model
(`MDL0`), texture (`TEX0`) and optional pose streams. The mesh raster is only an
approximation. The original ROM's stepped field frames and checked A/B body
suppression are the **measurement reference**, not the mesh raster.

The ONNX inputs include separate, dynamic rows of template and query descriptors,
supports, and geometry. Their first dimensions can differ between calls. Shape,
texture, names, meshes, species and clips are not graph initializers. The generic
12-feature head uses affine-luminance nuisance projection, contrast, unsigned
orientation, opponent colours, bounded chroma gain, part pooling and geometry.
The pairwise and background samples are fit by regularized logistic Newton / IRLS.
A withheld species is absent from all fit references and from all fit/calibration
frames where it occupies any enumerated slot; it can be supplied afterward as data.

## Prepare a private workspace outside the checkout

Requires the v7 repository root Python modules, FFmpeg-capable OpenCV, NumPy,
CPU PyTorch with the ONNX exporter, and ONNX ReferenceEvaluator. Run from the
repo root and keep all large inputs **and generated outputs** outside the checkout.
Do not commit private ROMs, checkpoints, movies, assets, renders, video labels,
checkpoints, learned coefficient files, ONNX files, or replay logs.

```sh
export PYTHONPATH="$PWD/research/dynamic_template_v1:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
lab="research/dynamic_template_v1"
python -m unittest discover -s "$lab" -p 'test_template.py'
```

`corpus_run.py` can create a local paired teacher run when given a user's local ROM,
local instrumented headless emulator and runtime assets, checkpoint ZIP, movie,
and private plan. The plan is a JSON object with `train` and `test` arrays. Each row
names a separately replayed episode and provides `name`, `first`, `skip`, `frames`
and optional `seed`, `idle`. Keep the fit, calibration and QA episodes separate.
The replay wrapper must support capture-frame, read/write-memory, set-input
including touch, reference-snapshot and load-state. The loader never writes a
private checkpoint or ROM. Put outputs in a persistent private folder.

```sh
python "$lab/corpus_run.py" "$ROM" "$HEADLESS" "$ASSETS" "$STATES" "$MOVIE" "$PRIVATE/corpus" --plan "$PLAN"
python -m rom.renderer.bank "$ROM" "$PRIVATE/training_bank.npz"
python "$lab/learn_compare.py" "$ROM" "$PRIVATE/training_bank.npz" "$PRIVATE/corpus" "$PRIVATE/weights.json" \
    --train train-f05-a train-f06-a train-d04-a train-d04-d train-d04-metal \
    --calibration train-f05-b train-d04-b train-f06-b train-d04-c --withhold 3 88
python "$lab/runtime_refs.py" "$PRIVATE/new_bank.npz" --rom "$ROM" --species 3 88
python "$lab/graph_verify.py" "$PRIVATE/new_bank.npz" "$PRIVATE/weights.json" "$PRIVATE/dynamic.onnx"
```

For separate model and texture data use `runtime_refs.py NEW_BANK --model MODEL
--texture TEXTURE --species ID`, with matching assets and optional repeated
`--animation`. The external identifier only groups scores and is not passed
to the head. Run `learn_compare.py --no-noise` to generate the same-fit control.
`score_dynamic.py` grades reference crops separately from positive-only, manually
located MKV patches and from unrestricted proposals. It can take local episode
names, local real clip labels and the matching local PTS plan, but accepts no
test examples into the learner.

This experiment is for preserving the regeneration method, not claiming
improved recall or held-node/AT identifiability. Shape similarity cannot replace
evidence about party state, map entry, engine timing and occupancy.
