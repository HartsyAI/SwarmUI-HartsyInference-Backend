# Known Issues & TODO

The working list: what is currently broken or unverified, and what is queued to fix it.
Engine-side work is tracked in the engine repo's
[`ROADMAP.md`](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/ROADMAP.md);
Comfy-parity gaps are in [`11-Comfy-Parity-Punchlist.md`](./11-Comfy-Parity-Punchlist.md).
Benchmark numbers live in the engine's
[benchmark scoreboards](https://github.com/HartsyAI/HartsyInference/tree/main/benchmarks/scoreboards),
not here — they move too fast for a hand-maintained table to stay honest.

## Known limitations

- **VAE decode is slow** when memory is tight (tens of seconds for 1024²) because of
  the OOM-retry pressure. Each retry costs a stream sync. A pre-flight memory budget
  check (see TODO below) would eliminate most retries.
- **F16 VAE produces black output on Flux Schnell** — pipeline runs without error but
  values come out NaN/saturated. F32 VAE works fine.
- **Iris-Z has not run on real weights.** The engine side (engine PR #801, `alpha.425`) is tested on
  tiny random weights only, and nothing has gone through Swarm. Needs that engine version: on an
  older one the checkpoint loads as FLUX.2 Klein 9B or Dev and generates noise. Core's FLUX.2
  classes claim the shard that carries their marker tensor, so the "Iris-Z" group is also shown
  for any model whose path contains `iris-z`. The `rgbd` task skips the restore, upscale and
  cutout passes, and estimates depth at the task's working size, not always the image's own.
- **Ming-Image 0.2 Design has not run on real weights through Swarm.** The engine path is tested on CPU with the manifest's own sizes and hashes; the GPU run through `/API/GenerateText2Image` is pending. Swarm sends its CFG Scale as set, and the engine's Ming default is 1, so set CFG Scale to 1. A negative prompt, LoRA, ControlNet, Init Image, inpainting, a refiner, the restore, SeedVR, upscale and Remove Background passes and a VAE override are refused by name.
- **A Ming-Image 0.2 file can show as "Ming Image 0.1" after an earlier scan.** SwarmUI matches a stored architecture ID (`ming-image`) before it runs the class detectors, so a sidecar that kept that value from a 0.1 classification keeps the 0.1 class. A file with no stored architecture is detected, and the extension then classes it 0.2 when the engine identifies it. To fix an old file, remove its stored `modelspec.class` and `modelspec.architecture` from the `.swarm.json` sidecar and restart SwarmUI.
- **Single-batch only.** Batch > 1 not validated; several pipelines are explicitly
  sized for B=1 in their activation buffers.
- **SeedVR2 restore on a fresh install** (found 2026-09-09 on swarm.hartsy.ai, where the
  Restore group failed with only "Something went wrong" over HTTP). Two causes, both fixed:
  the extension never downloaded the catalog's assets despite the param text promising
  "fetched on first use" (now `ResolveAuxModel`, and every restore/upscale/cutout failure
  is a `SwarmReadableErrorException`), and the catalog's embeddings asset pointed at a
  private repo (engine alpha.57 fetches the public `ByteDance-Seed/SeedVR2-3B/pos_emb.pt`).
  `hartsy pull seedvr2-3b` completes on a fresh box. Verified end-to-end 2026-09-10 through
  SwarmUI's own API on a CPU backend (engine alpha.58, which casts the fp16 checkpoints to
  F32 for the F32-only CPU kernels): the `seedvr2` Refiner Upscale Method takes a 96x64 init
  image to 192x128 in under 8 minutes, and the Restore group at a 256 px area target returns
  304x208, both markedly sharper than a bilinear resize.

## TODO

Tracked as `// TODO: ...` comments in the code where applicable.

### Memory + performance
- [ ] **F16 VAE precision**. Black output at F16 on Flux Schnell — debug whether the
  F16 GroupNorm kernel accumulates in F32 internally, and whether the F16 softmax
  subtracts max-before-exp. If both are clean, the issue is somewhere in the
  ResNetBlock / VaeAttention chain. F16 VAE is needed for 2K+ resolutions where even
  tiled F32 won't fit.
- [ ] **Pre-flight memory check before each VAE tile**. Currently we allocate
  optimistically and recover via OOM retry, which costs ~600 ms per retry. A
  pre-flight `cuMemGetInfo` + mempool trim would catch the tight cases and drain
  the pool before the alloc is even attempted, eliminating most retries.
- [ ] **`VramStrategy` foundation.** A single source of truth for VRAM budget, used by
  every pipeline phase to plan load/evict decisions, doesn't exist yet — budget
  decisions are made locally per-pipeline (e.g. Chroma's T5-vs-DiT eviction).
- [ ] **Img2img with `VaeEncoder` on the tiled path.** `VaeDecoder.DecodeTiled` exists
  and every pipeline routes through it; there is no `EncodeTiled` sibling, so large
  img2img/inpaint inputs go through the encoder untiled.

### Quality / correctness
- [ ] **Tile seam visibility audit.** 64-pixel RGB overlap with tent blending should
  be smooth, but worth a side-by-side vs an un-tiled F32 reference at a few
  resolutions to confirm.
- [ ] **Numerical comparison against ComfyUI** for the same prompt + seed at the
  same model. Identifies any silent precision drift in the F16 transformer path.

### Long-term (defer)
- [ ] **CPU-offloaded activations** for >24 GB models. Currently we only offload
  weights; activations always stay on GPU. Real "lowvram" mode would page activation
  tensors out too.
