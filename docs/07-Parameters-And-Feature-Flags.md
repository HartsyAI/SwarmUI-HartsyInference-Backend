# 07 — Parameters and Feature Flags

How parameters surface in the Swarm UI for our backend, and what feature flags we
advertise.

## Two questions, two mechanisms

| Question | Mechanism |
|----------|-----------|
| "What parameters does the user see?" | Parameter registration (`T2IParamTypes.Register<T>`) plus feature-flag gating |
| "Which backend can service which generation?" | `SupportedFeatures` plus `IsValidForThisBackend` |

## Parameter ownership

There are three buckets of parameters:

### A. Core Swarm parameters (we don't own these)

Prompt, negative prompt, width, height, steps, CFG, seed, model, LoRAs. These are
registered in Swarm core with no `FeatureFlag` (or with the universal `"text2image"`
flag). They surface for any backend.

Two of them describe a pass over the *finished* image rather than the denoise, and the
engine's request contract has no slot for that, so `GenerateImage` runs them itself
after `Images.GenerateAsync` (and after the SeedVR2 restore pass, when that is on):

- **`removebackground`** ("Remove Background", core says "internally uses RemBG") —
  the engine's matte (`VisionMode.BackgroundRemoval`, `ImageData.Alpha`; RMBG-1.4 unless
  **Remove Background Model** picks another) over the original colours, returned as an RGBA PNG.
  **Remove Background Model** (shown once Remove Background is on) lists the engine catalog entries
  flagged `BackgroundRemoval`: `rmbg` (RMBG-1.4, default), `rmbg3-int8` and `rmbg3` (Bria RMBG 3.0, an 8B
  diffusion editor that draws the matte; CC BY-NC 4.0, non-commercial). The RMBG 3.0 builds are large, so the
  backend evicts the cached generator (`FreeMemory`) before they load, as the engine does for its own post step. Runs at Init Image Creativity 0
  as well, because the engine's init-image short-circuit happens before this.
- **`refinerupscale`** with **no** refiner model — a pixel-space enlargement to
  `width×factor` by `height×factor`: Real-ESRGAN (x2plus up to 2×, x4plus above)
  through `VisionMode.Upscale`, or SeedVR2 through `engine.Restore`. Below 1 it is a
  plain shrink. *With* a refiner model the value still goes to the engine's PostApply
  hand-off, untouched here (the hires-fix item, punchlist P2).

Both fetch their weights on first use (`ResolveAuxModel`). `briaai/RMBG-1.4` was gated
on HuggingFace when this shipped and is not as of 2026-09-09; if it is gated again, set
`HF_TOKEN` in the SwarmUI environment (or point the engine catalog at one of the
byte-identical mirrors). Verified end-to-end 2026-09-09 through SwarmUI's own API on a CPU
backend with SD1.5: Remove Background at creativity 0 returns a colour-type-6 PNG with a
full-range matte; Refiner Upscale 4 returns 1024 px from a 256 px init image, markedly
sharper than a bilinear resize; Refiner Upscale 2 on `real-esrgan-x2plus` returns exactly 2×.

### B. ComfyUI-extension parameters that we want to support

The ComfyUI backend extension registers ~60 params with `FeatureFlag: "comfyui"`:
Sampler/Scheduler, ControlNet inputs, IP-Adapter weights, refiner toggles, the
alternate-guidance node family, custom-workflow IR, etc. These were tagged `"comfyui"`
because Swarm's authors didn't foresee non-Comfy backends needing them.

**We DO advertise `"comfyui"`. An earlier version of this doc argued against it — that
was wrong, and it actively broke generation when a Comfy backend was also configured.**

Why advertising is required: a param's `FeatureFlag` becomes a *hard requirement* on
the request at backend-selection time ([T2IEngine.cs:100-108](../../../Text2Image/T2IEngine.cs),
[T2IParamInput.cs:671-685](../../../Text2Image/T2IParamInput.cs)). The required flags
are the **union** across every param actually sent, and SwarmUI cannot split one
request across two backends. So when Comfy and HartsyInference are both installed, the
shared UI sends both families' params and a single request carries both `"comfyui"`
and `"hartsyinference"`. If we don't advertise `"comfyui"`, no single backend covers
the union → the generation is refused outright (Comfy lacks `hartsyinference`, we lack
`comfyui`). That deadlock is the bug this design fixes.

The honest pattern is therefore a **two-layer** one:

1. **Advertise `"comfyui"` so requests reach us.** We declare `"comfyui"` so comfyui-tagged
   requests are not pre-filtered away before our validator runs. This mirrors the built-in
   peer [`SwarmSwarmBackend`](../../../Backends/SwarmSwarmBackend.cs), whose `SupportedFeatures`
   forwards its remote's flag set — `"comfyui"` included whenever the remote has a Comfy backend.
   It is execution-safe: core never routes us through Comfy's workflow builder on the basis of
   this flag — each backend runs its own `Generate`.
2. **Enforce honesty in `IsValidForThisBackend`.** A flag-driven guard there (`ValidateComfyOnlyParams`)
   refuses — and cleanly routes to a Comfy backend — any comfyui-tagged param actually set that we
   can't service. The guard iterates the params present on the request, and refuses any
   `"comfyui"`-flagged one that isn't in a small allow-list of params we genuinely honor
   (`HonoredComfyParams`): Sampler, Scheduler, Use TCFG, the FLUX.1 Redux style-model
   strengths (merge/multiply/apply-start), the IP-Adapter scheduling knobs
   (weight/start/end/weight-type) — mapped onto the engine's
   `redux.*` / `ipadapter.*` Extra keys respectively — and Refiner Upscale Method, which
   picks the pixel-space upscaler when Refiner Upscale is set without a refiner model.
   Our `OnInit` appends four entries to Comfy's dropdown for it (`real-esrgan-x4plus`,
   `real-esrgan-x2plus`, `real-esrgan-anime6b`, `seedvr2`), since core validates a
   dropdown value against its list; unset and `pixel-*` map onto Real-ESRGAN by factor,
   a `model-<file>` from Comfy's upscale_models folder picks the nearest variant by name,
   and `latent-*` is refused without a refiner model (it needs the refiner's re-denoise).
   Custom-workflow IR (`comfyworkflowraw` /
   `comfyuicustomworkflow`) is refused explicitly. So advertising `"comfyui"` does **not**
   mean "we silently serve everything Comfy-tagged."

This satisfies [`docs/Making Extensions.md`](../../../../docs/Making%20Extensions.md)
Standards #2 (non-breakage of core) and #3 (self-containment / "just works"), without
touching `DisregardedFeatureFlags` (which Standard #4 forbids an extension from doing).

### Proposed core cleanup: a `standard_sampling` split

The root cause is that core's `"comfyui"` flag is *overloaded*: it means both "the
backend-agnostic Sampler/Scheduler/Refiner-override param family" and "real ComfyUI
custom-workflow capability." A peer backend that only wants the former is forced to claim
the latter (the small white lie above).

The clean upstream fix would be to split a `"standard_sampling"` flag out of `"comfyui"`
(move the 5 standard sampler/refiner params onto it and add it to Comfy's
`FeaturesSupported`). A peer backend could then advertise `"standard_sampling"` to service
sampling params **without** claiming `"comfyui"`, so genuinely-Comfy-only requests route to
Comfy purely by the flag filter — no white lie, no guard reliance.

This is **not implemented** — it's a core change to raise with upstream. Our extension does
not depend on it: the `"comfyui"` + validator-guard approach above is fully self-contained
on stock SwarmUI. If/when core gains `"standard_sampling"`, advertise it in `SupportedFeatures`
to drop the lie.

### C. Parameters specific to HartsyInference

Cases where HartsyInference exposes a setting that has no Comfy equivalent. The pattern is
always the same: declare a `T2IParamGroup`, then `T2IParamTypes.Register<T>` each param into
it with `Toggleable: true` and `FeatureFlag: "hartsyinference"` (see the invariant below on
why `Toggleable` is not optional). A minimal example:

```csharp
public static T2IParamGroup AceStepParamGroup, AceStepGuidanceGroup;
public static T2IRegisteredParam<string> AceStepSolverParam;

public override void OnInit()
{
    ScriptFiles.Add("Assets/hartsy-params.js");   // the model-aware half; see below
    AceStepParamGroup = new("ACE-Step", Toggles: false, Open: false);
    AceStepGuidanceGroup = new("ACE-Step Guidance", Open: false, IsAdvanced: true, Parent: AceStepParamGroup);

    AceStepSolverParam = T2IParamTypes.Register<string>(new(
        "ACE-Step Solver",
        "ACE-Step diffusion solver.",
        "ode",
        Toggleable: true,
        Group: AceStepGuidanceGroup,
        // Comma is AND: our backend must be running AND an ACE-Step model selected.
        FeatureFlag: "hartsyinference,hartsy_acestep",
        GetValues: _ => new List<string> { "ode", "sde" }));
}
```

### Names carry the model family, never the vendor

A param is named for the **model family that honors it** (`ACE-Step Solver`, `YuE Stage-1 Top K`),
never for this extension. Two consequences worth knowing before adding one:

- A param's ID is its name with everything except `a-z` stripped
  (`T2IParamTypes.CleanTypeNameMatcher = AsciiMatcher.LowercaseLetters`), so digits and
  punctuation vanish — "Ideogram 4 Magic Prompt" is `ideogrammagicprompt`. Check a new name
  against every registered param before using it: `T2IParamTypes.Register` is backed by
  `Dictionary.Add`, so a cleaned-name collision crashes SwarmUI at init. AudioLab in particular
  owns the bare `Cover Strength` / `LM Top K` / `YuE Temperature` spellings.
- Renaming an existing param needs a `T2IParamTypes.ParameterRemaps` entry
  (`RegisterParameterRemaps`). That dictionary is applied inside `GetType`, so one entry covers
  both saved presets and "reuse parameters" from previously generated images.

`HartsyInference.OnInit` registers 35 params. **There is deliberately no group named
after this extension.** A group named for the backend can never be model-scoped, and that is
the structural reason every param used to be permanently visible. Each one either lives in the
matching *core* group or in a group named for the *model family* — which is safe precisely
because such a group is model-gated and therefore absent for other models.

Into core's own groups:

| Param | Core group |
|---|---|
| `CFG Rescale` | Alternate Guidance |
| `Init Image Mode` | Init Image |
| `Video Audio Reference` | Advanced Video (beside core's `Video Audio Input`) |
| `Separate Vocals` | Advanced Video (beside `Video Audio Reference`, same `hartsy_audio_ref` flag) |
| `FaceID V2 Weight` | Image Prompting (flagged `"ipadapter"`, not `"hartsyinference"`, so it appears whenever an IP-Adapter is selected rather than only when our backend is picked) |

`Separate Vocals` (off by default) maps to the engine's `VideoRequest.SeparateDrivingVocals`: before
generation the driving speech (`Video Audio Reference`) goes through the Kim_Vocal_2 vocal separator,
so music or noise under the speech does not drive the lips (LongCat-Video-Avatar's upstream demo
always separates). It runs on the CPU and can take minutes. The engine then hands back the separated
voice as the soundtrack, so the video's audio is the voice alone, not the original mix. It is refused
on a model without driving audio (`VideoFeatures.DrivingAudio`), with no Video Audio Reference, and when
`Kim_Vocal_2.onnx` is in neither place the engine reads it from: `{models}/audio/fx/kim-vocal-2/` or the
engine's audio download cache (`fx/meituan-longcat--LongCat-Video-Avatar-1.6/vocal_separator/`). The
engine would download the file (66.8 MB) in that case; this extension refuses instead
(`Generation/KimVocal2Files`). The copy inside a LongCat-Video-Avatar-1.6 checkpoint's own
`vocal_separator` folder is not read: place or link it into the first folder.

Into model-family groups:

- **`WanAnimateParamGroup`** ("Wan Animate") — reference image, auto-preprocess toggle, and the
  pose/face driving-video overrides.
- **`Ideogram4ParamGroup`** ("Ideogram 4") — the magic-prompt toggle and its optional LLM-model
  override (`Generation.Ideogram4MagicPrompt`).
- **`IrisZParamGroup`** ("Iris-Z") — the task (`image`, `rgbd`, `depth`, `paint`), how a depth map
  is drawn or read, the working size and the depth seed count. They map onto the engine's
  `irisz.*` Extra keys. `rgbd` returns two images: the image, then its depth map, which is a
  second engine request (the `depth` task on the finished image).
- **`OvbParamGroup`** ("Open Vision Banana") — the task (`prompt`, `segment`, `depth`, `normals`) and
  whether `segment` also returns one mask per class. `prompt` sends the prompt verbatim; the other
  tasks build the release's prompt through the engine's `OvbPerception` (for `segment` the prompt is
  the class list, comma-separated) and return the painted answer at the photo's size. Seed 0 is the
  release's and matches `hartsy vision`. The image metadata's `hartsy_ovb_outputs` says which output
  is which (`painted segment | mask: person | ...`). A task does not run Remove Background, a
  refiner-less Refiner Upscale, the restore model or SeedVR, so it refuses them (the `prompt` task runs
  them); seamless tiling is refused on every task.
  Steps and CFG: SwarmUI's defaults (Steps 20, CFG Scale 7) are replaced by the release's 28 and 3.5,
  and the saved metadata shows the values that ran. SwarmUI sends its defaults whether or not you
  typed them, so a deliberate 20 steps or CFG 7 is replaced too; use 19 or 21 steps, or CFG 6.9 or 7.1.
  Any other value is kept.
- **`VideoRestoreParamGroup`** ("Restore / Upscale") — SeedVR2 knobs (model, target
  width/height, clip frames, frame overlap, strength). Not named "Video": it runs over a still
  image just as well. This one keeps the plain `"hartsyinference"` flag, because the pass really
  is backend-scoped rather than model-scoped.
- **`AceStepParamGroup`** ("ACE-Step") with three real nested children via `Parent:` —
  *Editing* (source audio, edit mode, repaint span, cover strength), *Planner* (the 5 Hz LM
  planner and its sampling knobs), *Guidance* (solver, ADG, CFG interval).
- **`YueParamGroup`** ("YuE") — the Stage-1 sampling knobs.
- **`LongCatAvatarParamGroup`** ("LongCat Avatar", flag `hartsy_longcat_avatar`) — `LongCat Avatar Total
  Frames`, the clip length of LongCat-Video-Avatar 1.5 and 1.6 (`Generation/LongCatAvatarLength`). The
  engine forces 25 fps. Up to 93 frames (3.72 s) is one segment, sent as `VideoRequest.Frames`. A longer
  clip is a chain, sent as `VideoRequest.ChainTotalFrames` with the engine's 93-frame segment: the first
  segment makes 93 frames and each later one 80 new frames after a 13-frame context, so 94-173 frames is
  two segments and 174-253 three, each costing about one segment's time. The engine trims the chain to
  the length asked for.
  - **Grid.** A length must be 1 + a multiple of 4 (93, 97, ..., 173, 241). The engine itself only
    snaps a single segment and trims a chain; this extension refuses any other value instead, naming
    the two nearest lengths, so the clip is never a different length from the one asked for.
  - **Limit.** The engine keeps a chain's decoded frames in memory and refuses one over 241 frames
    (9.64 s) at 832x480, the same pixel count at other sizes (`LongCatAvatarRecipe.MaxChainFrames`,
    mirrored in `LongCatAvatarLength.MaxChainFramesAtReferenceSize`). A longer request is refused
    with the largest length that fits at the request's size.
  - **Default.** The param steps 1, 5, ..., 93, 97, ... and shows 93 when switched on. With it off, Swarm's own `Text2Video Frames` / `Video Frames` are read
    when a request sends them (API callers), under the same rules. With neither, the clip follows
    the driving speech (`Video Audio Reference`): speech up to 3.72 s gets the engine's one 93-frame
    segment, and longer speech a chain that ends with it, snapped up to the grid and cut to the limit
    (the log says when speech was cut).

Nested groups are real: `T2IParamGroup` takes a `Parent`, which is how core nests Video Obscure
Options under Advanced Video. A group needs no flag of its own — `hideUnsupportableParams` hides
any group left with no visible params, so selecting MusicGen collapses the whole ACE-Step tree.

### Model gating lives in `Assets/hartsy-params.js`

`"hartsyinference"` answers "is our backend running", never "can this model use this". The
model half is a `featureSetChangers` entry (core's hook, also used by SwarmUI-AudioLab and
SwarmUI-API-Backends) that grants/removes a small set of `hartsy_*` flags from the selected
model's compat class: `hartsy_ideogram4`, `hartsy_irisz`, `hartsy_ovb`, `hartsy_acestep`, `hartsy_yue`, `hartsy_wan_animate`,
`hartsy_audio_ref`, `hartsy_refedit_choice`, `hartsy_anima_ref` (the Anima Reference group), and
`hartsy_reference_size` (Reference Max Pixels, granted to both Anima and MOSS-Image), and
`hartsy_longcat_avatar` (the LongCat Avatar group). `hartsy_ovb` is an
exception: OVB shares its Klein base's compat class, so the flag follows the `ovb` field of
`HartsyInferenceGetModelFeatures`, which is the backend's own rule (`ModelSupport.IsOvb`).
`hartsy_longcat_avatar` is the other: core may class the avatar's DiT shards as Wan, so the flag follows
that answer's `longcat_avatar` field (`LongCatAvatarResolver.IsAvatarDitFile`), and the same field also
grants `hartsy_audio_ref`, since the avatar's driving speech is the `Video Audio Reference`.
Params then require `"hartsyinference,<flag>"` —
comma is **AND**. Every such flag must also be in `HartsyInferenceBackend.DeclaredFeatures`, or
the generation is refused with a message naming no param; `WarnOnUndeclaredFeatureFlags` checks
this at startup for every registered param carrying a `hartsy`-prefixed flag.

Two flags come free from core and need no JS: `sdxl` (used by `CFG Rescale`, which only SDXL
honors) is granted per model by core and sits in `T2IEngine.DisregardedFeatureFlags`, so it
gates visibility without ever gating backend selection.

The same script also hides *core's* params — LoRAs, ControlNet, Refiner, Seamless Tiling,
Variation Seed, inpainting — on families whose recipe doesn't declare the matching
`ImageFeatures`, using the per-architecture map that `HartsyInferenceGetSupportedArchs` now
returns. That half only applies when no ComfyUI backend is loaded, since Comfy can service
those on families our engine can't. The audio half (hiding Width/Height/Init Image on ACE-Step,
MiniMax Music 3 and YuE2 checkpoints, the `audioArchs` list) applies regardless, because those
controls are meaningless on a music model whichever backend runs it.

⚠️ Three extensions now rewrite `param.feature_flag` on the same core params (ours, AudioLab's
and API-Backends'), each with its own save/restore key. Never capture a value starting with
`__` as the "original" — that is another extension's marker, and restoring it would hide a core
param on every model until the page reloads.

(The old `HartsyInference Dtype` / `Tile VAE Threshold` params were removed: the engine
never read them — dtype is engine-policy per model (bf16 unsupported by the shared kernels) and VAE
tiling is decided from measured VRAM, not a pixel threshold.)

## Feature flags advertised by `SupportedFeatures`

`HartsyInferenceBackend.DeclaredFeatures` is the full, current list — `SupportedFeatures`
just returns it, so every flag below is advertised unconditionally. The "Enforcement" column
is where each one is actually checked, if it's checked at all beyond just being declared:

| Flag | What it gates | Enforcement |
|------|---------------|-------------|
| `hartsyinference` | Our own params (section C above) | none needed — the flag only reaches us via our own params |
| `comfyui` | Lets comfyui-tagged requests reach our validator; honesty enforced by `ValidateComfyOnlyParams` — see the two-layer design above | `ValidateComfyOnlyParams` |
| `text2image` | Universal text-to-image params | none — always serviceable |
| `flux-dev` | FluxGuidanceScale param | none — in `T2IEngine.DisregardedFeatureFlags` so it's informational only, doesn't gate backend selection |
| `lora` | LoRA list | per-family, `ValidateImageFeatures` against the recipe's `ImageFeatures.Lora` |
| `endstepsearly` | End-step early-out | none — `ImageRequest.EndStepsEarly` is unconditional |
| `refiners` | Refiner workflow params | per-family, `ImageFeatures.Refiner` |
| `img2img` | Init image / denoise strength | per-family, `ImageFeatures.Img2Img` |
| `inpaint` | Mask + inpaint | per-family, `ImageFeatures.Inpaint` |
| `controlnet` | ControlNet inputs | per-family, `ImageFeatures.ControlNet` |
| `ipadapter` | IP-Adapter inputs, plus `FaceIdV2WeightParam` | per-family, `ImageFeatures.IpAdapter` |
| `variation_seed` | Second seed for blended noise | per-family, `ImageFeatures.VariationSeed` |
| `video` | Video models: Wan (T2V/I2V/VACE/Animate/S2V), LTX-Video, LTX-2 (2.3 and 2.5), Lance Video, MiniMax-H3 | per-family, `ValidateVideo` against `VideoFeatures` (a separate enum from `ImageFeatures`) |

Qwen-Image 2.1 Turbo needs no extension code. Core classifies the file as `qwen-image-2.1` from its keys, and the engine's `QwenImage21Variants` picks Turbo from a `turbo` token in the file name. That selects the fixed 8-step sigma schedule, with steps and CFG pinned to 8 and 1. The Turbo repo ships as two diffusers shards; the engine finds the sibling shard from either one, but SwarmUI's model list shows each shard as its own entry. Use the single-file build named with `turbo` for Swarm.

MovieRoll (distilled text-to-video only) is matched by folder: `MovieRoll/distilled-t2v/model.safetensors` (the engine
catalog's layout) or `MovieRoll/distilled/t2v/model.safetensors` (the upstream repository's), under `Stable-Diffusion` or
`diffusion_models`. Core classes the file as Hunyuan Image, so create `model.swarm.json` beside it with
`{"modelspec.architecture": "movieroll", "modelspec.resolution": "864x480"}`. If SwarmUI had already listed the model,
press **Reset Model Metadata** on the **Utilities** tab: it caches the class until the model file changes, so a restart
alone keeps it.

With its default settings, SwarmUI writes a model hash into a safetensors header on first use
(`Metadata > ImageMetadataIncludeModelHash`), which rewrites this 33 GB file and changes its sha256. Turn on
`Metadata > EditMetadataWriteJSON` before the first use to keep the file as downloaded.

The validator refuses, by name: the base and image-to-video releases, a file left on another class, a negative prompt,
a VAE or Qwen Model pick, and (through the checks every video family shares) an init or end image, reference media,
LoRAs, a sampler or scheduler, and a refiner.

The model runs a fixed schedule of 5 steps at CFG 1. **Steps**, **CFG Scale**, **Video Steps** and **Video CFG** may be
left unset, set to 5 and 1, or left at SwarmUI's own defaults, which the log reports as replaced by the model's
schedule. Any other value is refused. The output's metadata records the values the request carried.

Frames are 16n+1 (default 81, at least 17) at 864x480 and 24 fps by default. SwarmUI's gen page does not show the Text
To Video group for this class, so set frames through the API.

The F32 DiT file is 33.3 GB, about 16.6 GB as F16, and the pipeline keeps 6 GB free for activations, so a 12 GB or
24 GB card does not hold it whole: it runs by CUDA block streaming and needs ample system RAM. A backend without weight
streaming refuses it when the weights do not fit.

FastFrames S and L (text-to-video only) are matched by folder: any file in a folder whose name contains `fastframes`
runs the generator beside it (`framewise-2step.pt` for S, `dit.safetensors` for L). The engine's catalog folder
`<ModelRoot>/FastFrames` is added to the model list by the backend (see the model folders guide). The engine's recipe sets
everything: 832x480, 16 fps whatever Video FPS says, frames on the 4n+1 grid up to 81 (default 81; SwarmUI's
**Text2Video Frames**), and a fixed sampler without guidance, so Steps and CFG are logged as ignored. Leave Width and Height
unset or at 832x480; any other size is refused by the engine. It takes no init image, end frame, LoRA or negative prompt.

A family that doesn't support a per-family flag reports `ImageFeatures.None` for it
(`ModelSupport.SupportedFeatures`), and `IsValidForThisBackend`'s `ValidateImageFeatures`
step refuses the request early rather than letting it fail mid-generation. The check is
per **model**, not per compat class. `BuildSpec` sends the model class as `ModelSpec.Variant`,
and the engine resolves the checkpoint's variant from it (Qwen-Image base vs Edit vs
Edit-Plus, Wan vs Wan-Animate). So a base Qwen-Image refuses reference images while its Edit
builds accept them. The gen page asks `HartsyInferenceGetModelFeatures` for the selected model
and gates `hartsy_refedit_choice` / `hartsy_wan_animate` on its answer. `freeu` and
`yolov8` are not advertised — the engine has no equivalent for the first, and YOLO
post-processing belongs to a separate extension. (`seamless` *is* advertised as of the
central `Conv2D` interception work; this list previously said otherwise.)

`ValidateVideo` also refuses an incomplete **LTX-2.5 bundle**. 2.5 ships split across four
files (DiT, Gemma-4 text encoder, conv video VAE, audio VAE) and the engine's recipe takes
one path, so the extension hands it the containing *directory*. If a companion is missing
the engine would silently fall back to LTX-**2.3**'s Gemma 3 and 2.3 VAEs and generate with
them — a plausible video from the wrong model — so the request is refused instead, naming
what to stage. See [13 — Video Models Plan](./13-Video-Models-Plan.md).

With the exception of the broad `comfyui` routing flag (kept honest by the validator
guard), a capability flag is **only** advertised when we can actually service requests
gated by it. Lying ("we support controlnet!" then erroring at generation time) is worse
than being honest ("we don't yet, please use ComfyUI for this").

## Coexistence model (Comfy + HartsyInference both installed)

How a request routes when both backends exist:

| Request | Routes to |
|---------|-----------|
| Plain gen, model only HartsyInference has (e.g. nvfp4 Ideogram) | HartsyInference (model-availability filter) |
| Plain gen, model both backends have | Either — load-balanced. Pin one with the **Backend Type** or **Exact Backend ID** advanced params |
| Custom ComfyUI workflow, or any comfyui-only param we can't run | Comfy (our `IsValidForThisBackend` guard refuses and routes there) |
| Sampler / Scheduler set, Redux style-model strengths, IP-Adapter scheduling knobs, Refiner Upscale Method | Either — we honor these (`HonoredComfyParams` allow-list). A sampler or schedule the selected family cannot run is refused by `ValidateSamplingChoice` and routes to Comfy; a `latent-*` upscale method without a refiner model routes there too |

Two invariants make this work:

- **The Ideogram Magic Prompt param is `Toggleable`** (opt-in). A non-toggleable flagged
  param is sent on *every* request, which would force `"hartsyinference"` onto unrelated
  generations and refuse the Comfy backend. Any HartsyInference param carrying a
  `FeatureFlag` must be `Toggleable` for this reason.
- **We never block.** If we can't service a request we add a clear `RefusalReason` and
  return false, which routes the request to a Comfy backend if one is configured, rather
  than failing the generation.

## Permissions

Mirror the `APIBackendsPermissions` / `ComfyUIBackendExtension` pattern. All
permissions live in the extension entry file:

```csharp
public static class HartsyInferencePermissions
{
    public static readonly PermInfoGroup Group = new(
        "HartsyInference",
        "Permissions for the pure-C# HartsyInference backend.");

    public static readonly PermInfo PermUseHartsyInference = Permissions.Register(new(
        "use_hartsyinference",
        "Use HartsyInference backend",
        "Allows generating images using the in-process HartsyInference backend.",
        PermissionDefault.POWERUSERS, Group));

    public static readonly PermInfo PermAdminHartsyInference = Permissions.Register(new(
        "admin_hartsyinference",
        "Administer HartsyInference",
        "Allows clearing the pipeline cache, probing models, and managing devices.",
        PermissionDefault.ADMINS, Group));
}
```

The first gates whether `HartsyInferenceBackend.IsValidForThisBackend` returns true at
all for a user. The second gates the admin-only HTTP routes (see
[`08-Web-API-Routes.md`](./08-Web-API-Routes.md)).

## Parameter-flag examples

### LoRAs (a core Swarm param, not a Comfy one)

`T2IParamTypes.Loras` (plus the parallel `LoraWeights` / `LoraTencWeights` /
`LoraSectionConfinement` lists) is registered by **Swarm core**, not the Comfy extension,
and carries no `FeatureFlag` at all — so it's bucket A, not bucket B, and it's sent to
whichever backend is selected regardless of advertised flags. `HartsyInferenceBackend.BuildLoras`
reads the four lists directly and resolves each name to an on-disk path through Swarm's LoRA
model set, throwing a clear error if a named LoRA isn't found:

```csharp
private static LoraStack BuildLoras(T2IParamInput input)
{
    if (!input.TryGet(T2IParamTypes.Loras, out List<string> names) || names is null || names.Count == 0)
        return null;
    // ... resolve each name through Program.T2IModelSets["LoRA"], pair with LoraWeights/
    // LoraTencWeights/LoraSectionConfinement by index, build a LoraStack.
}
```

Because the param itself is unflagged, the `"lora"` entry in `DeclaredFeatures` doesn't
gate anything at backend-selection time — it's enforced one layer down, in
`ValidateImageFeatures`: if LoRAs are set and the loaded model's recipe reports
`ImageFeatures.None` for `Lora`, the request is refused with a clear reason instead of
silently ignoring the selection.

## What we explicitly don't surface

- Comfy workflow editor: it's a tab, not a param. No way to surface a workflow
  editor without a workflow IR. We don't have one.
- Stored Custom Workflows: same.
- TensorRT compile button: not applicable.

## Parameter validation

Validation that requires backend awareness (e.g., architecture support, comfyui-only
params, per-family `ImageFeatures` checks) lives in `HartsyInferenceBackend.IsValidForThisBackend`
and its private `Validate*` helpers (`ValidateMusic`, `ValidateVideo`, `ValidateImageFeatures`,
`ValidateComfyOnlyParams` — see the "honesty guard" region of `Backends/HartsyInferenceBackend.cs`).
They add a `RefusalReason` and return false, which routes to Comfy rather than throwing.

Parameter validation that's input-shape (e.g., "width must be multiple of 8") lives
where Swarm core puts it — at the `T2IParamType` level, with a `Validator`. We don't
override.

## Engine performance profile

The engine's performance profile (fused attention, fp8 GEMM, resident weights, etc.) is
default-on inside the engine itself — the extension configures none of it. See the engine's
[`docs/PERFORMANCE.md`](https://github.com/HartsyAI/HartsyInference/blob/main/docs/PERFORMANCE.md),
which is the single source of truth for this.

## Core's SeedVR group

Core's `SeedVR` group (`SeedVR Model` and its siblings) is honored here, so a request set up in core restores the same way. Core's
params carry the ComfyUI flag, which this backend advertises and reads by ID (`HonoredComfyParams`). `SeedVrPass` reads them, and
`RunSeedVr` runs the pass, in core's order: pre-downscale, the upscale, then the SeedVR2 restore. Core's mapping:

| Core param | Here |
|---|---|
| `SeedVR Model` | Picks the engine variant from the file's `txt_in.weight` width: 3072 is `seedvr2-7b`, anything else `seedvr2-3b`. The engine fetches its own weights on first use, since a bare SeedVR2 file cannot load without the catalog's VAE and frozen embeddings. |
| `SeedVR Pre-Downscale`, `SeedVR Upscale` | Resize before the restore, to the same size core makes (the upscaled size snapped down to a multiple of 16). |
| `SeedVR Upscale Method` | `pixel-*`: the engine's own area resize, which is the SeedVR2 contract. `model-*` / `real-esrgan-*`: Real-ESRGAN per frame first. `latent-*` and `pidmodel-*` are refused, since the engine has no path for them. |
| `SeedVR Color Correction Behavior` | `lab` and `adain` are the engine's colour transfers (`SeedVr2ColorTransfer`); `wavelet` is the engine's `Strength` lerp at 0; `none` is neither. |
| `SeedVR Split Latent`, `SeedVR Temporal Video Overlap` | On: chunks of `Restore Clip Frames`, with core's overlap (latent frames) times four as pixel frames. Off: the whole clip in one chunk, as core does. |
| Seed | The SeedVR section's seed (base seed + 9 unless set), as core seeds it. |
| `SeedVR GPU` (in core's SeedVR group) | Runs core's SeedVR pass on another CUDA GPU (`RestoreRequest.Device`), so the main model and SeedVR each get a card. `Same as main GPU` keeps it on this backend's GPU. |
| `Restore GPU` (in the Restore / Upscale group) | The same picker for the Restore / Upscale pass, so that pass works without core's group. |

VRAM: the DiT streams its blocks under the backend's Low VRAM mode, and packs to Q8_0 under Maximum (the engine's `QuantizedCompute` lever). Auto keeps fp16 and streams it when it does not fit.

Not mapped: core's SeedVR section steps, CFG and sampler (the engine's restore is one step), and the refiner-as-SeedVR path
(a SeedVR model picked as the Refiner Model). When both groups are on, core's group wins and the Restore / Upscale pass is skipped.
