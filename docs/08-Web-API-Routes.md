# 08: Web API Routes

Extra HTTP routes the extension adds to Swarm's WebAPI. Registered in
`WebAPI/HartsyInferenceWebAPI.cs`. Pattern mirrors `ComfyUIBackend/ComfyUIWebAPI.cs`.

## Why we need so few

The Comfy extension has many extra routes because it's *bridging two processes*:
saving/reading/listing/deleting workflows, redirecting to the Comfy process
(`ComfyBackendDirect/{*Path}`), returning generated workflow JSON, installing
custom node packs, extracting LoRAs, compiling TensorRT engines. We're
in-process and have no workflow IR, so most of those concerns vanish.

Our routes are about diagnostics, cache management, and architecture coverage.
All of them are read-only except `HartsyInferenceClearCache`. `HartsyInferenceMetricDepth` is the one route that runs a model (Depth Pro 2 metric depth).

## Registration

```csharp
public static void Register()
{
    API.RegisterAPICall(HartsyInferenceGetSupportedArchs, false, HartsyInferencePermissions.PermUseHartsyInference);
    API.RegisterAPICall(HartsyInferenceProbeModel, false, HartsyInferencePermissions.PermUseHartsyInference);
    API.RegisterAPICall(HartsyInferenceGetModelFeatures, false, HartsyInferencePermissions.PermUseHartsyInference);
    API.RegisterAPICall(HartsyInferenceGetModelDefaults, false, HartsyInferencePermissions.PermUseHartsyInference);
    API.RegisterAPICall(HartsyInferenceGetImageInputs, false, HartsyInferencePermissions.PermUseHartsyInference);
    API.RegisterAPICall(HartsyInferenceListLoadedPipelines, false, HartsyInferencePermissions.PermAdminHartsyInference);
    API.RegisterAPICall(HartsyInferenceGetDeviceInfo, false, HartsyInferencePermissions.PermAdminHartsyInference);
    API.RegisterAPICall(HartsyInferenceClearCache, true, HartsyInferencePermissions.PermAdminHartsyInference);
    API.RegisterAPICall(HartsyInferenceListGpus, false, Permissions.ViewBackendsList);
    API.RegisterAPICall(HartsyInferenceMetricDepth, false, HartsyInferencePermissions.PermUseHartsyInference);
}
```

The boolean is `isModifying` (true marks the call as a mutation).
`GetSupportedArchs`, `ProbeModel` and `GetImageInputs` need only `use_hartsyinference`
(default: power users); `ListLoadedPipelines`, `GetDeviceInfo` and `ClearCache` need
`admin_hartsyinference` (default: admins). `ListGpus` needs core's `view_backends_list`,
the same permission as listing backend types.

## Routes

### `HartsyInferenceGetSupportedArchs`

`Task<JObject> HartsyInferenceGetSupportedArchs(Session session)`

Lists every compat class `ModelSupport` knows about, split into what the
engine can drive today and what's mapped but not yet registered.

| | |
|---|---|
| Method | POST |
| Path | `/API/HartsyInferenceGetSupportedArchs` |
| Permission | `use_hartsyinference` |
| Mutating | false |

**Returns:**
```json
{
  "success": true,
  "supported": ["flux-1", "stable-diffusion-xl-v1", "z-image"],
  "pending": {
    "hunyuan-video": "Architecture 'hunyuan-video' maps to HartsyInference family 'hunyuan-video', but no video recipe is registered for it in this engine build. Currently drivable: wan-22-5b, wan-21-1_3b, ... Use the ComfyUI backend for this architecture in the meantime."
  }
}
```

The response also carries `features` and `sampling` (keyed by compat class) and
`image_inputs`: the `GetImageInputs` answer for every drivable main-model class
(sub-classes such as `/lora` and `/vae` skipped), keyed by Swarm model class
ID, so a client can size its upload flow for every architecture in one call.

`supported` holds compat-class IDs (`ModelSupport.SupportedArchitectures`),
not the engine's internal family IDs. A mapped family only counts as
supported once `RecipeRegistry`/`VideoRecipeRegistry` actually has a recipe
for it, checked live at call time. `pending` is an object, compat class ID to
the `WhyNotSupported` reason string, for classes that are mapped to a family
but have no registered recipe yet. The exact contents of both depend on which
recipes are registered in the running build; see `Generation/ModelSupport.cs`.

### `HartsyInferenceGetModelFeatures`

`Task<JObject> HartsyInferenceGetModelFeatures(Session session, string model_name)`

Returns the features of **one** model's resolved variant, plus which variant the engine
resolved it to and from what evidence. Checkpoints that share a compat class can differ: a
base Qwen-Image has no reference editing but its Edit builds do, and Wan-Animate takes a
driving video. So `hartsy-params.js` asks this per selected model, and the per-class map
from `HartsyInferenceGetSupportedArchs` only covers the moment before it answers.

| | |
|---|---|
| Method | POST |
| Path | `/API/HartsyInferenceGetModelFeatures` |
| Permission | `use_hartsyinference` |
| Mutating | false |

**Returns (success):**
```json
{
  "success": true,
  "model_name": "qwen_image_edit_2509_fp8_e4m3fn.safetensors",
  "features": ["img2img", "inpaint", "refedit", "lora", "controlnet"],
  "variant": "edit-plus",
  "variant_source": "callerhint"
}
```
`variant` is null for a family that declares no variants. `variant_source` is the engine's `ModelVariantSource`
lowercased (`structure`, `callerhint`, `metadata`, `filename` for a guess, or `default`), read from the recipe
descriptor's `Recipe` identity. The variant's display name is not on the descriptor, so this route no longer returns one.

### `HartsyInferenceGetModelDefaults`

`Task<JObject> HartsyInferenceGetModelDefaults(Session session, string model_name)`

Returns the recipe defaults the engine declares for **one** model's resolved family and variant, read from
the engine's recipe catalog (`RecipeCatalog.Describe`, the same catalog `IInferenceEngine.Recipes` exposes, held as
`ModelSupport.Recipes`). The gen page shows the video defaults
(frames, fps) as placeholder text on the toggleable params. It never writes them into a field: the engine applies
these values itself to any param left untoggled. Nothing is computed here, and the route is read-only.

When Swarm restores or selects a hosted model under `API Models/`, the gen page skips both local feature and
recipe lookups. It clears the previous checkpoint's placeholders and leaves provider controls to API-Backends.

| | |
|---|---|
| Method | POST |
| Path | `/API/HartsyInferenceGetModelDefaults` |
| Permission | `use_hartsyinference` |
| Mutating | false |

**Returns (success):** `descriptor` is the engine's `ModelDescriptor` wire form, serialized with System.Text.Json
(camelCase members, enums by name). Its `$type` is `image` or `video`. No file paths are included. The sample is the
engine's own output for `wan-21-14b` (its default `base` variant), wrapped in the route's envelope:
```json
{
  "success": true,
  "model_name": "wan2.1_t2v_14B_fp8.safetensors",
  "installed": true,
  "descriptor": {
    "$type": "video",
    "defaults": { "revision": 2, "steps": 50, "cfgScale": 6, "width": 832, "height": 480, "frames": 81, "fps": 24,
                  "flowShift": null, "audioFlowShift": null, "sampler": null, "scheduler": null,
                  "lockedFields": "None", "referenceSizing": "Native" },
    "constraints": { "frames": { "step": 4, "offset": 1, "normalization": "SnapNearest", "max": null } },
    "features": "InitImage, Lora, PromptWeighting",
    "sampling": { "samplers": [], "schedules": [] },
    "recipe": { "familyId": "wan-21-14b", "revision": 2, "variantId": "base", "variantSource": "Default", "profileId": null },
    "modality": "Video",
    "variants": ["vace", "animate", "s2v", "ti2v-5b", "i2v-22-14b", "animate2", "base"],
    "profileBound": false
  }
}
```

**Returns (error):** an unknown model, or a family with no image or video recipe (for example a music family), answers
`{ "success": false, "model_name": "...", "error": "..." }`.

### `HartsyInferenceProbeModel`

`Task<JObject> HartsyInferenceProbeModel(Session session, string model_name)`

Answers "will HartsyInference run this model, and how?" for a model already
known to Swarm's `Stable-Diffusion` model set, without loading it.

This route, `HartsyInferenceGetModelFeatures`, `HartsyInferenceGetModelDefaults` and `HartsyInferenceGetImageInputs` take
the exact listed name. Besides that, only the FastFrames catalog ids `fastframes-s` and `fastframes-l` resolve
(`FastFramesFolders.ResolveShortName`): to a file directly in a folder of exactly that name, among the models the calling
user may use, the generator when it is listed (else the first name in ordinal order). Nothing is matched by substring. An
id that two listed folders share, or that no listed folder has, answers `success: false` with the reason. Every file of a
FastFrames folder runs the same generator, so the answer is the one a generation request with that id gets.

| | |
|---|---|
| Method | POST |
| Path | `/API/HartsyInferenceProbeModel` |
| Permission | `use_hartsyinference` |
| Mutating | false |

**Inputs:**
```json
{
  "session_id": "...",
  "model_name": "sd_xl_base_1.0.safetensors"
}
```

**Returns (success):**
```json
{
  "success": true,
  "model_name": "sd_xl_base_1.0.safetensors",
  "arch_id": "stable-diffusion-xl-v1-base",
  "compat_class": "stable-diffusion-xl-v1",
  "state": "supported",
  "reason": "HartsyInference can generate with this model."
}
```

`state` is one of `supported`, `pending`, `unsupported`. When not supported,
`reason` is `ModelSupport.WhyNotSupported(compat_class)`, the same string
that ends up in `GetSupportedArchs`'s `pending` map.

**Returns (failure):** `model_name` missing, the `Stable-Diffusion` model
set isn't registered, or the named model doesn't exist:
```json
{ "success": false, "error": "Model 'nonexistent.safetensors' not found." }
```

### `HartsyInferenceGetImageInputs`

`Task<JObject> HartsyInferenceGetImageInputs(Session session, string model_name = "", string arch_id = "")`

What images a model takes as input, for the variant the engine resolves it to
(the engine's recipe descriptors), so Qwen-Image base and Edit builds, or Wan I2V and
Animate checkpoints, are described as what they are. The same engine limits
drive the backend's refusals, so a request sized from this answer is not
refused for its images.

| | |
|---|---|
| Method | POST |
| Path | `/API/HartsyInferenceGetImageInputs` |
| Permission | `use_hartsyinference` |
| Mutating | false |

**Inputs:** `model_name` (preferred; Wan and MiniMax-H3 narrow per checkpoint
file) or `arch_id`, a Swarm model class ID, sent to the engine as the variant
hint. A bare compat class ID is accepted as `arch_id` and answers for the
family as a whole.
```json
{ "session_id": "...", "model_name": "qwen_image_edit_2511_fp8.safetensors" }
```

**Returns (success):**
```json
{
  "success": true,
  "model_name": "qwen_image_edit_2511_fp8.safetensors",
  "arch_id": "qwen-image-edit-plus",
  "compat_class": "qwen-image",
  "family": "qwen-image",
  "kind": "image",
  "inputs": {
    "need": "optional",
    "modes": ["denoise", "reference"],
    "autoMode": "denoise",
    "maxImages": 3,
    "mask": true,
    "endFrame": false
  }
}
```

| Field | Meaning |
|---|---|
| `need` | `none` (text only), `optional`, or `required` (Wan 14B image2video / flf2v classes, and Wan-Animate's character image). |
| `modes` | What an attached image can be: `denoise` (Init Image + Creativity), `reference` (in-context edit reference: Init Image with `initimagemode=reference`, or prompt images; on Wan-Animate, the character to animate), `init` (video first frame). |
| `autoMode` | What `initimagemode=auto` does with an Init Image alone. Families offering both prefer `denoise`, so send `initimagemode=reference` for an edit on a Qwen Edit checkpoint. |
| `maxImages` | Most images one request may carry: Init Image plus prompt images. On video an init frame and reference images are separate tasks, so this is the larger of the two, not their sum; the end frame is separate. |
| `mask` | Whether a Mask Image (inpainting) applies. |
| `endFrame` | Whether a Video End Image applies. |

**Returns (failure):** neither input given, model not found, or the
architecture isn't drivable (`error` is `WhyNotSupported`, and `arch_id` /
`compat_class` are echoed):
```json
{ "success": false, "error": "Provide model_name or arch_id." }
```

### `HartsyInferenceListLoadedPipelines`

`Task<JObject> HartsyInferenceListLoadedPipelines(Session session)`

Snapshots every live `HartsyInferenceBackend` instance: its status and
configured device settings, plus current model and Swarm's own usage counter.

| | |
|---|---|
| Method | POST |
| Path | `/API/HartsyInferenceListLoadedPipelines` |
| Permission | `admin_hartsyinference` |
| Mutating | false |

**Returns:**
```json
{
  "success": true,
  "backends": [
    {
      "backend_id": 0,
      "status": "RUNNING",
      "current_model": "sd_xl_base_1.0.safetensors",
      "compute_backend": "auto",
      "gpu_id": "0",
      "text_encoder_gpu_id": "",
      "vae_gpu_id": "",
      "cfg_parallel_gpu_id": "",
      "dit_shard_gpu_id": "",
      "usages": 3
    }
  ]
}
```

`status` is the backend's `.Status.ToString()`, one of Swarm's `BackendStatus`
enum values: `DISABLED`, `ERRORED`, `WAITING`, `LOADING`, `IDLE`, `RUNNING`.
`usages` is Swarm's own `T2IBackendData.Usages` counter, passed through
verbatim.

### `HartsyInferenceGetDeviceInfo`

`Task<JObject> HartsyInferenceGetDeviceInfo(Session session)`

Reports each live backend's *configured* compute target. This is not a
hardware scan (the engine doesn't expose device enumeration ahead of backend
construction), so it's the same settings surface as
`HartsyInferenceListLoadedPipelines` minus `current_model`/`usages`.

| | |
|---|---|
| Method | POST |
| Path | `/API/HartsyInferenceGetDeviceInfo` |
| Permission | `admin_hartsyinference` |
| Mutating | false |

**Returns:**
```json
{
  "success": true,
  "devices": [
    {
      "backend_id": 0,
      "compute_backend": "auto",
      "gpu_id": "0",
      "text_encoder_gpu_id": "",
      "vae_gpu_id": "",
      "cfg_parallel_gpu_id": "",
      "dit_shard_gpu_id": "",
      "status": "RUNNING"
    }
  ]
}
```

### `HartsyInferenceListGpus`

`Task<JObject> HartsyInferenceListGpus(Session session, string compute_backend = "auto")`

The GPU choices for one Compute Backend value, from `Backends/GpuChoices.cs`. The backend
card script calls it to relist the GPU dropdown when Compute Backend changes. `kind` is the
compute kind the choices belong to, with `auto` resolved to the kind it uses on this machine.
Each list is built once per process from the engine's own device probes.

| | |
|---|---|
| Method | POST |
| Path | `/API/HartsyInferenceListGpus` |
| Permission | `view_backends_list` |
| Mutating | false |

**Returns:**
```json
{
  "success": true,
  "kind": "vulkan",
  "values": ["0"],
  "names": ["Auto: NVIDIA GeForce RTX 2060 SUPER (8 GB)"]
}
```

Under CUDA, values are CUDA ordinals for the GPUs that pass the engine's test computation.
Under Vulkan, `0` lets the engine pick, and the rest are the loader's raw indices, without
software rasterizers. On CPU the single entry is `0`.

### `HartsyInferenceMetricDepth`

`Task<JObject> HartsyInferenceMetricDepth(Session session, string image, string model = "", double focal_px = 0, bool return_arrays = false)`

Depth Pro 2 metric depth for **one image**: a near-is-white depth picture, the depth in metres, the focal length used and which pixels are valid. Runs on the first running
HartsyInference backend, one job at a time with the generations. There is no multi-view and no video here (the engine CLI and HTTP API do those). The weights are research-only
(Apple Machine Learning Research Model License), so the route never downloads them: a size that is not on disk is an error that names `hartsy pull <id>`.

| | |
|---|---|
| Method | POST |
| Path | `/API/HartsyInferenceMetricDepth` |
| Permission | `use_hartsyinference` |
| Mutating | false |

**Inputs:**
```json
{
  "session_id": "...",
  "image": "data:image/png;base64,...",
  "model": "depthpro2-s",
  "focal_px": 0,
  "return_arrays": false
}
```

`model` is `depthpro2-s` (default), `depthpro2-b`, `depthpro2-l` or `depthpro2-h` (H+). `focal_px` of 0 or less lets the model estimate the focal length.

**Returns:**
```json
{
  "success": true,
  "model": "depthpro2-s",
  "width": 1024, "height": 472,
  "depth_kind": "metric_meters",
  "focal_px": 1010.2, "focal_given": false,
  "valid_fraction": 0.97, "min_m": 3.1, "median_m": 14.8, "max_m": 210.4,
  "elapsed_seconds": 1.6,
  "depth_image": "data:image/png;base64,...",
  "depth_image_note": "..."
}
```

`depth_image` is the inverse depth stretched over the valid pixels (near white, invalid pixels such as sky black), the same contract as the depth ControlNet annotator, so it can be
fed back as a ControlNet image with the Preprocessor set to None. With `return_arrays`, the response also has `depth_f32_base64` (row-major little-endian float32 metres; infinite
depth stays Infinity), `valid_mask_u8_base64` (1 valid, 0 not) and `array_shape` (`[height, width]`). The image runs at its own size; the engine refuses one over 16384 patch tokens.

### `HartsyInferenceClearCache`

`Task<JObject> HartsyInferenceClearCache(Session session, int backend_id = -1, bool free_system_ram = false)`

Frees each matching backend's resident pipeline via `backend.FreeMemory(...)`.
The only mutating route.

| | |
|---|---|
| Method | POST |
| Path | `/API/HartsyInferenceClearCache` |
| Permission | `admin_hartsyinference` |
| Mutating | true |

**Inputs:**
```json
{
  "session_id": "...",
  "backend_id": -1,
  "free_system_ram": false
}
```

`backend_id = -1` (the default) clears every HartsyInference backend;
otherwise only the backend with that ID. `free_system_ram` is passed through
to `FreeMemory` to also drop CPU-side copies. There's no per-model eviction:
`FreeMemory` clears a backend's whole resident pipeline, not one entry. A
`backend_id` that matches nothing still returns success with
`backends_cleared: 0`.

**Returns:**
```json
{ "success": true, "backends_cleared": 1 }
```

## Routes we explicitly do NOT add

Comparing against `ComfyUIBackend/ComfyUIWebAPI.cs`'s registrations:

- `ComfySaveWorkflow`, `ComfyReadWorkflow`, `ComfyListWorkflows`,
  `ComfyDeleteWorkflow`: we have no workflow IR to save/read/list/delete
- `ComfyBackendDirect/{*Path}` passthrough: no separate Comfy process to
  redirect to
- `ComfyGetGeneratedWorkflow`: no JSON IR to return
- `ComfyInstallFeatures`: no custom node packs
- `ComfyListTorchInstalls`, `ComfyUpdateTorch`, `ComfyGetNodeTypesForBackend`:
  no Python/torch install and no node types to enumerate
- `DoLoraExtractionWS` (diff two checkpoints, write a LoRA): not yet; open
  item in [`11-Comfy-Parity-Punchlist.md`](./11-Comfy-Parity-Punchlist.md)
  (Tier 3)
- `DoTensorRTCreateWS`: not yet; same punchlist tier

## Architecture coverage

`GetSupportedArchs` and `ProbeModel` both read from
`Generation/ModelSupport.cs`, the compat-class-to-engine-family mapping table.
It's the whole of the extension's architecture knowledge: whether a mapped
family is actually drivable is asked of the engine's `RecipeRegistry` /
`VideoRecipeRegistry` at call time, not hard-coded here.
