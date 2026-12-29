using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using Newtonsoft.Json.Linq;
using SwarmUI.Accounts;
using SwarmUI.Backends;
using SwarmUI.Core;
using SwarmUI.Media;
using SwarmUI.Text2Image;
using SwarmUI.Utils;
using SwarmUI.WebAPI;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine.Catalog;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
// The class name collides with the trailing namespace segment, so alias it explicitly.
using SiBackend = Hartsy.Extensions.HartsyInferenceBackend.Backends.HartsyInferenceBackend;
using EngineVisionDepthMap = HartsyInference.Engine.Requests.VisionDepthMap;
using EngineVisionResult = HartsyInference.Engine.Requests.VisionResult;
using GpuChoices = Hartsy.Extensions.HartsyInferenceBackend.Backends.GpuChoices;

namespace Hartsy.Extensions.HartsyInferenceBackend.WebAPI;

/// <summary>Model discovery, inference, diagnostics and cache management for the HartsyInference backend.</summary>
/// <remarks>No ComfyUI equivalent: the in-process backend answers "what will this model do?" and "what is resident?"
/// directly. See docs/08-Web-API-Routes.md.</remarks>
[API.APIClass("HartsyInference model support, generation previews, depth estimation and backend management.")]
public static partial class HartsyInferenceWebAPI
{
    /// <summary>Model lookup shared by the checkpoint inspection routes.</summary>
    private const string ModelNameInput = "A model name visible to this user in Stable-Diffusion, or an unambiguous FastFrames catalog ID.";

    /// <summary>Input clip format shared by the video preview routes.</summary>
    private const string PreviewClipInput = "MP4 or WebM clip as a base64 data URL, up to 32 MiB decoded.";

    /// <summary>Successful response shared by the video preview routes.</summary>
    private const string PreviewOutput = """
        "success": true, "video": "data:video/mp4;base64,...", "frames": 13, "fps": 24, "seed": 43, "elapsed_seconds": 2.1
        """;

    /// <summary>The engine's wire form of a <see cref="ModelDescriptor"/>: camelCase members and enums by name, as its HTTP API writes them.</summary>
    private static readonly JsonSerializerOptions DescriptorJson = new(JsonSerializerDefaults.Web)
    {
        Converters = { new JsonStringEnumConverter() },
    };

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
        API.RegisterAPICall(HartsyInferenceLoxiEdit, true, HartsyInferencePermissions.PermUseHartsyInference);
        API.RegisterAPICall(HartsyInferencePixRenderer, true, HartsyInferencePermissions.PermUseHartsyInference);
        API.RegisterAPICall(HartsyInferenceWearAct, true, HartsyInferencePermissions.PermUseHartsyInference);
        API.RegisterAPICall(HartsyInferenceMetricDepth, false, HartsyInferencePermissions.PermUseHartsyInference);
        HartsyLogs.Init("Web API routes registered ('supported-archs', 'probe-model', 'model-features', 'model-defaults', 'image-inputs', 'list-pipelines', 'device-info', 'clear-cache', 'list-gpus', 'metric-depth').");
    }

    /// <summary>Enumerate every live HartsyInference backend instance with its handler data.</summary>
    private static IEnumerable<(BackendHandler.T2IBackendData data, SiBackend backend)> EnumerateBackends()
    {
        if (Program.Backends is null) yield break;
        foreach (BackendHandler.T2IBackendData data in Program.Backends.EnumerateT2IBackends)
        {
            if (data?.Backend is SiBackend si)
            {
                yield return (data, si);
            }
        }
    }

    /// <summary>POST /API/HartsyInferenceGetSupportedArchs: dispatched architectures, plus the engine-blocked "pending"
    /// ones with their reasons.</summary>
    /// <remarks>Each architecture's <c>features</c> are the composition features its recipe declares, lowercased, as the
    /// names <c>IsValidForThisBackend</c> refuses on, read from the engine's registries at call time. The gen-page script
    /// hides LoRAs, ControlNet, IP-Adapter, Refiner, Seamless Tiling, Variation Seed and inpainting on families without
    /// them, since core would otherwise offer them and refuse only after Generate.</remarks>
    [API.APIDescription("Lists supported architectures, pending architectures with reasons, features, sampling choices and image input requirements.",
        """
        "success": true, "supported": ["..."], "pending": { "arch": "reason" },
        "features": { "arch": ["..."] }, "sampling": { "arch": { "samplers": [], "schedulers": [] } },
        "image_inputs": { "model_class": { ... } }
        """)]
    public static async Task<JObject> HartsyInferenceGetSupportedArchs(Session session)
    {
        await Task.CompletedTask;
        JArray supported = [];
        JObject features = [];
        JObject sampling = [];
        foreach (string arch in ModelSupport.SupportedArchitectures)
        {
            supported.Add(arch);
            features[arch] = DescribeFeatures(arch);
            sampling[arch] = DescribeSampling(arch);
        }
        JObject pending = [];
        foreach (KeyValuePair<string, string> kv in ModelSupport.PendingArchitectures)
        {
            pending[kv.Key] = kv.Value;
        }
        return new JObject
        {
            ["success"] = true,
            ["supported"] = supported,
            ["pending"] = pending,
            ["features"] = features,
            ["sampling"] = sampling,
            ["image_inputs"] = DescribeImageInputsByArch(),
        };
    }

    /// <summary>The <see cref="ImageInputs"/> answer for every main-model class (sub-classes such as <c>/lora</c> and
    /// <c>/vae</c> skipped) whose compat class is drivable, keyed by Swarm model class id. Per model class rather than
    /// compat class because Qwen-Image's base and Edit builds share one compat class and differ exactly here.</summary>
    private static JObject DescribeImageInputsByArch()
    {
        JObject result = [];
        foreach (T2IModelClass modelClass in T2IModelClassSorter.ModelClasses.Values.OrderBy(c => c.ID, StringComparer.Ordinal))
        {
            if (modelClass?.ID is null || modelClass.ID.Contains('/'))
            {
                continue;
            }
            JObject inputs = ImageInputs.Describe(modelClass.CompatClass?.ID, modelClass.ID);
            if (inputs is not null)
            {
                result[modelClass.ID] = inputs;
            }
        }
        return result;
    }

    /// <summary>POST /API/HartsyInferenceGetImageInputs: the images a model takes as input.</summary>
    /// <remarks>Returns <c>{ need: none|optional|required, modes: [denoise|reference|init], autoMode, maxImages, mask, endFrame }</c>.
    /// Pass <paramref name="model_name"/> for a concrete model (preferred: Wan and MiniMax-H3 narrow per checkpoint file),
    /// or <paramref name="arch_id"/> for a Swarm model class id such as <c>qwen-image-edit-plus</c>. A bare compat class
    /// id cannot tell Qwen-Image base from Edit, so it answers for base. The same limits drive this backend's refusals.</remarks>
    [API.APIDescription("Describes input images, modes and limits for a checkpoint or architecture. Supply model_name or arch_id.",
        """
        "success": true, "model_name": null, "arch_id": "...", "compat_class": "...", "family": "...", "kind": "image",
        "inputs": { "need": "optional", "modes": ["denoise"], "autoMode": "denoise", "maxImages": 1, "mask": true, "endFrame": false }
        """)]
    public static async Task<JObject> HartsyInferenceGetImageInputs(Session session,
        [API.APIParameter(ModelNameInput + " Takes precedence over arch_id.")] string model_name = "",
        [API.APIParameter("Swarm model class ID or compatibility class ID to use when model_name is empty.")] string arch_id = "")
    {
        await Task.CompletedTask;
        string modelClass;
        string compat;
        string resolvedName = null;
        JObject inputs;
        if (!string.IsNullOrWhiteSpace(model_name))
        {
            if (!TryFindModel(session, model_name, out T2IModel model, out JObject error))
            {
                return error;
            }
            resolvedName = model.Name;
            modelClass = model.ModelClass?.ID;
            compat = ModelSupport.CompatIdOf(model);
            inputs = ImageInputs.Describe(model);
        }
        else if (!string.IsNullOrWhiteSpace(arch_id))
        {
            bool known = T2IModelClassSorter.ModelClasses.TryGetValue(arch_id, out T2IModelClass knownClass);
            modelClass = known ? knownClass.ID : null;
            compat = known ? knownClass.CompatClass?.ID : arch_id;
            inputs = ImageInputs.Describe(compat, modelClass);
        }
        else
        {
            return new JObject { ["success"] = false, ["error"] = "Provide model_name or arch_id." };
        }
        if (inputs is null)
        {
            return new JObject
            {
                ["success"] = false,
                ["error"] = ModelSupport.WhyNotSupported(compat),
                ["arch_id"] = modelClass,
                ["compat_class"] = compat,
            };
        }
        ModelSupport.Family family = ModelSupport.Resolve(compat);
        return new JObject
        {
            ["success"] = true,
            ["model_name"] = resolvedName,
            ["arch_id"] = modelClass,
            ["compat_class"] = compat,
            ["family"] = family.Id,
            ["kind"] = family.Kind.ToString().ToLowerInvariant(),
            ["inputs"] = inputs,
        };
    }

    /// <summary>The sampler and sigma-schedule names one architecture accepts, as
    /// <c>{ "samplers": [...], "schedulers": [...] }</c>. Empty arrays mean the family samples with its own solver
    /// and takes no selection; the gen-page script hides the Sampler/Scheduler controls on it, so a user
    /// on Wan or LTX is not offered a dropdown whose every value would be refused.</summary>
    private static JObject DescribeSampling(string arch)
    {
        ModelSupport.Family family = ModelSupport.Resolve(arch);
        SamplingCapabilities.SamplingSupport support = family?.Kind switch
        {
            ModelSupport.Kind.Video => SamplingCapabilities.ForVideo(family.Id),
            ModelSupport.Kind.Image => SamplingCapabilities.ForImage(family.Id),
            _ => SamplingCapabilities.Unknown,
        };
        JArray samplers = [];
        foreach (string name in support.Samplers)
        {
            samplers.Add(name);
        }
        JArray schedulers = [];
        foreach (string name in support.Schedules)
        {
            schedulers.Add(name);
        }
        return new JObject { ["samplers"] = samplers, ["schedulers"] = schedulers };
    }

    /// <summary>The declared feature names for one compat class as a lowercase array: the family's union. What one
    /// checkpoint of it does (its resolved variant) is <see cref="HartsyInferenceGetModelFeatures"/>'s answer.</summary>
    private static JArray DescribeFeatures(string arch)
    {
        ModelSupport.Family family = ModelSupport.Resolve(arch);
        return FlagNames(family?.Kind switch
        {
            ModelSupport.Kind.Image => ModelSupport.SupportedFeatures(arch).ToString(),
            ModelSupport.Kind.Video => ModelSupport.SupportedVideoFeatures(arch).ToString(),
            _ => "None",
        });
    }

    /// <summary>A <c>[Flags]</c> enum's <c>ToString()</c> as lowercase names, empty for <c>None</c>.</summary>
    private static JArray FlagNames(string flags)
    {
        JArray result = [];
        if (flags == "None")
        {
            return result;
        }
        foreach (string flag in flags.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
        {
            result.Add(flag.ToLowerInvariant());
        }
        return result;
    }

    /// <summary>POST /API/HartsyInferenceGetModelFeatures: the features ONE model's resolved variant has, plus which
    /// variant the engine resolved it to and from what evidence. Checkpoints that share a compat class can differ
    /// (a base Qwen-Image has no reference editing; its Edit builds do; Wan-Animate takes a driving video), so the
    /// gen-page script asks this per selected model instead of trusting the per-class map.</summary>
    [API.APIDescription("Reports the selected checkpoint's features, resolved variant and special editing capabilities.",
        """
        "success": true, "model_name": "...", "features": ["..."], "bernini": false, "variant": null,
        "variant_source": null, "ovb": false, "longcat_avatar": false
        """)]
    public static async Task<JObject> HartsyInferenceGetModelFeatures(Session session,
        [API.APIParameter(ModelNameInput)] string model_name)
    {
        await Task.CompletedTask;
        if (!TryFindModel(session, model_name, out T2IModel model, out JObject error))
        {
            return error;
        }
        ModelSupport.Family family = ModelSupport.Resolve(ModelSupport.CompatIdOf(model));
        RecipeIdentity recipe = family is null ? null : ModelSupport.Describe(model, family)?.Recipe;
        return new JObject
        {
            ["success"] = true,
            ["model_name"] = model.Name,
            ["features"] = FlagNames(family?.Kind switch
            {
                ModelSupport.Kind.Image => ModelSupport.SupportedFeatures(model).ToString(),
                ModelSupport.Kind.Video => ModelSupport.SupportedVideoFeatures(model).ToString(),
                _ => "None",
            }),
            ["bernini"] = BerniniEdits.Run is not null && (recipe?.FamilyId == "bernini-r" || recipe?.VariantId == "bernini-r"),
            ["variant"] = recipe?.VariantId,
            ["variant_source"] = recipe?.VariantSource?.ToString().ToLowerInvariant(),
            // The backend's own Open Vision Banana rule, so the gen page shows the task params exactly where the backend runs them.
            ["ovb"] = ModelSupport.IsOvb(model),
            // The backend's own LongCat-Video-Avatar rule (by folder). Core may class the shards as Wan, so the gen page cannot go by compat class.
            ["longcat_avatar"] = LongCatAvatarResolver.IsAvatarDitFile(model.RawFilePath),
        };
    }

    /// <summary>POST /API/HartsyInferenceGetModelDefaults: the recipe defaults the engine declares for ONE model's resolved
    /// family and variant, for the gen page to show as placeholders. Read-only: nothing is set on a request, and the engine
    /// applies these itself to any value left unset.</summary>
    /// <remarks>Returns <c>{ success, model_name, installed, descriptor }</c>. <c>descriptor</c> is the engine's
    /// <c>ModelDescriptor</c> wire form, whose <c>$type</c> is <c>image</c> or <c>video</c>. An unknown model, or a family
    /// with no image or video recipe, answers <c>success: false</c> with an <c>error</c>.</remarks>
    [API.APIDescription("Returns the engine's image or video recipe defaults and whether the checkpoint file exists.",
        """
        "success": true, "model_name": "...", "installed": true, "descriptor": { "$type": "image", ... }
        """)]
    public static async Task<JObject> HartsyInferenceGetModelDefaults(Session session,
        [API.APIParameter(ModelNameInput)] string model_name)
    {
        await Task.CompletedTask;
        if (!TryFindModel(session, model_name, out T2IModel model, out JObject error))
        {
            return error;
        }
        string compat = ModelSupport.CompatIdOf(model);
        ModelSupport.Family family = ModelSupport.Resolve(compat);
        ModelDescriptor descriptor = family is null ? null : ModelSupport.Describe(model, family);
        if (descriptor is null)
        {
            return new JObject
            {
                ["success"] = false,
                ["model_name"] = model.Name,
                ["error"] = $"No recipe defaults for '{model.Name}': its architecture '{compat}' has no image or video recipe in this engine build.",
            };
        }
        return new JObject
        {
            ["success"] = true,
            ["model_name"] = model.Name,
            ["installed"] = File.Exists(model.RawFilePath),
            ["descriptor"] = JObject.Parse(JsonSerializer.Serialize(descriptor, DescriptorJson)),
        };
    }

    /// <summary>Looks up a Stable-Diffusion model by name, or builds the API error that says why it can't.</summary>
    private static bool TryFindModel(Session session, string modelName, out T2IModel model, out JObject error)
    {
        model = null;
        error = null;
        if (string.IsNullOrWhiteSpace(modelName))
        {
            error = new JObject { ["success"] = false, ["error"] = "No model_name provided." };
            return false;
        }
        if (!Program.T2IModelSets.TryGetValue("Stable-Diffusion", out T2IModelHandler handler))
        {
            error = new JObject { ["success"] = false, ["error"] = "Stable-Diffusion model set unavailable." };
            return false;
        }
        model = handler.GetModel(modelName);
        if (model is null)
        {
            // Besides an exact name, only the FastFrames catalog ids resolve: to a file directly in a folder of that name, among the
            // models this user may use. No substring match, and two such folders refuse rather than guess.
            FastFramesFolders.ShortName shortName = FastFramesFolders.ResolveShortName(modelName, handler.ListModelNamesFor(session),
                FastFramesFolders.HostIgnoresCase);
            if (shortName.Error is not null)
            {
                error = new JObject { ["success"] = false, ["error"] = shortName.Error };
                return false;
            }
            model = shortName.Model is null ? null : handler.GetModel(shortName.Model);
        }
        if (model is null || !session.User.IsAllowedModel(model.Name))
        {
            error = new JObject { ["success"] = false, ["error"] = $"Model '{modelName}' not found." };
            return false;
        }
        model = FastFramesModels.Resolve(model);
        return true;
    }

    /// <summary>POST /API/HartsyInferenceProbeModel: answer "will HartsyInference run this model, and how?"
    /// for a model by name, WITHOUT loading it. Resolves the model's architecture compat class and
    /// reports supported / pending / unsupported with the human-readable reason.</summary>
    [API.APIDescription("Checks a model's architecture without loading its weights. The state is supported, pending or unsupported.",
        """
        "success": true, "model_name": "...", "arch_id": "...", "compat_class": "...", "state": "supported", "reason": "..."
        """)]
    public static async Task<JObject> HartsyInferenceProbeModel(Session session,
        [API.APIParameter(ModelNameInput)] string model_name)
    {
        await Task.CompletedTask;
        if (!TryFindModel(session, model_name, out T2IModel model, out JObject error))
        {
            return error;
        }
        string compat = ModelSupport.CompatIdOf(model);
        bool supported = ModelSupport.IsArchitectureSupported(compat);
        bool pending = !supported && compat is not null && ModelSupport.PendingArchitectures.ContainsKey(compat);
        string state = supported ? "supported" : pending ? "pending" : "unsupported";
        return new JObject
        {
            ["success"] = true,
            ["model_name"] = model.Name,
            ["arch_id"] = model.ModelClass?.ID,
            ["compat_class"] = compat,
            ["state"] = state,
            ["reason"] = supported ? "HartsyInference can generate with this model." : ModelSupport.WhyNotSupported(compat),
        };
    }

    /// <summary>POST /API/HartsyInferenceListLoadedPipelines: per-backend resident-model and status snapshot.</summary>
    [API.APIDescription("Lists each HartsyInference backend's current model, activity and device settings.",
        """
        "success": true, "backends": [{
            "backend_id": 0, "status": "RUNNING", "current_model": "", "compute_backend": "auto", "gpu_id": "0",
            "text_encoder_gpu_id": "", "vae_gpu_id": "", "cfg_parallel_gpu_id": "", "dit_shard_gpu_id": "", "vram_mode": "Auto", "usages": 0
        }]
        """)]
    public static async Task<JObject> HartsyInferenceListLoadedPipelines(Session session)
    {
        await Task.CompletedTask;
        JArray backends = [];
        foreach ((BackendHandler.T2IBackendData data, SiBackend backend) in EnumerateBackends())
        {
            backends.Add(new JObject
            {
                ["backend_id"] = data.ID,
                ["status"] = backend.Status.ToString(),
                ["current_model"] = backend.CurrentModelName ?? "",
                ["compute_backend"] = backend.Settings?.ComputeBackend ?? "auto",
                ["gpu_id"] = backend.Settings?.GPU_ID ?? "0",
                ["text_encoder_gpu_id"] = backend.Settings?.TextEncoderGpuId ?? "",
                ["vae_gpu_id"] = backend.Settings?.VaeGpuId ?? "",
                ["cfg_parallel_gpu_id"] = backend.Settings?.CfgParallelGpuId ?? "",
                ["dit_shard_gpu_id"] = backend.Settings?.DitShardGpuId ?? "",
                ["vram_mode"] = backend.Settings?.LowVram ?? "Auto",
                ["usages"] = data.Usages,
            });
        }
        return new JObject { ["success"] = true, ["backends"] = backends };
    }

    /// <summary>POST /API/HartsyInferenceGetDeviceInfo: each backend's configured GPU settings and status. Reads configuration only, no hardware probe.</summary>
    [API.APIDescription("Lists configured devices and backend status without probing hardware.",
        """
        "success": true, "devices": [{
            "backend_id": 0, "compute_backend": "auto", "gpu_id": "0", "text_encoder_gpu_id": "", "vae_gpu_id": "",
            "cfg_parallel_gpu_id": "", "dit_shard_gpu_id": "", "vram_mode": "Auto", "status": "RUNNING"
        }]
        """)]
    public static async Task<JObject> HartsyInferenceGetDeviceInfo(Session session)
    {
        await Task.CompletedTask;
        JArray devices = [];
        foreach ((BackendHandler.T2IBackendData data, SiBackend backend) in EnumerateBackends())
        {
            devices.Add(new JObject
            {
                ["backend_id"] = data.ID,
                ["compute_backend"] = backend.Settings?.ComputeBackend ?? "auto",
                ["gpu_id"] = backend.Settings?.GPU_ID ?? "0",
                ["text_encoder_gpu_id"] = backend.Settings?.TextEncoderGpuId ?? "",
                ["vae_gpu_id"] = backend.Settings?.VaeGpuId ?? "",
                ["cfg_parallel_gpu_id"] = backend.Settings?.CfgParallelGpuId ?? "",
                ["dit_shard_gpu_id"] = backend.Settings?.DitShardGpuId ?? "",
                ["vram_mode"] = backend.Settings?.LowVram ?? "Auto",
                ["status"] = backend.Status.ToString(),
            });
        }
        return new JObject { ["success"] = true, ["devices"] = devices };
    }

    /// <summary>POST /API/HartsyInferenceListGpus: the GPU choices for one Compute Backend value, so the backend card can relist its
    /// GPU field when Compute Backend changes. <c>kind</c> is the kind those choices belong to, with Auto resolved.</summary>
    /// <remarks>Same permission as listing backend types, which already carry these choices for Auto.</remarks>
    [API.APIDescription("Returns the resolved compute backend and matching lists of device values and display names.",
        """
        "success": true, "kind": "cuda", "values": ["0"], "names": ["GPU 0: ..."]
        """)]
    public static async Task<JObject> HartsyInferenceListGpus(Session session,
        [API.APIParameter("Compute backend selector. Use auto, cuda, vulkan or cpu.")] string compute_backend = "auto")
    {
        await Task.CompletedTask;
        (string kind, IReadOnlyList<GpuChoices.Choice> choices) = GpuChoices.ForCompute(compute_backend);
        return new JObject
        {
            ["success"] = true,
            ["kind"] = kind,
            ["values"] = new JArray(choices.Select(c => c.Value)),
            ["names"] = new JArray(choices.Select(c => c.Name)),
        };
    }

    /// <summary>POST /API/HartsyInferenceMetricDepth: Depth Pro 2 metric depth for one image: a near-is-white depth picture plus the depth in metres, the focal length used and which
    /// pixels are valid. One image only (no views, no video). The weights must already be on disk: they are research-only (Apple Machine Learning Research Model License), so this
    /// route never downloads them.</summary>
    /// <param name="image">The image as a data URL (<c>data:image/png;base64,...</c>), as every Swarm image field.</param>
    /// <param name="model">A Depth Pro 2 catalog id: <c>depthpro2-s</c> (default), <c>-b</c>, <c>-l</c> or <c>-h</c>.</param>
    /// <param name="focal_px">The camera's focal length in pixels; 0 or less lets the model estimate it.</param>
    /// <param name="return_arrays">Also return the float32 depth in metres (<c>depth_f32_base64</c>, row-major, infinite depth stays Infinity) and the validity mask (<c>valid_mask_u8_base64</c>, 1 valid, 0 not).</param>
    [API.APIDescription("Estimates metric depth for one image using installed Depth Pro 2 weights. The last three fields require return_arrays.",
        """
        "success": true, "model": "depthpro2-s", "width": 640, "height": 480, "depth_kind": "metric_meters",
        "focal_px": 500, "focal_given": false, "valid_fraction": 0.98, "min_m": 1, "median_m": 2, "max_m": 10,
        "elapsed_seconds": 0.5, "depth_image": "data:image/png;base64,...", "depth_image_note": "...",
        "depth_f32_base64": "...", "valid_mask_u8_base64": "...", "array_shape": [480, 640]
        """)]
    public static async Task<JObject> HartsyInferenceMetricDepth(Session session,
        [API.APIParameter("One image as a base64 data URL.")] string image,
        [API.APIParameter("Depth Pro 2 catalog ID. Empty selects depthpro2-s.")] string model = "",
        [API.APIParameter("Camera focal length in pixels. A nonpositive value requests estimation.")] double focal_px = 0,
        [API.APIParameter("Include base64 row-major float32 depths in metres, a byte mask (1 for valid pixels) and [height, width].")] bool return_arrays = false)
    {
        if (string.IsNullOrWhiteSpace(image))
        {
            return new JObject { ["success"] = false, ["error"] = "No image given." };
        }
        string modelId;
        try
        {
            modelId = MetricDepthMaps.IdFor(model);
        }
        catch (ArgumentException ex)
        {
            return new JObject { ["success"] = false, ["error"] = ex.Message };
        }
        SiBackend backend = EnumerateBackends().Select(b => b.backend).FirstOrDefault(b => b.Status == BackendStatus.RUNNING);
        if (backend is null)
        {
            return new JObject { ["success"] = false, ["error"] = "No HartsyInference backend is running." };
        }
        Image input;
        byte[] rgb;
        int width;
        int height;
        try
        {
            input = ImageFile.FromDataString(image) as Image;
            (rgb, width, height) = RgbToImage.ToHwcRgb(input);
        }
        catch (Exception ex)
        {
            return new JObject { ["success"] = false, ["error"] = $"The image could not be read: {ex.Message}" };
        }
        System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew();
        EngineVisionResult result;
        try
        {
            result = await backend.RunMetricDepth(modelId, rgb, width, height, focal_px > 0 ? focal_px : null, Program.GlobalProgramCancel);
        }
        catch (SwarmReadableErrorException ex)
        {
            return new JObject { ["success"] = false, ["error"] = ex.Message };
        }
        clock.Stop();
        EngineVisionDepthMap map = result.DepthMap;
        if (map is null || result.Camera is null)
        {
            return new JObject { ["success"] = false, ["error"] = "The engine returned no metric depth: its build predates Depth Pro 2." };
        }
        MetricDepthMaps.Summary summary = MetricDepthMaps.Summarize(map, result.Camera.Fx);
        JObject response = new()
        {
            ["success"] = true,
            ["model"] = modelId,
            ["width"] = summary.Width,
            ["height"] = summary.Height,
            ["depth_kind"] = "metric_meters",
            ["focal_px"] = summary.FocalPx,
            ["focal_given"] = focal_px > 0,
            ["valid_fraction"] = summary.ValidFraction,
            ["min_m"] = double.IsNaN(summary.MinMetres) ? null : summary.MinMetres,
            ["median_m"] = double.IsNaN(summary.MedianMetres) ? null : summary.MedianMetres,
            ["max_m"] = double.IsNaN(summary.MaxMetres) ? null : summary.MaxMetres,
            ["elapsed_seconds"] = Math.Round(clock.Elapsed.TotalSeconds, 2),
            ["depth_image"] = RgbToImage.FromHwcRgb(MetricDepthMaps.DisparityRgb(map), summary.Width, summary.Height).AsDataString(),
            ["depth_image_note"] = "Near is white, farthest valid pixel is dark, invalid pixels (sky) are black: usable as a depth control image with the ControlNet Preprocessor set to None.",
        };
        if (return_arrays)
        {
            response["depth_f32_base64"] = Convert.ToBase64String(System.Runtime.InteropServices.MemoryMarshal.AsBytes(map.Values.Data.AsSpan()));
            float[] valid = map.ValidMask?.Data;
            byte[] mask = new byte[map.Values.Data.Length];
            for (int i = 0; i < mask.Length; i++)
            {
                mask[i] = (byte)(valid is null || valid[i] != 0f ? 1 : 0);
            }
            response["valid_mask_u8_base64"] = Convert.ToBase64String(mask);
            response["array_shape"] = new JArray(summary.Height, summary.Width);
        }
        return response;
    }

    /// <summary>POST /API/HartsyInferenceClearCache: evict the pipeline cache. <paramref name="backend_id"/>
    /// of -1 clears every HartsyInference backend; otherwise just the matching one. Frees VRAM without
    /// restarting the server.</summary>
    [API.APIDescription("Frees cached pipelines and counts the backends that report releasing memory.",
        """
        "success": true, "backends_cleared": 1
        """)]
    public static async Task<JObject> HartsyInferenceClearCache(Session session,
        [API.APIParameter("HartsyInference backend ID. Use -1 for all HartsyInference backends.")] int backend_id = -1,
        [API.APIParameter("Also request release of system RAM.")] bool free_system_ram = false)
    {
        int cleared = 0;
        foreach ((BackendHandler.T2IBackendData data, SiBackend backend) in EnumerateBackends())
        {
            if (backend_id != -1 && data.ID != backend_id)
            {
                continue;
            }
            if (await backend.FreeMemory(free_system_ram))
            {
                cleared++;
            }
        }
        return new JObject { ["success"] = true, ["backends_cleared"] = cleared };
    }
}
