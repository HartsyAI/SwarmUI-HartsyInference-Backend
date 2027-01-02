using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using SwarmUI.Builtin_ComfyUIBackend;
using FreneticUtilities.FreneticDataSyntax;
using Newtonsoft.Json.Linq;
using SwarmUI.Backends;
using SwarmUI.Core;
using SwarmUI.DataHolders;
using SwarmUI.Media;
using SwarmUI.Text2Image;
using SwarmUI.Utils;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using Hartsy.Extensions.HartsyInferenceBackend.Services;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using SiLogs = HartsyInference.Core.Logging.Logs;
using HartsyInference.Cuda;
using HartsyInference.Engine;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Catalog;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using EngineImage = HartsyInference.Engine.Requests.ImageData;
using EngineLogLevel = HartsyInference.Core.Logging.LogLevel;
using EngineControlNetMode = HartsyInference.Diffusion.Adapters.ControlNetMode;
using EngineExtras = HartsyInference.Engine.Features.RequestExtras;
using EngineWanAnimate = HartsyInference.Engine.Recipes.Video.WanAnimateRecipePipeline;
using EngineH3ChainPlanner = HartsyInference.Engine.Recipes.Video.MiniMaxH3ChainPlanner;
using EngineH3Geometry = HartsyInference.Diffusion.Models.Denoisers.MiniMaxH3Geometry;
using EngineH3Recipe = HartsyInference.Engine.Recipes.Video.MiniMaxH3Recipe;
using AudioModelCache = HartsyInference.Audio.Cache.AudioModelCache;

namespace Hartsy.Extensions.HartsyInferenceBackend.Backends;

using ModelSpec = global::HartsyInference.Engine.Dispatch.ModelSpec;

/// <summary>SwarmUI backend that runs inference in-process through <c>HartsyInference.Engine</c>.
///
/// <para>This class is a <b>thin mapper</b> and nothing more. The Engine is the single source of truth for
/// "load a model + generate": it owns architecture detection, per-family recipes, pipeline caching, side-model
/// download, composition (LoRA / ControlNet / IP-Adapter / refiner / img2img / inpaint / regional) and sampling
/// defaults. The four things that remain SwarmUI's problem, and therefore ours, are:</para>
/// <list type="number">
/// <item><b>Load</b>: resolve a <see cref="T2IModel"/> to a checkpoint path and an Engine <see cref="ModelSpec"/>.</item>
/// <item><b>Map request</b>: the only place <c>input.Get(T2IParamTypes.*)</c> is read; produces an
/// <see cref="ImageRequest"/> / <see cref="VideoRequest"/> / <see cref="MusicRequest"/>.</item>
/// <item><b>Stream progress</b>: bridge <see cref="StepPreview"/> onto Swarm's <c>takeOutput</c> contract.</item>
/// <item><b>Map result</b>: Engine pixels/frames/samples back into a SwarmUI <see cref="Image"/>.</item>
/// </list>
/// </summary>
public partial class HartsyInferenceBackend : AbstractT2IBackend
{
    /// <summary>The engine assembly's informational version, so each job's log line names the engine it ran (the package reference floats,
    /// so the version is the only record of which one ran). Read once.</summary>
    private static readonly string EngineVersion = typeof(InferenceEngine).Assembly
        .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? typeof(InferenceEngine).Assembly.GetName().Version?.ToString() ?? "unknown";

    /// <summary>Settings saved to Data/Backends.fds. Nested in the backend class so BackendHandler.RegisterBackendType can find it by reflection.</summary>
    /// <remarks>Saved by field name, so renaming or retyping a field breaks every saved backend. Assets/hartsy-backend-card.js groups these fields into the card's sections, in this order.</remarks>
    public class HartsyInferenceBackendSettings : AutoConfiguration
    {
        [ConfigComment("Which hardware runs this backend. Auto picks the best one this machine supports.\nOnly choices that work on this machine are listed. After you change a GPU or driver, restart SwarmUI to refresh the list.")]
        [SettingsOptions(Impl = typeof(ComputeBackendOptions))]
        public string ComputeBackend = "auto";

        [ConfigComment("Local Loxi-Edit snapshot directory for offline character replacement. Leave blank to disable the editor. Requires FFmpeg and ffprobe.")]
        public string LoxiEditDirectory = "";

        [ConfigComment("PixRenderer streaming snapshot root on this CUDA backend. Leave blank to disable PixRenderer.")]
        public string PixRendererDirectory = "";

        [ConfigComment("Full path to Wan's original BF16 umT5 encoder repacked as safetensors for PixRenderer.")]
        public string PixRendererTextEncoder = "";

        [ConfigComment("Original WearAct-480p model.safetensors file for local noncommercial research. Leave blank to disable.")]
        public string WearActCheckpoint = "";

        [ConfigComment("Full path to the Wan 2.2 48-channel VAE.")]
        public string WearActVae = "";

        [ConfigComment("Full path to a Wan umT5-XXL encoder in safetensors format.")]
        public string WearActTextEncoder = "";

        [ConfigComment("Directory for temporary WearAct videos. Use the model storage drive.")]
        public string WearActScratchDirectory = "";

        [ConfigComment("Which GPU this backend runs on.\nTo use more than one GPU, add one backend per GPU.\nNot used when Compute Backend is CPU.")]
        [SettingsOptions(Impl = typeof(GpuChoices.MainGpuOptions))]
        public string GPU_ID = "0";

        [ConfigComment("How hard the engine works to fit models into GPU memory.\nAuto is right for almost everyone. The other modes trade speed for memory.\nStreaming, which loads a model in pieces while it runs, needs CUDA.")]
        [ManualSettingsOptions(Impl = null, Vals = ["Auto", "Performance", "Balanced", "Aggressive", "Maximum"],
            ManualNames = ["Auto (recommended)", "Performance (never stream)", "Balanced (unload between stages)",
                "Aggressive (always stream)", "Maximum (save the most memory)"])]
        public string LowVram = "Auto";

        [ConfigComment("Show a preview image while a generation runs.\nTurn it off to save a little time.")]
        public bool Previews = true;

        [ConfigComment("Allowed GPUs for this backend, including secondary placements. Enter comma-separated selectors such as cuda:0,cuda:1. Leave blank for no additional restriction.")]
        public string AllowedDevices = "";

        [ConfigComment("Allow the engine to use multiple GPUs where supported. Turn off to reject secondary placements.")]
        public bool AllowMultiGpu = true;

        [ConfigComment("Allow supported GPU workloads to stage weights in RAM. Turning this off can prevent large models from running.")]
        public bool AllowCpuOffload = true;

        [ConfigComment("Allow file-backed weights where supported. If disabled, the engine must account for mapped inputs in RAM.")]
        public bool AllowStorageOffload = true;

        [ConfigComment("Maximum VRAM available to this backend on each GPU, for example 10GiB. Leave blank for Auto.")]
        public string VramLimit = "";

        [ConfigComment("VRAM to leave available on each GPU, for example 512MiB. Leave blank for Auto.")]
        public string VramReserve = "";

        [ConfigComment("Host RAM limit for the model and its work, for example 20GiB. Leave blank for Auto.")]
        public string RamLimit = "";

        [ConfigComment("Host RAM to leave available, for example 2GiB. Leave blank for Auto.")]
        public string RamReserve = "";

        [ConfigComment("Limit for page-locked RAM used in transfers, for example 256MiB. Leave blank for Auto.")]
        public string PinnedRamLimit = "";

        [ConfigComment("Runs the text encoder on this GPU instead of the main one, which frees memory there.\nHelps most with large video models. A different GPU model can change results slightly.")]
        [SettingsOptions(Impl = typeof(GpuChoices.SecondGpuOptions))]
        public string TextEncoderGpuId = "";

        [ConfigComment("Runs image and video decoding on this GPU instead of the main one, which frees memory there.\nUseful for large images and long videos.")]
        [SettingsOptions(Impl = typeof(GpuChoices.SecondGpuOptions))]
        public string VaeGpuId = "";

        [ConfigComment("Splits a model that is too big for one GPU across the main GPU and this one.\nAdds memory, not speed. Can't be used together with CFG Parallel GPU.")]
        [SettingsOptions(Impl = typeof(GpuChoices.SecondGpuOptions))]
        public string DitShardGpuId = "";

        [ConfigComment("Runs the negative prompt on this GPU at the same time as the main GPU, for faster steps.\nThe model must fit on both GPUs, and only some models use it. Can't be used together with Model Split GPU.")]
        [SettingsOptions(Impl = typeof(GpuChoices.SecondGpuOptions))]
        public string CfgParallelGpuId = "";

        [ConfigComment("How many more generations can wait on this backend while it is busy.\nWith several backends, 0 sends extra generations to an idle backend right away.")]
        [ManualSettingsOptions(Impl = null, Vals = ["0", "1", "2", "3", "4", "5"],
            ManualNames = ["0 (send extras to other backends)", "1 (default)", "2", "3", "4", "5"])]
        public int OverQueue = 1;

        [ConfigComment("Whether to look for a newer HartsyInference engine when this backend starts.\nA new engine only loads after SwarmUI restarts, so this backend stays off until then.")]
        [ManualSettingsOptions(Impl = null, Vals = ["false", "true", "aggressive"],
            ManualNames = ["Don't update (default)", "Update, then wait for you to restart", "Update and restart SwarmUI automatically"])]
        public string AutoUpdate = "false";

        [ConfigComment("Folder that holds the engine's compiled GPU kernels (the folder containing 'Ptx' and 'Spirv').\nLeave it empty, since the kernels ship with the extension. Only for kernels you moved or built yourself.")]
        [SuggestionPlaceholder(Text = "Automatic (recommended)")]
        public string KernelDirectory = "";
    }

    /// <summary>Builds the ComputeBackend dropdown from the kinds this machine can use, using <see cref="BackendFactory.ValidSelectors"/>.</summary>
    /// <remarks>Offers kinds only: GPU_ID already picks the device. Cached for the process, since a probe creates a real GPU context.</remarks>
    public class ComputeBackendOptions : SettingsOptionsAttribute.AbstractImpl
    {
        private static readonly Lazy<(string[] Vals, string[] Names)> _options = new(Build);

        /// <summary>Friendly labels for known kinds. Any other kind is shown under the engine's own token.</summary>
        private static readonly Dictionary<string, string> KindLabels = new(StringComparer.OrdinalIgnoreCase)
        {
            ["auto"] = "Auto (recommended)",
            ["cpu"] = "CPU (very slow, can't run fp8 or bf16 models)",
            ["cuda"] = "CUDA (NVIDIA GPU)",
            ["vulkan"] = "Vulkan (any GPU)",
        };

        private static (string[] Vals, string[] Names) Build()
        {
            List<string> vals = [];
            List<string> names = [];
            foreach (string kind in Guard(() => BackendFactory.ValidSelectors.ToList(), "backend list") ?? [])
            {
                if (!IsUsable(kind))
                {
                    continue;
                }
                vals.Add(kind);
                names.Add(Label(kind));
            }
            if (vals.Count == 0)
            {
                // Nothing validated (e.g. engine assemblies not resolvable). 'auto' always resolves
                // (falls back to CPU), so never ship an empty dropdown.
                vals.Add("auto");
                names.Add(KindLabels["auto"]);
            }
            return ([.. vals], [.. names]);
        }

        /// <summary>'cuda' needs a real GPU computation, not just driver presence. Other kinds use <see cref="BackendFactory.Validate"/>.</summary>
        private static bool IsUsable(string kind)
        {
            if (!kind.Equals("cuda", StringComparison.OrdinalIgnoreCase))
            {
                return Guard(() => { BackendFactory.Validate(kind); return true; }, $"validate '{kind}'");
            }
            bool ok = Guard(() => BackendFactory.ProbeCuda(), "CUDA probe");
            if (!ok)
            {
                string why = Guard(() => BackendFactory.CudaProbeFailureReason, "CUDA probe reason") ?? "no reason reported";
                if (Guard(NoCudaDevices, "CUDA device count"))
                {
                    HartsyLogs.Debug($"ComputeBackend dropdown: no CUDA devices detected. Probe: {why}");
                    return false;
                }
                HartsyLogs.Warning($"ComputeBackend dropdown: excluding 'cuda': {why}");
            }
            return ok;
        }

        /// <summary>Check the driver directly. The topology list is also empty when cuBLAS or context creation fails on a real card.</summary>
        private static bool NoCudaDevices()
        {
            try
            {
                return CudaContext.GetDeviceCount() == 0;
            }
            catch (CudaException ex) when (ex.ErrorCode == 100) // CUDA_ERROR_NO_DEVICE from cuInit.
            {
                return true;
            }
            catch (DllNotFoundException)
            {
                // A missing CUDA driver is expected on CPU-only machines. Keep the warning if Swarm sees a card.
                return NvidiaUtil.QueryNvidia() is not { Length: > 0 };
            }
        }

        /// <summary>Says what Auto resolves to here, and names the CUDA card from the engine's <see cref="CudaTopology"/>, which is in CUDA ordinal order.</summary>
        /// <remarks>Not <see cref="NvidiaUtil"/>: nvidia-smi index order can differ from CUDA ordinals, so it could name the wrong card.</remarks>
        private static string Label(string kind)
        {
            if (kind.Equals("auto", StringComparison.OrdinalIgnoreCase))
            {
                return GpuChoices.AutoKind switch
                {
                    "cuda" => "Auto: CUDA (recommended)",
                    "vulkan" => "Auto: Vulkan (recommended)",
                    _ => "Auto (no usable GPU found)",
                };
            }
            string baseLabel = KindLabels.TryGetValue(kind, out string label) ? label : kind;
            if (!kind.Equals("cuda", StringComparison.OrdinalIgnoreCase))
            {
                return baseLabel;
            }
            IReadOnlyList<GpuTopologyInfo> gpus = Guard(() => CudaTopology.Probe(), "CUDA topology probe") ?? [];
            GpuTopologyInfo gpu0 = gpus.FirstOrDefault(d => d.Ordinal == 0 && d.Name is not null);
            if (gpu0.Name is null)
            {
                return baseLabel;
            }
            string detected = gpus.Count == 1 ? gpu0.Name : $"{gpu0.Name} + {gpus.Count - 1} more";
            return $"CUDA ({detected})";
        }

        /// <summary>Runs a probe. A throw (no engine, no driver, timeout) means "not usable", so this returns default instead.</summary>
        private static T Guard<T>(Func<T> probe, string what)
        {
            try
            {
                return probe();
            }
            catch (Exception ex)
            {
                HartsyLogs.Debug($"ComputeBackend dropdown: {what} failed ({ex.Message}).");
                return default;
            }
        }

        public override string[] GetOptions => _options.Value.Vals;

        public override string[] Names => _options.Value.Names;
    }

    public HartsyInferenceBackendSettings Settings => SettingsRaw as HartsyInferenceBackendSettings;

    /// <summary>The Engine facade. Owns the compute backend, every loaded pipeline, and all generation.</summary>
    private InferenceEngine _engine;

    /// <summary>Device for the ControlNet annotators: borrowed from the Engine when one exists, else created and owned here.</summary>
    /// <remarks>Borrowing avoids a second CUDA context on the same device, which would collide with the Engine's state.</remarks>
    private IBackend _preprocessBackend;
    private bool _ownsPreprocessBackend;
    private readonly object _preprocessBackendLock = new();

    /// <summary>Cancellation source for the in-flight generation.</summary>
    private CancellationTokenSource _cancelCts;

    /// <summary>Runs generations one at a time, even when OverQueue lets jobs wait here, since the Engine's caches and device are shared.</summary>
    private readonly SemaphoreSlim _genLock = new(1, 1);

    /// <summary>The device plus every setting that changes a memory verdict, as registered in <see cref="BackendDeviceRegistry"/>. Null before the first successful Init.</summary>
    /// <remarks>Backends sharing a key share one fit assessment. Kept across Shutdown, so a settings change can forget the old key's out-of-memory evidence.</remarks>
    public string FitProfileKey { get; private set; }

    /// <summary>The compute kind <see cref="Init"/>'s probe resolved, so device builders do not re-derive it via the cheaper <see cref="BackendFactory.Resolve"/>. Null before Init.</summary>
    /// <remarks>Volatile: <see cref="PreprocessBackend"/> reads it under its own lock while Init writes it unlocked. Init completes before any generation.</remarks>
    private volatile string _resolvedComputeSelector;
    private volatile MemoryPolicy _memoryPolicy;
    private volatile VramPolicy _vramPolicy;

    private MemoryPolicy ConfiguredMemory() => Settings is null ? null : BackendMemory.Create(
        Settings.AllowedDevices, Settings.AllowMultiGpu, Settings.AllowCpuOffload, Settings.AllowStorageOffload,
        Settings.VramLimit, Settings.VramReserve, Settings.RamLimit, Settings.RamReserve, Settings.PinnedRamLimit);

    /// <summary>Check before routing a direct preview and again while holding its generation lock.</summary>
    internal string DirectPreviewRestriction => BackendMemory.DirectModelRestriction(
        _resolvedComputeSelector is null ? ConfiguredMemory() : _memoryPolicy, _engine?.BackendSelector ?? _resolvedComputeSelector ?? "auto");

    /// <summary>Every feature flag this backend advertises. Static so the startup self-check in <c>HartsyInference</c> can compare it with our registered params' flags.</summary>
    /// <remarks><see cref="T2IEngine"/> refuses any job whose required flags this set does not cover (unless listed in <c>T2IEngine.DisregardedFeatureFlags</c>).
    /// That refusal names no param, so a flag added to a param and missed here shows up only as a refused generation.</remarks>
    public static readonly IReadOnlyList<string> DeclaredFeatures =
    [
        // "comfyui" lets Comfy-tagged params (e.g. Sampler) reach our validator. SwarmUI cannot split one request across
        // backends, so a request carrying both flags would otherwise match neither. Advertising is not a promise:
        // IsValidForThisBackend refuses comfyui-only params we cannot service, and composition features are checked per recipe.
        "hartsyinference",
        "comfyui",
        "text2image",
        "flux-dev",       // listed in DisregardedFeatureFlags (informational)
        "lora",           // per-family; gated by the recipe's ImageFeatures.Lora
        "endstepsearly",  // ImageRequest.EndStepsEarly
        "refiners",       // per-family; gated by ImageFeatures.Refiner
        "img2img",        // per-family; gated by ImageFeatures.Img2Img
        "inpaint",        // per-family; gated by ImageFeatures.Inpaint
        "controlnet",     // per-family; gated by ImageFeatures.ControlNet
        "ipadapter",      // per-family; gated by ImageFeatures.IpAdapter
        "variation_seed", // per-family; gated by ImageFeatures.VariationSeed
        "seamless",       // SeamlessTileable (shared core param, own flag); per-family, gated by ImageFeatures.SeamlessTiling
        "video",          // Wan (T2V/I2V + VACE / Animate / S2V) + LTX-Video + LTX-2 + Lance Video + MiniMax-H3
        // Model-scoped UI flags, granted per selected model by Assets/hartsy-params.js. T2IEngine needs them declared here.
        "hartsy_ideogram4",
        "hartsy_irisz",
        "hartsy_ovb",
        "hartsy_acestep",
        "hartsy_minimaxmusic",
        "hartsy_bernini",
        "hartsy_wan_animate",
        "hartsy_audio_ref",
        "hartsy_h3_chain",
        "hartsy_longcat_avatar",
        "hartsy_refedit_choice",
        "hartsy_anima_ref",
        "hartsy_reference_size",
    ];

    public override IEnumerable<string> SupportedFeatures
    {
        get
        {
            IEnumerable<string> features = HasLoxi ? DeclaredFeatures.Append("hartsy_loxi") : DeclaredFeatures;
            if (HasPixRenderer) features = features.Append("hartsy_pixrenderer");
            return HasWearAct ? features.Append("hartsy_wearact") : features;
        }
    }

    /// <summary>Bridges HartsyInference's logger into Swarm's log, so engine diagnostics (such as the OOM probe) reach the main log file. Idempotent.</summary>
    private static int _loggerWired = 0;

    private static void EnsureLoggerWired()
    {
        if (Interlocked.Exchange(ref _loggerWired, 1) != 0)
        {
            return;
        }
        // Pass everything through the bridge; Swarm's MinimumLevel does the filtering.
        SiLogs.MinLevel = EngineLogLevel.Verbose;
        SiLogs.SetLogger((level, msg) =>
        {
            switch (level)
            {
                case EngineLogLevel.Verbose: HartsyLogs.Verbose(msg, "Engine"); break;
                case EngineLogLevel.Debug: HartsyLogs.Debug(msg, "Engine"); break;
                case EngineLogLevel.Info: HartsyLogs.Info(msg, "Engine"); break;
                case EngineLogLevel.Warning: HartsyLogs.Warning(msg, "Engine"); break;
                case EngineLogLevel.Error: HartsyLogs.Error(msg, "Engine"); break;
                default: HartsyLogs.Info(msg, "Engine"); break;
            }
        });
    }

    // ─────────────────────────────── 1. Lifecycle ───────────────────────────────

    public override async Task Init()
    {
        EnsureLoggerWired();
        // Swarm owns the model root. Pin the engine to that resolved directory so side-model files are shared with Comfy.
        KnobStore.Set(EngineKnobs.ModelsRoot, Program.ServerSettings.Paths.ActualModelRoot);
        if (await MaybeAutoUpdateEngine())
        {
            // A staged engine update cannot hot-swap into this process, so fail loudly rather than serve the old version.
            Status = BackendStatus.ERRORED;
            AddLoadStatus("Engine update staged. RESTART SwarmUI to load the new engine. This backend is disabled until you restart.");
            HartsyLogs.Warning("Backend disabled: a newer engine is staged. Restart SwarmUI to load it (set AutoUpdate=aggressive to auto-restart).");
            return;
        }
        try
        {
            (string requested, int? deviceOrdinal) = BackendMemory.PrimaryChoice(Settings?.ComputeBackend, Settings?.GPU_ID);
            int? encoderOrdinal = BackendMemory.SecondaryOrdinal(nameof(Settings.TextEncoderGpuId), Settings?.TextEncoderGpuId);
            int? vaeOrdinal = BackendMemory.SecondaryOrdinal(nameof(Settings.VaeGpuId), Settings?.VaeGpuId);
            int? cfgOrdinal = BackendMemory.SecondaryOrdinal(nameof(Settings.CfgParallelGpuId), Settings?.CfgParallelGpuId);
            int? shardOrdinal = BackendMemory.SecondaryOrdinal(nameof(Settings.DitShardGpuId), Settings?.DitShardGpuId);
            VramPolicy vramPolicy = ParseVramSetting(Settings?.LowVram);
            MemoryPolicy memory = ConfiguredMemory();

            // Kernels live in the extension's output dir. BackendFactory resolves them beside the engine assemblies,
            // so the override is only for operators who moved them.
            if (!string.IsNullOrWhiteSpace(Settings?.KernelDirectory))
            {
                BackendFactory.KernelDirOverride = Settings.KernelDirectory;
            }
            string ptxDir = BackendFactory.KernelDir(BackendFactory.PtxDirName);
            string spvDir = BackendFactory.KernelDir(BackendFactory.SpirvDirName);
            AddLoadStatus($"Kernel paths: PTX={ptxDir} (exists={Directory.Exists(ptxDir)}), SPIR-V={spvDir} (exists={Directory.Exists(spvDir)})");

            // Restrict Auto probes first. Eager hardware validation waits for the engine to accept every placement.
            string allowed = BackendMemory.AllowedSelector(requested, deviceOrdinal ?? 0, memory, BackendFactory.ProbeCuda, BackendFactory.ProbeVulkan);
            if (allowed is not null)
            {
                deviceOrdinal = BackendFactory.ParseOrdinal(allowed);
                requested = BackendFactory.Kind(allowed);
            }

            // One ordinal for the probe, the engine and the device-sharing key, so the three cannot silently
            // disagree about which device this backend is talking about.
            int ordinal = deviceOrdinal ?? 0;

            // ResolveProbed, not Resolve: Resolve only checks that a driver sees a device, which a broken CUDA install still passes.
            // Probing also tries Vulkan, so AMD/Intel boxes land on their GPU. A throw counts as no usable GPU, so the refusal below
            // is reported instead of a raw exception.
            string resolved;
            try
            {
                resolved = BackendFactory.ResolveProbed(BackendFactory.WithOrdinal(requested, ordinal));
            }
            catch (Exception ex)
            {
                HartsyLogs.Warning($"Backend probe threw, treating as no usable GPU: {ex.Message}");
                resolved = "cpu";
            }

            // The CPU kernels are F32-only: fp8/bf16 checkpoint weights read past the end of their allocation,
            // corrupting the heap and aborting the process. Refuse to come up rather than serve a backend that
            // cannot generate safely. Only an explicit 'cpu' opts into it.
            if (resolved == "cpu" && BackendFactory.Kind(requested) != "cpu")
            {
                Status = BackendStatus.ERRORED;
                // Both reasons are shown: on a non-NVIDIA box the Vulkan reason is the actionable one. Brackets, since neither reason ends in punctuation.
                string msg = $"No usable GPU, so compute='{requested}' resolved to CPU, and this backend refuses to "
                    + "start on CPU. The CPU backend cannot run fp8/bf16 image models (it is F32-only and will "
                    + $"corrupt memory). CUDA: [{CudaReason()}] Vulkan: [{VulkanReason()}] "
                    + "Fix whichever of those is closest to working, or set this backend's ComputeBackend to 'cpu' "
                    + "explicitly to override.";
                AddLoadStatus(msg);
                HartsyLogs.Error($"Backend #{BackendData?.ID} refusing CPU fallback: {msg}");
                return;
            }
            string engineSelector = BackendMemory.EngineSelector(resolved, ordinal, memory, allowed);
            // Only compare ordinals after Auto has resolved the primary's compute backend.
            string teSelector = BackendMemory.CudaSecondary(engineSelector, encoderOrdinal);
            string vaeSelector = BackendMemory.CudaSecondary(engineSelector, vaeOrdinal);
            string cfgParallelSelector = BackendMemory.CudaSecondary(engineSelector, cfgOrdinal);
            string ditShardSelector = BackendMemory.CudaSecondary(engineSelector, shardOrdinal);
            bool enableDitSharding = ditShardSelector is not null;
            PlacementConfig placement = null;
            if (teSelector is not null || vaeSelector is not null || cfgParallelSelector is not null || ditShardSelector is not null)
            {
                if (teSelector is not null)
                    AddLoadStatus($"Text encoders placed on {teSelector} (denoiser stays on GPU {ordinal}).");
                if (vaeSelector is not null)
                    AddLoadStatus($"VAE placed on {vaeSelector} (denoiser stays on GPU {ordinal}).");
                if (cfgParallelSelector is not null)
                    AddLoadStatus($"CFG uncond branch placed on {cfgParallelSelector}, concurrent with cond on GPU {ordinal}.");
                if (enableDitSharding)
                    AddLoadStatus($"DiT sharding enabled: denoiser block loop split across GPU {ordinal} and "
                        + $"{ditShardSelector} (VRAM pooling, not a latency win).");
                placement = new PlacementConfig
                {
                    TextEncoderDevice = teSelector,
                    VaeDevice = vaeSelector,
                    CfgParallelDevice = cfgParallelSelector,
                    ShardDevices = ditShardSelector is not null
                        ? new[] { engineSelector, ditShardSelector }
                        : Array.Empty<string>(),
                    EnableDitSharding = enableDitSharding,
                };
            }

            // Do not carry a standalone annotator device across a new engine selection.
            DisposePreprocessBackend();

            AddLoadStatus($"Constructing HartsyInference.Engine (compute='{requested}' resolved to '{resolved}', device={deviceOrdinal?.ToString() ?? "auto"})...");
            EngineOptions engineOptions = new EngineOptions { VramPolicy = vramPolicy, Placement = placement, Memory = memory };
            // The RESOLVED kind, not the raw setting: BackendFactory.Create would re-resolve 'auto' cheaply and could build a device the probe rejected.
            _engine = BackendMemory.CreateEngine(engineSelector, engineOptions, BackendFactory.Validate);
            _memoryPolicy = memory;
            _vramPolicy = vramPolicy;
            _resolvedComputeSelector = engineSelector;
            // Asked, not assumed: a selector with no ordinal lets the engine rank devices, so only this call knows the card.
            // It also builds the backend, so an unusable explicit selector fails here.
            (string Key, string Name) device = EngineDeviceIdentity();
            AddLoadStatus($"Engine ready: {_engine.BackendDescription}{(device.Key is null ? "" : $" on {device.Name ?? device.Key} [{device.Key}]")}");
            HartsyLogs.Info($"Using '{resolved}' compute on {device.Name ?? device.Key ?? "the engine's default device"}.");
            // Everything besides the device that changes what fits: the tier and where the components run.
            string fitSettings = $"vram={Settings?.LowVram?.Trim().ToLowerInvariant()}|te={teSelector}|vae={vaeSelector}"
                + $"|cfg={cfgParallelSelector}|shard={(enableDitSharding ? ditShardSelector : "")}"
                + BackendMemory.ProfileSuffix(memory);
            RegisterDeviceUsage(resolved, ordinal, device, fitSettings);

            // MaxUsages = one live generation + OverQueue waiting slots, as in ComfyUI. OverQueue -1 gives MaxUsages 0 (UI-only).
            // The scheduler routes elsewhere once Usages reaches MaxUsages; _genLock keeps the extra slots queued.
            int overQueue = Math.Max(-1, Settings?.OverQueue ?? 0);
            MaxUsages = 1 + overQueue;

            // RUNNING = alive and ready to accept generations. IDLE in Swarm means "alive but currently
            // unavailable", which would make BackendHandler skip us for routing.
            Status = BackendStatus.RUNNING;
            AddLoadStatus($"Ready. Drivable image families: {string.Join(", ", RecipeRegistry.RegisteredNames)}.");
            HartsyLogs.Init($"Backend #{BackendData?.ID} live ({_engine.BackendDescription})");
        }
        catch (Exception ex)
        {
            Status = BackendStatus.ERRORED;
            AddLoadStatus($"Init failed: {ex.Message}");
            HartsyLogs.Error($"Backend #{BackendData?.ID} init failed: {ex.Message}");
            HartsyLogs.Debug($"Backend #{BackendData?.ID} init failed in detail: {ex}");
            throw;
        }
    }

    /// <summary>Registers this backend's device with <see cref="BackendDeviceRegistry"/>, which memory-aware routing (<see cref="ModelFitGate"/>) reads.</summary>
    /// <remarks>Backends sharing a device must co-fit in its VRAM, and the engine runs their generations on it one at a time.</remarks>
    /// <param name="kind">An ALREADY-RESOLVED backend kind, never <c>auto</c>. Re-resolving here is what this
    /// signature exists to prevent: the cheap <see cref="BackendFactory.Resolve"/> can disagree with the probe
    /// <see cref="Init"/> ran, and this keys the registry, so it would name a device the engine is not on.</param>
    /// <param name="device">What the engine reports it bound to. Key is null when this engine build cannot say, in
    /// which case the selector is all there is to key on; Name is for the warning, since a Vulkan key is a UUID and
    /// nobody can tell which of their cards that is.</param>
    /// <param name="fitSettings">Every setting besides the device that changes a memory verdict, joined into the
    /// backend's <see cref="FitProfileKey"/>.</param>
    private void RegisterDeviceUsage(string kind, int ordinal, (string Key, string Name) device, string fitSettings)
    {
        try
        {
            // Idempotent: Init reruns on this instance when settings change, and the registry is keyed by instance.
            string previousProfile = FitProfileKey;
            ReleaseDeviceUsage();
            if (!BackendFactory.IsDeviceKind(kind))
            {
                return;
            }
            // The engine's key first. The composed fallback uses the factory's grammar, so a device has one spelling.
            string key = device.Key ?? BackendFactory.CanonicalDeviceKey(BackendFactory.WithOrdinal(kind, ordinal));
            FitProfileKey = $"{key}|{fitSettings}";
            // A changed profile forgets its out-of-memory evidence. An unchanged one keeps it, including evidence other backends gathered.
            if (previousProfile is not null && previousProfile != FitProfileKey)
            {
                ModelFitGate.ForgetProfile(previousProfile);
            }
            int live = BackendDeviceRegistry.Register(this,
                new BackendDeviceEntry(key, device.Name, FitProfileKey, fitSettings, _engine));
            if (live > 1)
            {
                // Name the device too: a Vulkan key is a UUID, which does not say which card is shared.
                string named = string.IsNullOrWhiteSpace(device.Name) ? key : $"{device.Name} [{key}]";
                string warning = $"{live} HartsyInference backends now share one physical device: {named}. Their models " +
                    "must co-fit in that GPU's VRAM, and generations on this device run one at a time (the engine " +
                    "serializes same-GPU work; concurrent same-GPU execution is planned). If you gave these backends " +
                    "different GPU_IDs expecting different cards, note that under Vulkan the ordinal is the loader's raw " +
                    "device index and software rasterizers occupy indices, so two different numbers can land on one card.";
                AddLoadStatus($"WARNING: {warning}");
                HartsyLogs.Warning($"{warning}");
            }
        }
        catch (Exception ex)
        {
            HartsyLogs.Warning($"Device-usage registration failed; memory-aware routing may not account for this backend's device: {ex.Message}");
        }
    }

    /// <summary>Drops this backend from <see cref="BackendDeviceRegistry"/>, so routing stops considering its device.</summary>
    private void ReleaseDeviceUsage()
    {
        BackendDeviceRegistry.Release(this);
    }

    /// <summary>The device the engine bound to, as a key and a display name. Both are null when this engine build cannot say.</summary>
    /// <remarks>Reflective, because the property is newer than the compile-time floor (see <see cref="VulkanReason"/>).
    /// The engine ranks devices, so a composed <c>vulkan:0</c> can name a card the backend is not on.
    /// Reading the key builds the backend, so an unusable explicit <c>cuda</c>/<c>vulkan</c> selector fails here with a reason.
    /// The throw is unwrapped for <see cref="Init"/>'s handler.</remarks>
    private (string Key, string Name) EngineDeviceIdentity()
    {
        PropertyInfo prop = _engine?.GetType().GetProperty("DeviceKey", BindingFlags.Public | BindingFlags.Instance);
        if (prop is null)
        {
            // Engine build without DeviceKey: report nothing and keep the backend lazy.
            return (null, null);
        }
        try
        {
            string key = prop.GetValue(_engine) as string;
            // Reading the key above already built the backend, so this does not force construction.
            return (key, _engine.ComputeBackend?.Capabilities?.Name);
        }
        catch (TargetInvocationException ex) when (ex.InnerException is not null)
        {
            ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
            throw; // unreachable, and the compiler needs it said
        }
    }

    public override async Task Shutdown()
    {
        Status = BackendStatus.DISABLED;
        // Out of routing before the engine goes: a request being prepared must not ask a disposed engine for a fit.
        ReleaseDeviceUsage();
        _cancelCts?.Cancel();
        _cancelCts = null;
        _engine?.Dispose();
        _engine = null;
        DisposePreprocessBackend();
        CurrentModelName = null;
        await Task.CompletedTask;
    }

    // Tools call us directly, bypassing the scheduler that normally records activity.
    private T2IBackendAccess ClaimDirectGeneration()
    {
        if (BackendData is not { } data) return null;
        T2IBackendAccess claim = new(data);
        MemCleaner.TickIsGenerating();
        return claim;
    }

    public override Task<bool> FreeMemory(bool systemRam) =>
        Task.FromResult(BackendMemory.TryRelease(_genLock, () => FreeMemoryUnderLock(systemRam)));

    private bool FreeMemoryUnderLock(bool systemRam)
    {
        if (_engine is null)
        {
            return false;
        }
        _engine.FreeMemory();
        // Annotator weights live on the borrowed Engine backend, so the engine free covers them. Dropping the reference
        // re-borrows a fresh backend next use, in case the engine rebuilt its device. A standalone device is disposed.
        DisposePreprocessBackend();
        if (systemRam)
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
        }
        CurrentModelName = null;
        return true;
    }

    /// <summary>Triggered by Swarm when the user clicks Cancel.</summary>
    public void RequestCancel()
    {
        _cancelCts?.Cancel();
    }

    /// <summary>Why the Engine did not use CUDA, as a display string.</summary>
    /// <remarks>Direct references, not reflection: <c>ComputeBackendOptions</c> already names these members at compile time, so reflection here would imply a tolerance this file lacks.</remarks>
    private static string CudaReason()
        => (BackendFactory.CudaUnavailableReason ?? BackendFactory.CudaProbeFailureReason)?.Trim()
            ?? "no reason reported";

    /// <summary>Why the Engine did not use Vulkan, as a display string.</summary>
    /// <remarks>Reflective, because these properties are newer than the compile-time floor (see <see cref="CudaReason"/>), and a direct reference would stop an older engine building.
    /// A missing property is reported as unsupported, not as "no reason reported", which would claim the build looked and found nothing.</remarks>
    private static string VulkanReason()
    {
        PropertyInfo unavailable = typeof(BackendFactory)
            .GetProperty("VulkanUnavailableReason", BindingFlags.Public | BindingFlags.Static);
        if (unavailable is null)
        {
            return "not supported by this engine build; update HartsyInference to 2.0.0-alpha.158 or newer";
        }
        string probeFailure = typeof(BackendFactory)
            .GetProperty("VulkanProbeFailureReason", BindingFlags.Public | BindingFlags.Static)
            ?.GetValue(null) as string;
        return (unavailable.GetValue(null) as string ?? probeFailure)?.Trim() ?? "no reason reported";
    }

    /// <summary>Maps the backend's VRAM setting to the engine's per-backend policy, so backends on different cards keep their own.</summary>
    /// <remarks>The older <c>auto</c>/<c>on</c>/<c>off</c> spellings still load from a saved <c>Backends.fds</c>: <c>on</c> is Aggressive and <c>off</c> is Performance.
    /// Auto returns null, so the backend inherits the environment's policy.</remarks>
    private static VramPolicy ParseVramSetting(string mode)
    {
        string normalized = string.IsNullOrWhiteSpace(mode) ? "auto" : mode.Trim().ToLowerInvariant();
        VramTier? tier = normalized switch
        {
            "auto" => null,
            "performance" or "off" or "0" or "false" => VramTier.Performance,
            "balanced" => VramTier.Balanced,
            "aggressive" or "on" or "1" or "true" => VramTier.Aggressive,
            "maximum" or "max" => VramTier.Maximum,
            _ => null,
        };
        if (tier is null && normalized != "auto")
        {
            HartsyLogs.Warning($"LowVram='{mode}' is not recognized; using Auto. "
                + "Valid: Auto, Performance, Balanced, Aggressive, Maximum.");
            normalized = "auto";
        }
        HartsyLogs.Info($"VRAM mode: {(tier?.ToString() ?? "Auto")}"
            + (tier == VramTier.Performance ? " (models larger than VRAM will fail rather than stream)." : "."));
        return tier is VramTier resolved ? VramPolicy.For(resolved) : null;
    }

    // ─────────────────────────────── 2. Load ───────────────────────────────

    public override async Task<bool> LoadModel(T2IModel model, T2IParamInput input)
    {
        await Task.CompletedTask;
        if (model is null || _engine is null)
        {
            return false;
        }
        string compat = ModelSupport.CompatIdOf(model);
        if (!ModelSupport.IsArchitectureSupported(compat))
        {
            HartsyLogs.Debug($"LoadModel: architecture '{compat}' is not supported here. Returning false so another backend can handle it.");
            return false;
        }
        // The Engine loads and caches pipelines lazily inside generate, keyed on checkpoint path and LoRA/component identity.
        // A separate load step would only fight its cache.
        CurrentModelName = model.Name;
        return true;
    }

    // ─────────────────────────────── 3. Generate ───────────────────────────────

    public override async Task<Image[]> Generate(T2IParamInput input)
    {
        List<Image> images = [];
        await GenerateLive(input, "single", obj =>
        {
            if (obj is Image img)
            {
                images.Add(img);
            }
            else if (obj is T2IEngine.ImageOutput o && o.File is Image of)
            {
                images.Add(of);
            }
        });
        return [.. images];
    }

    public override async Task GenerateLive(T2IParamInput input, string batchId, Action<object> takeOutput)
    {
        // Status stays RUNNING throughout: it is the resting healthy state. BackendData.Usages tracks active use.
        //
        // Serialize: when OverQueue > 0 the scheduler may dispatch multiple jobs to us; run them one at a
        // time. Acquire BEFORE touching _cancelCts so the per-gen token belongs to the job holding the GPU.
        await _genLock.WaitAsync();
        // Linked to the input's InterruptToken, which Swarm trips when the Stop button is pressed.
        _cancelCts = CancellationTokenSource.CreateLinkedTokenSource(input.InterruptToken);
        long startMs = Environment.TickCount64;
        try
        {
            T2IModel model = input.Get(T2IParamTypes.Model)
                ?? throw new InvalidOperationException("No model selected.");
            string compat = ModelSupport.CompatIdOf(model);
            ModelSupport.Family family = ModelSupport.Resolve(compat);
            if (family is null || !ModelSupport.IsArchitectureSupported(compat))
            {
                throw new InvalidOperationException($"HartsyInference: {ModelSupport.WhyNotSupported(compat)}");
            }

            if (MemoryRefusal(input, family) is string refusal)
            {
                throw new SwarmUserErrorException(refusal);
            }

            string promptPreview = input.Get(T2IParamTypes.Prompt) ?? "";
            if (promptPreview.Length > 80)
            {
                promptPreview = promptPreview[..80] + "…";
            }
            HartsyLogs.Verbose($"Backend #{BackendData?.ID} accepted job batch='{batchId}' model='{model.Name}' "
                + $"compat='{compat}' family='{family.Id}' ({family.Kind}) engine='{EngineVersion}' prompt=\"{promptPreview}\"");

            CurrentModelName = model.Name;
            CancellationToken cancel = _cancelCts.Token;
            ModelSpec spec = ModelSupport.BuildSpec(model, family, input);
            IProgress<StepPreview> progress = BuildProgressBridge(batchId, takeOutput);

            async Task<Image[]> Dispatch() => family.Kind switch
            {
                ModelSupport.Kind.Video => [await GenerateVideo(spec, input, progress, cancel)],
                ModelSupport.Kind.Music => [await GenerateMusic(spec, input, progress, cancel)],
                _ when IsIrisZRgbd(input) => await GenerateIrisZRgbd(spec, input, family, progress, cancel),
                _ when IsOvbTask(input) => await GenerateOvbTask(spec, input, family, progress, cancel),
                _ => [await GenerateImage(spec, input, family, progress, cancel)],
            };

            Image[] outputs;
            try
            {
                outputs = await Dispatch();
            }
            catch (OutOfVramException first) when (BackendMemory.CanRetry(first, cancel))
            {
                // One retry: a pipeline cached from an earlier, larger model often holds VRAM this request needs, and FreeMemory releases it.
                // A second failure means the request does not fit.
                HartsyLogs.Warning($"{first.Message} Freeing cached models and retrying once.");
                FreeMemoryUnderLock(false);
                try
                {
                    outputs = await Dispatch();
                }
                catch (OutOfVramException second)
                {
                    // Too big for this card: record it so routing skips this card and any with no more memory, then let Swarm re-route.
                    if (BackendMemory.CanRetry(second, cancel) && ModelFitGate.RecordFailure(input, this))
                    {
                        HartsyLogs.Warning($"{second.Message} Redirecting '{model.Name}' to a GPU with more memory.");
                        throw new PleaseRedirectException();
                    }
                    throw new SwarmReadableErrorException(BackendMemory.DescribeVramFailure(second));
                }
            }
            catch (OutOfVramException only)
            {
                throw new SwarmReadableErrorException(BackendMemory.DescribeVramFailure(only));
            }
            catch (InvalidOperationException cacheRefused) when (HostMemoryFailure.IsFastFramesHostCacheRefusal(cacheRefused))
            {
                // FastFrames' offloaded frame cache does not fit host memory. The engine throws this one as a plain InvalidOperationException,
                // so it is told apart by its message; without this it would reach Swarm as an unknown error with a logged stack trace.
                HartsyLogs.Warning($"Refused '{model.Name}': {cacheRefused.Message}");
                throw new SwarmUserErrorException(HostMemoryFailure.DescribeFastFramesCache(cacheRefused.Message));
            }
            catch (NotSupportedException unsupported)
            {
                // Backstop for sampler/schedule refusals ValidateSamplingChoice missed. Some families accept a selection on
                // text-to-image but not on a secondary path (Boogu, OmniGen 2, Flux.1), which the capability table cannot express.
                throw new SwarmUserErrorException($"HartsyInference: {unsupported.Message}");
            }
            catch (VideoPlanningException refused)
            {
                // The planner's blocking issues (a request the family cannot run, e.g. the avatar without driving speech). Both the buffered
                // and the streaming video paths reach this; without it Swarm shows only "Something went wrong".
                throw new SwarmUserErrorException($"HartsyInference: {refused.Message}");
            }

            long totalMs = Environment.TickCount64 - startMs;
            int idx = 0;
            foreach (Image img in outputs)
            {
                HartsyLogs.Verbose($"Yielding output {idx + 1}/{outputs.Length} batch='{batchId}' "
                    + $"(genTime={totalMs}ms, bytes={img.RawData?.Length ?? 0})");
                takeOutput(new T2IEngine.ImageOutput
                {
                    File = img,
                    IsReal = true,
                    GenTimeMS = totalMs,
                });
                idx++;
            }
            HartsyLogs.Debug($"Job batch='{batchId}' complete: {outputs.Length} output(s) in {totalMs}ms.");
        }
        catch (OutOfHostMemoryException hostShort)
        {
            // The same host checks can fail on the first attempt or during a VRAM retry.
            HartsyLogs.Warning($"Refused batch '{batchId}': {hostShort.Message}");
            throw new SwarmUserErrorException(HostMemoryFailure.Describe(hostShort.Message, hostShort.RequiredBytes,
                hostShort.TotalBytes, hostShort.AvailableBytes));
        }
        catch (OperationCanceledException)
        {
            HartsyLogs.Info("Generation cancelled by user.");
        }
        finally
        {
            _cancelCts?.Dispose();
            _cancelCts = null;
            _genLock.Release(); // hand the GPU to the next queued generation, if any
            // No Status change: the backend stays RUNNING even when this generation failed, since only this request is at fault.
        }
    }

    /// <summary>The engine's Extra key naming the Iris-Z task.</summary>
    private const string IrisZTaskKey = "irisz.task";

    /// <summary>True when the request asks Iris-Z for an image together with its depth map.</summary>
    private static bool IsIrisZRgbd(T2IParamInput input) =>
        input.TryGet(HartsyInference.IrisZTaskParam, out string task) && task == "rgbd";

    /// <summary>Iris-Z image + depth: the image and its depth are generated jointly, then the depth is estimated again from the finished image, which is what the reference returns by default. The depth map is the second output.</summary>
    /// <remarks>Two engine requests, so this builds against any engine version: the first returns the jointly generated image, the second runs the <c>depth</c> task on it with the same seed. The restore, upscale and cutout passes are not applied to either output.</remarks>
    private async Task<Image[]> GenerateIrisZRgbd(ModelSpec spec, T2IParamInput input, ModelSupport.Family family,
        IProgress<StepPreview> progress, CancellationToken cancel)
    {
        ImageRequest request = BuildImageRequest(input, family);
        // The joint depth is discarded here; asking for it skips the engine's own re-estimation, which the second request does.
        Dictionary<string, object> jointExtra = new(request.Extra, StringComparer.Ordinal) { ["irisz.joint_depth"] = true };
        ImageResult image = await _engine.Images.GenerateAsync(spec, request with { Extra = jointExtra }, progress, cancel);
        Dictionary<string, object> depthExtra = new(request.Extra, StringComparer.Ordinal) { [IrisZTaskKey] = "depth" };
        ImageRequest depthRequest = request with
        {
            Seed = image.Seed,
            Extra = depthExtra,
            Img2Img = new Img2Img { InitImage = new ImageData { Rgb = image.Rgb, Width = image.Width, Height = image.Height } },
        };
        ImageResult depth = await _engine.Images.GenerateAsync(spec, depthRequest, progress, cancel);
        foreach (KeyValuePair<string, string> meta in image.Meta)
        {
            input.ExtraMeta[$"hartsy_{meta.Key}"] = meta.Value;
        }
        input.ExtraMeta["hartsy_engine_seed"] = image.Seed;
        return
        [
            RgbToImage.FromHwcRgb(image.Rgb, image.Width, image.Height),
            RgbToImage.FromHwcRgb(depth.Rgb, depth.Width, depth.Height),
        ];
    }

    /// <summary>The Open Vision Banana task a request asks for; <see cref="OvbResolver.TaskKind.Prompt"/> for every other model.</summary>
    private static OvbResolver.TaskKind OvbTaskOf(T2IParamInput input) =>
        ModelSupport.IsOvb(input.Get(T2IParamTypes.Model)) && input.TryGet(HartsyInference.OvbTaskParam, out string task)
            ? OvbResolver.TaskOf(task) : OvbResolver.TaskKind.Prompt;

    /// <summary>True when the request asks Open Vision Banana for a segment, depth or normals task.</summary>
    private static bool IsOvbTask(T2IParamInput input) => OvbTaskOf(input) != OvbResolver.TaskKind.Prompt;

    /// <summary>Open Vision Banana segment, depth or normals: the engine's perception code builds the release's task prompt, runs it
    /// over the Init Image through this request's image settings, and decodes the painted answer at the photo's size. Segment
    /// returns the painted map, then one mask per class unless turned off. The restore, upscale and cutout passes are not applied.</summary>
    private async Task<Image[]> GenerateOvbTask(ModelSpec spec, T2IParamInput input, ModelSupport.Family family,
        IProgress<StepPreview> progress, CancellationToken cancel)
    {
        OvbResolver.TaskKind task = OvbTaskOf(input);
        string taskName = OvbResolver.NameOf(task);
        ImageRequest request = BuildImageRequest(input, family);
        EngineImage photo = request.Img2Img?.InitImage
            ?? throw new SwarmUserErrorException($"HartsyInference: the OVB '{taskName}' task reads a photo: set it as the Init Image.");
        int seed = OvbResolver.EngineSeed(input.Get(T2IParamTypes.Seed, -1L), () => Random.Shared.Next());
        bool masks = input.Get(HartsyInference.OvbClassMasksParam, true);
        OvbGenerator.Output output = await OvbGenerator.RunAsync(task, request, photo, seed, masks,
            (taskRequest, token) => _engine.Images.GenerateAsync(spec, taskRequest, progress, token), cancel);
        HartsyLogs.Info($"Open Vision Banana '{taskName}' at seed {seed}, {request.Steps} steps, CFG "
            + $"{request.CfgScale?.ToString(CultureInfo.InvariantCulture)}; prompt sent: {output.Prompt}");
        input.ExtraMeta["hartsy_ovb_task"] = taskName;
        input.ExtraMeta["hartsy_ovb_prompt"] = output.Prompt;
        // Which output is which: the painted map, then one mask per class in the order the prompt lists them.
        input.ExtraMeta["hartsy_ovb_outputs"] = string.Join(" | ", OvbResolver.OutputLabels(task, request.Prompt, masks));
        input.ExtraMeta["hartsy_engine_seed"] = seed;
        return [.. output.Images.Select(image => RgbToImage.FromHwcRgb(image.Rgb, image.Width, image.Height))];
    }

    /// <summary>Replace Swarm defaults with the recipe's steps and CFG before saving generation metadata.</summary>
    private static void ApplyRecipeSchedule(T2IParamInput input, ModelSupport.Family family)
    {
        ImageDefaults defaults = (ModelSupport.Describe(input.Get(T2IParamTypes.Model), family) as ImageModelDescriptor)?.Defaults;
        // Only Open Vision Banana has fallback values when its descriptor is unavailable.
        if (defaults is null && family.Id == ModelClassRegistrations.DreamLite2CompatClassId)
        {
            return;
        }
        OvbResolver.ApplySchedule(
            NullableInt(input, T2IParamTypes.Steps), input.TryGet(T2IParamTypes.CFGScale, out double cfg) ? cfg : null,
            SwarmDefaultOf(T2IParamTypes.Steps.Type), SwarmDefaultOf(T2IParamTypes.CFGScale.Type), defaults?.Steps, defaults?.CfgScale,
            steps => input.Set(T2IParamTypes.Steps, steps), value => input.Set(T2IParamTypes.CFGScale, value), note => HartsyLogs.Info(note),
            T2IParamTypes.Steps.Type.Name, T2IParamTypes.CFGScale.Type.Name);
    }

    /// <summary>A SwarmUI parameter's declared default as a number, or null when it declares none.</summary>
    private static double? SwarmDefaultOf(T2IParamType param) =>
        double.TryParse(param.Default, NumberStyles.Float, CultureInfo.InvariantCulture, out double value) ? value : null;

    /// <summary>A refiner model owns its own resize. Only a separate pixel enlargement can add
    /// a SeedVR2 pass. Use the same decision for backend eligibility and generation.</summary>
    private static (bool Resize, double Factor, string Model) PixelResize(T2IParamInput input)
    {
        double upscaleFactor = 1;
        bool resize = input.Get(T2IParamTypes.RefinerModel) is null
            && input.TryGet(T2IParamTypes.RefinerUpscale, out upscaleFactor) && Math.Abs(upscaleFactor - 1.0) > 1e-6;
        string upscaleModel = null;
        if (resize && upscaleFactor > 1.0)
        {
            input.TryGet(ComfyUIBackendExtension.RefinerUpscaleMethod, out string method);
            upscaleModel = ResolveUpscaleModel(method, upscaleFactor);
        }
        return (resize, upscaleFactor, upscaleModel);
    }

    /// <summary>Runs a still-image generation and marshals the Engine's RGB result into a SwarmUI image.</summary>
    private async Task<Image> GenerateImage(ModelSpec spec, T2IParamInput input, ModelSupport.Family family,
        IProgress<StepPreview> progress, CancellationToken cancel)
    {
        (bool resize, double upscaleFactor, string upscaleModel) = PixelResize(input);
        ImageRequest request = BuildImageRequest(input, family);
        ImageResult result = await _engine.Images.GenerateAsync(spec, request, progress, cancel);
        byte[] rgb = result.Rgb;
        int width = result.Width, height = result.Height;
        // Passes below run on the engine's output, even when Init Image Creativity 0 returns the init image untouched.
        // Optional SeedVR2 restore pass. No FreeMemory here: RestoreService frees on pipeline load, and evicting cached models every generation would defeat the cache.
        // Core's SeedVR group, when on, owns the restore and runs after the refiner's upscale below. Its pass replaces this one.
        if (!SeedVrPass.IsActive(input)
            && input.TryGet(HartsyInference.RestoreModelParam, out string restoreModel)
            && !string.IsNullOrWhiteSpace(restoreModel))
        {
            (rgb, width, height) = await RestoreStill(restoreModel, rgb, width, height, BuildRestoreKnobs(input), progress, cancel);
        }
        // Core's Refiner Upscale with no refiner model is a plain enlargement of the finished image (Comfy reads
        // that combination the same way), so it runs here as a Real-ESRGAN or SeedVR2 pixel-space pass. With a
        // refiner model the engine's PostApply hand-off owns the resize instead (BuildRefiner passes Upscale through).
        if (resize)
        {
            (rgb, width, height) = await UpscaleStill(input, upscaleModel, upscaleFactor, rgb, width, height, progress, cancel);
        }
        if (SeedVrPass.IsActive(input))
        {
            List<byte[]> seedVrFrames;
            (seedVrFrames, width, height) = await RunSeedVr(SeedVrPass.Read(input, SeedVrPass.VariantFor), [rgb], width, height,
                still: true, input, progress, cancel);
            rgb = seedVrFrames[0];
        }
        // Engine-side metadata (resolved arch/seed/steps) folds into Swarm's saved-image metadata; "arch" in
        // particular is checkpoint-sniffed by the engine and not derivable Swarm-side.
        foreach (KeyValuePair<string, string> meta in result.Meta)
        {
            input.ExtraMeta[$"hartsy_{meta.Key}"] = meta.Value;
        }
        input.ExtraMeta["hartsy_engine_seed"] = result.Seed;
        // Core's Remove Background runs last, at the final resolution, and yields a real RGBA cutout: the engine's
        // RMBG-1.4 matte over the ORIGINAL colours (its gray composite is for the image→3D preprocessors, not here).
        if (input.Get(T2IParamTypes.RemoveBackground, false))
        {
            string matter = RemoveBackgroundMatters.IdFor(input.TryGet(HartsyInference.RemoveBackgroundModelParam, out string pickedMatter) ? pickedMatter : null);
            input.ExtraMeta["hartsy_remove_background_model"] = matter;
            byte[] alpha = await RemoveBackground(rgb, width, height, matter, cancel);
            return RgbToImage.FromHwcRgba(rgb, alpha, width, height);
        }
        // Ming-Image's engine alpha is the output's own matte. The Swarm-only passes that could resize the image are refused for Ming (ValidateImageFeatures),
        // so the alpha still matches the size it was made at.
        if (family.Id == MingImageClassification.EngineFamilyId && result.HasAlpha && width == result.Width && height == result.Height)
        {
            return RgbToImage.FromHwcRgba(rgb, result.Alpha, width, height);
        }
        return RgbToImage.FromHwcRgb(rgb, width, height);
    }

    // ─────────────────────────── Post-generation passes (restore / upscale / cutout) ───────────────────────────

    /// <summary>The Refiner Upscale Method value that routes the pixel-space pass to SeedVR2 instead of Real-ESRGAN.</summary>
    private const string SeedVr2UpscaleMethod = "seedvr2";

    /// <summary>Resolves a catalog model for an auxiliary pass (SeedVR2, Real-ESRGAN, RMBG), fetching any missing assets on first use.</summary>
    /// <remarks>The engine never downloads at generate time, so a missing id, a failed download or a gated repo (which needs <c>HF_TOKEN</c>) becomes one readable error.</remarks>
    private static async Task<ModelSpec> ResolveAuxModel(string id, Modality modality, CancellationToken cancel)
    {
        ModelSpec spec = ModelResolver.Resolve(id, null, modality);
        if (spec.Catalog is null)
        {
            if (spec.LocalPath is not null)
            {
                return spec;
            }
            throw new SwarmReadableErrorException(
                $"HartsyInference: '{id}' is neither a catalog model id nor a checkpoint path on this machine.");
        }
        IReadOnlyList<ModelAsset> missing = ModelDownloader.MissingAssets(spec.Catalog);
        await FetchMissingAssets(spec.Catalog.DisplayName, missing, id, cancel);
        return ModelResolver.Resolve(id, null, modality);
    }

    /// <summary>The SeedVR2 spec for a checkpoint picked in core's SeedVR Model list. The picked file is the DiT the engine
    /// runs. The catalog id supplies only the VAE and embedding every variant shares, so the id's own DiT never downloads.</summary>
    private static async Task<ModelSpec> ResolveSeedVrSpec(SeedVrSettings settings, CancellationToken cancel)
    {
        if (string.IsNullOrEmpty(settings.RestoreModelPath))
        {
            return await ResolveAuxModel(settings.RestoreModelId, Modality.Restore, cancel);
        }
        ModelSpec spec = ModelResolver.Resolve(settings.RestoreModelId, null, Modality.Restore);
        if (spec.Catalog is null)
        {
            throw new SwarmReadableErrorException($"HartsyInference: '{settings.RestoreModelId}' is not a SeedVR2 catalog id.");
        }
        List<ModelAsset> sideAssets = ModelDownloader.MissingAssets(spec.Catalog).Where(asset => asset.Role != "transformer").ToList();
        await FetchMissingAssets(spec.Catalog.DisplayName, sideAssets, settings.RestoreModelId, cancel);
        return spec with { LocalPath = settings.RestoreModelPath };
    }

    /// <summary>Downloads the given assets of a catalog entry on first use, with the same logging and error text for every caller.</summary>
    private static async Task FetchMissingAssets(string displayName, IReadOnlyList<ModelAsset> missing, string id, CancellationToken cancel)
    {
        if (missing.Count == 0)
        {
            return;
        }
        string files = string.Join(", ", missing.Select(a => $"{a.Repo}/{a.RepoPath}"));
        HartsyLogs.Info($"{displayName}: fetching {missing.Count} file(s) on first use ({files}).");
        try
        {
            Dictionary<string, int> lastBucket = new();
            await ModelDownloader.DownloadAsync(missing, (asset, fraction) =>
            {
                int bucket = (int)(fraction * 4);
                if (bucket > lastBucket.GetValueOrDefault(asset.FileName, -1))
                {
                    lastBucket[asset.FileName] = bucket;
                    HartsyLogs.Debug($"Downloading '{asset.FileName}': {fraction * 100:0}%");
                }
            }, cancel);
            HartsyLogs.Info($"{displayName}: finished fetching {missing.Count} file(s).");
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            throw new SwarmReadableErrorException(
                $"HartsyInference: could not fetch {displayName} ({files}): {ex.Message}\n\n"
                + $"Place the file(s) under '{Path.Combine(RepoPaths.ModelsRoot(), missing[0].TargetSubdir)}' by hand, "
                + "or set HF_TOKEN in SwarmUI's environment if the repo is gated or private.");
        }
    }

    /// <summary>SeedVR2 over one still, with the engine's failure text kept readable (the HTTP API otherwise shows "Something went wrong").</summary>
    private async Task<(byte[] Rgb, int Width, int Height)> RestoreStill(string restoreModel, byte[] rgb, int width, int height,
        RestoreRequest knobs, IProgress<StepPreview> progress, CancellationToken cancel)
    {
        ModelSpec restoreSpec = await ResolveAuxModel(restoreModel, Modality.Restore, cancel);
        RestoreRequest restoreRequest = knobs with
        {
            Image = new EngineImage { Rgb = rgb, Width = width, Height = height },
        };
        try
        {
            await foreach (VideoFrame restored in _engine.Restore.RestoreAsync(restoreSpec, restoreRequest, progress, cancel))
            {
                rgb = restored.Rgb;
                width = restored.Width;
                height = restored.Height;
            }
        }
        catch (Exception ex) when (ex is not OperationCanceledException and not OutOfVramException and not OutOfHostMemoryException and not SwarmReadableErrorException)
        {
            throw new SwarmReadableErrorException($"HartsyInference: the SeedVR2 restore pass ({restoreModel}) failed: {ex.Message}");
        }
        return (rgb, width, height);
    }

    /// <summary>Runs core's SeedVR group over one still or a clip, in core's order: pre-downscale, the upscale, then the SeedVR2 restore.</summary>
    /// <remarks>Core's Upscale Method picks the pre-upscale. <c>pixel-*</c> leaves the resize to the engine's area resize, which is the SeedVR2
    /// contract. <c>model-*</c> and <c>real-esrgan-*</c> run Real-ESRGAN over each frame first. Core's latent and PiD methods have no engine path.
    /// Split Latent off restores the whole clip in one chunk, as core does; on, chunks use the Restore Clip Frames setting and core's overlap in
    /// latent frames becomes four pixel frames each.</remarks>
    private async Task<(List<byte[]> Frames, int Width, int Height)> RunSeedVr(SeedVrSettings settings, List<byte[]> frames, int width, int height,
        bool still, T2IParamInput input, IProgress<StepPreview> progress, CancellationToken cancel)
    {
        if (settings.Downscale < 1.0)
        {
            int downWidth = Math.Max(1, (int)Math.Round(width * settings.Downscale));
            int downHeight = Math.Max(1, (int)Math.Round(height * settings.Downscale));
            frames = [.. frames.Select(f => RgbToImage.ResizeHwcRgb(f, width, height, downWidth, downHeight))];
            width = downWidth;
            height = downHeight;
        }
        double scale = settings.Upscale / settings.Downscale;
        int targetWidth = width, targetHeight = height;
        if (Math.Abs(scale - 1.0) > 1e-6)
        {
            // Core snaps the upscaled size down to a multiple of 16 (SeedVR2's patch contract); the engine's area target follows it.
            targetWidth = Math.Max(16, (int)Math.Round(width * scale) / 16 * 16);
            targetHeight = Math.Max(16, (int)Math.Round(height * scale) / 16 * 16);
            string method = settings.UpscaleMethod.Trim().ToLowerInvariant();
            if (method.StartsWith("model-", StringComparison.Ordinal) || method.StartsWith("real-esrgan", StringComparison.Ordinal))
            {
                string model = ResolveUpscaleModel(method, scale);
                ModelSpec upscaleSpec = await ResolveAuxModel(model, Modality.Vision, cancel);
                // Every frame is read at the source size; the upscaled size is only known after the first result.
                int sourceWidth = width, sourceHeight = height;
                List<byte[]> upscaled = [];
                foreach (byte[] frame in frames)
                {
                    VisionResult result = await RunVision(upscaleSpec, new VisionRequest
                    {
                        Image = new EngineImage { Rgb = frame, Width = sourceWidth, Height = sourceHeight },
                        Mode = VisionMode.Upscale,
                        TargetWidth = targetWidth,
                        TargetHeight = targetHeight,
                    }, "SeedVR upscale", cancel);
                    EngineImage up = result.Image
                        ?? throw new SwarmReadableErrorException("HartsyInference: the SeedVR pre-upscale pass returned no image.");
                    upscaled.Add(up.Rgb);
                    width = up.Width;
                    height = up.Height;
                }
                frames = upscaled;
            }
            else if (!method.StartsWith("pixel-", StringComparison.Ordinal))
            {
                throw new SwarmReadableErrorException(
                    $"HartsyInference: SeedVR upscale method '{settings.UpscaleMethod}' has no engine path. Use a Pixel or Model method.");
            }
        }

        ModelSpec restoreSpec = await ResolveSeedVrSpec(settings, cancel);
        int chunkFrames = input.TryGet(HartsyInference.RestoreClipFramesParam, out int rcf) ? rcf : 5;
        RestoreRequest knobs = CoreSeedVrKnobs(input) with
        {
            TargetWidth = targetWidth,
            TargetHeight = targetHeight,
            Strength = settings.Strength,
            ColorTransfer = settings.ColorTransfer,
            Seed = settings.Seed,
        };
        if (!still)
        {
            knobs = knobs with
            {
                ClipFrames = settings.SplitLatent ? chunkFrames : frames.Count,
                Overlap = settings.SplitLatent ? settings.TemporalOverlap * 4 : 0,
            };
        }
        try
        {
            List<byte[]> restored = [];
            if (still)
            {
                knobs = knobs with { Image = new EngineImage { Rgb = frames[0], Width = width, Height = height } };
            }
            else
            {
                knobs = knobs with { Frames = [.. frames.Select(f => new ImageData { Rgb = f, Width = width, Height = height })] };
            }
            await foreach (VideoFrame restoredFrame in _engine.Restore.RestoreAsync(restoreSpec, knobs, progress, cancel))
            {
                restored.Add(restoredFrame.Rgb);
                width = restoredFrame.Width;
                height = restoredFrame.Height;
            }
            return (restored, width, height);
        }
        catch (Exception ex) when (ex is not OperationCanceledException and not OutOfVramException and not OutOfHostMemoryException and not SwarmReadableErrorException)
        {
            throw new SwarmReadableErrorException($"HartsyInference: the SeedVR2 pass ({settings.RestoreModelId}) failed: {ex.Message}");
        }
    }

    /// <summary>Refiner Upscale with no refiner model: enlarges the finished still by <paramref name="factor"/> in pixel space.</summary>
    /// <remarks>The Refiner Upscale Method picks the engine (<see cref="ResolveUpscaleModel"/>). Real-ESRGAN runs model passes then resizes down, while SeedVR2 treats the size as an area target.</remarks>
    private async Task<(byte[] Rgb, int Width, int Height)> UpscaleStill(T2IParamInput input, string model, double factor, byte[] rgb, int width, int height,
        IProgress<StepPreview> progress, CancellationToken cancel)
    {
        int targetWidth = Math.Max(1, (int)Math.Round(width * factor));
        int targetHeight = Math.Max(1, (int)Math.Round(height * factor));
        if (factor < 1.0)
        {
            return (RgbToImage.ResizeHwcRgb(rgb, width, height, targetWidth, targetHeight), targetWidth, targetHeight);
        }
        HartsyLogs.Debug($"Refiner upscale x{factor}: {width}x{height} to {targetWidth}x{targetHeight} via '{model}'.");
        if (model == SeedVr2UpscaleMethod)
        {
            string restoreModel = input.TryGet(HartsyInference.RestoreModelParam, out string picked) && !string.IsNullOrWhiteSpace(picked)
                ? picked
                : "seedvr2-3b";
            RestoreRequest knobs = BuildRestoreKnobs(input) with { TargetWidth = targetWidth, TargetHeight = targetHeight };
            return await RestoreStill(restoreModel, rgb, width, height, knobs, progress, cancel);
        }
        ModelSpec spec = await ResolveAuxModel(model, Modality.Vision, cancel);
        VisionResult result = await RunVision(spec, new VisionRequest
        {
            Image = new EngineImage { Rgb = rgb, Width = width, Height = height },
            Mode = VisionMode.Upscale,
            TargetWidth = targetWidth,
            TargetHeight = targetHeight,
        }, "Real-ESRGAN upscale", cancel);
        EngineImage up = result.Image
            ?? throw new SwarmReadableErrorException("HartsyInference: the Real-ESRGAN upscale pass returned no image.");
        return (up.Rgb, up.Width, up.Height);
    }

    /// <summary>Maps Comfy's Refiner Upscale Method onto the pass this backend runs.</summary>
    /// <remarks>Unset and <c>pixel-*</c> become Real-ESRGAN (x2plus up to 2x, x4plus above, since a model pass beats a resampler).
    /// <c>real-esrgan-*</c> and <c>seedvr2</c> are used as given. A <c>model-&lt;file&gt;</c> picks the nearest Real-ESRGAN variant by name,
    /// as Comfy's ESRGAN architectures are not loadable here. <c>latent-*</c> never reaches this: <see cref="ValidateImageFeatures"/> refuses it without a refiner model.</remarks>
    private static string ResolveUpscaleModel(string method, double factor)
    {
        string m = (method ?? "").Trim().ToLowerInvariant();
        if (m.Contains("seedvr"))
        {
            return SeedVr2UpscaleMethod;
        }
        if (m.StartsWith("real-esrgan-", StringComparison.Ordinal))
        {
            return m;
        }
        if (m.StartsWith("model-", StringComparison.Ordinal))
        {
            if (m.Contains("anime"))
            {
                return "real-esrgan-anime6b";
            }
            return m.Contains("x2") || m.Contains("2x") ? "real-esrgan-x2plus" : "real-esrgan-x4plus";
        }
        return factor <= 2.0 + 1e-6 ? "real-esrgan-x2plus" : "real-esrgan-x4plus";
    }

    /// <summary>The matte of the finished still from the catalog matter <paramref name="matter"/> (RMBG-1.4 unless the Remove Background Model parameter picked
    /// another). Only the alpha plane of the engine's result is used.</summary>
    /// <remarks>Needs engine 2.0.0-alpha.56 or newer; RMBG 3.0 needs the alpha.4xx builds that carry it.</remarks>
    private async Task<byte[]> RemoveBackground(byte[] rgb, int width, int height, string matter, CancellationToken cancel)
    {
        if (RemoveBackgroundMatters.ReleasesGeneratorFirst(matter))
        {
            // An 8B matter cannot sit beside the generator on a consumer card: evict the cached pipelines first, as the engine does for its own post step.
            _engine.FreeMemory();
        }
        ModelSpec spec = await ResolveAuxModel(matter, Modality.Vision, cancel);
        VisionResult result = await RunVision(spec, new VisionRequest
        {
            Image = new EngineImage { Rgb = rgb, Width = width, Height = height },
            Mode = VisionMode.BackgroundRemoval,
        }, "background removal", cancel);
        if (result.Image?.Alpha is not { } alpha || alpha.Length != width * height)
        {
            throw new SwarmReadableErrorException(
                "HartsyInference: background removal returned no alpha plane: the engine build predates 2.0.0-alpha.56.");
        }
        return alpha;
    }

    /// <summary>One Depth Pro 2 metric-depth pass on one image, for the HartsyInferenceMetricDepth route. Runs on this backend's engine, one job at a time with the generations.</summary>
    /// <remarks>Never downloads: the Depth Pro 2 weights are research-only (Apple Machine Learning Research Model License), so a missing file is an error that names <c>hartsy pull</c>, not a fetch.
    /// One image only: views and video are not offered here.</remarks>
    public async Task<VisionResult> RunMetricDepth(string modelId, byte[] rgb, int width, int height, double? focalPx, CancellationToken cancel)
    {
        if (_engine is null)
        {
            throw new SwarmReadableErrorException("HartsyInference: this backend is not initialised yet, so it cannot run Depth Pro 2.");
        }
        ModelSpec spec = ModelResolver.Resolve(modelId, null, Modality.Vision);
        if (spec.Catalog is not null)
        {
            IReadOnlyList<ModelAsset> missing = ModelDownloader.MissingAssets(spec.Catalog);
            if (missing.Count > 0)
            {
                throw new SwarmReadableErrorException(MetricDepthMaps.MissingWeightsMessage(modelId, missing.Count));
            }
        }
        await _genLock.WaitAsync(cancel);
        try
        {
            using var claim = ClaimDirectGeneration();
            return await RunVision(spec, new VisionRequest
            {
                Image = new EngineImage { Rgb = rgb, Width = width, Height = height },
                Mode = VisionMode.MetricDepth,
                FocalLengthPx = focalPx,
            }, "metric depth", cancel);
        }
        finally
        {
            _genLock.Release();
        }
    }

    /// <summary>One vision call with readable failure text. VRAM, host-memory and cancellation errors pass through so the retry, refusal and cancel paths still see them.</summary>
    private async Task<VisionResult> RunVision(ModelSpec spec, VisionRequest request, string label, CancellationToken cancel)
    {
        try
        {
            return await _engine.Vision.RunAsync(spec, request, cancel);
        }
        catch (Exception ex) when (ex is not OperationCanceledException and not OutOfVramException and not OutOfHostMemoryException and not SwarmReadableErrorException)
        {
            throw new SwarmReadableErrorException($"HartsyInference: the {label} pass failed: {ex.Message}");
        }
    }

    private static RestoreRequest CoreSeedVrKnobs(T2IParamInput input) => new()
    {
        Device = RestoreDevice(input, HartsyInference.SeedVrGpuParam),
        Vram = MapVramOverrides(input),
    };

    /// <summary>The restore knobs shared by the still and video paths (target size, strength, seed).</summary>
    private static RestoreRequest BuildRestoreKnobs(T2IParamInput input) => new()
    {
        TargetWidth = input.TryGet(HartsyInference.RestoreWidthParam, out int rw) ? rw : null,
        TargetHeight = input.TryGet(HartsyInference.RestoreHeightParam, out int rh) ? rh : null,
        Strength = input.TryGet(HartsyInference.RestoreStrengthParam, out double rst) ? (float)rst : null,
        Seed = input.Get(T2IParamTypes.Seed, -1L) is long seed and >= 0 ? (int)(seed & 0x7FFFFFFF) : null,
        Device = RestoreDevice(input, HartsyInference.RestoreGpuParam),
        // The generation's VRAM Mode reaches the restore too, so a low-VRAM choice streams the restore's weights as well.
        Vram = MapVramOverrides(input),
    };

    /// <summary>The device a SeedVR pass runs on, from the picker of the path that runs it; null for this backend's own GPU.</summary>
    private static string RestoreDevice(T2IParamInput input, T2IRegisteredParam<string> picker) =>
        input.TryGet(picker, out string gpu) && !string.IsNullOrWhiteSpace(gpu) && gpu != "main" ? gpu : null;

    /// <summary>Runs a video generation, collecting the streamed frames and muxing them into a container.</summary>
    private async Task<Image> GenerateVideo(ModelSpec spec, T2IParamInput input, IProgress<StepPreview> progress, CancellationToken cancel)
    {
        VideoRequest request = BuildVideoRequest(input);
        if (IsMovieRoll(input))
        {
            LogMovieRollSchedule(spec, input);
        }
        string format = input.Get(T2IParamTypes.VideoFormat, "h264-mp4");

        // Stream frames straight to ffmpeg when nothing needs the whole clip in memory (no boomerang, trim, restore or audio).
        // Families that cannot stream throw NotSupportedException, and those requests fall back to buffering.
        bool wantsBoomerang = input.Get(T2IParamTypes.VideoBoomerang, false);
        bool wantsTrim = input.Get(T2IParamTypes.TrimVideoStartFrames, 0) > 0 || input.Get(T2IParamTypes.TrimVideoEndFrames, 0) > 0;
        bool wantsRestore = SeedVrPass.IsActive(input)
            || (input.TryGet(HartsyInference.RestoreModelParam, out string restoreModelCheck) && !string.IsNullOrWhiteSpace(restoreModelCheck));
        if (input.TryGet(HartsyInference.EditEndParam, out double end))
        {
            if (wantsRestore || format != "h264-mp4")
            {
                throw new SwarmUserErrorException("Bernini range edits require H.264 MP4 and restore disabled.");
            }
            if (BerniniEdits.Run is null)
            {
                throw new SwarmUserErrorException("Update HartsyInference to 2.0.0-alpha.502 or later for video range editing.");
            }
            VideoClip edited = await BerniniEdits.Run(_engine.Video, spec, request, input.Get(HartsyInference.EditStartParam, 0d),
                end, input.Get(HartsyInference.PreserveEditAudioParam, true), progress, cancel);
            return new Image(edited.Data, MediaType.VideoMp4);
        }
        bool wantsAudio = input.Get(T2IParamTypes.VideoAudioInput) is not null || IsLongCatAvatar(input);
        // No generated soundtrack either: streaming has no AudioTrack, so one would be dropped. Core's HasJointAVLatents names those families.
        bool generatesAudio = input.Get(T2IParamTypes.Model)?.ModelClass?.CompatClass?.HasJointAVLatents == true;
        if (!wantsBoomerang && !wantsTrim && !wantsRestore && !wantsAudio && !generatesAudio)
        {
            try
            {
                return await GenerateVideoStreaming(spec, request, format, progress, cancel);
            }
            catch (NotSupportedException ex)
            {
                HartsyLogs.Debug($"Streaming generation not available ({ex.Message}); falling back to buffered.");
            }
        }

        VideoGenerationResult generated = await _engine.Video.GenerateAsync(spec, request, progress, cancel);
        int fps = generated.Fps ?? throw new InvalidOperationException("HartsyInference: the video result reports no frame rate, so it cannot be muxed.");
        List<byte[]> frames = [];
        int width = 0, height = 0;
        foreach (VideoFrame frame in generated.Frames)
        {
            frames.Add(frame.Rgb);
            width = frame.Width;
            height = frame.Height;
        }
        // The engine returns frames only for LongCat, so the driving speech is the soundtrack, cut to the clip.
        VideoOutputEncoder.AudioTrack audio = generated.Audio is null && IsLongCatAvatar(input)
            ? LongCatDrivingAudioTrack(input, frames.Count, generated.Fps ?? LongCatAvatarResolver.OutputFps)
            : ToAudioTrack(generated.Audio);
        if (frames.Count == 0)
        {
            throw new InvalidOperationException("HartsyInference: the video pipeline produced no frames.");
        }
        // Boomerang is applied by the engine (VideoRecipeUtils.ToVideoFrames, via VideoRequest.VideoBoomerang), so it is not applied again here.
        // Optional SeedVR2 restore pass: frames go straight to the restore service, with no container round-trip.
        if (SeedVrPass.IsActive(input))
        {
            // The resident T2V DiT and SeedVR2's VAE peak cannot share 24 GB.
            _engine.FreeMemory();
            (frames, width, height) = await RunSeedVr(SeedVrPass.Read(input, SeedVrPass.VariantFor), frames, width, height,
                still: false, input, progress, cancel);
        }
        else if (input.TryGet(HartsyInference.RestoreModelParam, out string restoreModel)
            && !string.IsNullOrWhiteSpace(restoreModel))
        {
            // The resident T2V DiT and SeedVR2's VAE peak cannot share 24 GB.
            _engine.FreeMemory();
            ModelSpec restoreSpec = await ResolveAuxModel(restoreModel, Modality.Restore, cancel);
            RestoreRequest restoreRequest = BuildRestoreKnobs(input) with
            {
                Frames = [.. frames.Select(f => new ImageData { Rgb = f, Width = width, Height = height })],
                ClipFrames = input.TryGet(HartsyInference.RestoreClipFramesParam, out int rcf) ? rcf : 5,
                Overlap = input.TryGet(HartsyInference.RestoreOverlapParam, out int rov) ? rov : 1,
            };
            List<byte[]> restoredFrames = [];
            await foreach (VideoFrame restoredFrame in _engine.Restore.RestoreAsync(restoreSpec, restoreRequest, progress, cancel))
            {
                restoredFrames.Add(restoredFrame.Rgb);
                width = restoredFrame.Width;
                height = restoredFrame.Height;
            }
            frames = restoredFrames;
        }
        if (audio is not null && !VideoOutputEncoder.FormatSupportsAudio(format))
        {
            HartsyLogs.Warning($"Video format '{format}' cannot carry audio, so the {audio.SampleRate} Hz track is dropped. Choose 'h264-mp4', 'h265-mp4', 'prores' or 'webm' to keep it.");
            audio = null;
        }
        return VideoOutputEncoder.Encode([.. frames], width, height, fps, format, cancel, audio);
    }

    /// <summary>The streaming path of <see cref="GenerateVideo"/>: pipes frames from <c>IVideoService.GenerateFramesAsync</c> into <see cref="VideoOutputEncoder.EncodeStreamingAsync"/> as they decode.</summary>
    /// <remarks>Peeks one frame for width/height, since the request's own size is snapped per family. Callers only reach this with no audio track, matching the GenerateVideo gate.</remarks>
    private async Task<Image> GenerateVideoStreaming(ModelSpec spec, VideoRequest request, string format, IProgress<StepPreview> progress, CancellationToken cancel)
    {
        // The stream carries no result object, so the frame rate comes from the planner, which resolves the family's rate when the request leaves it unset.
        int fps = (await _engine.VideoPlanning.PlanAsync(spec, request, cancel)).EffectiveSettings.Fps;
        IAsyncEnumerator<VideoFrame> frames = _engine.Video.GenerateFramesAsync(spec, request, progress, cancel).GetAsyncEnumerator(cancel);
        if (!await frames.MoveNextAsync())
        {
            await frames.DisposeAsync();
            throw new InvalidOperationException("HartsyInference: the video pipeline produced no frames.");
        }
        VideoFrame first = frames.Current;
        // RgbFramesFrom takes ownership of `frames`: its finally disposes it once the encoder drains or unwinds the stream.
        return await VideoOutputEncoder.EncodeStreamingAsync(
            RgbFramesFrom(first, frames), first.Width, first.Height, fps, format, cancel);
    }

    /// <summary>Yields <paramref name="first"/>'s RGB bytes, then the rest of <paramref name="remaining"/>: the peek-and-reprepend glue for <see cref="GenerateVideoStreaming"/>.</summary>
    private static async IAsyncEnumerable<byte[]> RgbFramesFrom(VideoFrame first, IAsyncEnumerator<VideoFrame> remaining)
    {
        try
        {
            yield return first.Rgb;
            while (await remaining.MoveNextAsync())
            {
                yield return remaining.Current.Rgb;
            }
        }
        finally
        {
            await remaining.DisposeAsync();
        }
    }

    /// <summary>True when the request's model is a LongCat-Video-Avatar DiT shard (1.5 or 1.6).</summary>
    private static bool IsLongCatAvatar(T2IParamInput input) =>
        LongCatAvatarResolver.IsAvatarDitFile(input.Get(T2IParamTypes.Model)?.RawFilePath);

    /// <summary>True when the request's model is a MovieRoll file.</summary>
    private static bool IsMovieRoll(T2IParamInput input) =>
        MovieRollResolver.IsMovieRollFile(input.Get(T2IParamTypes.Model)?.RawFilePath);

    /// <summary>The requested step count: the video group's, else the core one.</summary>
    private static int? RequestedVideoSteps(T2IParamInput input) =>
        NullableInt(input, T2IParamTypes.VideoSteps) ?? NullableInt(input, T2IParamTypes.Steps);

    /// <summary>The requested CFG scale: the video group's, else the core one.</summary>
    private static double? RequestedVideoCfg(T2IParamInput input) =>
        input.TryGet(T2IParamTypes.VideoCFG, out double videoCfg) ? videoCfg
            : input.TryGet(T2IParamTypes.CFGScale, out double baseCfg) ? baseCfg : null;

    /// <summary>The request's steps and CFG parameters beside the schedule the engine's descriptor declares for MovieRoll.</summary>
    private static MovieRollResolver.Schedule MovieRollSchedule(T2IParamInput input, VideoModelDescriptor descriptor)
    {
        static MovieRollResolver.ScheduleSetting Setting(T2IParamType param, bool isCfg, double? requested) =>
            new(param.Name, isCfg, requested, SwarmDefaultOf(param));
        double? Cfg(T2IRegisteredParam<double> param) => input.TryGet(param, out double value) ? value : null;
        return new(descriptor.Defaults.Steps, descriptor.Defaults.CfgScale,
        [
            Setting(T2IParamTypes.Steps.Type, isCfg: false, NullableInt(input, T2IParamTypes.Steps)),
            Setting(T2IParamTypes.CFGScale.Type, isCfg: true, Cfg(T2IParamTypes.CFGScale)),
            Setting(T2IParamTypes.VideoSteps.Type, isCfg: false, NullableInt(input, T2IParamTypes.VideoSteps)),
            Setting(T2IParamTypes.VideoCFG.Type, isCfg: true, Cfg(T2IParamTypes.VideoCFG)),
        ]);
    }

    /// <summary>Says in the log when the model's schedule replaces SwarmUI's default steps or CFG. The validator has refused any other value.</summary>
    private static void LogMovieRollSchedule(ModelSpec spec, T2IParamInput input)
    {
        if (ModelSupport.DescribeSpec(spec) is VideoModelDescriptor descriptor
            && MovieRollResolver.FixedScheduleNote(MovieRollSchedule(input, descriptor)) is string note)
        {
            HartsyLogs.Info(note);
        }
    }

    /// <summary>The driving speech, decoded and cut to the clip's length, as the mux track of a LongCat avatar video.</summary>
    private static VideoOutputEncoder.AudioTrack LongCatDrivingAudioTrack(T2IParamInput input, int frameCount, int fps)
    {
        VideoOutputEncoder.AudioTrack full = ToAudioTrack(AudioClipCodec.DecodeNative(ToAudioClip(input.Get(HartsyInference.VideoAudioReferenceParam))));
        if (full is null || fps <= 0)
        {
            return full;
        }
        int samples = (int)Math.Min(full.Left.Length, (long)frameCount * full.SampleRate / fps);
        return new VideoOutputEncoder.AudioTrack
        {
            Left = full.Left[..samples],
            Right = full.Right is null ? null : full.Right[..samples],
            SampleRate = full.SampleRate,
        };
    }

    /// <summary>Adapts the Engine's planar <see cref="AudioBuffer"/> onto the encoder's stereo mux track.</summary>
    private static VideoOutputEncoder.AudioTrack ToAudioTrack(AudioBuffer audio)
    {
        if (audio is null || audio.IsEmpty)
        {
            return null;
        }
        (float[] left, float[] right) = audio.ToStereo();
        return new VideoOutputEncoder.AudioTrack { Left = left, Right = right, SampleRate = audio.SampleRate };
    }

    /// <summary>Runs a music generation. The Engine returns an encoded WAV, carried as an <see cref="Image"/> keyed by <see cref="MediaType.AudioWav"/>.</summary>
    private async Task<Image> GenerateMusic(ModelSpec spec, T2IParamInput input, IProgress<StepPreview> progress, CancellationToken cancel)
    {
        MusicRequest request = LimitMusicDuration(BuildMusicRequest(input), spec, input);
        AudioResult result = await _engine.Music.GenerateAsync(spec, request, progress, cancel);
        HartsyLogs.Verbose($"Music: {result.DurationSeconds:0.0}s @ {result.SampleRate} Hz ({result.Format}).");
        foreach (KeyValuePair<string, string> meta in result.Meta)
        {
            input.ExtraMeta[$"hartsy_{meta.Key}"] = meta.Value;
        }
        return new Image(result.Data, MediaType.AudioWav);
    }

    /// <summary>Caps the music length at what the model renders, so a slider value past the limit is shortened instead of refused by the engine.</summary>
    /// <remarks>The Generate tab shows nothing for a status frame (core reads <c>gen_progress</c> only for its percent and preview) and a finished take has no toast.
    /// The note therefore goes to the log and to the <c>parser_warnings</c> metadata entry, which the metadata panel draws as its own red row.
    /// It is set before the take is returned, because the metadata is captured as the output is taken.</remarks>
    private static MusicRequest LimitMusicDuration(MusicRequest request, ModelSpec spec, T2IParamInput input)
    {
        bool aceStepV1 = spec.Variant == ModelClassRegistrations.AceStepV1ClassId;
        MusicDurationLimit.Result limited = MusicDurationLimit.Apply(spec.Requested, spec.Catalog?.DisplayName ?? spec.Requested, request.Duration, aceStepV1);
        if (limited.Note.Length > 0)
        {
            HartsyLogs.Warning(limited.Note);
            MusicDurationLimit.AddWarning(input.ExtraMeta, limited.Note);
        }
        return request with { Duration = limited.Seconds };
    }

    /// <summary>Bridges the Engine's <see cref="StepPreview"/> ticks onto Swarm's <c>takeOutput</c> progress contract, and logs a progress bar at each 5% step.</summary>
    /// <remarks>Each tick sends a <c>{batch_index, overall_percent, current_percent}</c> JObject, or the richer preview JObject when the Engine supplied pixels.</remarks>
    private IProgress<StepPreview> BuildProgressBridge(string batchId, Action<object> takeOutput)
    {
        PreviewEncoder previewEncoder = new(Settings?.Previews ?? true);
        int lastLoggedThreshold = -1;
        return new InlineProgress<StepPreview>(p =>
        {
            double overall = p.TotalSteps > 0 ? Math.Clamp((double)p.Step / p.TotalSteps, 0.0, 1.0) : 0.0;
            int threshold = (int)(overall * 20); // 0..20 buckets of 5%
            if (threshold != lastLoggedThreshold)
            {
                lastLoggedThreshold = threshold;
                HartsyLogs.Verbose($"Progress batch='{batchId}' {RenderProgressBar(overall)} step {p.Step}/{p.TotalSteps}");
            }
            JObject previewObj = previewEncoder.TryEncode(p, batchId, overall);
            // Send the preview JObject when one was encoded (preview and percent in one message, as Comfy does), else just the percent.
            takeOutput(previewObj ?? new JObject
            {
                ["batch_index"] = batchId,
                ["overall_percent"] = overall,
                ["current_percent"] = overall,
            });
        });
    }

    /// <summary>An <see cref="IProgress{T}"/> that runs on the reporting thread. <see cref="Progress{T}"/> would reorder or drop sampler ticks.</summary>
    private sealed class InlineProgress<T>(Action<T> handler) : IProgress<T>
    {
        private readonly Action<T> _handler = handler;

        public void Report(T value) => _handler(value);
    }

    /// <summary>Renders a text progress bar for log lines, such as <c>[████████░░░░░░░░░░░░] 40.0%</c>, 20 cells wide so each cell is 5%.</summary>
    private static string RenderProgressBar(double fraction, int width = 20)
    {
        fraction = Math.Clamp(fraction, 0.0, 1.0);
        int filled = (int)Math.Round(fraction * width);
        if (filled > width)
        {
            filled = width;
        }
        return $"[{new string('█', filled)}{new string('░', width - filled)}] {fraction * 100:F1}%";
    }

    // ─────────────────────────────── 4. Request mapping ───────────────────────────────
    //
    // T2IParamTypes values are read only in this section. Each mapper produces one Engine request record; anything the flat
    // contract does not name rides in Extra under a documented key. Params we cannot express are refused in IsValidForThisBackend.

    /// <summary>Maps the Swarm request onto the Engine's <see cref="ImageRequest"/>.</summary>
    private ImageRequest BuildImageRequest(T2IParamInput input, ModelSupport.Family family)
    {
        string prompt = input.Get(T2IParamTypes.Prompt) ?? "";
        if (family.Id == "ideogram4" && input.Get(HartsyInference.Ideogram4MagicPromptParam, false))
        {
            // Ideogram 4 is trained on structured JSON captions; the expander rewrites a plain prompt through a
            // running LLM backend. Opt-in, and a no-op that returns the prompt unchanged when unavailable.
            prompt = Ideogram4MagicPrompt.Expand(
                prompt,
                input.Get(T2IParamTypes.Width, DefaultImageSize),
                input.Get(T2IParamTypes.Height, DefaultImageSize),
                input.Get(HartsyInference.Ideogram4MagicPromptModelParam, ""),
                input.SourceSession,
                msg => HartsyLogs.Verbose($"[Ideogram4] {msg}"));
        }
        Image initImage = input.Get(T2IParamTypes.InitImage);
        Image maskImage = input.Get(T2IParamTypes.MaskImage);
        // For reference-edit recipes, prompt images are the references: the Init Image comes first, then the prompt images in prompt order.
        bool refEditFamily = (ModelSupport.SupportedFeatures(input.Get(T2IParamTypes.Model)) & ImageFeatures.RefEdit) != 0;
        IReadOnlyList<ControlNetConditioning> controlNets = BuildControlNets(input, out List<(int Index, string UnionType)> unionTypes);
        // Open Vision Banana reads the Init Image only as a reference: engines before HartsyInference#1508 drop one sent under 'auto'.
        bool ovb = ModelSupport.IsOvb(input.Get(T2IParamTypes.Model));
        bool dreamLite = family.Id == ModelClassRegistrations.DreamLite2CompatClassId;
        if (ovb || dreamLite)
        {
            ApplyRecipeSchedule(input, family);
        }
        string scheduler = input.Get(ComfyUIBackendExtension.SchedulerParam, null);
        string initMode = OvbResolver.InitImageMode(ovb, input.Get(HartsyInference.InitImageModeParam, "auto"));
        long seed = input.Get(T2IParamTypes.Seed, -1L);
        VramOverrides vram = MapVramOverrides(input);
        ImageRequest request = new ImageRequest
        {
            Prompt = prompt,
            NegativePrompt = input.Get(T2IParamTypes.NegativePrompt),
            Width = NullableInt(input, T2IParamTypes.Width),
            Height = NullableInt(input, T2IParamTypes.Height),
            Steps = NullableInt(input, T2IParamTypes.Steps),
            // Core's toggle; the Engine also reads it, to gate Krea 2's joint-attention prompt-weight patch.
            ModelSpecificEnhancements = input.Get(T2IParamTypes.ModelSpecificEnhancements, true),
            CfgScale = input.TryGet(T2IParamTypes.CFGScale, out double cfg) ? (float)cfg : null,
            CfgRescale = input.TryGet(HartsyInference.CfgRescaleParam, out double cfgRescale) ? (float)cfgRescale : null,
            // Comfy's TCFG param (same paper, arXiv 2503.18137, same boolean). ValidateComfyOnlyParams passes it because "usetcfg" is in HonoredComfyParams.
            Tcfg = input.TryGet(ComfyUIBackendExtension.UseTCFG, out bool tcfg) ? tcfg : null,
            SeamlessTiling = input.TryGet(T2IParamTypes.SeamlessTileable, out string seamless) ? seamless : null,
            // OVB folds a seed past 32 bits the way its task path must, so one seed paints one picture on either path.
            Seed = ovb ? OvbResolver.FoldSeed(seed) : seed,
            ClipSkip = NullableInt(input, T2IParamTypes.ClipStopAtLayer),
            // Comfy's Sampler and Scheduler are two orthogonal selections; the Engine combines them (dpmpp_2m + karras gives dpmpp_2m_karras).
            // ValidateSamplingChoice refuses unsupported values before generation, so the request can route to Comfy.
            Sampler = input.Get(ComfyUIBackendExtension.SamplerParam, null),
            // Swarm's identity schedule is implicit for DreamLite2's fixed Euler solver.
            Scheduler = dreamLite && string.Equals(scheduler, "normal", StringComparison.OrdinalIgnoreCase) ? null : scheduler,
            SigmaShift = input.TryGet(T2IParamTypes.SigmaShift, out double shift) ? shift : null,
            EndStepsEarly = input.TryGet(T2IParamTypes.EndStepsEarly, out double endEarly) ? endEarly : null,
            InstructPix2PixCfg = input.TryGet(T2IParamTypes.IP2PCFG2, out double ip2p) ? ip2p : null,
            Batch = 1, // Swarm drives batching itself: one Generate call per image
            Components = BuildComponents(input),
            Loras = BuildLoras(input),
            ControlNets = controlNets,
            IpAdapter = refEditFamily ? null : BuildIpAdapter(input),
            ReferenceImages = refEditFamily ? BuildReferenceImages(input) : null,
            Refiner = BuildRefiner(input),
            Img2Img = initImage is null ? null : new Img2Img
            {
                InitImage = ToEngineImage(initImage),
                Creativity = input.Get(T2IParamTypes.InitImageCreativity, 0.6),
                Mode = initMode switch
                {
                    "denoise" => Img2ImgMode.Denoise,
                    "reference" => Img2ImgMode.Reference,
                    _ => Img2ImgMode.Auto,
                },
            },
            Inpaint = maskImage is null ? null : new Inpaint
            {
                Mask = ToEngineImage(maskImage),
                Grow = input.Get(T2IParamTypes.MaskGrow, 0),
                Blur = input.Get(T2IParamTypes.MaskBlur, 0),
                ShrinkGrow = input.Get(T2IParamTypes.MaskShrinkGrow, 0),
                // Shrink Grow is a toggle: on at 0 crops tight to the mask, which ShrinkGrow alone cannot say.
                CropToMask = input.TryGet(T2IParamTypes.MaskShrinkGrow, out int _),
                RecompositeMask = input.Get(T2IParamTypes.InitImageRecompositeMask, true),
            },
            MaskCompositeUnthresholded = input.Get(T2IParamTypes.MaskCompositeUnthresholded, false),
            Regional = BuildRegional(input, prompt),
            VariationSeed = BuildVariationSeed(input),
            Extra = BuildImageExtra(input, family, initImage, unionTypes),
            Vram = vram,
            Memory = BackendMemory.ImageRetention(_vramPolicy, vram),
        };
        return request;
    }

    /// <summary>Per-request swappable-component overrides (VAE + the text encoders the user picked).</summary>
    private static ComponentOverrides BuildComponents(T2IParamInput input)
    {
        ComponentOverrides overrides = new()
        {
            Vae = ModelPath(input.Get(T2IParamTypes.VAE)),
            T5Xxl = ModelPath(input.Get(T2IParamTypes.T5XXLModel)),
            ClipL = ModelPath(input.Get(T2IParamTypes.ClipLModel)),
            ClipG = ModelPath(input.Get(T2IParamTypes.ClipGModel)),
            ClipVision = ModelPath(input.Get(T2IParamTypes.ClipVisionModel)),
            Qwen = ModelPath(input.Get(T2IParamTypes.QwenModel)),
            Llama = ModelPath(input.Get(T2IParamTypes.LLaMAModel)),
            Gemma = ModelPath(input.Get(T2IParamTypes.GemmaModel)),
            Ling = ModelPath(input.Get(T2IParamTypes.LingModel)),
        };
        bool any = overrides.Vae is not null || overrides.T5Xxl is not null || overrides.ClipL is not null
            || overrides.ClipG is not null || overrides.ClipVision is not null || overrides.Qwen is not null
            || overrides.Llama is not null || overrides.Gemma is not null || overrides.Ling is not null;
        return any ? overrides : null;
    }

    /// <summary>Turns the Reference Adapter pick into the file the Engine loads. Blank stays blank, which is the released adapter the Engine fetches itself.</summary>
    private static string ResolveAnimaReferenceAdapter(string name)
    {
        if (string.IsNullOrWhiteSpace(name) || name == "(Released Adapter)")
        {
            return "";
        }
        Program.T2IModelSets.TryGetValue("LoRA", out T2IModelHandler loraHandler);
        string path = loraHandler?.GetModel(name)?.RawFilePath;
        if (path is null)
        {
            throw new SwarmUserErrorException($"HartsyInference: Reference Adapter '{name}' was not found in the LoRA model folder.");
        }
        return path;
    }

    /// <summary>Maps the Loras, LoraWeights, LoraTencWeights and LoraSectionConfinement lists onto the Engine's <see cref="LoraStack"/>.</summary>
    private static LoraStack BuildLoras(T2IParamInput input)
    {
        if (!input.TryGet(T2IParamTypes.Loras, out List<string> names) || names is null || names.Count == 0)
        {
            return null;
        }
        input.TryGet(T2IParamTypes.LoraWeights, out List<string> weights);
        input.TryGet(T2IParamTypes.LoraTencWeights, out List<string> tencWeights);
        input.TryGet(T2IParamTypes.LoraSectionConfinement, out List<string> confinements);
        Program.T2IModelSets.TryGetValue("LoRA", out T2IModelHandler loraHandler);
        List<LoraEntry> entries = new(names.Count);
        for (int i = 0; i < names.Count; i++)
        {
            string name = names[i];
            if (string.IsNullOrWhiteSpace(name))
            {
                continue;
            }
            T2IModel loraModel = loraHandler?.GetModel(name);
            string path = loraModel?.RawFilePath;
            if (path is null)
            {
                throw new SwarmUserErrorException($"HartsyInference: LoRA '{name}' was not found in the LoRA model folder.");
            }
            entries.Add(new LoraEntry
            {
                Model = path,
                Weight = ParseAt(weights, i, 1.0),
                TextEncoderWeight = tencWeights is not null && i < tencWeights.Count ? ParseAt(tencWeights, i, 1.0) : null,
                SectionConfinement = confinements is not null && i < confinements.Count && !string.IsNullOrWhiteSpace(confinements[i])
                    ? confinements[i]
                    : null,
            });
        }
        return entries.Count == 0 ? null : new LoraStack { Entries = entries };
    }

    // Eligibility and execution must consult the same slots, without processing any pixels during routing.
    private static IEnumerable<(T2IParamTypes.ControlNetParamHolder Holder, T2IModel Model, Image Hint, EngineControlNetMode Mode, bool RawMap)>
        ControlSlots(T2IParamInput input)
    {
        T2IParamTypes.ControlNetParamHolder[] holders = T2IParamTypes.Controlnets;
        if (holders is null)
        {
            yield break;
        }
        for (int slot = 0; slot < holders.Length; slot++)
        {
            T2IParamTypes.ControlNetParamHolder holder = holders[slot];
            if (holder?.Model is null)
            {
                continue;
            }
            T2IModel cnModel = input.Get(holder.Model);
            if (cnModel is null)
            {
                continue;
            }
            Image hint = input.Get(holder.Image) ?? input.Get(T2IParamTypes.InitImage);
            (EngineControlNetMode mode, bool rawMap) = ControlNetPreprocessing.Resolve(
                SlotParam(input, ComfyUIBackendExtension.ControlNetUnionTypeParams, slot),
                SlotParam(input, ComfyUIBackendExtension.ControlNetPreprocessorParams, slot),
                cnModel.RawFilePath);
            yield return (holder, cnModel, hint, mode, rawMap);
        }
    }

    /// <summary>Maps Swarm's ControlNet slots onto the Engine's conditioning list, running the matching annotator over each hint image first.</summary>
    /// <remarks>Annotation stays host-side: the Engine expects preprocessed hints, and the annotators consume SwarmUI images and fetch weights through Swarm.</remarks>
    private IReadOnlyList<ControlNetConditioning> BuildControlNets(T2IParamInput input, out List<(int Index, string UnionType)> unionTypes)
    {
        unionTypes = [];
        List<ControlNetConditioning> layers = [];
        foreach (var (holder, cnModel, hint, mode, rawMap) in ControlSlots(input))
        {
            if (hint is null)
            {
                throw new SwarmUserErrorException(
                    $"HartsyInference: ControlNet '{cnModel.Name}' has no control image. Set the ControlNet Image (or an Init Image).");
            }
            EngineImage annotated;
            if (rawMap)
            {
                AddLoadStatus($"ControlNet '{cnModel.Name}' → {mode}, control image used as it is (preprocessor None).");
                annotated = ControlNetPreprocessing.PassThrough(hint);
            }
            else
            {
                AddLoadStatus($"ControlNet '{cnModel.Name}' → {mode} preprocessing.");
                annotated = ControlNetPreprocessing.Preprocess(
                    mode, hint,
                    input.Get(T2IParamTypes.Width, DefaultImageSize), input.Get(T2IParamTypes.Height, DefaultImageSize),
                    PreprocessBackend, msg => AddLoadStatus(msg));
            }
            // Keyed by the EMITTED slot index (the engine indexes request.ControlNets positionally); a skipped
            // holder must not shift the pairing. Only union checkpoints consult it engine-side.
            unionTypes.Add((layers.Count, UnionTypeString(mode)));
            layers.Add(new ControlNetConditioning
            {
                Model = cnModel.RawFilePath,
                Image = annotated,
                Strength = input.Get(holder.Strength, 1.0),
                Start = input.Get(holder.Start, 0.0),
                End = input.Get(holder.End, 1.0),
            });
        }
        return layers.Count == 0 ? null : layers;
    }

    /// <summary>The value the request sets for one ControlNet slot's ComfyUI-registered parameter (Preprocessor or Union Type), or null when it is not set.</summary>
    private static string SlotParam(T2IParamInput input, T2IRegisteredParam<string>[] parameters, int slot)
    {
        if (parameters is null || slot >= parameters.Length || parameters[slot] is null)
        {
            return null;
        }
        return input.TryGet(parameters[slot], out string value) && !string.IsNullOrWhiteSpace(value) ? value : null;
    }

    /// <summary>The engine's union-control token for a detected preprocessing mode. Each must be one that <c>ControlNetResolver.ResolveUnionType</c> recognizes.</summary>
    private static string UnionTypeString(EngineControlNetMode mode) => mode switch
    {
        EngineControlNetMode.Depth => "depth",
        EngineControlNetMode.OpenPose => "openpose",
        EngineControlNetMode.Scribble => "softedge",
        EngineControlNetMode.SoftEdge => "softedge",
        EngineControlNetMode.Normal => "normal",
        EngineControlNetMode.Segmentation => "segment",
        EngineControlNetMode.Tile => "tile",
        EngineControlNetMode.Inpaint => "repaint",
        // Canny + LineArt both drive the thin-line head.
        _ => "canny",
    };

    /// <summary>Maps the image-prompt inputs onto the Engine's IP-Adapter conditioning. The adapter model rides in Extra under <c>ipadapter.model</c>.</summary>
    private static IpAdapter BuildIpAdapter(T2IParamInput input)
    {
        if (!input.TryGet(T2IParamTypes.PromptImages, out List<Image> promptImages) || promptImages is null || promptImages.Count == 0)
        {
            return null;
        }
        return new IpAdapter
        {
            PromptImages = [.. promptImages.Select(ToEngineImage)],
            Grouping = input.Get(T2IParamTypes.SmartImagePromptResizing, false),
            FaceIdV2Weight = input.TryGet(HartsyInference.FaceIdV2WeightParam, out double faceId) ? faceId : null,
        };
    }

    /// <summary>Maps the refiner group onto the Engine's second-pass config.</summary>
    private static Refiner BuildRefiner(T2IParamInput input)
    {
        T2IModel refinerModel = input.Get(T2IParamTypes.RefinerModel);
        if (refinerModel is null)
        {
            return null;
        }
        return new Refiner
        {
            Model = refinerModel.RawFilePath,
            // Swarm knows every model's family from its compat class, so any model can act as a refiner. The engine's header sniff covers only classic architectures.
            FamilyId = ModelSupport.Resolve(refinerModel.ModelClass?.CompatClass?.ID)?.Id,
            Vae = ModelPath(input.Get(T2IParamTypes.RefinerVAE)),
            Method = input.Get(T2IParamTypes.RefinerMethod, null),
            Control = input.TryGet(T2IParamTypes.RefinerControl, out double control) ? control : null,
            Steps = NullableInt(input, T2IParamTypes.RefinerSteps),
            CfgScale = input.TryGet(T2IParamTypes.RefinerCFGScale, out double refinerCfg) ? refinerCfg : null,
            Upscale = input.TryGet(T2IParamTypes.RefinerUpscale, out double upscale) && upscale > 1e-6 ? upscale : null,
        };
    }

    /// <summary>Regional prompting: the Engine parses the raw prompt as the plan, plus mask and per-segment overrides.</summary>
    private static Regional BuildRegional(T2IParamInput input, string prompt)
    {
        if (!HasRegionalSyntax(prompt) && !HasRegionalSyntax(input.Get(T2IParamTypes.NegativePrompt)))
        {
            return null;
        }
        return new Regional
        {
            Plan = prompt,
            SortOrder = input.Get(T2IParamTypes.SegmentSortOrder, null),
            // Same fallbacks as core's Comfy path: these params are absent (not 0) when their toggle is off.
            MaskGrow = input.Get(T2IParamTypes.SegmentMaskGrow, 16),
            MaskBlur = input.Get(T2IParamTypes.SegmentMaskBlur, 10),
            // Exact so a toggled-on 0 crops tight, as in core; absent means core's default of 16.
            MaskOversize = input.Get(T2IParamTypes.SegmentMaskOversize, 16),
            ExactMaskOversize = true,
            Steps = NullableInt(input, T2IParamTypes.SegmentSteps),
            CfgScale = input.TryGet(T2IParamTypes.SegmentCFGScale, out double segCfg) ? segCfg : null,
        };
    }

    /// <summary>True when the text carries Swarm's regional / segment prompt syntax.</summary>
    private static bool HasRegionalSyntax(string text) =>
        !string.IsNullOrEmpty(text)
        && (text.Contains("<region:", StringComparison.OrdinalIgnoreCase)
            || text.Contains("<segment:", StringComparison.OrdinalIgnoreCase));

    /// <summary>Variation-seed blending; null unless a non-zero strength AND a seed were both supplied.</summary>
    private static VariationSeed BuildVariationSeed(T2IParamInput input)
    {
        if (!input.TryGet(T2IParamTypes.VariationSeedStrength, out double strength) || strength <= 0)
        {
            return null;
        }
        if (!input.TryGet(T2IParamTypes.VariationSeed, out long varSeed))
        {
            return null;
        }
        return new VariationSeed { Seed = varSeed, Strength = strength };
    }

    /// <summary>Everything the Engine's flat image contract does not name: its documented Extra keys plus this extension's custom params.</summary>
    private IReadOnlyDictionary<string, object> BuildImageExtra(T2IParamInput input, ModelSupport.Family family, Image initImage,
        List<(int Index, string UnionType)> controlNetUnionTypes)
    {
        Dictionary<string, object> extra = new(StringComparer.Ordinal);
        // Engine-documented keys (Features/HartsyInference.Engine.Features.RequestExtras.cs).
        if (T2IParamTypes.TryGetType("useipadapter", out T2IParamType ipaType, input)
            && input.TryGetRaw(ipaType, out object ipaRaw)
            && ipaRaw is string ipaModel && !string.IsNullOrWhiteSpace(ipaModel) && ipaModel != "None")
        {
            extra[EngineExtras.IpAdapterModel] = ipaModel;
        }
        if (input.Get(T2IParamTypes.ClipVisionModel) is T2IModel clipVision)
        {
            extra[EngineExtras.IpAdapterClipVision] = clipVision.RawFilePath;
        }
        // IP-Adapter scheduling/weighting: forward Comfy's own params (we don't re-register them).
        if (input.TryGet(ComfyUIBackendExtension.IPAdapterWeight, out double ipaWeight))
        {
            extra[EngineExtras.IpAdapterWeight] = ipaWeight;
        }
        if (input.TryGet(ComfyUIBackendExtension.IPAdapterStart, out double ipaStart))
        {
            extra[EngineExtras.IpAdapterStart] = ipaStart;
        }
        if (input.TryGet(ComfyUIBackendExtension.IPAdapterEnd, out double ipaEnd))
        {
            extra[EngineExtras.IpAdapterEnd] = ipaEnd;
        }
        if (input.TryGet(ComfyUIBackendExtension.IPAdapterWeightType, out string ipaWeightType)
            && !string.IsNullOrWhiteSpace(ipaWeightType))
        {
            // Comfy live-appends "name///name (New)" variants; the engine wants the bare name and safely
            // falls back to "standard" for anything it doesn't recognize.
            int marker = ipaWeightType.IndexOf("///", StringComparison.Ordinal);
            extra[EngineExtras.IpAdapterWeightType] = marker < 0 ? ipaWeightType : ipaWeightType[..marker];
        }
        foreach ((int index, string unionType) in controlNetUnionTypes)
        {
            extra[EngineExtras.ControlNetUnionTypePrefix + index.ToString(CultureInfo.InvariantCulture)] = unionType;
        }
        // FLUX.1 Redux: Comfy's style-model params map onto the engine's redux.* keys. The model rides by name, resolved from the style_models folders.
        if (input.TryGet(ComfyUIBackendExtension.UseStyleModel, out string styleModel)
            && !string.IsNullOrWhiteSpace(styleModel) && styleModel != "None")
        {
            extra[EngineExtras.ReduxStyleModel] = styleModel;
            if (input.TryGet(ComfyUIBackendExtension.StyleModelMultiplyStrength, out double reduxMultiply))
            {
                extra[EngineExtras.ReduxMultiply] = reduxMultiply;
            }
            if (input.TryGet(ComfyUIBackendExtension.StyleModelMergeStrength, out double reduxMerge))
            {
                extra[EngineExtras.ReduxMerge] = reduxMerge;
            }
            if (input.TryGet(ComfyUIBackendExtension.StyleModelApplyStart, out double reduxApplyStart))
            {
                extra[EngineExtras.ReduxApplyStart] = reduxApplyStart;
            }
        }
        // Extension-registered custom params.
        if (input.TryGet(HartsyInference.Ideogram4MagicPromptParam, out bool magic))
        {
            extra["hartsy.ideogram4_magic_prompt"] = magic;
        }
        if (input.TryGet(HartsyInference.Ideogram4MagicPromptModelParam, out string magicModel) && !string.IsNullOrWhiteSpace(magicModel))
        {
            extra["hartsy.ideogram4_magic_prompt_model"] = magicModel;
        }
        // Iris-Z task params ride the engine's irisz.* Extra keys (HartsyInference.Engine.Features.RequestExtras, engine alpha.425+).
        // Literal keys: the engine ignores them for every other model, and an older engine simply never reads them.
        if (input.TryGet(HartsyInference.IrisZTaskParam, out string irisTask) && irisTask != "auto")
        {
            extra[IrisZTaskKey] = irisTask;
        }
        if (input.TryGet(HartsyInference.IrisZDepthFormatParam, out string irisDepthFormat))
        {
            extra["irisz.depth_format"] = irisDepthFormat;
        }
        if (input.TryGet(HartsyInference.IrisZInputDepthFormatParam, out string irisInputFormat))
        {
            extra["irisz.input_depth_format"] = irisInputFormat;
        }
        if (input.TryGet(HartsyInference.IrisZResolutionParam, out string irisResolution) && int.TryParse(irisResolution, out int irisSide))
        {
            extra["irisz.resolution"] = irisSide;
        }
        if (input.TryGet(HartsyInference.IrisZDepthSeedsParam, out int irisSeeds))
        {
            extra["irisz.depth_seeds"] = irisSeeds;
        }
        // FLUX.1 Canny/Depth are plain Flux.1 checkpoints with a wider x_embedder, so there is no ControlNet slot to key preprocessing off.
        // The engine only learns the variant after loading weights, so a filename heuristic on the main model stands in, as in
        // ControlNetPreprocessing.DetectMode. A wrong guess fails with FluxPipeline's own error, not silent corruption. Fill is not matched: it uses Img2Img + Inpaint.
        if (family.Id == "flux1" && initImage is not null)
        {
            string modelPath = input.Get(T2IParamTypes.Model)?.RawFilePath ?? "";
            string modelName = System.IO.Path.GetFileNameWithoutExtension(modelPath).ToLowerInvariant();
            EngineControlNetMode? toolsMode = ControlNetPreprocessing.FluxToolsMode(modelName);
            if (toolsMode is not null)
            {
                AddLoadStatus($"FLUX.1 Tools checkpoint detected ('{modelName}') → {toolsMode} preprocessing.");
                EngineImage annotated = ControlNetPreprocessing.Preprocess(
                    toolsMode.Value, initImage,
                    input.Get(T2IParamTypes.Width, DefaultImageSize), input.Get(T2IParamTypes.Height, DefaultImageSize),
                    PreprocessBackend, msg => AddLoadStatus(msg));
                extra[EngineExtras.FluxToolsControlImage] = annotated;
            }
        }
        AddReferenceExtras(input, family, initImage, extra);
        return extra;
    }

    /// <summary>Forwards the reference options the user toggled on, for the families that read them. Sent only where the reference path
    /// runs (a prompt image, or the init image used as the reference): the engine turns that path on for any reference option, even with no image to read.</summary>
    private static void AddReferenceExtras(T2IParamInput input, ModelSupport.Family family, Image initImage, Dictionary<string, object> extra)
    {
        bool anima = family?.Id == "anima";
        bool moss = family?.Id == "moss-image";
        if (!anima && !moss)
        {
            return;
        }
        bool hasPromptImages = input.TryGet(T2IParamTypes.PromptImages, out List<Image> promptImages) && promptImages is { Count: > 0 };
        bool initAsReference = initImage is not null && input.Get(HartsyInference.InitImageModeParam, "auto") == "reference";
        if (!hasPromptImages && !initAsReference)
        {
            return;
        }
        if (input.TryGet(HartsyInference.ReferenceMaxPixelsParam, out int maxPixels))
        {
            extra[EngineExtras.ReferenceMaxPixels] = (double)maxPixels;
        }
        if (!anima)
        {
            return;
        }
        if (input.TryGet(HartsyInference.AnimaReferenceAdapterParam, out string adapter))
        {
            extra[EngineExtras.ReferenceAdapter] = ResolveAnimaReferenceAdapter(adapter);
        }
        if (input.TryGet(HartsyInference.AnimaReferenceStrengthParam, out double strength))
        {
            extra[EngineExtras.ReferenceStrength] = strength;
        }
        if (input.TryGet(HartsyInference.AnimaReferenceGuidanceParam, out double guidance))
        {
            extra[EngineExtras.ReferenceGuidance] = guidance;
        }
        if (input.TryGet(HartsyInference.AnimaReferenceCorrectionParam, out string correction))
        {
            extra[EngineExtras.ReferenceCorrection] = correction;
        }
        if (input.TryGet(HartsyInference.AnimaReferenceRescalePhiParam, out double rescalePhi))
        {
            extra[EngineExtras.ReferenceRescalePhi] = rescalePhi;
        }
        if (input.TryGet(HartsyInference.AnimaReferenceStartParam, out double start))
        {
            extra[EngineExtras.ReferenceStart] = start;
        }
        if (input.TryGet(HartsyInference.AnimaReferenceEndParam, out double end))
        {
            extra[EngineExtras.ReferenceEnd] = end;
        }
        if (input.TryGet(HartsyInference.AnimaReferenceOutsideParam, out string outside))
        {
            extra[EngineExtras.ReferenceOutside] = outside;
        }
    }

    /// <summary>Reads the video end image, by name as the Swarm field name varies across versions.</summary>
    private static Image GetVideoEndImage(T2IParamInput input)
    {
        if (T2IParamTypes.TryGetType("videoendimage", out T2IParamType type, input) && input.TryGetRaw(type, out object raw) && raw is Image endImage)
        {
            return endImage;
        }
        return null;
    }

    /// <summary>Maps the Swarm request onto the Engine's <see cref="VideoRequest"/>.</summary>
    private static VideoRequest BuildVideoRequest(T2IParamInput input)
    {
        Image initImage = input.Get(T2IParamTypes.InitImage);
        Image endFrame = GetVideoEndImage(input);
        int? frames = ResolveFrames(input);
        RefuseIncompatibleH3Conditioning(input, initImage, endFrame);
        (int? chainTotal, int chainContext) = ResolveH3Chain(input, frames);
        if (IsLongCatAvatar(input))
        {
            // One segment (Frames) or a chain (ChainTotalFrames, with the engine's 93-frame segment); see Generation/LongCatAvatarLength.
            LongCatAvatarLength.Plan longCatLength = PlanLongCatLength(input);
            frames = longCatLength.Frames;
            chainTotal = longCatLength.ChainTotalFrames;
        }
        Dictionary<string, object> extra = new(StringComparer.Ordinal);
        Image reference = input.Get(HartsyInference.AnimateReferenceImageParam);
        // Comfy parity: a prompt-attached image is the Animate character reference, as core's WanPhantomSubjectToVideo workflow
        // treats PromptImages. The explicit param wins when both are given.
        bool isAnimate = IsWanAnimate(input);
        if (isAnimate && input.TryGet(T2IParamTypes.PromptImages, out List<Image> animateRefs) && animateRefs is { Count: > 0 })
        {
            if (animateRefs.Count > 1)
            {
                throw new SwarmUserErrorException(
                    $"Wan-Animate takes a single character reference image, but {animateRefs.Count} images are "
                    + "attached to the prompt. Remove the extras (or use the Animate Reference Image param).");
            }
            if (reference is null)
            {
                reference = animateRefs[0];
            }
            else
            {
                HartsyLogs.Warning("Both the Animate Reference Image param and a prompt-attached image "
                    + "are set; the param wins and the prompt-attached image is ignored. Clear one of them to avoid this warning.");
            }
        }
        if (reference is not null)
        {
            extra[EngineWanAnimate.ReferenceImageKey] = ToEngineImage(reference);
        }
        Image poseVideo = input.Get(HartsyInference.AnimatePoseVideoParam);
        Image faceVideo = input.Get(HartsyInference.AnimateFaceVideoParam);
        // With Animate intent, a video Init Image drives motion across all frames; a still uses the engine's tile-across-frames fallback.
        // Without Animate intent, Init stays a plain start frame.
        bool animateIntent = reference is not null || poseVideo is not null || faceVideo is not null;
        bool initIsVideo = initImage?.Type?.MetaType == MediaMetaType.Video;
        bool initDrives = animateIntent && initIsVideo;
        // MovieRoll's schedule is fixed: steps and CFG stay unset, so the engine resolves its recipe defaults. The validator refused chosen values.
        bool fixedSchedule = IsMovieRoll(input);
        return new VideoRequest
        {
            Prompt = input.Get(T2IParamTypes.Prompt) ?? "",
            NegativePrompt = input.Get(T2IParamTypes.NegativePrompt),
            Width = NullableInt(input, T2IParamTypes.Width),
            Height = NullableInt(input, T2IParamTypes.Height),
            Steps = fixedSchedule ? null : RequestedVideoSteps(input),
            CfgScale = fixedSchedule ? null : (float?)RequestedVideoCfg(input),
            Seed = input.Get(T2IParamTypes.Seed, -1L),
            // Same two orthogonal selections as the image path. The video families that cannot honor them refuse by
            // name in the Engine; ValidateSamplingChoice catches that here first so the request can route instead.
            Sampler = input.Get(ComfyUIBackendExtension.SamplerParam, null),
            Scheduler = input.Get(ComfyUIBackendExtension.SchedulerParam, null),
            InitImage = initImage is null || initDrives ? null : ToEngineImage(initImage),
            DrivingVideo = initDrives ? ToVideoClip(initImage) : null,
            DrivingPoseVideo = poseVideo is null ? null : ToVideoClip(poseVideo),
            DrivingBackgroundVideo = input.Get(HartsyInference.AnimateBackgroundVideoParam) is Image bg ? ToVideoClip(bg) : null,
            DrivingMaskVideo = input.Get(HartsyInference.AnimateMaskVideoParam) is Image maskVid ? ToVideoClip(maskVid) : null,
            DrivingFaceVideo = faceVideo is null ? null : ToVideoClip(faceVideo),
            DrivingAutoPreprocess = input.Get(HartsyInference.AnimateAutoPreprocessParam, true),
            // 0, unset, or at-or-below the chunk length all mean one chunk. The engine floors the total at the chunk length, so this only adds chunks.
            AnimateTotalFrames = input.TryGet(HartsyInference.AnimateTotalFramesParam, out int animateTotal)
                && animateTotal > 0 ? animateTotal : null,
            AnimateContinueMotionFrames = input.Get(HartsyInference.AnimateMotionContextFramesParam, 5),
            AnimateColorCorrection = input.TryGet(HartsyInference.AnimateColorCorrectionParam, out double animateColorFix)
                ? animateColorFix : null,
            AnimatePoseStrength = input.TryGet(HartsyInference.AnimatePoseStrengthParam, out double animatePose)
                ? animatePose : null,
            AnimateReferenceImageStrength = input.TryGet(HartsyInference.AnimateReferenceStrengthParam, out double animateRefStrength)
                ? animateRefStrength : null,
            VideoModel = ModelPath(input.Get(T2IParamTypes.VideoModel)),
            VideoSwapModel = VideoSwapPath(input),
            // Untouched slider = auto: Swarm sends group params whenever the group is open, so the 0.5 default must
            // not override Wan 2.2's official boundary. The engine warps an explicit fraction via the flow shift.
            VideoSwapPercent = input.TryGet(T2IParamTypes.VideoSwapPercent, out double swapPercent) && swapPercent != 0.5
                ? swapPercent : null,
            VideoResolution = input.Get(T2IParamTypes.VideoResolution, null),
            // LongCat-Video-Avatar renders at the engine's fixed 25 fps; the request's FPS does not apply to it.
            Fps = IsLongCatAvatar(input) ? LongCatAvatarResolver.OutputFps : NullableInt(input, T2IParamTypes.VideoFPS),
            VideoFormat = input.Get(T2IParamTypes.VideoFormat, null),
            // Boomerang is applied to the decoded frames on the way out (see GenerateVideo) so the Engine
            // doesn't waste a second pass; the flag is still carried for pipelines that want it.
            VideoBoomerang = input.Get(T2IParamTypes.VideoBoomerang, false),
            VideoEndFrame = endFrame is null ? null : ToEngineImage(endFrame),
            VideoAudioInput = ToAudioClip(input.Get(T2IParamTypes.VideoAudioInput)),
            VideoAudioReference = ToAudioClip(input.Get(HartsyInference.VideoAudioReferenceParam)),
            // Checked again here, not only in ValidateVideo: with the file missing the engine would download it.
            SeparateDrivingVocals = input.Get(HartsyInference.SeparateVocalsParam, false)
                && (SeparatorMissingRefusal() is string separatorWhy ? throw new SwarmUserErrorException("HartsyInference: " + separatorWhy) : true),
            // On Animate checkpoints the prompt-attached image is consumed above as the character reference; passing it here too would trip the feature gate.
            ReferenceImages = isAnimate ? null : BuildReferenceImages(input),
            ReferenceVideos = BuildReferenceVideos(input),
            ReferenceAudios = BuildReferenceAudios(input),
            Frames = frames,
            TrimVideoStartFrames = input.Get(T2IParamTypes.TrimVideoStartFrames, 0),
            TrimVideoEndFrames = input.Get(T2IParamTypes.TrimVideoEndFrames, 0),
            Components = BuildComponents(input),
            Loras = BuildLoras(input),
            ChainTotalFrames = chainTotal,
            ChainContextFrames = chainContext,
            Extra = extra,
            Vram = MapVramOverrides(input),
        };
    }

    /// <summary>Refuses start/end-frame conditioning combined with reference media on MiniMax-H3, whichever checkpoint is loaded.</summary>
    /// <remarks>fl2va and ref2va are separate tasks: reference blocks restart the packed layout's position cursor, so their rows overlap keyframe rows.
    /// Checked here, at request construction, so the message can name the params the user set.</remarks>
    private static void RefuseIncompatibleH3Conditioning(T2IParamInput input, Image initImage, Image endFrame)
    {
        if (!IsMiniMaxH3(input))
        {
            return;
        }
        bool hasFrames = initImage is not null || endFrame is not null;
        bool hasRefs = (input.TryGet(T2IParamTypes.PromptImages, out List<Image> pi) && pi is { Count: > 0 })
            || (input.TryGet(T2IParamTypes.PromptAudios, out List<AudioFile> pa) && pa is { Count: > 0 })
            || (input.TryGet(T2IParamTypes.PromptVideos, out List<VideoFile> pv) && pv is { Count: > 0 });
        if (hasFrames && hasRefs)
        {
            throw new SwarmUserErrorException(
                "MiniMax-H3 cannot combine start/end-frame conditioning with reference media: fl2va and ref2va are "
                + "separate tasks shipped as separate checkpoints, and their packed-layout coordinates overlap. "
                + $"Remove either the {(initImage is not null ? "Init Image" : "Video End Frame")} or the media "
                + "attached to the prompt.");
        }
    }

    /// <summary>Validates MiniMax-H3's chain params by dry-running the real planner (pure arithmetic, no GPU) rather than re-deriving its rules.</summary>
    /// <remarks>The chain grid is 39+51k (17k+5 intersected with whole 40 Hz audio rows), not the plain 17k+5 grid that <see cref="MiniMaxH3Geometry.AlignFrameCount"/> uses.</remarks>
    private static (int? Total, int Context) ResolveH3Chain(T2IParamInput input, int? frames)
    {
        int? total = input.TryGet(HartsyInference.H3ChainTotalFramesParam, out int totalRaw) && totalRaw > 0
            ? totalRaw : null;
        bool contextSet = input.TryGet(HartsyInference.H3ChainContextFramesParam, out int contextRaw);
        int context = contextSet ? SnapChainContextFrames(contextRaw)
            : EngineH3ChainPlanner.DefaultContextFrames;
        if (contextSet && total is null)
        {
            throw new SwarmUserErrorException(
                "HartsyInference: H3 Chain Context Frames is set without H3 Chain Total Frames, so it has nothing "
                + "to apply to. Set Total Frames past one segment's length to actually chain, or remove Context Frames.");
        }
        if (total is int t)
        {
            int maxSegment = EngineH3Geometry.AlignFrameCount(frames ?? new EngineH3Recipe().Defaults.Frames);
            try
            {
                EngineH3ChainPlanner.Plan(t, context, maxSegment);
            }
            catch (ArgumentOutOfRangeException ex)
            {
                throw new SwarmUserErrorException(
                    $"HartsyInference: H3 chain settings are invalid: {ex.Message.Replace("\r\n", " ").Replace('\n', ' ')}");
            }
        }
        return (total, context);
    }

    /// <summary>Snaps to the nearest valid context length, not up, since rounding up can push a value past the segment cap.</summary>
    /// <remarks>For example, 100 at the default 124-frame segment: rounding up gives 141 (fails), nearest gives 90 (passes).</remarks>
    private static int SnapChainContextFrames(int frames)
    {
        int k = (int)Math.Round((frames - 39) / 51.0, MidpointRounding.AwayFromZero);
        return 39 + Math.Max(0, k) * 51;
    }

    /// <summary>The length a LongCat-Video-Avatar request asked for: LongCat Avatar Total Frames, else Swarm's own frame count; null for neither.</summary>
    private static int? RequestedLongCatFrames(T2IParamInput input) =>
        NullableInt(input, HartsyInference.LongCatAvatarTotalFramesParam) ?? ResolveFrames(input);

    /// <summary>The request's size for the LongCat chain limit; the model's 832x480 where it is unset.</summary>
    private static (int Width, int Height) LongCatSize(T2IParamInput input) =>
        (NullableInt(input, T2IParamTypes.Width) ?? LongCatAvatarLength.ReferenceWidth,
            NullableInt(input, T2IParamTypes.Height) ?? LongCatAvatarLength.ReferenceHeight);

    /// <summary>The clip length of a LongCat-Video-Avatar request. With no length asked for, the driving speech is decoded for its duration.</summary>
    /// <exception cref="SwarmUserErrorException">The asked length is not on the 1 + 4k grid or is over the engine's chain limit.</exception>
    private static LongCatAvatarLength.Plan PlanLongCatLength(T2IParamInput input)
    {
        (int width, int height) = LongCatSize(input);
        int? requested = RequestedLongCatFrames(input);
        double? speechSeconds = null;
        if (requested is null && ToAudioClip(input.Get(HartsyInference.VideoAudioReferenceParam)) is AudioClip speech)
        {
            AudioBuffer decoded = AudioClipCodec.DecodeNative(speech);
            speechSeconds = decoded is null || decoded.IsEmpty ? null : decoded.Seconds;
        }
        // ValidateVideo refused these already; checked again because a request can reach here without that pass.
        if (LongCatAvatarLength.Refusal(requested, width, height) is string refusal)
        {
            throw new SwarmUserErrorException("HartsyInference: " + refusal);
        }
        LongCatAvatarLength.Plan plan = LongCatAvatarLength.For(requested, speechSeconds, width, height);
        if (plan.Note is not null)
        {
            HartsyLogs.Warning(plan.Note);
        }
        if (plan.TotalFrames is int total)
        {
            HartsyLogs.Info($"LongCat-Video-Avatar: {total} frames ({LongCatAvatarLength.Seconds(total)}) at {width}x{height}, "
                + (plan.Segments == 1 ? "one segment." : $"a chain of {plan.Segments} segments."));
        }
        return plan;
    }

    /// <summary>The requested frame count, or null to let the family's own default stand.</summary>
    /// <remarks>Null when neither param is set, so each recipe picks its own length.</remarks>
    private static int? ResolveFrames(T2IParamInput input) =>
        NullableInt(input, T2IParamTypes.Text2VideoFrames) ?? NullableInt(input, T2IParamTypes.VideoFrames);

    /// <summary>Whether the selected model is MiniMax-H3, by core's own compat class rather than a name guess.</summary>
    private static bool IsMiniMaxH3(T2IParamInput input) =>
        input.Get(T2IParamTypes.Model)?.ModelClass?.CompatClass?.ID == T2IModelClassSorter.CompatMiniMaxH3.ID;

    /// <summary>Whether the selected checkpoint is Wan-Animate or Wan-Animate-2.</summary>
    /// <remarks>Animate shares Wan's compat classes, so the engine's header-sniffed variant detection decides: only Animate claims <see cref="VideoFeatures.DrivingVideo"/>.</remarks>
    private static bool IsWanAnimate(T2IParamInput input)
    {
        T2IModel model = input.Get(T2IParamTypes.Model);
        string compat = ModelSupport.CompatIdOf(model);
        return compat is not null && compat.StartsWith("wan-2", StringComparison.Ordinal)
            && (ModelSupport.SupportedVideoFeatures(model) & VideoFeatures.DrivingVideo) != 0;
    }

    /// <summary>Reference media caps the model was trained under, mirroring what the reference node accepts.</summary>
    private const int MaxRefImages = ImageInputs.MaxReferenceImages, MaxRefAudios = 3, MaxRefVideos = 3;

    /// <summary>Reference images from the prompt box, as an ordered list. Swarm does not parse the <c>&lt;Picture N&gt;</c> tags; the model's encoder does.</summary>
    /// <remarks>Core's <see cref="T2IParamTypes.PromptImages"/> carrier is what the prompt box fills on drag or paste.
    /// The consuming recipe applies its own slot cap, which can be tighter.</remarks>
    private static IReadOnlyList<EngineImage> BuildReferenceImages(T2IParamInput input)
    {
        if (!input.TryGet(T2IParamTypes.PromptImages, out List<Image> images) || images is not { Count: > 0 })
        {
            return null;
        }
        List<EngineImage> kept = [.. images.Where(i => i is not null).Take(MaxRefImages).Select(ToEngineImage)];
        WarnIfTruncated(images.Count, kept.Count, "images");
        return kept.Count == 0 ? null : kept;
    }

    /// <summary>Standalone reference audio from the prompt box, referenced as <c>&lt;Audio N&gt;</c> in the prompt.</summary>
    private static IReadOnlyList<AudioClip> BuildReferenceAudios(T2IParamInput input)
    {
        if (!input.TryGet(T2IParamTypes.PromptAudios, out List<AudioFile> audios) || audios is not { Count: > 0 })
        {
            return null;
        }
        List<AudioClip> kept = [.. audios.Where(a => a is not null).Take(MaxRefAudios)
            .Select(ToAudioClip).Where(c => c is not null).Cast<AudioClip>()];
        WarnIfTruncated(audios.Count, kept.Count, "audio clips");
        return kept.Count == 0 ? null : kept;
    }

    /// <summary>Reference videos from the prompt box, unpaired with the reference audio. The model correlates them through the inline <c>&lt;Video N&gt;</c>/<c>&lt;Audio N&gt;</c> tags.</summary>
    /// <remarks><see cref="ReferenceVideo.Audio"/> can carry a per-clip soundtrack, which this UI does not expose.</remarks>
    private static IReadOnlyList<ReferenceVideo> BuildReferenceVideos(T2IParamInput input)
    {
        if (!input.TryGet(T2IParamTypes.PromptVideos, out List<VideoFile> videos) || videos is not { Count: > 0 })
        {
            return null;
        }
        List<ReferenceVideo> kept = [.. videos.Where(v => v is not null).Take(MaxRefVideos)
            .Select(v => new ReferenceVideo { Video = ToVideoClip(v), Audio = null })];
        WarnIfTruncated(videos.Count, kept.Count, "videos");
        return kept.Count == 0 ? null : kept;
    }

    /// <summary>Logs a warning when media past the model's cap is dropped, so it does not look as if the model ignored it.</summary>
    private static void WarnIfTruncated(int supplied, int used, string what)
    {
        if (supplied > used)
        {
            HartsyLogs.Warning($"{supplied} reference {what} attached but this model takes at most "
                + $"{used}; the extra {what} were dropped. Remove the extras to avoid this warning.");
        }
    }

    /// <summary>Maps the Text2Audio group and this extension's music params onto the Engine's <see cref="MusicRequest"/>.</summary>
    /// <remarks>One source-audio param and one edit-mode dropdown fill exactly one of Continuation, Repaint or Cover, so the engine's multiple-mode error cannot occur.</remarks>
    private static MusicRequest BuildMusicRequest(T2IParamInput input)
    {
        long seed = input.Get(T2IParamTypes.Seed, -1L);
        AudioClip sourceAudio = ToAudioClip(input.Get(HartsyInference.AceStepSourceAudioParam));
        string editMode = input.Get(HartsyInference.AceStepEditModeParam, "continuation");
        string lmModel = input.Get(HartsyInference.AceStepLmPlannerParam, "none");
        MusicRequest request = new MusicRequest
        {
            // ACE-Step convention (which the Engine follows): the prompt carries the lyrics, the style/genre tags
            // come from Text2AudioStyle. An empty prompt means instrumental.
            Prompt = input.Get(T2IParamTypes.Prompt) ?? "",
            Genre = input.Get(T2IParamTypes.Text2AudioStyle, "") ?? "",
            // Unset unless the user toggled it on, so the engine's recipe picks the family's duration.
            Duration = input.TryGet(T2IParamTypes.Text2AudioDuration, out double duration) ? duration : null,
            Vram = MapVramOverrides(input),
            Seed = seed < 0 ? Random.Shared.Next() : (int)(seed & 0x7FFFFFFF),
            InferSteps = NullableInt(input, T2IParamTypes.Steps),
            CfgScale = input.TryGet(T2IParamTypes.CFGScale, out double cfg) ? cfg : null,
            Shift = input.TryGet(T2IParamTypes.SigmaShift, out double shift) ? shift : null,
            Bpm = input.TryGet(T2IParamTypes.Text2AudioBPM, out long bpm) && bpm > 0 ? (int)bpm : null,
            KeyScale = input.Get(T2IParamTypes.Text2AudioKeyScale, "") ?? "",
            TimeSignature = input.Get(T2IParamTypes.Text2AudioTimeSignature, "") ?? "",
            VocalLanguage = input.Get(T2IParamTypes.Text2AudioLanguage, "") ?? "",
            Continuation = editMode == "continuation" ? sourceAudio : null,
            Repaint = editMode == "repaint" ? sourceAudio : null,
            Cover = editMode == "cover" ? sourceAudio : null,
        };
        if (input.TryGet(HartsyInference.AceStepRepaintStartParam, out double repaintStart))
        {
            request = request with { RepaintStart = repaintStart };
        }
        if (input.TryGet(HartsyInference.AceStepRepaintEndParam, out double repaintEnd))
        {
            request = request with { RepaintEnd = repaintEnd };
        }
        if (input.TryGet(HartsyInference.AceStepCoverStrengthParam, out double coverStrength))
        {
            request = request with { CoverStrength = coverStrength };
        }
        if (lmModel != "none")
        {
            request = request with
            {
                LmModel = lmModel,
                Thinking = input.Get(HartsyInference.AceStepLmThinkingParam, true),
                LmTemperature = input.Get(HartsyInference.AceStepLmTemperatureParam, 0.85),
                LmCfgScale = input.Get(HartsyInference.AceStepLmCfgParam, 2.0),
                LmTopK = input.Get(HartsyInference.AceStepLmTopKParam, 0),
                LmTopP = input.Get(HartsyInference.AceStepLmTopPParam, 0.9),
                LmNegativePrompt = input.Get(HartsyInference.AceStepLmNegativePromptParam, "") ?? "",
            };
        }
        if (input.TryGet(HartsyInference.AceStepSolverParam, out string inferMethod))
        {
            request = request with { InferMethod = inferMethod };
        }
        if (input.TryGet(HartsyInference.AceStepGuidanceTypeParam, out string guidanceType))
        {
            request = request with { GuidanceType = guidanceType };
        }
        if (input.TryGet(HartsyInference.AceStepErgTagParam, out bool ergTag))
        {
            request = request with { UseErgTag = ergTag };
        }
        if (input.TryGet(HartsyInference.AceStepErgLyricParam, out bool ergLyric))
        {
            request = request with { UseErgLyric = ergLyric };
        }
        if (input.TryGet(HartsyInference.AceStepErgDiffusionParam, out bool ergDiffusion))
        {
            request = request with { UseErgDiffusion = ergDiffusion };
        }
        if (input.TryGet(HartsyInference.AceStepCfgIntervalStartParam, out double cfgStart))
        {
            request = request with { CfgIntervalStart = cfgStart };
        }
        if (input.TryGet(HartsyInference.AceStepCfgIntervalEndParam, out double cfgEnd))
        {
            request = request with { CfgIntervalEnd = cfgEnd };
        }
        return request;
    }

    // ─── mapping helpers ───

    /// <summary>Image width/height when the request leaves them unset.</summary>
    public const int DefaultImageSize = 1024;

    /// <summary>Use the same positive dimensions and frame overrides as generation, without decoding any media.</summary>
    internal static VideoRequest VideoFitRequest(T2IParamInput input)
    {
        VideoRequest request = new()
        {
            Prompt = "",
            Width = NullableInt(input, T2IParamTypes.Width),
            Height = NullableInt(input, T2IParamTypes.Height),
            Frames = ResolveFrames(input),
        };
        return IsLongCatAvatar(input) ? BackendMemory.LongCatFitRequest(request, RequestedLongCatFrames(input)) : request;
    }

    /// <summary>Read the same first-frame dimensions as ToEngineImage, without allocating an RGB copy.</summary>
    internal static VideoInputGeometry VideoFitInput(T2IParamInput input)
    {
        Image image = input.Get(T2IParamTypes.InitImage);
        if (image is null || image.Type?.MetaType == MediaMetaType.Video)
        {
            return null;
        }
        (int width, int height) = RgbToImage.GetDimensions(image);
        return new VideoInputGeometry(width, height, input.Get(T2IParamTypes.VideoResolution, null));
    }

    /// <summary>The geometry and VRAM overrides a generation will run with, for the engine's memory estimate, so routing judges what will actually run.</summary>
    /// <remarks>Frames stay null when the request leaves them to the family; the engine then substitutes the recipe's own.
    /// The estimate takes a concrete size, so a video size the user left unset takes the one the engine's planner resolved (<paramref name="videoPlan"/>).</remarks>
    public static MemoryEstimateRequest MapMemoryEstimateRequest(T2IParamInput input, ModelSupport.Family family, VideoEffectiveSettings videoPlan)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(family);
        bool video = family.Kind == ModelSupport.Kind.Video;
        // The engine prices the working segment, even when the user asks for a longer Avatar chain.
        int? frames = video && IsLongCatAvatar(input) ? videoPlan.Frames : video ? ResolveFrames(input) : 1;
        return new MemoryEstimateRequest(
            NullableInt(input, T2IParamTypes.Width) ?? (video ? videoPlan.Width : DefaultImageSize),
            NullableInt(input, T2IParamTypes.Height) ?? (video ? videoPlan.Height : DefaultImageSize),
            frames,
            Vram: MapVramOverrides(input))
        {
            VideoSwapModel = video ? VideoSwapPath(input) : null,
            Components = BackendMemory.ForecastComponents(family.Id, () => BuildComponents(input)),
        };
    }

    private static string VideoSwapPath(T2IParamInput input) => ModelPath(input.Get(T2IParamTypes.VideoSwapModel));

    /// <summary>An int param's value, or null when the request didn't set it (so the Engine's family default wins).</summary>
    private static int? NullableInt(T2IParamInput input, T2IRegisteredParam<int> param) =>
        input.TryGet(param, out int value) && value > 0 ? value : null;

    /// <summary>The per-generation VRAM lever overrides, or null when the request pinned none.</summary>
    /// <remarks>Null for an untouched group: the engine treats null as "follow the backend's policy", and an empty override would still count as a decision.
    /// Only runtime-scoped levers appear here; quantized compute and multi-GPU spill are fixed when the pipeline is built.</remarks>
    private static VramOverrides MapVramOverrides(T2IParamInput input)
    {
        VramOverrides overrides = new VramOverrides
        {
            Tier = ParseTierOverride(input, HartsyInference.VramModeParam),
            WeightStreaming = ParseLever(input, HartsyInference.VramWeightStreamingParam),
            KeepResident = ParseLever(input, HartsyInference.VramKeepResidentParam),
            PhaseUnload = ParseLever(input, HartsyInference.VramPhaseUnloadParam),
            ActivationOffload = ParseLever(input, HartsyInference.VramActivationOffloadParam),
            FreeAfterGeneration = ParseLever(input, HartsyInference.VramFreeAfterGenerationParam),
            Caches = ParseCachePrecision(input, HartsyInference.VramCachePrecisionParam),
            ChunkScale = input.TryGet(HartsyInference.VramChunkScaleParam, out double scale) && scale > 0
                ? (float)scale : null,
        };
        return overrides.IsEmpty ? null : overrides;
    }

    /// <summary>"Backend default" (and anything unrecognized) leaves the lever unset so the backend's policy stands.</summary>
    private static LeverState? ParseLever(T2IParamInput input, T2IRegisteredParam<string> param)
        => input.TryGet(param, out string value)
            ? value?.Trim().ToLowerInvariant() switch
            {
                "auto" => LeverState.Auto,
                "on" => LeverState.On,
                "off" => LeverState.Off,
                _ => null,
            }
            : null;

    private static VramTier? ParseTierOverride(T2IParamInput input, T2IRegisteredParam<string> param)
        => input.TryGet(param, out string value)
            ? value?.Trim().ToLowerInvariant() switch
            {
                "performance" => VramTier.Performance,
                "auto" => VramTier.Auto,
                "balanced" => VramTier.Balanced,
                "aggressive" => VramTier.Aggressive,
                "maximum" => VramTier.Maximum,
                _ => null,
            }
            : null;

    private static CachePrecision? ParseCachePrecision(T2IParamInput input, T2IRegisteredParam<string> param)
        => input.TryGet(param, out string value)
            ? value?.Trim().ToLowerInvariant() switch
            {
                "auto" => CachePrecision.Auto,
                "full" => CachePrecision.Full,
                "half" => CachePrecision.Half,
                _ => null,
            }
            : null;

    /// <summary>Parses the i-th entry of a Swarm parallel string list as a double.</summary>
    private static double ParseAt(List<string> list, int index, double fallback)
    {
        if (list is null || index >= list.Count || !double.TryParse(list[index], System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out double value))
        {
            return fallback;
        }
        return value;
    }

    /// <summary>The annotator device: the Engine's backend when one exists (shared caches, no second CUDA context), else a lazily created device we own.</summary>
    private IBackend PreprocessBackend()
    {
        string resolved = _resolvedComputeSelector;
        MemoryPolicy memory = resolved is null ? ConfiguredMemory() : _memoryPolicy;
        if (ControlNetPreprocessing.MemoryRefusal(memory, resolved ?? Settings?.ComputeBackend) is string refusal)
        {
            throw new NotSupportedException(refusal);
        }
        IBackend existing = _preprocessBackend;
        if (existing is not null)
        {
            return existing;
        }
        lock (_preprocessBackendLock)
        {
            if (_preprocessBackend is null)
            {
                InferenceEngine engine = _engine;
                if (engine is not null)
                {
                    _preprocessBackend = engine.ComputeBackend;
                    _ownsPreprocessBackend = false;
                }
                else
                {
                    // Prefer Init's probed kind: Create would re-resolve 'auto' cheaply, which is the disagreement Init avoids.
                    // Otherwise the annotator could land on CPU, or on a card the probe rejected.
                    string selector = resolved;
                    if (selector is null)
                    {
                        (string requested, int? ordinal) = BackendMemory.PrimaryChoice(Settings?.ComputeBackend, Settings?.GPU_ID);
                        selector = BackendFactory.WithOrdinal(requested, ordinal ?? 0);
                    }
                    AddLoadStatus($"Creating ControlNet annotator device (compute='{selector}')...");
                    _preprocessBackend = BackendFactory.Create(selector);
                    _ownsPreprocessBackend = true;
                }
            }
            return _preprocessBackend;
        }
    }

    /// <summary>Drops the annotator device reference. Disposes it only when standalone, since disposing a borrowed Engine backend would evict its resident weights.</summary>
    private void DisposePreprocessBackend()
    {
        lock (_preprocessBackendLock)
        {
            if (_ownsPreprocessBackend)
            {
                _preprocessBackend?.Dispose();
            }
            _preprocessBackend = null;
            _ownsPreprocessBackend = false;
        }
    }

    /// <summary>A picked model's on-disk path, or null when nothing was picked.</summary>
    private static string ModelPath(T2IModel model) => model?.RawFilePath;

    /// <summary>Decodes a SwarmUI image into the Engine's raw RGB24 payload.</summary>
    private static EngineImage ToEngineImage(Image image)
    {
        (byte[] rgb, int width, int height) = RgbToImage.ToHwcRgb(image);
        return new EngineImage { Rgb = rgb, Width = width, Height = height };
    }

    /// <summary>Wraps a SwarmUI video upload as the Engine's encoded-video payload; the Engine decodes it via ffmpeg.</summary>
    private static VideoClip ToVideoClip(Image video) =>
        video is null ? null : new VideoClip { Data = video.RawData, Format = video.Type?.Extension };

    /// <summary>Same, for the core prompt-box video carrier (<see cref="T2IParamTypes.PromptVideos"/>).</summary>
    private static VideoClip ToVideoClip(VideoFile video) =>
        video is null ? null : new VideoClip { Data = video.RawData, Format = video.Type?.Extension };

    /// <summary>Wraps a SwarmUI audio param as the Engine's encoded-audio payload.</summary>
    private static AudioClip ToAudioClip(AudioFile audio) =>
        audio is null ? null : new AudioClip { Data = audio.RawData, Format = audio.Type?.Extension };

    // ─────────────────────────────── 5. Validation (the honesty guard) ───────────────────────────────

    /// <summary>Refuses a sampler or sigma schedule the selected family cannot run, so Swarm can route the request to a Comfy backend.</summary>
    /// <remarks>Support is asked of the Engine, the same way <see cref="ModelSupport.SupportedFeatures"/> asks the recipe registry, so the answer cannot drift from the pipeline.
    /// Refusing here beats a <see cref="NotSupportedException"/> mid-generation, which some families (Wan UniPC, LTX, Ideogram 4, Lumina2, Lance image) throw from inside the pipeline.</remarks>
    private static bool ValidateSamplingChoice(T2IParamInput input, ModelSupport.Family family)
    {
        input.TryGet(ComfyUIBackendExtension.SamplerParam, out string sampler);
        input.TryGet(ComfyUIBackendExtension.SchedulerParam, out string schedule);
        bool wantsSampler = !string.IsNullOrWhiteSpace(sampler);
        // "normal" is the identity schedule: the Engine treats it as no selection, so this does too.
        bool wantsSchedule = !string.IsNullOrWhiteSpace(schedule)
            && !string.Equals(schedule, "normal", StringComparison.OrdinalIgnoreCase);
        if (!wantsSampler && !wantsSchedule)
        {
            return true;
        }

        SamplingCapabilities.SamplingSupport support = family.Kind == ModelSupport.Kind.Video
            ? SamplingCapabilities.ForVideo(family.Id)
            : SamplingCapabilities.ForImage(family.Id);
        if (support.Samplers.Count == 0 && support.Schedules.Count == 0)
        {
            input.RefusalReasons.Add(
                $"HartsyInference: {family.Id} samples with its own solver and takes no sampler or scheduler "
                + "selection. Remove the Sampler and Scheduler settings and try again.");
            return false;
        }
        if (wantsSampler && !support.Samplers.Contains(sampler, StringComparer.OrdinalIgnoreCase))
        {
            input.RefusalReasons.Add(
                $"HartsyInference: the '{sampler}' sampler isn't available on {family.Id} (it has "
                + $"{string.Join(", ", support.Samplers)}). Pick one of those.");
            return false;
        }
        if (wantsSchedule && !support.Schedules.Contains(schedule, StringComparer.OrdinalIgnoreCase))
        {
            string available = support.Schedules.Count == 0
                ? $"{family.Id} owns its own sigma spacing"
                : $"it has {string.Join(", ", support.Schedules)}";
            input.RefusalReasons.Add(
                $"HartsyInference: the '{schedule}' scheduler isn't available on {family.Id} ({available}). "
                + "Pick one it has, or leave the scheduler unset.");
            return false;
        }
        // A re-spaced schedule cannot combine with img2img or inpaint: the init latent is noised at the family's own sigma, so the sampler
        // would start at the wrong noise level. Refusing here keeps the request routable.
        if (wantsSchedule && (input.Get(T2IParamTypes.InitImage) is not null || input.Get(T2IParamTypes.MaskImage) is not null))
        {
            input.RefusalReasons.Add(
                $"HartsyInference: the '{schedule}' scheduler can't be combined with an init image or mask: the init "
                + "latent is noised at the model's own sigma, so a re-spaced schedule would start from the wrong "
                + "noise level. Drop the scheduler.");
            return false;
        }
        return true;
    }

    /// <summary>IDs of comfyui-tagged params this backend services, so the comfy-only guard in <see cref="IsValidForThisBackend"/> does not refuse them.</summary>
    /// <remarks>Refiner sampler and scheduler are absent: the refiner shares the base loop's scheduler (StepSwap), so there is no separate choice to honor.</remarks>
    private static readonly HashSet<string> HonoredComfyParams =
        ["sampler", "scheduler",
         // Tangential Damping CFG: Comfy's param drives ImageRequest.Tcfg, so no second control is registered.
         "usetcfg",
         // Refiner Upscale Method: picks the pixel-space engine when there is no refiner model; see ResolveUpscaleModel.
         "refinerupscalemethod",
         // Core's SeedVR group, run on the engine's SeedVR2 restore; see SeedVrPass and RunSeedVr.
         "seedvrmodel", "seedvrpredownscale", "seedvrupscale", "seedvrupscalemethod", "seedvrcolorcorrectionbehavior",
         "seedvrsplitlatent", "seedvrtemporalvideooverlap",
         // Style-model (FLUX.1 Redux) strengths, mapped onto the engine's redux.* Extra keys.
         "stylemodelmergestrength", "stylemodelmultiplystrength", "stylemodelapplystart",
         // IP-Adapter scheduling knobs, mapped onto the engine's ipadapter.* Extra keys.
         "ipadapterweight", "ipadapterstart", "ipadapterend", "ipadapterweighttype"];

    /// <summary>Prompt-syntax tags the Engine's request contract cannot express. Feeding them to a text encoder would corrupt the output.</summary>
    /// <remarks><c>region</c> and <c>segment</c> are not here: they map to <see cref="Regional"/> and are gated per family.</remarks>
    private static readonly System.Text.RegularExpressions.Regex UnsupportedPromptSyntax =
        new(@"<(object|clear|embed)\s*:|<break\s*>",
            System.Text.RegularExpressions.RegexOptions.IgnoreCase | System.Text.RegularExpressions.RegexOptions.Compiled);

    /// <summary>Check the active backend policy even when a forecast failed or was never requested.</summary>
    internal string MemoryRefusal(T2IParamInput input, ModelSupport.Family family)
    {
        ModelSupport.Kind kind = family.Kind;
        if (kind is not (ModelSupport.Kind.Image or ModelSupport.Kind.Video)) return null;
        MemoryPolicy policy = _memoryPolicy;
        if (policy?.CpuOffload == "off" && BackendMemory.OffloadRefusal(policy, MapVramOverrides(input)) is string refusal)
            return refusal;

        if (kind == ModelSupport.Kind.Image && ControlNetPreprocessing.MemoryRefusal(policy,
            _resolvedComputeSelector ?? Settings?.ComputeBackend) is string learnedRefusal)
        {
            foreach (var slot in ControlSlots(input))
            {
                if (slot.Hint is null) break; // BuildControlNets reports the missing input.
                if (ControlNetPreprocessing.UsesBackend(slot.Mode, slot.RawMap)) return learnedRefusal;
            }
            if (family.Id == "flux1" && input.Get(T2IParamTypes.InitImage) is not null)
            {
                string name = Path.GetFileNameWithoutExtension(input.Get(T2IParamTypes.Model)?.RawFilePath ?? "");
                if (ControlNetPreprocessing.FluxToolsMode(name) == EngineControlNetMode.Depth) return learnedRefusal;
            }
        }

        // Multi-output image paths skip finishing passes. Only inspect the restore device and
        // engine policy for a pass this request actually runs.
        bool upscale = kind == ModelSupport.Kind.Image && PixelResize(input).Model == SeedVr2UpscaleMethod;
        bool core = SeedVrPass.IsActive(input);
        input.TryGet(HartsyInference.RestoreModelParam, out string model);
        if (!core && !upscale && string.IsNullOrWhiteSpace(model)) return null;
        if (kind == ModelSupport.Kind.Image && (IsIrisZRgbd(input) || IsOvbTask(input))) return null;
        InferenceEngine engine = _engine;
        if (engine is null) return "HartsyInference: the backend is unavailable for SeedVR2 restore.";
        return RestorePreflight.Refusal(engine, core ? CoreSeedVrKnobs(input) : null,
            model, upscale, () => BuildRestoreKnobs(input));
    }

    public override bool IsValidForThisBackend(T2IParamInput input)
    {
        // Core's SeedVR pass runs after the base generation, so a method this backend cannot run is refused here, before the
        // generation spends its time. Otherwise the job would finish and then fail, and the output would be lost.
        if (!ValidateSeedVrMethod(input))
        {
            return false;
        }
        T2IModel model = input.Get(T2IParamTypes.Model);
        if (model is null)
        {
            return true; // let other validators speak
        }
        string compat = ModelSupport.CompatIdOf(model);
        if (!ModelSupport.IsArchitectureSupported(compat))
        {
            input.RefusalReasons.Add($"HartsyInference: {ModelSupport.WhyNotSupported(compat)}");
            return false;
        }
        ModelSupport.Family family = ModelSupport.Resolve(compat);

        // Refuse unsupported prompt syntax by name rather than feeding the tag text to the tokenizer. A clean refusal routes to Comfy.
        foreach (string promptText in new[] { input.Get(T2IParamTypes.Prompt), input.Get(T2IParamTypes.NegativePrompt) })
        {
            if (string.IsNullOrEmpty(promptText))
            {
                continue;
            }
            System.Text.RegularExpressions.Match match = UnsupportedPromptSyntax.Match(promptText);
            if (match.Success)
            {
                string tag = match.Value.TrimStart('<').TrimEnd(':', '>', ' ');
                input.RefusalReasons.Add(
                    $"HartsyInference: the '<{tag}:...>' prompt syntax isn't supported (no equivalent on the engine's request contract). "
                    + "Remove the tag and try again.");
                return false;
            }
        }

        // The image-then-animate flow (Comfy's ImageToVideoGenInfo, driven by the Video Model param) has no Engine equivalent.
        // Refuse upfront rather than return a still image.
        if (family.Kind != ModelSupport.Kind.Video && input.Get(T2IParamTypes.VideoModel) is not null)
        {
            input.RefusalReasons.Add(
                "HartsyInference: the image-then-animate flow (Video Model param) isn't supported. "
                + "For image-to-video, select a video model as the main model and set an Init Image instead.");
            return false;
        }

        if (family.Kind == ModelSupport.Kind.Music && !ValidateMusic(input, family))
        {
            return false;
        }
        if (family.Kind == ModelSupport.Kind.Video && !ValidateVideo(input, compat, family))
        {
            return false;
        }
        if (family.Kind == ModelSupport.Kind.Image && !ValidateImageFeatures(input, compat, family))
        {
            return false;
        }
        if (MemoryRefusal(input, family) is string refusal)
        {
            input.RefusalReasons.Add(refusal);
            return false;
        }
        // Last, after every capability check: memory routing only matters among backends that can run the request.
        return ValidateComfyOnlyParams(input) && ModelFitGate.Allows(input, this);
    }

    /// <summary>Refuses image-only knobs on music models, plus any music param the selected family would silently ignore.</summary>
    /// <remarks>Music has no per-family feature model, so these checks are hard-coded by family id. YuE and MusicGen belong to AudioLab, which routes them through its own providers.</remarks>
    private static bool ValidateMusic(T2IParamInput input, ModelSupport.Family family)
    {
        if (input.Get(T2IParamTypes.InitImage) is not null)
        {
            input.RefusalReasons.Add("HartsyInference: this is a music model. Remove the Init Image.");
            return false;
        }
        if (input.Get(T2IParamTypes.RefinerModel) is not null)
        {
            input.RefusalReasons.Add("HartsyInference: refiners can't run over audio outputs. Remove the Refiner Model selection.");
            return false;
        }
        if (input.TryGet(T2IParamTypes.Loras, out List<string> loras) && loras is not null && loras.Count > 0)
        {
            input.RefusalReasons.Add("HartsyInference: LoRAs aren't supported for music models. Remove the LoRA selection.");
            return false;
        }
        bool hasSourceAudio = input.Get(HartsyInference.AceStepSourceAudioParam) is not null;
        bool isAceStep = family.Id == "acestep";
        if (hasSourceAudio && !isAceStep)
        {
            input.RefusalReasons.Add(
                $"HartsyInference: music editing (continuation/repaint/cover) is ACE-Step only; '{family.Id}' has no "
                + "audio-conditioned edit path. Remove ACE-Step Source Audio or pick an ACE-Step model.");
            return false;
        }
        // Pre-empt the engine's src_latents-conflict throw with a routable refusal.
        if (hasSourceAudio && input.TryGet(HartsyInference.AceStepLmPlannerParam, out string lmModel) && lmModel != "none")
        {
            input.RefusalReasons.Add(
                "HartsyInference: the ACE-Step edit modes and the 5 Hz LM planner both occupy the src_latents slot. "
                + "Set ACE-Step LM Planner to none, or remove the Source Audio.");
            return false;
        }
        if (hasSourceAudio && input.Get(HartsyInference.AceStepEditModeParam, "continuation") == "repaint"
            && input.Get(HartsyInference.AceStepRepaintEndParam, 0.0) <= input.Get(HartsyInference.AceStepRepaintStartParam, 0.0))
        {
            input.RefusalReasons.Add(
                $"HartsyInference: repaint needs Repaint End > Repaint Start (got {input.Get(HartsyInference.AceStepRepaintStartParam, 0.0)}"
                + $"..{input.Get(HartsyInference.AceStepRepaintEndParam, 0.0)} s).");
            return false;
        }
        if (!isAceStep)
        {
            (bool Set, string Name)[] aceOnly =
            [
                (input.TryGet(HartsyInference.AceStepLmPlannerParam, out string lm) && lm != "none", "ACE-Step LM Planner"),
                (input.TryGet(HartsyInference.AceStepSolverParam, out string im) && im != "ode", "ACE-Step Solver"),
                (input.TryGet(HartsyInference.AceStepGuidanceTypeParam, out string gt) && gt != "apg", "ACE-Step Guidance Type"),
                (input.TryGet(HartsyInference.AceStepCfgIntervalStartParam, out double cis) && cis > 0, "ACE-Step CFG Interval Start"),
                (input.TryGet(HartsyInference.AceStepCfgIntervalEndParam, out double cie) && cie < 1, "ACE-Step CFG Interval End"),
            ];
            foreach ((bool set, string name) in aceOnly)
            {
                if (set)
                {
                    input.RefusalReasons.Add(
                        $"HartsyInference: {name} is ACE-Step only; '{family.Id}' would silently ignore it. Unset it or pick an ACE-Step model.");
                    return false;
                }
            }
        }
        if (family.Id != "minimaxmusic3"
            && input.TryGet(HartsyInference.MiniMaxMusicLmPrecisionParam, out string precision) && precision != "bf16")
        {
            input.RefusalReasons.Add(
                $"HartsyInference: MiniMax Music LM Precision is MiniMax Music 3 only; '{family.Id}' would silently ignore it. Unset it or pick a MiniMax Music 3 model.");
            return false;
        }
        return true;
    }

    /// <summary>Video model checks. LoRAs are refused because <see cref="VideoRequest"/> has no composition phase, and a refiner cannot run over an encoded clip.</summary>
    private static bool ValidateVideo(T2IParamInput input, string compat, ModelSupport.Family family)
    {
        if (!ValidateSamplingChoice(input, family))
        {
            return false;
        }
        // Base LongCat-Video: its DiT folder must hold the config and the shard index. The engine can derive the geometry without config.json;
        // this extension requires it, because a missing file means an incomplete download, so the request is refused here, not run and left to time out.
        if (LongCatVideoResolver.IsDitFile(input.Get(T2IParamTypes.Model)?.RawFilePath))
        {
            string videoMissing = LongCatVideoResolver.RefusalFor(LongCatVideoResolver.Resolve(input.Get(T2IParamTypes.Model).RawFilePath, File.Exists));
            if (videoMissing is not null)
            {
                input.RefusalReasons.Add("HartsyInference: " + videoMissing);
                return false;
            }
        }
        // MovieRoll: only the distilled text-to-video file runs, it must carry the video class, and it takes no negative prompt, component pick
        // or schedule of its own. Init images, LoRAs and refiners are refused by the checks below; samplers by the check above.
        if (family.Id == MovieRollResolver.FamilyId)
        {
            T2IModel movieRoll = input.Get(T2IParamTypes.Model);
            VideoModelDescriptor descriptor = (VideoModelDescriptor)ModelSupport.Describe(movieRoll, family);
            IReadOnlyList<string> reasons = MovieRollResolver.Refusals(new MovieRollResolver.Request(movieRoll.RawFilePath,
                movieRoll.ModelClass?.CompatClass?.ID, input.Get(T2IParamTypes.NegativePrompt),
                input.Get(T2IParamTypes.VAE) is not null, input.Get(T2IParamTypes.QwenModel) is not null,
                MovieRollSchedule(input, descriptor)));
            if (reasons.Count > 0)
            {
                foreach (string reason in reasons)
                {
                    input.RefusalReasons.Add("HartsyInference: " + reason);
                }
                return false;
            }
        }
        // LongCat-Video-Avatar: the Init Image is the identity, the Video Audio Reference is the driving speech, and the checkpoint must be complete.
        // Every avatar reason is collected, then the request is refused once.
        T2IModel longCatModel = input.Get(T2IParamTypes.Model);
        if (IsLongCatAvatar(input))
        {
            int avatarReasonsBefore = input.RefusalReasons.Count;
            if (input.Get(T2IParamTypes.InitImage) is null)
            {
                input.RefusalReasons.Add("HartsyInference: LongCat-Video-Avatar needs an Init Image, the person to animate. It has no text-to-video mode.");
            }
            if (input.Get(HartsyInference.VideoAudioReferenceParam) is null)
            {
                input.RefusalReasons.Add("HartsyInference: LongCat-Video-Avatar needs Driving Audio: set Video Audio Reference to the speech clip it lip-syncs to.");
            }
            try
            {
                string missingWhy = LongCatAvatarResolver.RefusalFor(LongCatAvatarResolver.Resolve(longCatModel.RawFilePath, File.Exists));
                if (missingWhy is not null)
                {
                    input.RefusalReasons.Add("HartsyInference: " + missingWhy);
                }
            }
            catch (InvalidOperationException ex)
            {
                input.RefusalReasons.Add("HartsyInference: " + ex.Message);
            }
            (int lengthWidth, int lengthHeight) = LongCatSize(input);
            if (LongCatAvatarLength.Refusal(RequestedLongCatFrames(input), lengthWidth, lengthHeight) is string lengthWhy)
            {
                input.RefusalReasons.Add("HartsyInference: " + lengthWhy);
            }
            if (input.RefusalReasons.Count > avatarReasonsBefore)
            {
                return false;
            }
        }
        // Init and end-frame conditioning are per family. Without this check the Engine would silently generate text-to-video.
        // Checkpoint-aware: Wan's Animate, VACE and S2V variants share compat classes, so the engine's header sniff decides.
        VideoFeatures videoSupported = ModelSupport.SupportedVideoFeatures(input.Get(T2IParamTypes.Model));
        // LTX-2.5 ships as four files and is handed to the Engine as a folder. Reference media rides the prompt box
        // (core's PromptImages/Audios/Videos carriers), so these checks read what the user attached there.
        bool hasRefImages = input.TryGet(T2IParamTypes.PromptImages, out List<Image> refImgs) && refImgs is { Count: > 0 };
        bool hasRefAudios = input.TryGet(T2IParamTypes.PromptAudios, out List<AudioFile> refAuds) && refAuds is { Count: > 0 };
        bool hasRefVideos = input.TryGet(T2IParamTypes.PromptVideos, out List<VideoFile> refVids) && refVids is { Count: > 0 };
        // On an Animate checkpoint a prompt-attached image is the character reference (BuildVideoRequest consumes
        // it as such, mirroring core's PromptImages-as-Wan-reference convention), not a ReferenceImages request.
        bool animateCheckpoint = compat.StartsWith("wan-2", StringComparison.Ordinal) && (videoSupported & VideoFeatures.DrivingVideo) != 0;
        (VideoFeatures Feature, string Name, bool Requested)[] videoChecks =
        [
            (VideoFeatures.InitImage, "image-to-video (Init Image)", input.Get(T2IParamTypes.InitImage) is not null),
            (VideoFeatures.EndFrame, "end-frame conditioning (Video End Image)", GetVideoEndImage(input) is not null),
            (VideoFeatures.ReferenceImages, "reference images (attached to the prompt)", hasRefImages && !animateCheckpoint),
            (VideoFeatures.ReferenceVideos, "reference videos (attached to the prompt)", hasRefVideos),
            (VideoFeatures.ReferenceAudios, "reference audio (attached to the prompt, or Video Audio Reference)",
                hasRefAudios || ((videoSupported & VideoFeatures.DrivingAudio) == 0 && input.Get(HartsyInference.VideoAudioReferenceParam) is not null)),
            (VideoFeatures.DrivingVideo, "Wan-Animate driving (Animate Reference Image / Pose Video / Face Video)",
                input.Get(HartsyInference.AnimateReferenceImageParam) is not null
                || input.Get(HartsyInference.AnimatePoseVideoParam) is not null
                || input.Get(HartsyInference.AnimateFaceVideoParam) is not null
                || (animateCheckpoint && hasRefImages)),
            (VideoFeatures.LongFormChain, "long-form chaining (H3 Chain Total Frames)",
                input.TryGet(HartsyInference.H3ChainTotalFramesParam, out int chainCheck) && chainCheck > 0),
            (VideoFeatures.DrivingAudio, "vocal separation of driving audio (Separate Vocals)",
                input.Get(HartsyInference.SeparateVocalsParam, false)),
        ];
        foreach ((VideoFeatures feature, string name, bool requested) in videoChecks)
        {
            if (requested && (videoSupported & feature) == 0)
            {
                // For H3 the limit is the checkpoint, not the architecture, so the hint points at the sibling checkpoint.
                string h3Hint = family.Id == "minimax-h3"
                    ? " MiniMax-H3 ships this as two checkpoints: fl2va does start/end frames, ref2va does reference"
                        + " media. Load the other one for this."
                    : " Remove it or pick a video model from a supported architecture.";
                input.RefusalReasons.Add(
                    $"HartsyInference: {name} isn't supported by this checkpoint (architecture '{compat}', engine "
                    + $"family '{family.Id}'). It applies: "
                    + $"{(videoSupported == VideoFeatures.None ? "text-to-video only" : videoSupported.ToString())}."
                    + h3Hint);
                return false;
            }
        }
        if (input.Get(HartsyInference.SeparateVocalsParam, false))
        {
            if (input.Get(HartsyInference.VideoAudioReferenceParam) is null)
            {
                input.RefusalReasons.Add("HartsyInference: Separate Vocals works on the driving speech, and no Video Audio Reference is set. "
                    + "Set one, or turn Separate Vocals off.");
                return false;
            }
            // The engine downloads the separator when it finds none; refuse instead, naming where to put it.
            if (SeparatorMissingRefusal() is string separatorWhy)
            {
                input.RefusalReasons.Add("HartsyInference: " + separatorWhy);
                return false;
            }
        }
        // Feature-driven: MiniMax-H3 merges LoRAs, other video families do not read them, and silently dropping a LoRA is worse than refusing it.
        if (input.TryGet(T2IParamTypes.Loras, out List<string> loras) && loras is not null && loras.Count > 0
            && (videoSupported & VideoFeatures.Lora) == 0)
        {
            input.RefusalReasons.Add(
                $"HartsyInference: LoRAs aren't supported on architecture '{compat}' (engine family '{family.Id}'), because "
                + "that family's recipe never merges them. Remove the LoRA selection.");
            return false;
        }
        if (input.Get(T2IParamTypes.RefinerModel) is not null)
        {
            input.RefusalReasons.Add("HartsyInference: refiners can't run over video outputs. Remove the Refiner Model selection.");
            return false;
        }
        return true;
    }

    /// <summary>The refusal for Separate Vocals when the Kim_Vocal_2 file is in neither place the engine reads it from, else null.</summary>
    /// <remarks>The audio models folder is resolved as the engine resolves it (the models root the backend set, then the audio folder in
    /// any case); the cache root is the engine's own <see cref="AudioModelCache.CacheRoot"/>. Nothing is created or downloaded.</remarks>
    private static string SeparatorMissingRefusal()
    {
        string placed = KimVocal2Files.PlacedPath(ModelFolders.Under(RepoPaths.ModelsRoot(), ModelFolders.Audio));
        string cached = KimVocal2Files.CachePath(AudioModelCache.CacheRoot);
        return KimVocal2Files.MissingRefusal(placed, cached, KimVocal2Files.IsUsableFile);
    }

    /// <summary>Checks each composition object against the features the family's Engine recipe declares, and refuses by name.</summary>
    /// <remarks>Driven by <see cref="IArchitectureRecipe.Supports"/>, so it never claims more than the Engine applies.</remarks>
    /// <summary>Refuses core's SeedVR upscale methods this backend has no pass for: the latent and PiD ones. Only checked when the
    /// pass runs at a size change, since a method only applies then.</summary>
    private static bool ValidateSeedVrMethod(T2IParamInput input)
    {
        if (!SeedVrPass.IsActive(input))
        {
            return true;
        }
        double scale = input.Get(ComfyUIBackendExtension.SeedVRUpscale, 1) / input.Get(ComfyUIBackendExtension.SeedVRPreDownscale, 1);
        if (Math.Abs(scale - 1.0) <= 1e-6)
        {
            return true;
        }
        string method = input.Get(ComfyUIBackendExtension.SeedVRUpscaleMethod, "pixel-lanczos").Trim();
        if (method.StartsWith("latent", StringComparison.OrdinalIgnoreCase) || method.StartsWith("pidmodel", StringComparison.OrdinalIgnoreCase))
        {
            input.RefusalReasons.Add(
                $"HartsyInference: the SeedVR upscale method '{method}' needs a latent or PiD pass this engine does not run. "
                + "Pick a Pixel or Model method.");
            return false;
        }
        return true;
    }

    /// <summary>Refuses an Open Vision Banana request it cannot run: a negative prompt, seamless tiling, a task with no photo, segment
    /// classes the legend prompt cannot carry, or a finishing pass a task run would skip. The engine's feature list refuses the rest
    /// (masks, ControlNet, a denoise Init Image Mode).</summary>
    private static bool ValidateOvb(T2IParamInput input)
    {
        OvbResolver.TaskKind task = OvbTaskOf(input);
        string prompt = input.Get(T2IParamTypes.Prompt) ?? "";
        int promptImages = input.TryGet(T2IParamTypes.PromptImages, out List<Image> images) && images is not null
            ? images.Count(i => i is not null) : 0;
        bool seamless = input.TryGet(T2IParamTypes.SeamlessTileable, out string tiling) && OvbResolver.SeamlessRequested(tiling);
        IReadOnlyList<string> refusals = OvbResolver.Refusals(new OvbResolver.Request(task, prompt,
            input.Get(T2IParamTypes.NegativePrompt), input.Get(T2IParamTypes.InitImage) is not null, promptImages,
            seamless, OvbSkippedPasses(input)));
        string problem = refusals.Count > 0 ? refusals[0]
            : task == OvbResolver.TaskKind.Segment ? OvbGenerator.SegmentPromptProblem(prompt) : null;
        if (problem is null)
        {
            return true;
        }
        input.RefusalReasons.Add($"HartsyInference: {problem}");
        return false;
    }

    /// <summary>The finishing passes <paramref name="input"/> turns on that <see cref="GenerateImage"/> runs and an OVB task run does
    /// not, by their names on the gen page: Remove Background, a refiner-less Refiner Upscale, the restore model and SeedVR.</summary>
    private static IReadOnlyList<string> OvbSkippedPasses(T2IParamInput input) => OvbResolver.SkippedPasses(
        input.Get(T2IParamTypes.RemoveBackground, false), input.Get(T2IParamTypes.RefinerModel) is not null,
        input.TryGet(T2IParamTypes.RefinerUpscale, out double upscale) ? upscale : null,
        input.TryGet(HartsyInference.RestoreModelParam, out string restoreModel) ? restoreModel : null, SeedVrPass.IsActive(input),
        T2IParamTypes.RemoveBackground.Type.Name, T2IParamTypes.RefinerUpscale.Type.Name, HartsyInference.RestoreModelParam.Type.Name);

    private static bool ValidateImageFeatures(T2IParamInput input, string compat, ModelSupport.Family family)
    {
        if (!ValidateSamplingChoice(input, family))
        {
            return false;
        }
        // The finishing passes this extension runs after the engine returns would replace or resize Ming-Image's output and alpha, so each is refused by name.
        IReadOnlyList<string> finishing = OvbSkippedPasses(input);
        if (family.Id == MingImageClassification.EngineFamilyId && finishing.Count > 0)
        {
            input.RefusalReasons.Add(
                $"HartsyInference: {string.Join(", ", finishing)} isn't supported on Ming-Image. Its image and alpha come from the engine and must reach "
                + "Swarm unchanged. Remove it, or pick another model.");
            return false;
        }
        if (ModelSupport.IsOvb(input.Get(T2IParamTypes.Model)) && !ValidateOvb(input))
        {
            return false;
        }
        // Refiner Upscale without a refiner model is a pixel-space pass (Real-ESRGAN or SeedVR2). The latent methods need a
        // refiner's re-denoise, which this backend does not do, so refuse them and let Comfy serve.
        if (input.Get(T2IParamTypes.RefinerModel) is null
            && input.TryGet(T2IParamTypes.RefinerUpscale, out double upscale) && upscale > 1.0 + 1e-6
            && input.TryGet(ComfyUIBackendExtension.RefinerUpscaleMethod, out string upscaleMethod)
            && upscaleMethod is not null && upscaleMethod.StartsWith("latent", StringComparison.OrdinalIgnoreCase))
        {
            input.RefusalReasons.Add(
                $"HartsyInference: the '{upscaleMethod}' upscale method needs a refiner model's latent pass. Without a "
                + "refiner this backend upscales in pixel space. Pick a Pixel, Model, Real-ESRGAN or SeedVR2 method.");
            return false;
        }
        // A refiner model must come from a family whose recipe can consume an init image (the PostApply hand-off).
        // Refusing here names the model; the engine-side check would fail mid-generation.
        if (input.Get(T2IParamTypes.RefinerModel) is T2IModel refModel && refModel is not null)
        {
            ModelSupport.Family refFamily = ModelSupport.Resolve(refModel.ModelClass?.CompatClass?.ID);
            // The classic SDXL refiner checkpoint is the internal pair; it has no Img2Img bit but is fully handled.
            bool isSdxlRefinerClass = refModel.ModelClass?.CompatClass?.ID == "stable-diffusion-xl-v1-refiner";
            if (!isSdxlRefinerClass)
            {
                if (refFamily is null || refFamily.Kind != ModelSupport.Kind.Image)
                {
                    input.RefusalReasons.Add(
                        $"HartsyInference: refiner model '{refModel.Name}' has no image-family mapping, so it can't run a refine pass.");
                    return false;
                }
                ImageFeatures refFeatures = ModelSupport.SupportedFeatures(refModel);
                if ((refFeatures & (ImageFeatures.Img2Img | ImageFeatures.RefEdit)) == 0)
                {
                    input.RefusalReasons.Add(
                        $"HartsyInference: '{refModel.Name}' ({refFamily.Id}) can't be a refiner, because its recipe has no "
                        + "img2img path to consume the base image with. Pick a model whose family supports Init Image.");
                    return false;
                }
            }
        }
        ImageFeatures supported = ModelSupport.SupportedFeatures(input.Get(T2IParamTypes.Model));
        List<(ImageFeatures Feature, string Name, bool Requested)> checks =
        [
            (ImageFeatures.Lora, "LoRAs", input.TryGet(T2IParamTypes.Loras, out List<string> loras) && loras is not null && loras.Count > 0),
            (ImageFeatures.ControlNet, "ControlNet", AnyControlNetSelected(input)),
            // Prompt images are either adapter conditioning or edit references, depending on the family, so either bit satisfies the slot.
            (ImageFeatures.IpAdapter | ImageFeatures.RefEdit, "IP-Adapter / reference image prompting",
                input.TryGet(T2IParamTypes.PromptImages, out List<Image> imgs) && imgs is not null && imgs.Count > 0),
            (ImageFeatures.Refiner, "Refiners", input.Get(T2IParamTypes.RefinerModel) is not null),
            // An Init Image is satisfied by either mode: strength-based img2img, or reference editing on an edit model where Creativity does not apply.
            (ImageFeatures.Img2Img | ImageFeatures.RefEdit, "img2img (Init Image)", input.Get(T2IParamTypes.InitImage) is not null),
            (ImageFeatures.Inpaint, "inpainting (Mask Image)", input.Get(T2IParamTypes.MaskImage) is not null),
            (ImageFeatures.Regional, "regional / segment prompting",
                HasRegionalSyntax(input.Get(T2IParamTypes.Prompt)) || HasRegionalSyntax(input.Get(T2IParamTypes.NegativePrompt))),
            (ImageFeatures.VariationSeed, "Variation Seed",
                input.TryGet(T2IParamTypes.VariationSeedStrength, out double varStrength) && varStrength > 0
                && input.TryGet(T2IParamTypes.VariationSeed, out long _)),
        ];
        foreach ((ImageFeatures feature, string name, bool requested) in checks)
        {
            if (requested && (supported & feature) == 0)
            {
                input.RefusalReasons.Add(
                    $"HartsyInference: {name} isn't supported on architecture '{compat}' (engine family '{family.Id}'). "
                    + $"That family's recipe applies: {(supported == ImageFeatures.None ? "text-to-image only" : supported.ToString())}. "
                    + "Remove it or pick a model from a supported architecture.");
                return false;
            }
        }
        // An explicit init-image mode must match the family: reference needs RefEdit, denoise needs Img2Img.
        // RefEdit-only families ignore Mode, so "denoise" there would silently run as an edit.
        if (input.Get(T2IParamTypes.InitImage) is not null
            && input.TryGet(HartsyInference.InitImageModeParam, out string initMode))
        {
            if (initMode == "reference" && (supported & ImageFeatures.RefEdit) == 0)
            {
                input.RefusalReasons.Add(
                    $"HartsyInference: reference-edit Init Image Mode isn't supported on '{compat}' (engine family '{family.Id}'), because "
                    + "that family only does strength-based img2img. Set Init Image Mode to denoise or auto.");
                return false;
            }
            if (initMode == "denoise" && (supported & ImageFeatures.Img2Img) == 0)
            {
                input.RefusalReasons.Add(
                    $"HartsyInference: denoise Init Image Mode isn't supported on '{compat}' (engine family '{family.Id}'), because "
                    + "that family is a reference-edit model with no denoise-strength path. Set Init Image Mode to reference or auto.");
                return false;
            }
        }
        return ValidateImageInputs(input, compat, family, supported);
    }

    /// <summary>Refuses image inputs the resolved variant would drop: prompt images on a family that only edits the Init Image, or more images than it reads.</summary>
    /// <remarks>Limits are the engine's own <see cref="ImageInputs.LimitsFor"/>. A base Qwen-Image build needs no check here: its variant lacks
    /// <see cref="ImageFeatures.RefEdit"/>, so the feature checks already refuse reference editing.</remarks>
    private static bool ValidateImageInputs(T2IParamInput input, string compat, ModelSupport.Family family, ImageFeatures supported)
    {
        T2IModel model = input.Get(T2IParamTypes.Model);
        if (model is null)
        {
            return true;
        }
        bool hasInit = input.Get(T2IParamTypes.InitImage) is not null;
        // Prompt images count only where they become edit references; elsewhere they are IP-Adapter input, gated above.
        int promptImages = (supported & ImageFeatures.RefEdit) != 0
            && input.TryGet(T2IParamTypes.PromptImages, out List<Image> imgs) && imgs is not null
            ? imgs.Count(i => i is not null) : 0;
        ImageInputLimits limits = ImageInputs.LimitsFor(model, family);
        if (!hasInit && promptImages > 0 && limits.ReferencesRequireInitImage)
        {
            input.RefusalReasons.Add(
                $"HartsyInference: '{compat}' (engine family '{family.Id}') edits the Init Image and never reads prompt "
                + "images on their own. Attach the image as the Init Image instead.");
            return false;
        }
        int images = (hasInit ? 1 : 0) + promptImages;
        if (images > limits.MaxImages)
        {
            input.RefusalReasons.Add(
                $"HartsyInference: '{compat}' (engine family '{family.Id}') reads at most {limits.MaxImages} input "
                + $"image{(limits.MaxImages == 1 ? "" : "s")} (Init Image plus prompt images); this request has {images}. "
                + $"Remove {images - limits.MaxImages}.");
            return false;
        }
        return true;
    }

    /// <summary>True when any of Swarm's ControlNet slots has a model picked.</summary>
    private static bool AnyControlNetSelected(T2IParamInput input)
    {
        T2IParamTypes.ControlNetParamHolder[] holders = T2IParamTypes.Controlnets;
        if (holders is null)
        {
            return false;
        }
        foreach (T2IParamTypes.ControlNetParamHolder holder in holders)
        {
            if (holder?.Model is not null && input.Get(holder.Model) is not null)
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>Refuses any comfyui-tagged param that is set and that this backend cannot service, routing the request to Comfy.</summary>
    /// <remarks>Driven by each param's own FeatureFlag, so new Comfy params are covered automatically. "comfyui" is advertised so such requests reach this check.</remarks>
    private static bool ValidateComfyOnlyParams(T2IParamInput input)
    {
        // Params actually set on the request, keyed by cleaned param ID.
        Dictionary<string, object> setParams = input.InternalSet.ValuesInput;

        // Explicit safety net: never accept a custom ComfyUI workflow, raw or via the stored-workflow selector.
        foreach (string wfKey in new[] { "comfyworkflowraw", "comfyuicustomworkflow" })
        {
            if (setParams.TryGetValue(wfKey, out object wfVal) && !string.IsNullOrWhiteSpace($"{wfVal}"))
            {
                input.RefusalReasons.Add(
                    "HartsyInference: custom workflows aren't supported by this engine. "
                    + "Remove the custom workflow and try again.");
                return false;
            }
        }
        foreach (string paramId in setParams.Keys.ToArray())
        {
            if (HonoredComfyParams.Contains(paramId))
            {
                continue;
            }
            if (!T2IParamTypes.TryGetType(paramId, out T2IParamType pType, input) || pType.FeatureFlag is null)
            {
                continue;
            }
            if (!pType.FeatureFlag.Split(',').Contains("comfyui"))
            {
                continue;
            }
            string valStr = $"{setParams[paramId]}";
            // Skip params left at their default or ignore value, as they have no effect.
            if (valStr == pType.Default || (pType.IgnoreIf is not null && valStr == pType.IgnoreIf))
            {
                continue;
            }
            input.RefusalReasons.Add(
                $"HartsyInference: the '{pType.Name}' setting isn't supported by this engine. "
                + "Remove it and try again.");
            return false;
        }
        return true;
    }

    // ─────────────────────────────── 6. Engine auto-update ───────────────────────────────

    /// <summary>Checks NuGet for a newer HartsyInference engine and, when <c>AutoUpdate</c> opts in, stages a rebuild of this extension against it.</summary>
    /// <remarks>The engine is an in-process library, so a staged update takes effect on the next SwarmUI start. 'aggressive' also
    /// calls <see cref="Program.RequestRestart"/>. Returns true when a newer engine was staged and this backend must refuse to run on the old one.
    /// Returns false when up to date, when staging failed, when a restart is already underway, or when the boot-loop guard trips.</remarks>
    private async Task<bool> MaybeAutoUpdateEngine()
    {
        string mode = (Settings?.AutoUpdate ?? "false").Trim().ToLowerInvariant();
        if (mode is "false" or "" or "0" or "no" or "off")
        {
            return false;
        }
        bool aggressive = mode is "aggressive" or "force";
        // Boot-loop guard: 'aggressive' records the target version before restarting. Coming back still behind that exact
        // version means the restore is not advancing, so do not auto-restart again.
        string updateMarker = Path.Combine(
            Path.GetDirectoryName(typeof(HartsyInferenceBackend).Assembly.Location) ?? ".",
            ".hartsy-engine-update-pending");
        try
        {
            string loaded = LoadedEngineVersion();
            string latest = await LatestEnginePackageVersion();
            AddLoadStatus($"Auto-update: loaded engine={loaded ?? "unknown"}, latest published={latest ?? "unknown"}.");
            if (latest is null)
            {
                AddLoadStatus("Auto-update: could not query NuGet; skipping.");
                return false;
            }
            if (loaded is not null && !IsNewerAlpha(latest, loaded))
            {
                // Up to date: any prior staged update applied, so clear the marker.
                if (File.Exists(updateMarker))
                {
                    try { File.Delete(updateMarker); }
                    catch (Exception mEx) { HartsyLogs.Debug($"Auto-update: couldn't clear update marker: {mEx.Message}"); }
                }
                AddLoadStatus("Auto-update: engine is already up to date.");
                return false;
            }
            string pending = File.Exists(updateMarker) ? File.ReadAllText(updateMarker).Trim() : null;
            if (aggressive && string.Equals(pending, latest, StringComparison.Ordinal))
            {
                HartsyLogs.Warning($"Auto-update: engine {latest} was already staged on a previous restart but the running engine is still {loaded}. "
                    + $"Not auto-restarting again (avoiding a boot loop). The rebuild's NuGet restore isn't resolving {latest}.");
                AddLoadStatus($"Auto-update: {latest} did not apply after a restart. Auto-restart paused to avoid a loop (see logs).");
                return false; // run degraded on the old engine rather than bricking the backend
            }

            string csproj = ExtensionProjectPath();
            if (csproj is null)
            {
                HartsyLogs.Warning("Auto-update: the extension's '.csproj' file was not found next to the assembly; cannot rebuild.");
                return false;
            }
            AddLoadStatus($"Auto-update: verifying engine {latest} compiles against this extension (this can take a minute)...");
            string dir = Path.GetDirectoryName(csproj);
            // Verification build before touching anything: a new engine can have breaking API changes. This writes to the csproj's
            // default output, not Swarm's load folder. RestoreForceEvaluate re-resolves the floating alpha.* versions.
            (int code, string output) = await RunDotnet($"build \"{csproj}\" -c Release /p:RestoreForceEvaluate=true", dir);
            if (code != 0)
            {
                HartsyLogs.Warning($"Auto-update: engine {latest} does not compile against this extension; staying on the current engine. Build output:\n{output}");
                AddLoadStatus($"Auto-update: engine {latest} failed to compile. Keeping the current engine (see logs).");
                return false;
            }

            // The engine is in-process and cannot hot-swap. SwarmUI's ExtensionsManager.BuildExtension skips rebuilds by the
            // extension's git commit hash, not the engine version, so the cached build must be invalidated.
            string selfDll = typeof(HartsyInferenceBackend).Assembly.Location;
            try
            {
                // Unlinking a loaded assembly is allowed on Linux: the process keeps its mapping, and the file is gone for the next start.
                if (File.Exists(selfDll))
                {
                    File.Delete(selfDll);
                }
            }
            catch (Exception delEx)
            {
                HartsyLogs.Warning($"Auto-update: couldn't invalidate cached build '{selfDll}' ({delEx.Message}). "
                    + $"Delete that file (or its folder under src/bin/extensions/) and restart to load engine {latest}.");
                AddLoadStatus($"Auto-update: couldn't invalidate cached build. Delete '{Path.GetFileName(selfDll)}' manually and restart.");
                return false;
            }
            HartsyLogs.Info($"Engine {latest} verified and the cached extension build was invalidated. SwarmUI will rebuild against the new engine on next start (an in-process library cannot be hot-swapped).");
            if (aggressive)
            {
                HartsyLogs.Info("AutoUpdate is set to 'aggressive', so requesting a SwarmUI restart to rebuild and load the new engine.");
                AddLoadStatus($"Auto-update: engine {latest} verified. Restarting SwarmUI to rebuild and apply.");
                try { File.WriteAllText(updateMarker, latest); }
                catch (Exception mEx) { HartsyLogs.Debug($"Auto-update: couldn't write update marker: {mEx.Message}"); }
                Program.RequestRestart();
                return false; // process is restarting; no need to error the backend
            }
            AddLoadStatus($"Auto-update: engine {latest} staged. RESTART SwarmUI to load it.");
            return true; // staged but not loaded: caller errors the backend so it won't run stale
        }
        catch (Exception ex)
        {
            HartsyLogs.Warning($"Auto-update failed; continuing with the current engine: {ex.ReadableString()}");
            AddLoadStatus("Auto-update: failed (continuing with the current engine).");
            return false;
        }
    }

    /// <summary>The NuGet version baked into the loaded engine assembly (e.g. "1.0.0-alpha.11"), or null.</summary>
    private static string LoadedEngineVersion()
    {
        Assembly asm = typeof(IBackend).Assembly;
        string info = asm.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion;
        // Informational version may carry a build-metadata suffix ("1.0.0-alpha.11+abc123"); trim it.
        if (info is not null)
        {
            int plus = info.IndexOf('+');
            if (plus >= 0)
            {
                info = info[..plus];
            }
        }
        return info;
    }

    /// <summary>Queries NuGet's flat-container index for the highest published HartsyInference version.</summary>
    private static async Task<string> LatestEnginePackageVersion()
    {
        try
        {
            using HttpClient http = new() { Timeout = TimeSpan.FromSeconds(20) };
            string json = await http.GetStringAsync("https://api.nuget.org/v3-flatcontainer/hartsyinference/index.json");
            JObject parsed = JObject.Parse(json);
            if (parsed["versions"] is not JArray versions)
            {
                return null;
            }
            string best = null;
            foreach (JToken v in versions)
            {
                string s = v.ToString();
                if (best is null || IsNewerAlpha(s, best))
                {
                    best = s;
                }
            }
            return best;
        }
        catch (Exception ex)
        {
            HartsyLogs.Warning($"Auto-update: NuGet version query failed; continuing with the current engine: {ex.ReadableString()}");
            return null;
        }
    }

    /// <summary>True if <paramref name="candidate"/> is a newer "1.0.0-alpha.N" than <paramref name="current"/>. Unparseable forms fall back to an ordinal compare.</summary>
    private static bool IsNewerAlpha(string candidate, string current)
    {
        static int Num(string v)
        {
            int dash = v.LastIndexOf("alpha.", StringComparison.OrdinalIgnoreCase);
            if (dash < 0)
            {
                return -1;
            }
            string tail = v[(dash + "alpha.".Length)..];
            int dot = tail.IndexOfAny(['.', '-', '+']);
            if (dot >= 0)
            {
                tail = tail[..dot];
            }
            return int.TryParse(tail, out int n) ? n : -1;
        }
        int a = Num(candidate), b = Num(current);
        if (a >= 0 && b >= 0)
        {
            return a > b;
        }
        return string.CompareOrdinal(candidate, current) > 0;
    }

    /// <summary>Locates this extension's <c>.csproj</c> by walking up from the loaded assembly's directory.</summary>
    private static string ExtensionProjectPath()
    {
        string dir = Path.GetDirectoryName(typeof(HartsyInferenceBackend).Assembly.Location);
        for (int i = 0; i < 8 && dir is not null; i++)
        {
            string[] found = Directory.GetFiles(dir, "*.csproj", SearchOption.TopDirectoryOnly);
            if (found.Length > 0)
            {
                return found[0];
            }
            dir = Path.GetDirectoryName(dir);
        }
        return null;
    }

    /// <summary>Runs <c>dotnet &lt;args&gt;</c> in <paramref name="workDir"/> and returns (exitCode, combined output).</summary>
    private static async Task<(int Code, string Output)> RunDotnet(string args, string workDir)
    {
        System.Diagnostics.ProcessStartInfo psi = new("dotnet", args)
        {
            WorkingDirectory = workDir,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        using System.Diagnostics.Process proc = System.Diagnostics.Process.Start(psi);
        string stdout = await proc.StandardOutput.ReadToEndAsync();
        string stderr = await proc.StandardError.ReadToEndAsync();
        await proc.WaitForExitAsync();
        return (proc.ExitCode, (stdout + "\n" + stderr).Trim());
    }
}
