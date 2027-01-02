using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Threading;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>Translate administrator settings once for both forecast and execution. Placement,
/// unit parsing and resource admission belong to the engine.</summary>
internal static class BackendMemory
{
    /// <summary>Ask the engine to release the image pipeline at its last lease. The recipe lever alone
    /// cannot evict cached pipelines for models such as SD 1.5.</summary>
    internal static MemoryPolicy ImageRetention(VramPolicy backend, VramOverrides request)
    {
        VramPolicy effective = VramPolicyResolver.Apply(backend ?? VramPolicy.For(VramTier.Auto), request);
        return effective.FreeAfterGeneration == LeverState.On && request?.KeepResident != LeverState.On
            ? new MemoryPolicy { Retention = "unload" } : null;
    }

    /// <summary>Idle and explicit cleanup must never sweep device allocations while a job owns them.</summary>
    internal static bool TryRelease(SemaphoreSlim generation, Func<bool> release)
    {
        if (!generation.Wait(0)) return false;
        try
        {
            return release();
        }
        finally
        {
            generation.Release();
        }
    }

    private static string Optional(string value)
        => string.IsNullOrWhiteSpace(value) || value.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase)
            ? null : value.Trim().ToLowerInvariant();

    public static MemoryPolicy Create(string devices = null, bool multiGpu = true, bool cpuOffload = true, bool storageOffload = true,
        string vramLimit = null, string vramReserve = null, string ramLimit = null, string ramReserve = null, string pinnedRamLimit = null)
    {
        MemoryPolicy policy = new()
        {
            Devices = Optional(devices)?.Split(',').Select(device => device.Trim()).ToArray(),
            MultiGpu = multiGpu ? null : "off",
            CpuOffload = cpuOffload ? null : "off",
            StorageOffload = storageOffload ? null : "off",
            VramLimit = Optional(vramLimit),
            VramReserve = Optional(vramReserve),
            RamLimit = Optional(ramLimit),
            RamReserve = Optional(ramReserve),
            PinnedRamLimit = Optional(pinnedRamLimit),
        };
        return policy == new MemoryPolicy() ? null : policy.Snapshot();
    }

    /// <summary>ComputeBackend names a kind only. WithOrdinal would silently replace an embedded device id with GPU_ID.</summary>
    internal static (string Backend, int? Ordinal) PrimaryChoice(string computeBackend, string gpuId)
    {
        string kind = Optional(computeBackend) ?? "auto";
        if (BackendFactory.HasExplicitOrdinal(kind) || !BackendFactory.IsValidSelector(kind))
            throw new ArgumentException("ComputeBackend must be Auto, CUDA, Vulkan or CPU. Select the device separately in GPU_ID.");
        if (kind == "cpu" || Optional(gpuId) is null) return (kind, null);
        // Legacy GPU_ID lists select the first card. Component pickers each name exactly one card.
        return (kind, GpuOrdinal("GPU_ID", gpuId.Split(',')[0]));
    }

    internal static int? SecondaryOrdinal(string field, string value) =>
        string.IsNullOrWhiteSpace(value) || value.Trim().Equals("none", StringComparison.OrdinalIgnoreCase)
            ? null : GpuOrdinal(field, value);

    private static int GpuOrdinal(string field, string value)
    {
        if (int.TryParse(value.Trim(), NumberStyles.None, CultureInfo.InvariantCulture, out int ordinal)) return ordinal;
        throw new ArgumentException($"Invalid {field}. Select a non-negative GPU number in the backend settings.");
    }

    /// <summary>For an unrestricted backend the existing probe handles Auto. With a GPU list,
    /// probe only eligible devices, in the configured order. A nonzero saved ordinal is a pin.
    /// Vulkan's zero menu entry is ranked Auto. CUDA's zero menu entry is GPU zero.</summary>
    public static string AllowedSelector(string requested, int ordinal, MemoryPolicy policy,
        Func<int, bool> probeCuda, Func<int?, bool> probeVulkan)
    {
        string kind = BackendFactory.Kind(requested);
        if (policy?.Devices is null || kind == "cpu") return null;
        foreach (string device in policy.Devices)
        {
            string api = BackendFactory.Kind(device);
            int index = BackendFactory.ParseOrdinal(device);
            if (kind != "auto" && kind != api) continue;
            if ((ordinal != 0 || kind == "cuda") && index != ordinal) continue;
            if (kind == "auto" && !(api == "cuda" ? probeCuda(index) : probeVulkan(index))) continue;
            return $"{api}:{index}";
        }
        throw new ArgumentException("No permitted GPU matches the selected compute backend and GPU. Check Allowed GPUs and the primary GPU setting.");
    }

    public static string EngineSelector(string resolved, int ordinal, MemoryPolicy policy, string allowed)
    {
        if (allowed is not null) return allowed;
        if (policy is not null && resolved == "cuda" && ordinal == 0) return "cuda:0";
        return BackendFactory.WithOrdinal(resolved, ordinal);
    }

    /// <summary>The secondary pickers name CUDA devices. A matching Vulkan ordinal is a different selector.</summary>
    public static string CudaSecondary(string primary, int? ordinal)
    {
        if (ordinal is null) return null;
        if (BackendFactory.Kind(primary) != "cuda")
            throw new ArgumentException($"Multi-GPU settings require a CUDA primary. The backend selected {primary}. "
                + "Select CUDA and include both GPUs in Allowed GPUs, or set secondary GPU choices to None.");
        return BackendFactory.ParseOrdinal(primary) == ordinal.Value ? null : BackendFactory.WithOrdinal("cuda", ordinal.Value);
    }

    /// <summary>The lazy engine checks the complete placement against the policy before hardware validation
    /// can provision CUDA for a denied device. The first model shard uses the resolved primary.</summary>
    public static InferenceEngine CreateEngine(string selector, EngineOptions options, Action<string> validate)
    {
        InferenceEngine engine = new(selector, options);
        try
        {
            PlacementConfig placement = engine.Placement;
            validate(engine.BackendSelector);
            if (placement.TextEncoderDevice is string encoder) validate(encoder);
            if (placement.VaeDevice is string vae) validate(vae);
            if (placement.CfgParallelDevice is string cfg) validate(cfg);
            foreach (string shard in placement.ShardDevices.Skip(1)) validate(shard);
            return engine;
        }
        catch
        {
            engine.Dispose();
            throw;
        }
    }

    /// <summary>Route tool previews only to compatible backends, before decoding any inputs.
    /// An incompatible first backend must not block a compatible second one or be reported as busy.</summary>
    internal static T[] CompatiblePreviews<T>(T[] configured, Func<T, string> restriction, out string blockedBy)
    {
        string first = null;
        List<T> eligible = new();
        foreach (T candidate in configured)
        {
            string reason = restriction(candidate);
            if (reason is null) eligible.Add(candidate);
            else first ??= reason;
        }
        blockedBy = eligible.Count == 0 ? first : null;
        return eligible.ToArray();
    }

    internal static string PreviewRefusal(string tool, string restriction)
        => $"{tool} cannot run with this backend's memory settings ({restriction}). Choose a compatible backend.";

    /// <summary>Loxi, PixRenderer and learned annotators use one backend directly. They cannot enforce
    /// a resource budget or move their weights in response to an offload restriction.
    /// Check the validated policy even on a cache hit, before any model access.</summary>
    public static string DirectModelRestriction(MemoryPolicy policy, string selector)
    {
        if (policy is null) return null;
        // Snapshot already validated these byte counts. Zero reserve leaves no headroom,
        // whereas zero limit forbids even the first byte.
        static bool Positive(string size) => size?.Any(c => c is >= '1' and <= '9') == true;
        string kind = BackendFactory.Kind(selector);
        bool cpu = kind == "cpu";
        bool Matches(string device) => BackendFactory.HasExplicitOrdinal(selector)
            && kind == BackendFactory.Kind(device) && BackendFactory.ParseOrdinal(selector) == BackendFactory.ParseOrdinal(device);
        if (!cpu && policy.Devices is not null && !policy.Devices.Any(Matches))
            return "Allowed GPUs";
        if (policy.PrimaryDevice is not null && !Matches(policy.PrimaryDevice))
            return "primary device";
        if (Optional(policy.RamLimit) is not null) return "RAM limit";
        if (Positive(policy.RamReserve)) return "RAM reserve";
        if (Optional(policy.StorageOffload) == "off") return "disabled storage offload";
        if (!cpu)
        {
            if (Optional(policy.VramLimit) is not null) return "VRAM limit";
            if (Positive(policy.VramReserve)) return "VRAM reserve";
            if (Optional(policy.PinnedRamLimit) is not null) return "pinned RAM limit";
            if (Optional(policy.CpuOffload) == "off") return "disabled CPU offload";
        }
        // A direct Loxi caller can also supply a VideoRequest with controls not
        // exposed by these backend settings. There is no request planner here.
        if (Optional(policy.Mode) is not null || Optional(policy.SplitMode) is not null || policy.SplitRatios is not null
            || Optional(policy.CpuCompute) == "off" || Optional(policy.Retention) is not null
            || Optional(policy.ExpertCacheRam) is not null || Optional(policy.ExpertCacheVram) is not null
            || Optional(policy.Prefetch) is not null)
            return "request memory overrides";
        return null;
    }

    /// <summary>Only an explicit request to stream or offload conflicts with disabled CPU offload.
    /// Automatic lever choices remain the engine's decision.</summary>
    public static bool ConflictsWithCpuOffload(MemoryPolicy policy, VramOverrides request)
        => policy?.CpuOffload == "off" && (request?.WeightStreaming == LeverState.On || request?.ActivationOffload == LeverState.On);

    /// <summary>A hard capability refusal, independent of any fit estimate, tier or backend pin.</summary>
    public static string OffloadRefusal(MemoryPolicy policy, VramOverrides request)
        => ConflictsWithCpuOffload(policy, request)
            ? "HartsyInference: This backend disables CPU offload. Set VRAM Weight Streaming "
                + "and VRAM Activation Offload to Auto or Off, or choose a backend that allows CPU offload."
            : null;

    public static bool CanRetry(OutOfVramException failure, CancellationToken cancel)
        => !failure.RetryCannotHelp && !cancel.IsCancellationRequested;

    /// <summary>Keep the engine's admission decision. A driver failure alone cannot tell us whether a
    /// different placement is allowed or whether the recipe could run there.</summary>
    public static string DescribeVramFailure(OutOfVramException failure)
    {
        if (failure.RetryCannotHelp) return failure.Message;
        // The driver can refuse an allocation even when reported free memory exceeds the request.
        string detail = failure.RequestedBytes > 0
            ? $"The driver refused a {Size(failure.RequestedBytes)} allocation with {Size(failure.AvailableBytes)} reported free."
            : failure.Message;
        return $"Out of VRAM on the HartsyInference backend. {detail}\n\nFree VRAM on the selected device before retrying.";

        static string Size(long bytes) => bytes < 1_048_576 ? $"{bytes} B" : $"{bytes / 1_048_576d:0.##} MiB";
    }

    /// <summary>Missing estimates leave a backend eligible unless the same workload already ran out
    /// of memory there. A backend pin or Performance still leaves the decision to the engine.</summary>
    public static bool BypassFitRouting(bool pinned, VramTier tier, MemoryFitVerdict verdict, bool outOfMemory)
        => pinned || tier == VramTier.Performance || (verdict == MemoryFitVerdict.Unknown && !outOfMemory);

    /// <summary>Forecast one LongCat Avatar segment at a time. Speech can extend the chain, but
    /// never the generator's segment, so preflight does not need to decode the driving audio.</summary>
    internal static VideoRequest LongCatFitRequest(VideoRequest request, int? requestedFrames)
    {
        LongCatAvatarLength.Plan length = LongCatAvatarLength.For(requestedFrames, null,
            request.Width ?? LongCatAvatarLength.ReferenceWidth, request.Height ?? LongCatAvatarLength.ReferenceHeight);
        return request with { Frames = length.Frames, ChainTotalFrames = length.ChainTotalFrames };
    }

    /// <summary>Only Ming currently forecasts its selected Ling weights. Pass the same components
    /// as generation so a warm encoder is credited only for the matching pipeline, including its VAE.</summary>
    internal static ComponentOverrides ForecastComponents(string family, Func<ComponentOverrides> read)
        => family == MingImageClassification.EngineFamilyId ? read() : null;

    /// <summary>An allocation failure on one Ming encoder is not evidence against a different package.</summary>
    internal static string ComponentFailureKey(ComponentOverrides components)
        => components is null ? "" : $"|ling={components.Ling?.Length}:{components.Ling}|vae={components.Vae?.Length}:{components.Vae}";

    /// <summary>Never share fit decisions or previous allocation failures across different constraints.</summary>
    public static string ProfileSuffix(MemoryPolicy policy)
    {
        if (policy is null) return "";
        string devices = policy.Devices is null ? "" : string.Join(",", policy.Devices);
        return $"|devices={devices}|multi={policy.MultiGpu}|offload={policy.CpuOffload}|storage={policy.StorageOffload}"
            + $"|vramLimit={policy.VramLimit}|vramReserve={policy.VramReserve}|ramLimit={policy.RamLimit}"
            + $"|ramReserve={policy.RamReserve}|pinned={policy.PinnedRamLimit}";
    }
}
