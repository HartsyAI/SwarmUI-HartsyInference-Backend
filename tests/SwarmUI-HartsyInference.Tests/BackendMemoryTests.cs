using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using Xunit;

namespace SwarmUI_HartsyInference.Tests;

public sealed class BackendMemoryTests
{
    [Fact]
    public void ImageRetentionFollowsTheEffectiveFreeAfterGenerationSetting()
    {
        VramPolicy maximum = VramPolicy.For(VramTier.Maximum);
        Assert.Equal("unload", BackendMemory.ImageRetention(maximum, null).Retention);
        Assert.Equal("unload", BackendMemory.ImageRetention(null, new() { Tier = VramTier.Maximum }).Retention);
        Assert.Equal("unload", BackendMemory.ImageRetention(null, new() { FreeAfterGeneration = LeverState.On }).Retention);
        Assert.Null(BackendMemory.ImageRetention(null, null));
        Assert.Null(BackendMemory.ImageRetention(VramPolicy.For(VramTier.Aggressive), null));
        Assert.Null(BackendMemory.ImageRetention(maximum, new() { Tier = VramTier.Auto }));
        Assert.Null(BackendMemory.ImageRetention(maximum, new() { FreeAfterGeneration = LeverState.Off }));
        Assert.Null(BackendMemory.ImageRetention(maximum, new() { KeepResident = LeverState.On }));
    }

    [Fact]
    public void CleanupCannotOverlapGenerationOrOtherCleanup()
    {
        using SemaphoreSlim gate = new(1, 1);
        gate.Wait();
        Assert.False(BackendMemory.TryRelease(gate, () => throw new Exception()));
        gate.Release();
        Assert.True(BackendMemory.TryRelease(gate, () => !gate.Wait(0)));
        Assert.Throws<InvalidOperationException>(() =>
            BackendMemory.TryRelease(gate, () => throw new InvalidOperationException()));
        Assert.True(gate.Wait(0));
    }

    [Theory]
    [InlineData(17, 49, 49, null)]
    [InlineData(17, 173, null, 173)]
    [InlineData(173, 173, null, 173)]
    [InlineData(null, null, null, null)]
    public void LongCatForecastUsesTheWorkingSegmentInsteadOfTheClipLength(int? swarmFrames, int? requested,
        int? segment, int? chain)
    {
        VideoRequest request = new() { Prompt = "", Frames = swarmFrames };
        VideoRequest planned = BackendMemory.LongCatFitRequest(request, requested);
        Assert.Equal(segment, planned.Frames);
        Assert.Equal(chain, planned.ChainTotalFrames);
    }

    [Fact]
    public void OnlyMingReadsTheGenerationComponentsForItsForecast()
    {
        ComponentOverrides selected = new() { Ling = "Ling-w4a8.safetensors", Vae = "Ming-vae.safetensors" };
        Assert.Same(selected, BackendMemory.ForecastComponents("ming-image", () => selected));
        Assert.Null(BackendMemory.ForecastComponents("ming-image", () => null));
        Assert.Null(BackendMemory.ForecastComponents("zimage", () => throw new InvalidOperationException()));
        Assert.Null(BackendMemory.ForecastComponents("wan-21-14b", () => throw new InvalidOperationException()));
    }

    [Fact]
    public void MingFailuresStayWithTheSelectedEncoderAndVae()
    {
        ComponentOverrides selected = new() { Ling = "Ling-w4a8.safetensors", Vae = "Ming-vae.safetensors" };
        string key = BackendMemory.ComponentFailureKey(selected);
        Assert.Empty(BackendMemory.ComponentFailureKey(null));
        Assert.NotEmpty(key);
        Assert.Equal(key, BackendMemory.ComponentFailureKey(selected with { }));
        Assert.NotEqual(key, BackendMemory.ComponentFailureKey(selected with { Ling = "Ling-int8.safetensors" }));
        Assert.NotEqual(key, BackendMemory.ComponentFailureKey(selected with { Vae = null }));
    }

    [Theory]
    [InlineData(LeverState.On, LeverState.Auto, true)]
    [InlineData(LeverState.Off, LeverState.On, true)]
    [InlineData(LeverState.Auto, LeverState.Off, false)]
    [InlineData(LeverState.Off, LeverState.Off, false)]
    public void OnlyExplicitOffloadConflictsWithBackendRestriction(LeverState streaming, LeverState activation, bool conflicts)
    {
        VramOverrides request = new() { WeightStreaming = streaming, ActivationOffload = activation };
        MemoryPolicy restricted = BackendMemory.Create(cpuOffload: false);
        Assert.Equal(conflicts, BackendMemory.ConflictsWithCpuOffload(restricted, request));
        Assert.False(BackendMemory.ConflictsWithCpuOffload(restricted, null));
        Assert.False(BackendMemory.ConflictsWithCpuOffload(BackendMemory.Create(ramLimit: "4GiB"), request));
        Assert.False(BackendMemory.ConflictsWithCpuOffload(null, request));
    }

    [Fact]
    public void UnassessedBackendsRemainEligibleOnlyWhenTheySupportTheRequestedOffload()
    {
        MemoryPolicy restricted = BackendMemory.Create(cpuOffload: false);
        MemoryPolicy unrestricted = BackendMemory.Create(ramReserve: "1GiB");
        MemoryPolicy[] backends = [restricted, unrestricted];
        foreach (VramOverrides request in new VramOverrides[]
        {
            new() { WeightStreaming = LeverState.On },
            new() { ActivationOffload = LeverState.On },
            new() { WeightStreaming = LeverState.On, Tier = VramTier.Performance },
        })
        {
            Assert.Same(unrestricted, Assert.Single(backends, policy => BackendMemory.OffloadRefusal(policy, request) is null));
            Assert.Contains("disables CPU offload", BackendMemory.OffloadRefusal(restricted, request));
        }
        Assert.Null(BackendMemory.OffloadRefusal(restricted, null));
        Assert.Null(BackendMemory.OffloadRefusal(restricted, new() { WeightStreaming = LeverState.Auto, ActivationOffload = LeverState.Off }));
    }

    [Fact]
    public void ExistingCardsKeepAutoAndTheirProfileKeys()
    {
        Assert.Null(BackendMemory.Create());
        Assert.Null(BackendMemory.Create("  ", vramLimit: " Auto ", ramReserve: ""));
        Assert.Equal("", BackendMemory.ProfileSuffix(null));
    }

    [Fact]
    public void ConstraintsReachTheEngineWithoutRoundingOrReordering()
    {
        MemoryPolicy policy = BackendMemory.Create(" CUDA:2, cuda:0 ", false, false, false, "9GiB", "384MiB", "16GiB", "0", "128MiB");
        Assert.Equal(new[] { "cuda:2", "cuda:0" }, policy.Devices);
        Assert.Equal("off", policy.MultiGpu);
        Assert.Equal("off", policy.CpuOffload);
        Assert.Equal("off", policy.StorageOffload);
        Assert.Equal("9gib", policy.VramLimit);
        Assert.Equal("384mib", policy.VramReserve);
        Assert.Equal("16gib", policy.RamLimit);
        Assert.Equal("0", policy.RamReserve);
        Assert.Equal("128mib", policy.PinnedRamLimit);
        Assert.Throws<ArgumentException>(() =>
        {
            using InferenceEngine engine = new("cuda", 1, new EngineOptions { Memory = policy });
        });
    }

    [Theory]
    [InlineData("cuda:0,")]
    [InlineData("cuda:0,cuda:0")]
    [InlineData("0")]
    [InlineData("cpu")]
    public void InvalidGpuChoicesAreRejected(string devices)
        => Assert.ThrowsAny<ArgumentException>(() => BackendMemory.Create(devices));

    [Fact]
    public void InvalidSizesCannotSilentlyDisableALimit()
        => Assert.ThrowsAny<ArgumentException>(() => BackendMemory.Create(ramLimit: "unknown"));

    [Theory]
    [InlineData("CUDA", "0", "cuda", 0)]
    [InlineData(" auto ", " 2, 1 ", "auto", 2)]
    [InlineData("vulkan", " 01 ", "vulkan", 1)]
    [InlineData("cpu", "-1", "cpu", null)]
    [InlineData(null, null, "auto", null)]
    [InlineData("auto", "Auto", "auto", null)]
    public void PrimaryChoiceKeepsOrdinalsAndLegacyDefaults(string compute, string gpu, string kind, int? ordinal)
        => Assert.Equal((kind, ordinal), BackendMemory.PrimaryChoice(compute, gpu));

    [Theory]
    [InlineData("cuda:1")]
    [InlineData("vulkan:0")]
    [InlineData("auto:2")]
    [InlineData("cuda:1+cuda:2")]
    public void EmbeddedDeviceCannotBeReplacedByDefaultGpu(string compute)
    {
        ArgumentException error = Assert.Throws<ArgumentException>(() => BackendMemory.PrimaryChoice(compute, "0"));
        Assert.Contains("ComputeBackend", error.Message);
        Assert.Contains("GPU_ID", error.Message);
    }

    [Theory]
    [InlineData("-1")]
    [InlineData("2147483648")]
    [InlineData("cuda:1")]
    [InlineData("x,1")]
    [InlineData(",2")]
    [InlineData("1.5")]
    public void InvalidSavedGpuCannotBecomeAutoOrDropASplit(string value)
    {
        ArgumentException main = Assert.Throws<ArgumentException>(() => BackendMemory.PrimaryChoice("auto", value));
        Assert.Contains("GPU_ID", main.Message);
        ArgumentException secondary = Assert.Throws<ArgumentException>(() => BackendMemory.SecondaryOrdinal("DitShardGpuId", value));
        Assert.Contains("DitShardGpuId", secondary.Message);
    }

    [Fact]
    public void SecondaryGpuZeroIsADeviceAndBlankIsNone()
    {
        Assert.Equal(0, BackendMemory.SecondaryOrdinal("VaeGpuId", " 0 "));
        Assert.Null(BackendMemory.SecondaryOrdinal("TextEncoderGpuId", " "));
        Assert.Null(BackendMemory.SecondaryOrdinal("CfgParallelGpuId", "None"));
        Assert.Throws<ArgumentException>(() => BackendMemory.SecondaryOrdinal("VaeGpuId", "1,2"));
    }

    [Fact]
    public void RestrictionsRunBeforeHardwareProbes()
    {
        MemoryPolicy policy = BackendMemory.Create("vulkan:2,cuda:0");
        string device = BackendMemory.AllowedSelector("auto", 2, policy, _ => throw new InvalidOperationException(), id => id == 2);
        Assert.Equal("vulkan:2", device);
        Assert.Throws<ArgumentException>(() => BackendMemory.AllowedSelector("auto", 3, policy,
            _ => throw new InvalidOperationException(), _ => throw new InvalidOperationException()));
        Assert.Throws<ArgumentException>(() => BackendMemory.AllowedSelector("cuda", 0,
            BackendMemory.Create("cuda:2"), null, null));
        Assert.Equal("vulkan:2", BackendMemory.AllowedSelector("vulkan", 0, policy, null, null));
    }

    [Fact]
    public void RestrictedAutoCannotDropASavedCudaSecondaryWhenVulkanHasTheSameOrdinal()
    {
        MemoryPolicy policy = BackendMemory.Create("vulkan:0");
        string primary = BackendMemory.AllowedSelector("auto", 0, policy, _ => throw new InvalidOperationException(), id => id == 0);
        Assert.Equal("vulkan:0", primary);
        Assert.Null(BackendMemory.CudaSecondary(primary, null));
        ArgumentException error = Assert.Throws<ArgumentException>(() => BackendMemory.CudaSecondary(primary, 0));
        Assert.Contains("CUDA primary", error.Message);
        Assert.Contains(primary, error.Message);
    }

    [Theory]
    [InlineData("cuda", 0, null)]
    [InlineData("cuda:0", 0, null)]
    [InlineData("cuda:2", 2, null)]
    [InlineData("cuda:2", 0, "cuda")]
    [InlineData("cuda", 2, "cuda:2")]
    public void OnlyTheSameCudaDeviceIsRedundant(string primary, int secondary, string expected)
        => Assert.Equal(expected, BackendMemory.CudaSecondary(primary, secondary));

    [Fact]
    public void AReserveDoesNotChangeWhichVulkanDeviceIsRanked()
    {
        MemoryPolicy policy = BackendMemory.Create(ramReserve: "512MiB");
        Assert.Equal("vulkan", BackendMemory.EngineSelector("vulkan", 0, policy, null));
        Assert.Equal("vulkan:0", BackendMemory.EngineSelector("vulkan", 0, policy, "vulkan:0"));
        Assert.Equal("cuda:0", BackendMemory.EngineSelector("cuda", 0, policy, null));
        Assert.Equal("cuda:1", BackendMemory.EngineSelector("cuda", 1, policy, null));
    }

    [Theory]
    [InlineData("primary")]
    [InlineData("encoder")]
    [InlineData("vae")]
    [InlineData("cfg")]
    [InlineData("shard")]
    [InlineData("single")]
    public void WholePlacementMustBePermittedBeforeAnyHardwareValidation(string role)
    {
        string primary = role == "vae" ? "vulkan:0" : "cuda:0";
        MemoryPolicy policy = role switch
        {
            "primary" => BackendMemory.Create("cuda:1"),
            "single" => BackendMemory.Create("cuda:0,cuda:1", multiGpu: false),
            _ => BackendMemory.Create(primary),
        };
        PlacementConfig placement = role switch
        {
            "primary" => PlacementConfig.Single,
            "encoder" => new() { TextEncoderDevice = "cuda:1" },
            "cfg" => new() { CfgParallelDevice = "cuda:1" },
            "shard" => new() { EnableDitSharding = true, ShardDevices = [primary, "cuda:1"] },
            _ => new() { VaeDevice = "cuda:1" },
        };
        List<string> validated = [];
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
        {
            using InferenceEngine engine = BackendMemory.CreateEngine(primary,
                new EngineOptions { Memory = policy, Placement = placement }, validated.Add);
        });
        Assert.Contains(role == "single" ? "single-device" : "allowed GPU", error.Message);
        Assert.Empty(validated);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PermittedComponentsAreStillValidatedOnStartup(bool split)
    {
        MemoryPolicy policy = BackendMemory.Create("cuda:2,cuda:0,cuda:1,cuda:3");
        string primary = BackendMemory.AllowedSelector("auto", 0, policy, id => id == 2, null);
        PlacementConfig placement = new()
        {
            TextEncoderDevice = "cuda",
            VaeDevice = "cuda:1",
            CfgParallelDevice = split ? null : "cuda:3",
            EnableDitSharding = split,
            ShardDevices = split ? [primary, "cuda:3"] : [],
        };
        List<string> validated = [];
        using InferenceEngine engine = BackendMemory.CreateEngine(primary,
            new EngineOptions { Memory = policy, Placement = placement }, validated.Add);
        Assert.Equal(new[] { "cuda:2", "cuda", "cuda:1", "cuda:3" }, validated);
    }

    [Fact]
    public void HardwareValidationUsesTheEnginesResolvedOrdinal()
    {
        List<string> validated = [];
        using InferenceEngine engine = BackendMemory.CreateEngine("cuda",
            new EngineOptions { Memory = BackendMemory.Create("cuda:2") }, validated.Add);
        Assert.Equal("cuda:2", Assert.Single(validated));
    }

    [Fact]
    public void OnlyTransientVramErrorsCanRetryOrRedirect()
    {
        OutOfVramException refusal = new("over limit") { RetryCannotHelp = true };
        Assert.False(BackendMemory.CanRetry(refusal, default));
        OutOfVramException transient = new("allocation failed");
        Assert.False(BackendMemory.CanRetry(transient, new CancellationToken(true)));
        Assert.True(BackendMemory.CanRetry(transient, default));
    }

    [Fact]
    public void DriverFailureUsesBinaryUnitsWithoutAssumingOffloadOrAnotherGpu()
    {
        string text = BackendMemory.DescribeVramFailure(new OutOfVramException(4096, 2 * 1024 * 1024));
        Assert.Contains("4096 B", text);
        Assert.Contains("2 MiB reported free", text);
        Assert.DoesNotContain(" MB", text);
        Assert.DoesNotContain("DitShardGpuId", text);
        Assert.DoesNotContain("LowVram", text);
        Assert.DoesNotContain("retrying once already failed", text);
    }

    [Fact]
    public void DetailedRefusalsKeepTheirReasonAndDoNotInventMissingByteCounts()
    {
        OutOfVramException refusal = new("Prefill exceeds the configured VRAM limit.") { RetryCannotHelp = true };
        Assert.Equal(refusal.Message, BackendMemory.DescribeVramFailure(refusal));
        string text = BackendMemory.DescribeVramFailure(new OutOfVramException("Failed to allocate the attention workspace."));
        Assert.Contains("attention workspace", text);
        Assert.DoesNotContain("reported free", text);
    }

    [Fact]
    public void UnknownForecastHonorsAnObservedFailureWithoutOverridingAnExplicitChoice()
    {
        const MemoryFitVerdict unknown = MemoryFitVerdict.Unknown;
        Assert.True(BackendMemory.BypassFitRouting(false, VramTier.Balanced, unknown, outOfMemory: false));
        Assert.False(BackendMemory.BypassFitRouting(false, VramTier.Balanced, unknown, outOfMemory: true));
        Assert.True(BackendMemory.BypassFitRouting(true, VramTier.Balanced, unknown, outOfMemory: true));
        Assert.True(BackendMemory.BypassFitRouting(false, VramTier.Performance, unknown, outOfMemory: true));
        Assert.False(BackendMemory.BypassFitRouting(false, VramTier.Balanced, MemoryFitVerdict.Resident, outOfMemory: false));
    }

    [Fact]
    public void EveryConstraintSeparatesFitAndAllocationFailureHistory()
    {
        MemoryPolicy[] policies =
        [
            BackendMemory.Create(), BackendMemory.Create("cuda:1"), BackendMemory.Create("cuda:2"),
            BackendMemory.Create(multiGpu: false), BackendMemory.Create(cpuOffload: false), BackendMemory.Create(storageOffload: false),
            BackendMemory.Create(vramLimit: "1"), BackendMemory.Create(vramReserve: "1"), BackendMemory.Create(ramLimit: "1"),
            BackendMemory.Create(ramReserve: "1"), BackendMemory.Create(pinnedRamLimit: "1"),
        ];
        Assert.Equal(policies.Length, policies.Select(BackendMemory.ProfileSuffix).Distinct().Count());
    }
}
