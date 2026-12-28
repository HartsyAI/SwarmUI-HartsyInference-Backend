using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine.Planning.Memory;
using Xunit;

namespace SwarmUI_HartsyInference.Tests;

public sealed class DirectModelMemoryTests
{
    [Fact]
    public void PreviewRoutingSkipsRestrictedBackendsAndKeepsTheConfiguredOrder()
    {
        MemoryPolicy[] configured =
        [
            BackendMemory.Create(cpuOffload: false),
            BackendMemory.Create("cuda:1", multiGpu: false),
            BackendMemory.Create(ramLimit: "0"),
            BackendMemory.Create(),
        ];
        MemoryPolicy[] eligible = BackendMemory.CompatiblePreviews(configured,
            policy => BackendMemory.DirectModelRestriction(policy, "cuda:1"), out string blockedBy);
        Assert.Null(blockedBy);
        Assert.Collection(eligible, policy => Assert.Same(configured[1], policy), policy => Assert.Null(policy));
    }

    [Fact]
    public void APreviewWithoutACompatibleCudaBackendNamesTheFirstRestriction()
    {
        MemoryPolicy[] configured = [BackendMemory.Create(cpuOffload: false), BackendMemory.Create(vramReserve: "1GiB")];
        MemoryPolicy[] eligible = BackendMemory.CompatiblePreviews(configured,
            policy => BackendMemory.DirectModelRestriction(policy, "cuda:0"), out string blockedBy);
        Assert.Empty(eligible);
        Assert.Equal("disabled CPU offload", blockedBy);
    }

    [Fact]
    public void AutoAndDeviceOnlySettingsRemainAvailable()
    {
        Assert.Null(BackendMemory.DirectModelRestriction(BackendMemory.Create(), "auto"));
        MemoryPolicy policy = BackendMemory.Create("cuda:0, vulkan:02", multiGpu: false,
            ramReserve: "0MiB", vramReserve: "0.00GiB");
        Assert.Null(BackendMemory.DirectModelRestriction(policy, "cuda:0"));
        Assert.Null(BackendMemory.DirectModelRestriction(policy, "vulkan:2"));
        Assert.Equal("Allowed GPUs", BackendMemory.DirectModelRestriction(policy, "cuda:2"));
        Assert.Equal("Allowed GPUs", BackendMemory.DirectModelRestriction(policy, "vulkan"));
        Assert.Equal("Allowed GPUs", BackendMemory.DirectModelRestriction(policy, "auto"));
    }

    [Theory]
    [InlineData("cpu")]
    [InlineData("cuda:0")]
    [InlineData("vulkan:1")]
    public void BothHostLimitsAndStoragePermissionsAreChecked(string selector)
    {
        Assert.Equal("RAM limit", BackendMemory.DirectModelRestriction(BackendMemory.Create(ramLimit: "0"), selector));
        Assert.Equal("RAM limit", BackendMemory.DirectModelRestriction(BackendMemory.Create(ramLimit: "32GiB"), selector));
        Assert.Equal("RAM reserve", BackendMemory.DirectModelRestriction(BackendMemory.Create(ramReserve: "0.5MiB"), selector));
        Assert.Equal("disabled storage offload", BackendMemory.DirectModelRestriction(BackendMemory.Create(storageOffload: false), selector));
    }

    [Fact]
    public void OnlyForcedCpuCanIgnoreDeviceBudgetsAndTransferRestrictions()
    {
        MemoryPolicy cap = BackendMemory.Create("cuda:0", vramLimit: "0", vramReserve: "2GiB", pinnedRamLimit: "0", cpuOffload: false);
        Assert.Null(BackendMemory.DirectModelRestriction(cap, "cpu"));
        Assert.Equal("VRAM limit", BackendMemory.DirectModelRestriction(cap, "cuda:0"));
        Assert.Equal("VRAM reserve", BackendMemory.DirectModelRestriction(BackendMemory.Create(vramReserve: "1"), "auto"));
        Assert.Equal("pinned RAM limit", BackendMemory.DirectModelRestriction(BackendMemory.Create(pinnedRamLimit: "0"), "vulkan:0"));
        Assert.Equal("disabled CPU offload", BackendMemory.DirectModelRestriction(BackendMemory.Create(cpuOffload: false), "cuda:1"));
    }

    [Fact]
    public void RequestOverridesCannotRetargetOrReshapeDirectModels()
    {
        MemoryPolicy policy = new MemoryPolicy { PrimaryDevice = "cuda:1", MultiGpu = "off" }.Snapshot();
        Assert.Null(BackendMemory.DirectModelRestriction(policy, "cuda:1"));
        Assert.Equal("primary device", BackendMemory.DirectModelRestriction(policy, "cuda:0"));
        Assert.Equal("request memory overrides", BackendMemory.DirectModelRestriction(policy with { Mode = "offload" }, "cuda:1"));
        Assert.Equal("request memory overrides", BackendMemory.DirectModelRestriction(new MemoryPolicy { CpuCompute = "off" }, "cpu"));
    }
}
