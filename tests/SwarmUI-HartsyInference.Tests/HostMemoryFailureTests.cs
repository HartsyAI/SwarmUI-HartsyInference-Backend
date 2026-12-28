using System;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using Xunit;

namespace SwarmUI_HartsyInference.Tests;

/// <summary>The engine's host-memory refusals reach the Swarm user as the engine's own text, with no stack trace.</summary>
public sealed class HostMemoryFailureTests
{
    private const string FastFramesMessage = "FF-S needs 11901 MiB of host memory for the offloaded frame cache (21 latent frames); the host has "
        + "8967 MiB available. Generate fewer frames, or free host memory first.";

    private const string PreflightMessage = "FLUX.2 Klein 9B: Needs at least 30.1 GB of host RAM for the weight copies it holds, and this machine has "
        + "32.0 GB, of which 4.0 GB is left to the system: a streamed run would page for its whole length or fail to commit. To fit it: use a "
        + "quantized (NVFP4 or FP8) build of the model; or set vram.hostRamRefuse=false to run it anyway, paging.";

    [Fact]
    public void DescribeKeepsTheEngineMessageVerbatim()
    {
        string text = HostMemoryFailure.Describe(PreflightMessage, 31L * 1024 * 1024 * 1024, 32L * 1024 * 1024 * 1024);
        Assert.Contains(PreflightMessage, text);
        Assert.Contains("vram.hostRamRefuse=false", text);
        Assert.StartsWith("HartsyInference: ", text);
    }

    [Fact]
    public void DescribeStatesTheSizesInMiB()
    {
        string text = HostMemoryFailure.Describe("x", 12000L * 1024 * 1024, 8000L * 1024 * 1024);
        Assert.Contains("12000 MiB", text);
        Assert.Contains("8000 MiB", text);
    }

    [Theory]
    [InlineData(4096L, 4096L, "CPU weights and workspace exceed the configured 4 GiB RAM limit.")]
    [InlineData(32768L, 0L, "No free RAM is available after other reservations.")]
    public void DescribePreservesTheActualLimitOrFreeMemoryRefusal(long totalMiB, long availableMiB, string message)
    {
        string text = HostMemoryFailure.Describe(message, 5000L << 20, totalMiB << 20, availableMiB << 20);
        Assert.Equal($"HartsyInference: {message}", text);
    }

    [Theory]
    [InlineData(0L, 100L)]
    [InlineData(100L, 0L)]
    [InlineData(0L, 0L)]
    public void DescribeLeavesOutSizesTheEngineDidNotReport(long required, long total)
    {
        string text = HostMemoryFailure.Describe("engine says no", required, total);
        Assert.DoesNotContain("MiB", text);
        Assert.Contains("engine says no", text);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("   ")]
    public void DescribeFallsBackWhenTheEngineGaveNoMessage(string message)
    {
        string text = HostMemoryFailure.Describe(message, 0, 0);
        Assert.Contains("needs more host memory", text);
    }

    [Fact]
    public void DescribeHasNoStackTrace()
    {
        Exception thrown = null;
        try
        {
            throw new InvalidOperationException(FastFramesMessage);
        }
        catch (Exception ex)
        {
            thrown = ex;
        }
        string text = HostMemoryFailure.DescribeFastFramesCache(thrown.Message);
        Assert.DoesNotContain(" at ", text);
        Assert.DoesNotContain("Exception", text);
        Assert.Equal(FastFramesMessage.Length + "HartsyInference: not enough host memory (RAM). ".Length, text.Length);
    }

    [Fact]
    public void FastFramesCacheRefusalIsRecognised()
    {
        Assert.True(HostMemoryFailure.IsFastFramesHostCacheRefusal(new InvalidOperationException(FastFramesMessage)));
        Assert.Contains(FastFramesMessage, HostMemoryFailure.DescribeFastFramesCache(FastFramesMessage));
    }

    [Fact]
    public void OtherFailuresAreNotTakenForTheCacheRefusal()
    {
        Assert.False(HostMemoryFailure.IsFastFramesHostCacheRefusal(new InvalidOperationException("FastFrames: no generator in 'x'.")));
        Assert.False(HostMemoryFailure.IsFastFramesHostCacheRefusal(new InvalidOperationException("Out of VRAM: the driver refused it.")));
        Assert.False(HostMemoryFailure.IsFastFramesHostCacheRefusal(new ArgumentException(FastFramesMessage)));
        Assert.False(HostMemoryFailure.IsFastFramesHostCacheRefusal(new OutOfMemoryException(FastFramesMessage)));
        Assert.False(HostMemoryFailure.IsFastFramesHostCacheRefusal(null));
    }
}
