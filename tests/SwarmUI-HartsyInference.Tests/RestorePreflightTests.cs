using System;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using Xunit;

namespace SwarmUI_HartsyInference.Tests;

/// <summary>Admission on lazy engines only. No pixels, model files or devices needed.</summary>
public sealed class RestorePreflightTests
{
    [Theory]
    [InlineData(true, null, false)]
    [InlineData(false, "seedvr2-3b", false)]
    [InlineData(false, null, true)]
    public void OnlyTheBackendAllowingTheRequestedRestoreDeviceIsEligible(bool core, string model, bool upscale)
    {
        using InferenceEngine first = new("cuda:0", new EngineOptions { Memory = BackendMemory.Create("cuda:0") });
        using InferenceEngine second = new("cuda:1", new EngineOptions { Memory = BackendMemory.Create("cuda:1") });
        RestoreRequest selected = new() { Device = "cuda:1" };
        string Refusal(InferenceEngine engine) =>
            RestorePreflight.Refusal(engine, core ? selected : null, model, upscale, () => selected);

        Assert.Contains("cuda:1", Refusal(first));
        Assert.Same(second, Assert.Single(new[] { first, second }, engine => Refusal(engine) is null));
    }

    [Fact]
    public void RestoreRequiresStageOffloadEvenWithoutAnExplicitStreamingRequest()
    {
        using InferenceEngine restricted = new("cuda:0", new EngineOptions { Memory = BackendMemory.Create(cpuOffload: false) });
        using InferenceEngine eligible = new("cuda:1");
        string Refusal(InferenceEngine engine) =>
            RestorePreflight.Refusal(engine, null, "seedvr2-7b", false, () => new RestoreRequest());

        Assert.Contains("CPU offload", Refusal(restricted));
        Assert.Null(Refusal(eligible));
        Assert.Null(RestorePreflight.Refusal(restricted, null, "", false, () => throw new InvalidOperationException()));
    }

    [Theory]
    [InlineData(true, null, false)]
    [InlineData(false, "seedvr2-3b", false)]
    [InlineData(false, null, true)]
    public void BudgetRefusalCoversEachSeedVrEntryPoint(bool core, string picked, bool upscale)
    {
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = new MemoryPolicy { RamLimit = "8GiB" } });
        NotSupportedException error = Assert.Throws<NotSupportedException>(() =>
            RestorePreflight.Validate(engine, core ? new RestoreRequest() : null, picked, upscale, () => new RestoreRequest()));
        Assert.Contains("SeedVR2", error.Message);
        Assert.Contains(error.Message, RestorePreflight.Refusal(engine, core ? new RestoreRequest() : null,
            picked, upscale, () => new RestoreRequest()));
    }

    [Fact]
    public void NonSeedVrUpscaleDoesNotCheckRestorePolicy()
    {
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = new MemoryPolicy { StorageOffload = "off" } });
        RestorePreflight.Validate(engine, null, "", false, () => throw new InvalidOperationException());
    }

    [Fact]
    public void CorePassReplacesStandaloneButAlsoChecksSeparateSeedVrUpscaleDevice()
    {
        using InferenceEngine engine = new("cuda:1", new EngineOptions { Memory = new MemoryPolicy { Devices = ["cuda:1"] } });
        RestoreRequest core = new() { Device = "cuda:1" };
        RestoreRequest denied = new() { Device = "cuda:2" };
        RestorePreflight.Validate(engine, core, "seedvr2-3b", false, () => throw new InvalidOperationException());
        Assert.Null(RestorePreflight.Refusal(engine, core, "seedvr2-3b", false, () => denied));
        Assert.Contains("cuda:2", RestorePreflight.Refusal(engine, core, "seedvr2-3b", true, () => denied));
        Assert.Throws<ArgumentException>(() => RestorePreflight.Validate(engine, core, "seedvr2-3b", true, () => denied));
        Assert.Throws<ArgumentException>(() => RestorePreflight.Validate(engine, denied, null, true, () => core));
    }

    [Fact]
    public void OnlyStandalonePassUsesManualTargetDimensions()
    {
        using InferenceEngine engine = new("cpu");
        RestoreRequest staleSize = new() { TargetWidth = 0 };
        RestorePreflight.Validate(engine, null, null, true, () => staleSize);
        Assert.ThrowsAny<ArgumentException>(() => RestorePreflight.Validate(engine, null, "seedvr2-3b", true, () => staleSize));
    }
}
