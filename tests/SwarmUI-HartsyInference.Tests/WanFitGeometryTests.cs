using System;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using Xunit;

namespace SwarmUI_HartsyInference.Tests;

public sealed class WanFitGeometryTests
{
    private static RecipeIdentity Recipe(string variant, string family = "wan-21-14b") =>
        new() { FamilyId = family, Revision = 1, VariantId = variant };

    private static readonly VideoEffectiveSettings Planned = new()
    {
        Width = 832, Height = 480, Frames = 81, Fps = 16, Steps = 30, CfgScale = 5, Seed = 1,
        ReferenceSizing = default, LockedFields = default,
    };

    [Theory]
    [InlineData("wan-21-14b", "base", "Image")]
    [InlineData("wan-21-14b", "i2v-22-14b", "Model Preferred")]
    [InlineData("wan-22-5b", "ti2v-5b", "Image Aspect, Model Res")]
    [InlineData("wan-21-1_3b", null, null)]
    public void ForecastKeepsSourceSeparateFromThePlannedModelGrid(string family, string variant, string resolution)
    {
        MemoryEstimateRequest request = new(0, 0, 80) { VideoSwapModel = "low-noise.safetensors" };
        MemoryEstimateRequest mapped = WanFitGeometry.Apply(request, Recipe(variant, family), Planned,
            () => new VideoInputGeometry(1920, 1088, resolution));

        Assert.Equal((832, 480, 81), (mapped.Width, mapped.Height, mapped.Frames.Value));
        Assert.Equal(new VideoInputGeometry(1920, 1088, resolution), mapped.VideoInput);
        Assert.Equal(request.VideoSwapModel, mapped.VideoSwapModel);
    }

    [Theory]
    [InlineData("wan-21-14b", "animate")]
    [InlineData("wan-21-14b", "animate2")]
    [InlineData("wan-21-14b", "s2v")]
    [InlineData("wan-21-14b", "vace")]
    [InlineData("wan-21-14b", "bernini-r")]
    [InlineData("wan-21-14b", "unrecognized")]
    [InlineData("fastframes", "base")]
    public void OtherRecipesNeverProbeTheInputImage(string family, string variant)
    {
        MemoryEstimateRequest request = new(1024, 576);
        Assert.Equal(request, WanFitGeometry.Apply(request, Recipe(variant, family), Planned,
            () => throw new InvalidOperationException("Unexpected header read.")));
    }

    [Fact]
    public void LargeImageFailureCannotSuppressASmallerSourceOrAnotherResolutionPolicy()
    {
        MemoryEstimateRequest text = WanFitGeometry.Apply(new(832, 480), Recipe("base"), Planned, () => null);
        Assert.Equal("", WanFitGeometry.FailureKey(text));
        MemoryEstimateRequest image = text with { VideoInput = new VideoInputGeometry(1920, 1088, "Image") };
        string key = WanFitGeometry.FailureKey(image);
        Assert.NotEmpty(key);
        Assert.NotEqual(key, WanFitGeometry.FailureKey(image with { VideoInput = new VideoInputGeometry(832, 480, "Image") }));
        Assert.NotEqual(key, WanFitGeometry.FailureKey(image with { VideoInput = new VideoInputGeometry(1920, 1088) }));
        Assert.NotEqual(key, WanFitGeometry.FailureKey(image with { VideoInput = new VideoInputGeometry(1920, 1088, "Model Preferred") }));
        Assert.NotEqual(key, WanFitGeometry.FailureKey(image with { Width = 1280, Height = 720 }));
        Assert.Equal(key, WanFitGeometry.FailureKey(image with { Frames = 101, VideoInput = new VideoInputGeometry(1920, 1088, "image") }));
    }
}
