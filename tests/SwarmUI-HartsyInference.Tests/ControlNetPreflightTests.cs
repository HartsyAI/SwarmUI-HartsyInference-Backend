using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Diffusion.Adapters;
using Xunit;

namespace SwarmUI_HartsyInference.Tests;

public sealed class ControlNetPreflightTests
{
    [Theory]
    [InlineData("MiDaS", ControlNetMode.Depth)]
    [InlineData("OpenPose", ControlNetMode.OpenPose)]
    [InlineData("HED", ControlNetMode.SoftEdge)]
    [InlineData("scribble", ControlNetMode.Scribble)]
    [InlineData("Line_Art", ControlNetMode.LineArt)]
    [InlineData("Normal", ControlNetMode.Normal)]
    [InlineData("Segmentation", ControlNetMode.Segmentation)]
    public void LearnedAnnotatorsExcludeOnlyRestrictedBackends(string preprocessor, ControlNetMode expected)
    {
        var (mode, rawMap) = ControlNetPreprocessing.Resolve("auto", preprocessor, "canny.safetensors");
        Assert.Equal(expected, mode);
        Assert.True(ControlNetPreprocessing.UsesBackend(mode, rawMap));
        Assert.Contains("RAM limit", ControlNetPreprocessing.MemoryRefusal(BackendMemory.Create(ramLimit: "2GiB"), "cuda:0"));
        Assert.Null(ControlNetPreprocessing.MemoryRefusal(BackendMemory.Create(), "cuda:1"));
    }

    [Theory]
    [InlineData("depth", "NoNe", "depth", ControlNetMode.Depth)]
    [InlineData("canny", "depth", "depth", ControlNetMode.Canny)]
    [InlineData(null, "Canny", "depth", ControlNetMode.Canny)]
    [InlineData("auto", "tile", "depth", ControlNetMode.Tile)]
    [InlineData("repaint", null, "depth", ControlNetMode.Inpaint)]
    [InlineData(null, null, "canny", ControlNetMode.Canny)]
    public void RawMapsAndPureFiltersDoNotExcludeBackends(
        string union, string preprocessor, string file, ControlNetMode expected)
    {
        var (mode, rawMap) = ControlNetPreprocessing.Resolve(union, preprocessor, $"depth/{file}.safetensors");
        Assert.Equal(expected, mode);
        Assert.False(ControlNetPreprocessing.UsesBackend(mode, rawMap));
    }

    [Theory]
    [InlineData(null, null, true)]
    [InlineData("auto", "custom", true)]
    [InlineData(null, "None", false)]
    public void DefaultDepthRequiresALearnedAnnotatorUnlessTheMapIsPrepared(
        string union, string preprocessor, bool usesBackend)
    {
        var (mode, rawMap) = ControlNetPreprocessing.Resolve(union, preprocessor, "union.safetensors");
        Assert.Equal(ControlNetMode.Depth, mode);
        Assert.Equal(usesBackend, ControlNetPreprocessing.UsesBackend(mode, rawMap));
    }

    [Fact]
    public void UnionThenPreprocessorThenCheckpointDetermineLearnedMode()
    {
        Assert.Equal(ControlNetMode.Depth, ControlNetPreprocessing.Resolve("depth", "canny", "tile").Mode);
        Assert.Equal(ControlNetMode.Depth, ControlNetPreprocessing.Resolve(null, null, "control-depth.safetensors").Mode);
        Assert.Equal(ControlNetMode.Depth, ControlNetPreprocessing.DetectMode("union.safetensors"));
    }

    [Fact]
    public void FluxToolsWithoutSlotsOnlyUsesBackendForDepth()
    {
        Assert.Equal(ControlNetMode.Depth, ControlNetPreprocessing.FluxToolsMode("Flux1-Depth"));
        Assert.Equal(ControlNetMode.Canny, ControlNetPreprocessing.FluxToolsMode("flux1-canny-depth"));
        Assert.Null(ControlNetPreprocessing.FluxToolsMode("flux1-fill"));
    }
}
