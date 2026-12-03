using System;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine.Requests;
using Xunit;

namespace SwarmUI_HartsyInference.Tests;

/// <summary>The model choice, depth picture and statistics behind the HartsyInferenceMetricDepth route.</summary>
public sealed class MetricDepthMapsTests
{
    private static VisionDepthMap Map(float[] depth, float[] valid = null, int width = 2, VisionDepthKind kind = VisionDepthKind.MetricMeters) => new()
    {
        Values = new VisionArray(depth, depth.Length / width, width),
        ValidMask = valid is null ? null : new VisionArray(valid, depth.Length / width, width),
        Kind = kind,
    };

    [Fact]
    public void ModelIds_ListEveryDepthPro2SizeFromTheCatalog() =>
        Assert.Equal(["depthpro2-b", "depthpro2-h", "depthpro2-l", "depthpro2-s"], MetricDepthMaps.ModelIds());

    [Theory]
    [InlineData(null, "depthpro2-s")]
    [InlineData("  ", "depthpro2-s")]
    [InlineData(" DepthPro2-L ", "depthpro2-l")]
    [InlineData("depthpro2-h", "depthpro2-h")]
    public void IdFor_BlankIsSAndAnIdIsLowerCased(string picked, string expected) => Assert.Equal(expected, MetricDepthMaps.IdFor(picked));

    [Theory]
    [InlineData("rmbg")]
    [InlineData("depthpro2-xl")]
    [InlineData("../depthpro2-s")]
    public void IdFor_RefusesAnythingThatIsNotADepthPro2Model(string picked) => Assert.Throws<ArgumentException>(() => MetricDepthMaps.IdFor(picked));

    [Fact]
    public void MissingWeightsMessage_NamesThePullCommandAndTheLicenceAndDoesNotOfferADownload()
    {
        string message = MetricDepthMaps.MissingWeightsMessage("depthpro2-b", 2);
        Assert.Contains("`hartsy pull depthpro2-b`", message);
        Assert.Contains("research-only", message);
        Assert.Contains("2 file(s) missing", message);
        Assert.Contains("does not fetch", message);
    }

    [Fact]
    public void DisparityRgb_NearIsWhiteFarIsDarkAndInvalidIsBlack()
    {
        // depths 1 m, 2 m, 4 m and a sky pixel (infinite, mask 0): inverse depth 1, 0.5, 0.25.
        byte[] rgb = MetricDepthMaps.DisparityRgb(Map([1f, 2f, 4f, float.PositiveInfinity], [1f, 1f, 1f, 0f]));
        Assert.Equal(12, rgb.Length);
        Assert.Equal(255, rgb[0]);
        Assert.Equal((byte)Math.Round((0.5 - 0.25) / 0.75 * 255.0), rgb[3]);
        Assert.Equal(0, rgb[6]);
        Assert.Equal([0, 0, 0], rgb[9..12]);
        Assert.Equal(rgb[0], rgb[1]);
        Assert.Equal(rgb[0], rgb[2]);
    }

    [Fact]
    public void DisparityRgb_ADepthWithNoRangeIsAllWhite()
    {
        byte[] rgb = MetricDepthMaps.DisparityRgb(Map([3f, 3f]));
        Assert.All(rgb, value => Assert.Equal(255, value));
    }

    [Fact]
    public void DisparityRgb_NoValidPixelsIsAllBlack()
    {
        byte[] rgb = MetricDepthMaps.DisparityRgb(Map([float.PositiveInfinity, 5f], [0f, 0f]));
        Assert.All(rgb, value => Assert.Equal(0, value));
    }

    [Fact]
    public void DisparityRgb_RefusesRelativeDepth() =>
        Assert.Throws<ArgumentException>(() => MetricDepthMaps.DisparityRgb(Map([1f, 2f], kind: VisionDepthKind.RelativeInverse)));

    [Fact]
    public void Summarize_IsOverTheValidPixelsOnly()
    {
        MetricDepthMaps.Summary summary = MetricDepthMaps.Summarize(Map([1f, 2f, 4f, float.PositiveInfinity], [1f, 1f, 1f, 0f]), 812.5);
        Assert.Equal(2, summary.Width);
        Assert.Equal(2, summary.Height);
        Assert.Equal(812.5, summary.FocalPx);
        Assert.Equal(0.75, summary.ValidFraction);
        Assert.Equal(1.0, summary.MinMetres);
        Assert.Equal(2.0, summary.MedianMetres);
        Assert.Equal(4.0, summary.MaxMetres);
    }

    [Fact]
    public void Summarize_WithNoValidPixelsHasNoDepthRange()
    {
        MetricDepthMaps.Summary summary = MetricDepthMaps.Summarize(Map([float.PositiveInfinity, float.PositiveInfinity], [0f, 0f]), 500);
        Assert.Equal(0.0, summary.ValidFraction);
        Assert.True(double.IsNaN(summary.MinMetres));
    }
}
