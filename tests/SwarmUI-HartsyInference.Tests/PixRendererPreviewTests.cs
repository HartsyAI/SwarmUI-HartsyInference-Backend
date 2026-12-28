using System;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using Xunit;

namespace Hartsy.Extensions.HartsyInferenceBackend.Tests;

public sealed class PixRendererPreviewTests
{
    [Fact]
    public void AcceptsBothReferenceRolesAndBoundaries()
    {
        PixRendererPreview.Validate("sphere", 2, 0, 0.25, "appearance");
        PixRendererPreview.Validate(new string('a', 2048), 161, int.MaxValue, 1, "first");
        Assert.Throws<ArgumentException>(() => PixRendererPreview.Validate(new string('a', 2049), 121, 0, 1, "first"));
    }

    [Theory]
    [InlineData(" ", 121, 0, 1, "appearance")]
    [InlineData("a", 1, 0, 1, "appearance")]
    [InlineData("a", 162, 0, 1, "appearance")]
    [InlineData("a", 121, -1, 1, "appearance")]
    [InlineData("a", 121, 0, 0.24, "appearance")]
    [InlineData("a", 121, 0, 1.01, "first")]
    [InlineData("a", 121, 0, double.NaN, "first")]
    [InlineData("a", 121, 0, 1, "custom")]
    public void RejectInvalidInputBeforeLoadingModel(string prompt, int count, int seed, double strength, string mode)
        => Assert.Throws<ArgumentException>(() => PixRendererPreview.Validate(prompt, count, seed, strength, mode));
}
