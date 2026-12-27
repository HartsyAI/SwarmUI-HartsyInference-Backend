using System;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using Xunit;

namespace Hartsy.Extensions.HartsyInferenceBackend.Tests;

public sealed class LoxiPreviewTests
{
    [Theory]
    [InlineData(5, "small", 144, 256)]
    [InlineData(45, "portrait", 256, 448)]
    [InlineData(9, "landscape", 448, 256)]
    public void PreviewSizesAreBounded(int count, string size, int width, int height)
        => Assert.Equal((width, height), LoxiPreview.Grid(count, size));

    [Theory]
    [InlineData(4, "small")]
    [InlineData(6, "portrait")]
    [InlineData(49, "portrait")]
    [InlineData(9, "custom")]
    public void RejectIncompleteOrOversizeRequests(int count, string size)
        => Assert.Throws<ArgumentException>(() => LoxiPreview.Grid(count, size));

    [Fact]
    public void RoleSpecificUploadsAndFractionalRates()
    {
        Assert.Equal(new byte[] { 1, 2 }, LoxiPreview.Decode("data:video/mp4;base64,AQI=", true));
        Assert.Throws<ArgumentException>(() => LoxiPreview.Decode("data:video/mp4;base64,AQI=", false));
        Assert.Throws<ArgumentException>(() => LoxiPreview.Decode("file.mp4", true));
        Assert.Throws<ArgumentException>(() => LoxiPreview.Decode("data:image/png;base64,", false));
        Assert.Throws<FormatException>(() => LoxiPreview.Decode("data:image/jpeg;base64,****", false));
        Assert.Equal("23.976", LoxiPreview.Rate(23.976));
        Assert.Throws<ArgumentOutOfRangeException>(() => LoxiPreview.Rate(double.NaN));
    }
}
