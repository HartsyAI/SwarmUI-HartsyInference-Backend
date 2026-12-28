using System;
using System.IO;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using Xunit;

namespace Hartsy.Extensions.HartsyInferenceBackend.Tests;

public sealed class VideoToolsTests
{
    [Fact]
    public void ConfiguredBinaryWorksEvenWhenSwarmCachedAMiss()
    {
        DirectoryInfo folder = Directory.CreateTempSubdirectory("video tools ");
        string path = Path.Combine(folder.FullName, OperatingSystem.IsWindows() ? "ffmpeg.exe" : "ffmpeg");
        try
        {
            File.WriteAllBytes(path, []);
            Lazy<string> miss = new(() => null);
            Assert.Null(miss.Value);
            Assert.Equal(path, VideoTools.ResolveFfmpeg(miss, folder.FullName));
            Lazy<string> unused = new(() => throw new InvalidOperationException());
            Assert.Equal(path, VideoTools.ResolveFfmpeg(unused, folder.FullName));
            Assert.False(unused.IsValueCreated);
            File.Delete(path);
            Assert.Null(VideoTools.ResolveFfmpeg(miss, folder.FullName));
        }
        finally
        {
            File.Delete(path);
            folder.Delete();
        }
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("relative-folder")]
    public void NoConfiguredToolPreservesSwarmChoice(string folder)
    {
        Lazy<string> fallback = new(() => "vendor/ffmpeg-win.exe");
        Assert.Equal(fallback.Value, VideoTools.ResolveFfmpeg(fallback, folder));
    }
}
