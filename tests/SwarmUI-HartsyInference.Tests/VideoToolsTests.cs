using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine;
using Xunit;

namespace Hartsy.Extensions.HartsyInferenceBackend.Tests;

public sealed class VideoToolsTests
{
    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("ffmpeg")]
    public void BareCommandDoesNotSearchTheWorkingDirectory(string command) =>
        Assert.Null(VideoTools.HostPath(command));

    [Fact]
    public void RelativeComfyHintIsMadeAbsolute()
    {
        string relative = Path.Combine("dlbackend", "Comfy tools", "ffmpeg-win64.exe");
        Assert.Equal(Path.GetFullPath(relative), VideoTools.HostPath(relative));
        Assert.Equal(Path.GetFullPath(relative), VideoTools.HostPath(Path.GetFullPath(relative)));
    }

    [LocalToolsFact]
    public async Task ExistingInstallationWorksOfflineWithoutEvaluatingComfy()
    {
        using IDisposable offline = DownloadPermission.LocalOnly();
        Lazy<string> unused = new(() => throw new InvalidOperationException());
        FfmpegRuntime.Tools tools = await VideoTools.ResolveAsync(unused, FfmpegRuntime.Operation.Decode, null, default);
        Assert.True(Path.IsPathFullyQualified(tools.Ffmpeg.Path));
        Assert.True(Path.IsPathFullyQualified(tools.Ffprobe.Path));
        Assert.False(unused.IsValueCreated);
    }

    private sealed class LocalToolsFactAttribute : FactAttribute
    {
        public LocalToolsFactAttribute()
        {
            string extension = OperatingSystem.IsWindows() ? ".exe" : "";
            foreach (string folder in (Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator))
            {
                if (Path.IsPathFullyQualified(folder) && File.Exists(Path.Combine(folder, "ffmpeg" + extension))
                    && File.Exists(Path.Combine(folder, "ffprobe" + extension))) return;
            }
            Skip = "Requires FFmpeg and ffprobe on PATH.";
        }
    }

    [Fact]
    public async Task CancelBeforeDiscoveryDoesNotEvaluateSwarm()
    {
        Lazy<string> unused = new(() => throw new InvalidOperationException());
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => VideoTools.ResolveAsync(unused,
            FfmpegRuntime.Operation.Decode, "libx264", new CancellationToken(true)));
        Assert.False(unused.IsValueCreated);
    }
}
