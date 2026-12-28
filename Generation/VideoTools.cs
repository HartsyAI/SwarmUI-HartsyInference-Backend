using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using HartsyInference.Engine;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>Supply Swarm's lazy Comfy lookup after Engine checks configuration and the service PATH.</summary>
internal static class VideoTools
{
    internal static Task<FfmpegRuntime.Tools> ResolveAsync(Lazy<string> swarm, FfmpegRuntime.Operation operation,
        string encoder, CancellationToken cancel) =>
        FfmpegRuntime.EnsureAsync(operation, hostHint: () => HostPath(swarm.Value), encoder: encoder, cancel: cancel);

    internal static string HostPath(string command)
    {
        // Swarm returns a bare PATH command or a path relative to its own working directory.
        if (string.IsNullOrWhiteSpace(command) || Path.GetFileName(command) == command) return null;
        return Path.GetFullPath(command);
    }
}
