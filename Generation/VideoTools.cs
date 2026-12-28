using System;
using System.IO;
using HartsyInference.Core.Configuration;
using HartsyInference.Video.Encoding;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>Use the same server setting as the engine's ffprobe lookup, retaining Swarm's PATH and Comfy fallback.</summary>
internal static class VideoTools
{
    internal static string ResolveFfmpeg(Lazy<string> swarm) => ResolveFfmpeg(swarm, EngineKnobs.FfmpegDir.Value);

    internal static string ResolveFfmpeg(Lazy<string> swarm, string directory)
    {
        string path = FfmpegLocator.Resolve("ffmpeg", directory);
        return Path.IsPathFullyQualified(path) ? path : swarm.Value;
    }
}
