using System;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>Turns the engine's host-memory refusals into the text the Swarm user sees.
/// <para>Two engine refusals reach here. <c>OutOfHostMemoryException</c> is the pre-load check: a streamed run whose weight copies exceed
/// the machine's RAM less a reserve. FastFrames' offloaded frame cache has its own check, made before the first frame, which the engine
/// throws as a plain <see cref="InvalidOperationException"/> (engine alpha.456), so it is recognised by its message.</para>
/// <para>No SwarmUI or engine types here, so the test project compiles this file alone.</para></summary>
public static class HostMemoryFailure
{
    /// <summary>The text FastFrames' host-cache refusal carries, in the engine's <c>FastFramesPipeline.CheckHostFits</c>.</summary>
    public const string FastFramesCacheMarker = "of host memory for the offloaded frame cache";

    /// <summary>The prefix every message from this backend carries.</summary>
    private const string Prefix = "HartsyInference: ";

    /// <summary>True when <paramref name="ex"/> is FastFrames' refusal of an offloaded frame cache that does not fit host memory.</summary>
    public static bool IsFastFramesHostCacheRefusal(Exception ex) =>
        ex is InvalidOperationException && ex.Message is { } message
        && message.Contains(FastFramesCacheMarker, StringComparison.Ordinal);

    /// <summary>The message for an <c>OutOfHostMemoryException</c>: the engine's own text, which already names what to change, with the
    /// sizes in front when the engine reported them. <paramref name="requiredBytes"/> is the host copies the run would hold and
    /// <paramref name="totalBytes"/> the machine's total RAM (the engine does not report what is free); either is 0 when not reported.</summary>
    public static string Describe(string engineMessage, long requiredBytes, long totalBytes)
    {
        string message = string.IsNullOrWhiteSpace(engineMessage) ? "The run needs more host memory than this machine has." : engineMessage.Trim();
        string sizes = requiredBytes > 0 && totalBytes > 0
            ? $": the run holds {MiB(requiredBytes)} MiB of weight copies in RAM and the machine has {MiB(totalBytes)} MiB in total"
            : "";
        return $"{Prefix}not enough host memory (RAM){sizes}. {message}";
    }

    /// <summary>The message for FastFrames' host-cache refusal: the engine's text unchanged, which already says to generate fewer frames
    /// or free host memory.</summary>
    public static string DescribeFastFramesCache(string engineMessage) =>
        $"{Prefix}not enough host memory (RAM). {engineMessage?.Trim()}";

    private static long MiB(long bytes) => bytes / (1024 * 1024);
}
