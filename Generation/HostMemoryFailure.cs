using System;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>Turns the engine's host-memory refusals into the text the Swarm user sees.
/// <para><c>OutOfHostMemoryException</c> covers physical RAM, live availability and configured budgets.
/// FastFrames' offloaded frame cache has its own check, made before the first frame, which the engine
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

    /// <summary>Preserve the legacy weight-copy message when the check used total physical memory.</summary>
    public static string Describe(string engineMessage, long requiredBytes, long totalBytes)
        => Describe(engineMessage, requiredBytes, totalBytes, null);

    /// <summary>For live availability and limit checks the engine identifies the actual resource and phase.
    /// The reported total can be the configured cap and the requirement can include workspace.</summary>
    public static string Describe(string engineMessage, long requiredBytes, long totalBytes, long? availableBytes)
    {
        if (availableBytes.HasValue)
            return Prefix + (string.IsNullOrWhiteSpace(engineMessage) ? "The run exceeds the available host memory budget." : engineMessage.Trim());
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
