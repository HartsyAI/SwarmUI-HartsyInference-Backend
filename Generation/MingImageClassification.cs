using System;
using System.Collections.Concurrent;
using System.IO;
using HartsyInference.Engine.Recipes.Image;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>Whether a Ming-Image transformer file is Ming-Image 0.2, decided by the engine's resolver. Core's Ming detector reads tensor keys
/// that 0.1 and 0.2 share, so a file is classed as 0.2 only when the engine identifies it by SHA-256 after a size match. A filename never decides it.
/// SwarmUI-free, so the tests link it.</summary>
public static class MingImageClassification
{
    /// <summary>The engine's family id for Ming-Image (<c>RecipeRegistry</c>, <c>MingImageRecipe.Matches</c>).</summary>
    public const string EngineFamilyId = "ming-image";

    /// <summary>Path → (size, write time, verdict). The resolver hashes a file on a size match, so a verdict is kept for an unchanged file.</summary>
    private static readonly ConcurrentDictionary<string, (long Bytes, long Stamp, bool Identified)> _verdicts = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>The pure decision over a resolved package: an identified 0.2 transformer, of either capability.</summary>
    public static bool IsIdentified02(MingImagePackage package) =>
        package is not null && package.Transformer.Identified && package.Release == MingImageRelease.V0_2;

    /// <summary>Whether the file at <paramref name="path"/> is an identified 0.2 transformer. Reads the header, and hashes the file only on a size match.
    /// A file the engine cannot identify, or a path that is not a file, is false. Blocks on the resolver's async read; the verdict is cached by path,
    /// size and write time.</summary>
    public static bool IsIdentified02File(string path)
    {
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
        {
            // A relative or unresolved model path lands here: the resolver never runs, so the class falls back to core's 0.1.
            HartsyLogs.WarnOnce($"ming-classify-missing:{path}", $"Ming-Image classification: '{path}' does not resolve to a file from the SwarmUI working directory; the 0.2 class is skipped.");
            return false;
        }
        FileInfo info = new(path);
        long stamp = info.LastWriteTimeUtc.Ticks;
        if (_verdicts.TryGetValue(path, out (long Bytes, long Stamp, bool Identified) known) && known.Bytes == info.Length && known.Stamp == stamp)
        {
            return known.Identified;
        }

        bool identified;
        try
        {
            MingImagePackage package = MingImagePackageResolver.ResolveAsync(new MingImageRequest(path)).GetAwaiter().GetResult();
            identified = IsIdentified02(package);
            if (!identified)
            {
                HartsyLogs.WarnOnce($"ming-classify:{path}", $"Ming-Image classification: '{path}' is {package.Release}, not 0.2 ({package.Evidence}).");
            }
        }
        catch (MingImagePackageException ex)
        {
            // Not a Ming-Image file the engine identifies (an unknown build, or a header that is not Ming-Image).
            identified = false;
            HartsyLogs.WarnOnce($"ming-classify:{path}", $"Ming-Image classification: '{path}' is not an identified Ming-Image file: {ex.Message}");
        }
        _verdicts[path] = (info.Length, stamp, identified);
        return identified;
    }
}
