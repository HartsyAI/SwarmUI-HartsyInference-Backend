using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>Picks the FastFrames generator file for a selected FastFrames model file.
/// <para>SwarmUI lists the companion files of a FastFrames folder (<c>kv_refiner.safetensors</c>, <c>pixel_decoder.safetensors</c>) as
/// FastFrames models, but the generator is the file the engine reads as the transformer: <c>framewise-2step.pt</c> for S and
/// <c>dit.safetensors</c> for L. The engine finds the companions beside the generator, so the generator is the path that gets passed on.</para>
/// <para>No SwarmUI types here, so the test project compiles this file alone.</para></summary>
public static class FastFramesGenerator
{
    /// <summary>The S generator, a Causal Forcing++ PyTorch pickle.</summary>
    public const string SGenerator = "framewise-2step.pt";

    /// <summary>The L generator, a safetensors file.</summary>
    public const string LGenerator = "dit.safetensors";

    /// <summary>The folder under a model root that the engine's catalog downloads FastFrames into (<c>ModelCatalog</c> entries
    /// <c>fastframes-s</c> and <c>fastframes-l</c>, TargetSubdir <c>FastFrames/fastframes-s</c> and <c>FastFrames/fastframes-l</c>).
    /// The engine's models root is SwarmUI's model root, so the download lands beside <c>Stable-Diffusion</c>, not inside it.</summary>
    public const string FamilyFolder = "FastFrames";

    /// <summary>The <see cref="FamilyFolder"/> folders that SwarmUI's Stable-Diffusion model list must scan as well as its own, so a
    /// catalog download is listed as <c>fastframes-s/...</c> and <c>fastframes-l/...</c> and the model name <c>fastframes-s</c> resolves.
    /// One per model root that has the folder, in root order, minus any the list already scans: one of
    /// <paramref name="scannedFolders"/> is the folder or holds it (a FastFrames folder copied into <c>Stable-Diffusion</c> stays
    /// listed once, by SwarmUI's own scan). Calling it again after the folders were added returns nothing.</summary>
    /// <param name="modelRoots">SwarmUI's model roots, as absolute paths.</param>
    /// <param name="scannedFolders">The folders the Stable-Diffusion list scans now.</param>
    /// <param name="directoryExists">Answers whether a folder exists.</param>
    public static IReadOnlyList<string> FoldersToScan(IEnumerable<string> modelRoots, IEnumerable<string> scannedFolders,
        Func<string, bool> directoryExists)
    {
        ArgumentNullException.ThrowIfNull(directoryExists);
        List<string> scanned = [.. (scannedFolders ?? []).Where(f => !string.IsNullOrWhiteSpace(f)).Select(Normalize)];
        List<string> add = [];
        foreach (string root in modelRoots ?? [])
        {
            if (string.IsNullOrWhiteSpace(root))
            {
                continue;
            }
            string folder = Path.GetFullPath(Path.Combine(root.Trim(), FamilyFolder));
            string key = Normalize(folder);
            if (!directoryExists(folder) || scanned.Any(s => Covers(s, key)))
            {
                continue;
            }
            scanned.Add(key);
            add.Add(folder);
        }
        return add;
    }

    /// <summary>An absolute path with forward slashes and no trailing slash, for comparing folders SwarmUI built with either slash.</summary>
    private static string Normalize(string path) => Path.GetFullPath(path).Replace('\\', '/').TrimEnd('/');

    /// <summary>True when <paramref name="folder"/> is <paramref name="scanned"/> or sits inside it. Compared ignoring case, as
    /// folder names are on Windows, where SwarmUI and the engine share the model root.</summary>
    private static bool Covers(string scanned, string folder) =>
        string.Equals(scanned, folder, StringComparison.OrdinalIgnoreCase)
        || folder.StartsWith(scanned + "/", StringComparison.OrdinalIgnoreCase);

    /// <summary>True when the file sits in a folder whose own name contains "fastframes" (FastFrames/fastframes-s, fastframes-l). Only the
    /// file's own folder counts, not an ancestor.</summary>
    public static bool IsFastFramesFile(string path)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return false;
        }
        string folder = Path.GetDirectoryName(path);
        if (string.IsNullOrEmpty(folder))
        {
            return false;
        }
        return Path.GetFileName(folder).Contains("fastframes", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Returns the generator path for the selected FastFrames file. A selected generator is returned as it is; any other
    /// file (a companion) resolves to the S generator, then the L generator, in the same folder.</summary>
    /// <exception cref="InvalidOperationException">Neither generator is in the folder.</exception>
    public static string Resolve(string selectedPath)
    {
        if (string.IsNullOrWhiteSpace(selectedPath))
        {
            throw new InvalidOperationException("FastFrames: no model file was selected.");
        }
        string name = Path.GetFileName(selectedPath);
        if (name.Equals(SGenerator, StringComparison.OrdinalIgnoreCase) || name.Equals(LGenerator, StringComparison.OrdinalIgnoreCase))
        {
            return selectedPath;
        }
        string folder = Path.GetDirectoryName(selectedPath) ?? "";
        foreach (string candidate in new[] { SGenerator, LGenerator })
        {
            string path = Path.Combine(folder, candidate);
            if (File.Exists(path))
            {
                return path;
            }
        }
        throw new InvalidOperationException(
            $"FastFrames: no generator in '{folder}'. Put {SGenerator} (S) or {LGenerator} (L) beside the kv_refiner and pixel_decoder files.");
    }
}
