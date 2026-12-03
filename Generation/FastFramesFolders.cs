using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>Where SwarmUI finds FastFrames, and how its short names resolve.
/// <para>The engine's catalog downloads FastFrames to <c>&lt;ModelRoot&gt;/FastFrames/fastframes-s</c> and <c>.../fastframes-l</c>
/// (<c>ModelCatalog</c> TargetSubdir). The engine's models root is SwarmUI's model root, so the download lands beside
/// <c>Stable-Diffusion</c>, which is outside every folder SwarmUI scans. The backend adds the <c>FastFrames</c> folder to the
/// Stable-Diffusion list's folders, by the rules here.</para>
/// <para>No SwarmUI types here, so the test project compiles this file alone.</para></summary>
public static class FastFramesFolders
{
    /// <summary>The folder under a model root that the catalog downloads FastFrames into.</summary>
    public const string FamilyFolder = "FastFrames";

    /// <summary>The catalog ids of the two FastFrames entries, which are also the names of their folders.</summary>
    public static IReadOnlyList<string> ShortIds { get; } = ["fastframes-s", "fastframes-l"];

    /// <summary>The model root SwarmUI uses when its ModelRoot setting lists none (<c>Program.BuildModelLists</c>).</summary>
    public const string DefaultModelRoot = "Models";

    /// <summary>Whether this host compares folder names ignoring case: Windows and macOS file systems do by default, Linux does not.</summary>
    public static bool HostIgnoresCase => OperatingSystem.IsWindows() || OperatingSystem.IsMacOS();

    /// <summary>The absolute model roots of SwarmUI's ModelRoot setting (semicolon-separated, each relative to
    /// <paramref name="currentDirectory"/> unless absolute). An empty setting is SwarmUI's own fallback, <c>Models</c>.</summary>
    public static IReadOnlyList<string> ModelRoots(string setting, string currentDirectory)
    {
        string[] roots = [.. (setting ?? "").Split(';').Select(r => r.Trim()).Where(r => r.Length > 0)];
        if (roots.Length == 0)
        {
            roots = [DefaultModelRoot];
        }
        return [.. roots.Select(r => Path.GetFullPath(Path.Combine(currentDirectory ?? "", r)))];
    }

    /// <summary>The <see cref="FamilyFolder"/> folders to add to the scan: one per root that has it, in root order, skipping one that a
    /// scanned folder already is or holds (a FastFrames folder copied into <c>Stable-Diffusion</c> stays listed once, by SwarmUI's own
    /// scan) and one that holds a scanned folder (a ModelRoot or SDModelFolder entry pointing into <c>FastFrames/fastframes-s</c> already
    /// lists those files, and adding the parent would list each twice, under two names). Calling it again after the folders were added
    /// returns nothing.</summary>
    /// <param name="modelRoots">The model roots, as absolute paths (<see cref="ModelRoots"/>).</param>
    /// <param name="scannedFolders">The folders the Stable-Diffusion list scans now.</param>
    /// <param name="directoryExists">Answers whether a folder exists.</param>
    /// <param name="ignoreCase">Whether folder names compare ignoring case (<see cref="HostIgnoresCase"/>).</param>
    public static IReadOnlyList<string> FoldersToScan(IEnumerable<string> modelRoots, IEnumerable<string> scannedFolders,
        Func<string, bool> directoryExists, bool ignoreCase)
    {
        ArgumentNullException.ThrowIfNull(directoryExists);
        StringComparison comparison = ignoreCase ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
        List<string> scanned = [.. (scannedFolders ?? []).Where(f => !string.IsNullOrWhiteSpace(f)).Select(Normalize)];
        List<string> add = [];
        foreach (string folder in FamilyFolders(modelRoots))
        {
            string key = Normalize(folder);
            if (!directoryExists(folder) || scanned.Any(s => Within(key, s, comparison) || Within(s, key, comparison)))
            {
                continue;
            }
            scanned.Add(key);
            add.Add(folder);
        }
        return add;
    }

    /// <summary>The FastFrames folders the roots would hold (<c>&lt;root&gt;/FastFrames</c>), whether or not they exist.</summary>
    public static IEnumerable<string> FamilyFolders(IEnumerable<string> modelRoots) =>
        (modelRoots ?? []).Where(r => !string.IsNullOrWhiteSpace(r)).Select(r => Path.GetFullPath(Path.Combine(r.Trim(), FamilyFolder)));

    /// <summary>Serialises <see cref="AddTo"/>: SwarmUI fires the model refresh event from background threads too (other extensions
    /// refresh without SwarmUI's refresh lock), and two overlapping calls must not both add the folder.</summary>
    private static readonly object Gate = new();

    /// <summary>Adds the folders <see cref="FoldersToScan"/> picks to a folder list read through <paramref name="get"/> and written through
    /// <paramref name="set"/>, under one lock, deciding from the list as it is at that moment. Returns the folders added (none when
    /// another call already added them).</summary>
    public static IReadOnlyList<string> AddTo(Func<string[]> get, Action<string[]> set, IEnumerable<string> modelRoots,
        Func<string, bool> directoryExists, bool ignoreCase)
    {
        ArgumentNullException.ThrowIfNull(get);
        ArgumentNullException.ThrowIfNull(set);
        lock (Gate)
        {
            string[] current = get() ?? [];
            IReadOnlyList<string> add = FoldersToScan(modelRoots, current, directoryExists, ignoreCase);
            if (add.Count > 0)
            {
                set([.. current, .. add]);
            }
            return add;
        }
    }

    /// <summary>The folders SwarmUI's pickle-to-safetensors utility may convert: every scanned folder except a FastFrames folder of a
    /// model root. That utility converts every <c>.pt</c> under a folder and moves the original into <c>backups/</c>; for the S
    /// generator it would write an empty <c>framewise-2step.safetensors</c> (the pickle holds dicts, which the script drops) and move
    /// <c>framewise-2step.pt</c> away, after which FastFrames S cannot run.</summary>
    public static IReadOnlyList<string> ConvertibleFolders(IEnumerable<string> scannedFolders, IEnumerable<string> modelRoots, bool ignoreCase)
    {
        StringComparison comparison = ignoreCase ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
        List<string> family = [.. FamilyFolders(modelRoots).Select(Normalize)];
        return [.. (scannedFolders ?? []).Where(f => !string.IsNullOrWhiteSpace(f) && !family.Any(x => string.Equals(Normalize(f), x, comparison)))];
    }

    /// <summary>What a FastFrames short id names in SwarmUI's model list: <see cref="Model"/> when it names one folder, else
    /// <see cref="Error"/>. Both null when the name is not a short id.</summary>
    public sealed record ShortName(string Model, string Error);

    /// <summary>Resolves a FastFrames catalog id (<c>fastframes-s</c>, <c>fastframes-l</c>) against listed model names. Only those ids
    /// are resolved, and only to a file directly in a folder of that exact name (<c>fastframes-s/...</c> or
    /// <c>FastFrames/fastframes-s/...</c>), never by substring. Two such folders are ambiguous and refused by name. In the folder the
    /// generator is picked when it is listed, else the first name in ordinal order, so the answer never depends on list order.</summary>
    /// <param name="name">The name asked for.</param>
    /// <param name="listed">The model names the user may use.</param>
    /// <param name="ignoreCase">Whether folder names compare ignoring case.</param>
    public static ShortName ResolveShortName(string name, IEnumerable<string> listed, bool ignoreCase)
    {
        string id = ShortIds.FirstOrDefault(i => string.Equals(i, name?.Trim(), StringComparison.OrdinalIgnoreCase));
        if (id is null)
        {
            return new(null, null);
        }
        StringComparison comparison = ignoreCase ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
        List<(string Folder, string Model)> matches = [];
        foreach (string model in listed ?? [])
        {
            int slash = model?.LastIndexOf('/') ?? -1;
            if (slash <= 0)
            {
                continue;
            }
            string folder = model[..slash];
            string own = folder[(folder.LastIndexOf('/') + 1)..];
            if (string.Equals(own, id, comparison))
            {
                matches.Add((folder, model));
            }
        }
        List<string> folders = [.. matches.Select(m => m.Folder).Distinct(ignoreCase ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal)
            .Order(StringComparer.Ordinal)];
        if (folders.Count == 0)
        {
            return new(null, $"No model is listed in a '{id}' folder. Put the FastFrames files in '{FamilyFolder}/{id}' under the model root and refresh the model list.");
        }
        if (folders.Count > 1)
        {
            return new(null, $"'{id}' names more than one listed folder ({string.Join(", ", folders.Select(f => $"'{f}'"))}). Use the full model name.");
        }
        string[] files = [.. matches.Select(m => m.Model).Order(StringComparer.Ordinal)];
        string generator = files.FirstOrDefault(f => f.EndsWith("/" + FastFramesGenerator.SGenerator, comparison)
            || f.EndsWith("/" + FastFramesGenerator.LGenerator, comparison));
        return new(generator ?? files[0], null);
    }

    /// <summary>An absolute path with forward slashes and no trailing slash, for comparing folders SwarmUI built with either slash.</summary>
    private static string Normalize(string path) => Path.GetFullPath(path).Replace('\\', '/').TrimEnd('/');

    /// <summary>True when <paramref name="folder"/> is <paramref name="outer"/> or sits inside it.</summary>
    private static bool Within(string folder, string outer, StringComparison comparison) =>
        string.Equals(folder, outer, comparison) || folder.StartsWith(outer + "/", comparison);
}
