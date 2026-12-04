using System.IO;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>
/// Where the engine looks for the Kim_Vocal_2 vocal separator that <c>VideoRequest.SeparateDrivingVocals</c> runs, so a request is refused
/// when the file is not there. The engine downloads the file (66.8 MB) when it finds none; this extension never lets a generation download it.
/// </summary>
/// <remarks>
/// The engine's lookup (<c>FxCatalog.EnsureKimVocal2PathAsync</c>, internal) is, in order: a file placed in the audio models folder,
/// <c>{models}/audio/fx/kim-vocal-2/Kim_Vocal_2.onnx</c>; then the audio download cache's copy of the LongCat-Video-Avatar-1.6 repo file,
/// <c>{cache}/fx/meituan-longcat--LongCat-Video-Avatar-1.6/vocal_separator/Kim_Vocal_2.onnx</c>; then the download. The two paths are
/// built here from the folders the backend passes in. This file has no SwarmUI or engine types on purpose: <c>tests/SwarmUI-HartsyInference.Tests</c>
/// compiles it alone.
/// </remarks>
public static class KimVocal2Files
{
    /// <summary>The separator's file name.</summary>
    public const string FileName = "Kim_Vocal_2.onnx";

    /// <summary>The engine's catalog id, which is also its folder under <c>audio/fx</c>.</summary>
    public const string CatalogId = "kim-vocal-2";

    /// <summary>The repo the engine downloads the file from.</summary>
    public const string Repo = "meituan-longcat/LongCat-Video-Avatar-1.6";

    /// <summary>The file's path inside <see cref="Repo"/>.</summary>
    public const string RepoFile = "vocal_separator/" + FileName;

    /// <summary>A file placed by hand: <c>{audio models folder}/fx/kim-vocal-2/Kim_Vocal_2.onnx</c>.</summary>
    /// <param name="audioModelsFolder">The engine's audio models folder (<c>{models root}/audio</c>, as the engine spells it on disk).</param>
    public static string PlacedPath(string audioModelsFolder) => Path.Combine(audioModelsFolder, "fx", CatalogId, FileName);

    /// <summary>The audio download cache's copy: <c>{cache}/fx/meituan-longcat--LongCat-Video-Avatar-1.6/vocal_separator/Kim_Vocal_2.onnx</c>.</summary>
    /// <param name="audioCacheRoot">The engine's audio download cache root (<c>AudioModelCache.CacheRoot</c>).</param>
    public static string CachePath(string audioCacheRoot) =>
        Path.Combine(audioCacheRoot, "fx", Repo.Replace("/", "--"), "vocal_separator", FileName);

    /// <summary>True when <paramref name="path"/> is a file the engine would read: present, and when it is a link, its target is present too.</summary>
    public static bool IsUsableFile(string path)
    {
        if (string.IsNullOrEmpty(path))
        {
            return false;
        }
        FileInfo info = new(path);
        if (!info.Exists)
        {
            return false;
        }
        if (info.LinkTarget is null)
        {
            return true;
        }
        FileSystemInfo target = info.ResolveLinkTarget(returnFinalTarget: true);
        return target is not null && target.Exists;
    }

    /// <summary>The refusal for a request that asks for vocal separation, or null when the separator is in either place.</summary>
    /// <param name="placedPath">From <see cref="PlacedPath"/>.</param>
    /// <param name="cachePath">From <see cref="CachePath"/>.</param>
    /// <param name="isUsable">Tests a path; <see cref="IsUsableFile"/> in production, injected so the tests need no files.</param>
    public static string MissingRefusal(string placedPath, string cachePath, System.Func<string, bool> isUsable)
    {
        if (isUsable(placedPath) || isUsable(cachePath))
        {
            return null;
        }
        return $"Separate Vocals needs the Kim_Vocal_2 vocal separator ({FileName}, 66.8 MB), and it is not on this machine. "
            + $"Place it at '{placedPath}' (it ships as {RepoFile} in the {Repo} repository), or turn Separate Vocals off. "
            + "It is not downloaded during a generation.";
    }
}
