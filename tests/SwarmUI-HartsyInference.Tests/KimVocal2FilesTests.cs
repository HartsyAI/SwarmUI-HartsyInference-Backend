using System;
using System.Collections.Generic;
using System.IO;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Core.Configuration;
using Xunit;

namespace Hartsy.Extensions.HartsyInferenceBackend.Tests;

public sealed class KimVocal2FilesTests
{
    private static readonly string Placed = KimVocal2Files.PlacedPath(Path.Combine("models", "audio"));
    private static readonly string Cached = KimVocal2Files.CachePath(Path.Combine("cache", "hartsyinference", "models"));

    private static Func<string, bool> Files(params string[] present)
    {
        HashSet<string> set = new(present, StringComparer.OrdinalIgnoreCase);
        return set.Contains;
    }

    [Fact]
    public void ThePlacedPathIsTheEnginesFxFolder()
    {
        Assert.Equal(Path.Combine("models", "audio", "fx", "kim-vocal-2", "Kim_Vocal_2.onnx"), Placed);
    }

    [Fact]
    public void TheCachePathIsTheRepoFileUnderTheFxCache()
    {
        Assert.Equal(Path.Combine("cache", "hartsyinference", "models", "fx", "meituan-longcat--LongCat-Video-Avatar-1.6", "vocal_separator",
            "Kim_Vocal_2.onnx"), Cached);
    }

    [Fact]
    public void AFilePlacedByHandIsEnough()
    {
        Assert.Null(KimVocal2Files.MissingRefusal(Placed, Cached, Files(Placed)));
    }

    [Fact]
    public void ACachedCopyIsEnough()
    {
        Assert.Null(KimVocal2Files.MissingRefusal(Placed, Cached, Files(Cached)));
    }

    [Fact]
    public void NeitherIsRefusedNamingWhereToPutIt()
    {
        string why = KimVocal2Files.MissingRefusal(Placed, Cached, Files());
        Assert.NotNull(why);
        Assert.Contains(Placed, why);
        Assert.Contains("vocal_separator/Kim_Vocal_2.onnx", why);
        Assert.Contains("not downloaded", why);
    }

    [Fact]
    public void AFileInAnotherFolderDoesNotCount()
    {
        // The 1.6 checkpoint ships the file in its own vocal_separator folder, but the engine does not read it from there.
        string inCheckpoint = Path.Combine("models", "LongCat", "LongCat-Video-Avatar-1.6", "vocal_separator", "Kim_Vocal_2.onnx");
        Assert.NotNull(KimVocal2Files.MissingRefusal(Placed, Cached, Files(inCheckpoint)));
    }

    [Fact]
    public void ThePlacedPathFollowsTheAudioFolderAsTheEngineSpellsItOnDisk()
    {
        string root = Path.Combine(Path.GetTempPath(), "kimvocal2-test-" + Guid.NewGuid().ToString("N"));
        try
        {
            // An existing folder spelled in another case is the one the engine reads (on a case-insensitive disk either spelling names it).
            Directory.CreateDirectory(Path.Combine(root, "Audio"));
            string audio = ModelFolders.Under(root, ModelFolders.Audio);
            Assert.True(Directory.Exists(audio));
            Assert.Equal(Path.Combine(root, "audio"), audio, ignoreCase: true);
            Assert.Equal(Path.Combine(audio, "fx", "kim-vocal-2", "Kim_Vocal_2.onnx"), KimVocal2Files.PlacedPath(audio));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void AUsableFileIsOneThatExists()
    {
        string path = Path.Combine(Path.GetTempPath(), "kimvocal2-test-" + Guid.NewGuid().ToString("N") + ".onnx");
        try
        {
            Assert.False(KimVocal2Files.IsUsableFile(path));
            File.WriteAllBytes(path, [1, 2, 3]);
            Assert.True(KimVocal2Files.IsUsableFile(path));
            Assert.False(KimVocal2Files.IsUsableFile(null));
            Assert.False(KimVocal2Files.IsUsableFile(""));
        }
        finally
        {
            File.Delete(path);
        }
    }
}
