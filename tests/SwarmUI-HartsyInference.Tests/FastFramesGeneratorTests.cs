using System;
using System.IO;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using Xunit;

namespace SwarmUI_HartsyInference.Tests;

/// <summary>The FastFrames companion files resolve to the generator beside them.</summary>
public sealed class FastFramesGeneratorTests : IDisposable
{
    private readonly string root = Path.Combine(Path.GetTempPath(), "ff-gen-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(root))
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private string Folder(string name, params string[] files)
    {
        string dir = Path.Combine(root, name);
        Directory.CreateDirectory(dir);
        foreach (string file in files)
        {
            File.WriteAllText(Path.Combine(dir, file), "stub");
        }
        return dir;
    }

    [Fact]
    public void ACompanionInAnSFolderResolvesToTheSGenerator()
    {
        string dir = Folder("fastframes-s", "framewise-2step.pt", "kv_refiner.safetensors", "pixel_decoder.safetensors");

        Assert.Equal(Path.Combine(dir, "framewise-2step.pt"), FastFramesGenerator.Resolve(Path.Combine(dir, "kv_refiner.safetensors")));
        Assert.Equal(Path.Combine(dir, "framewise-2step.pt"), FastFramesGenerator.Resolve(Path.Combine(dir, "pixel_decoder.safetensors")));
    }

    [Fact]
    public void ACompanionInAnLFolderResolvesToTheLGenerator()
    {
        string dir = Folder("fastframes-l", "dit.safetensors", "kv_refiner.safetensors", "pixel_decoder.safetensors");

        Assert.Equal(Path.Combine(dir, "dit.safetensors"), FastFramesGenerator.Resolve(Path.Combine(dir, "kv_refiner.safetensors")));
    }

    [Fact]
    public void ASelectedGeneratorIsReturnedAsItIs()
    {
        string dir = Folder("fastframes-s", "framewise-2step.pt", "kv_refiner.safetensors");

        Assert.Equal(Path.Combine(dir, "framewise-2step.pt"), FastFramesGenerator.Resolve(Path.Combine(dir, "framewise-2step.pt")));
    }

    [Fact]
    public void ASFolderNeverFallsBackToAnLGenerator()
    {
        // The S generator is preferred when both are present, so the choice does not depend on the folder listing.
        string dir = Folder("fastframes-x", "framewise-2step.pt", "dit.safetensors", "kv_refiner.safetensors");

        Assert.Equal(Path.Combine(dir, "framewise-2step.pt"), FastFramesGenerator.Resolve(Path.Combine(dir, "kv_refiner.safetensors")));
    }

    [Fact]
    public void AFolderWithNoGeneratorRefusesByName()
    {
        string dir = Folder("fastframes-s", "kv_refiner.safetensors", "pixel_decoder.safetensors");

        InvalidOperationException ex = Assert.Throws<InvalidOperationException>(
            () => FastFramesGenerator.Resolve(Path.Combine(dir, "kv_refiner.safetensors")));
        Assert.Contains("framewise-2step.pt", ex.Message);
        Assert.Contains("dit.safetensors", ex.Message);
    }

    [Fact]
    public void AnLGeneratorInAnLFolderIsAFastFramesFile()
    {
        // Core classes this file as Wan 2.1 14B; the routing in ModelSupport.CompatIdOf sends it to FastFrames because of its folder.
        string dir = Folder("fastframes-l", "dit.safetensors");

        Assert.True(FastFramesGenerator.IsFastFramesFile(Path.Combine(dir, "dit.safetensors")));
    }

    [Fact]
    public void AWanFileOutsideAFastFramesFolderIsNotAFastFramesFile()
    {
        string dir = Folder("wan21-14b", "dit.safetensors");

        Assert.False(FastFramesGenerator.IsFastFramesFile(Path.Combine(dir, "dit.safetensors")));
    }

    [Fact]
    public void AFastFramesAncestorDoesNotCountForAFileInASubfolder()
    {
        string dir = Folder("fastframes-l/other", "dit.safetensors");

        Assert.False(FastFramesGenerator.IsFastFramesFile(Path.Combine(dir, "dit.safetensors")));
    }

    [Fact]
    public void AnEmptySelectionRefuses()
    {
        Assert.Throws<InvalidOperationException>(() => FastFramesGenerator.Resolve(""));
    }

    [Fact]
    public void TheCatalogFolderBesideStableDiffusionIsAddedToTheScan()
    {
        // The engine's catalog downloads to <ModelRoot>/FastFrames/fastframes-s, which SwarmUI's own scan does not reach.
        string modelRoot = Path.Combine(root, "Models");
        Folder("Models/FastFrames/fastframes-s", "framewise-2step.pt", "kv_refiner.safetensors", "pixel_decoder.safetensors");
        string[] scanned = [Path.Combine(modelRoot, "Stable-Diffusion"), Path.Combine(modelRoot, "diffusion_models")];

        Assert.Equal([Path.Combine(modelRoot, "FastFrames")], FastFramesGenerator.FoldersToScan([modelRoot], scanned, Directory.Exists));
    }

    [Fact]
    public void AFolderAlreadyScannedIsNotAddedAgain()
    {
        string modelRoot = Path.Combine(root, "Models");
        Folder("Models/FastFrames/fastframes-l", "dit.safetensors");
        string family = Path.Combine(modelRoot, "FastFrames");
        // SwarmUI builds its folder paths with forward slashes and may end one with a slash; the second call sees the first's result.
        string[] scanned = [modelRoot.Replace('\\', '/') + "/Stable-Diffusion", family.Replace('\\', '/') + "/"];

        Assert.Empty(FastFramesGenerator.FoldersToScan([modelRoot], scanned, Directory.Exists));
    }

    [Fact]
    public void AFolderInsideAScannedFolderIsNotAddedAgain()
    {
        // A model root scanned as a whole (SDModelFolder set to '.') already lists FastFrames.
        string modelRoot = Path.Combine(root, "Models");
        Folder("Models/FastFrames/fastframes-s", "kv_refiner.safetensors");

        Assert.Empty(FastFramesGenerator.FoldersToScan([modelRoot], [modelRoot], Directory.Exists));
    }

    [Fact]
    public void ARootWithoutTheFolderAddsNothing()
    {
        string modelRoot = Path.Combine(root, "Models");
        Folder("Models/Stable-Diffusion");

        Assert.Empty(FastFramesGenerator.FoldersToScan([modelRoot, "", null], [Path.Combine(modelRoot, "Stable-Diffusion")], Directory.Exists));
    }

    [Fact]
    public void EveryRootWithTheFolderIsAddedOnceInRootOrder()
    {
        string first = Path.Combine(root, "A"), second = Path.Combine(root, "B");
        Folder("A/FastFrames/fastframes-s", "kv_refiner.safetensors");
        Folder("B/FastFrames/fastframes-l", "dit.safetensors");

        Assert.Equal([Path.Combine(first, "FastFrames"), Path.Combine(second, "FastFrames")],
            FastFramesGenerator.FoldersToScan([first, second, first], [], Directory.Exists));
    }
}
