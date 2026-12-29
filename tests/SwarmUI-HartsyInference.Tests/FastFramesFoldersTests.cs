using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using Xunit;

namespace SwarmUI_HartsyInference.Tests;

/// <summary>Where the backend makes SwarmUI look for FastFrames, and what a FastFrames short name resolves to.</summary>
public sealed class FastFramesFoldersTests : IDisposable
{
    private readonly string root = Path.Combine(Path.GetTempPath(), "ff-folders-" + Guid.NewGuid().ToString("N"));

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

    private string ModelRoot => Path.Combine(root, "Models");

    private string Family => Path.Combine(ModelRoot, "FastFrames");

    [Fact]
    public void TheCatalogFolderBesideStableDiffusionIsAddedToTheScan()
    {
        // The engine's catalog downloads to <ModelRoot>/FastFrames/fastframes-s, which SwarmUI's own scan does not reach.
        Folder("Models/FastFrames/fastframes-s", "framewise-2step.pt", "kv_refiner.safetensors", "pixel_decoder.safetensors");
        string[] scanned = [Path.Combine(ModelRoot, "Stable-Diffusion"), Path.Combine(ModelRoot, "diffusion_models")];

        Assert.Equal([Family], FastFramesFolders.FoldersToScan([ModelRoot], scanned, Directory.Exists, ignoreCase: true));
    }

    [Fact]
    public void AFolderAlreadyScannedIsNotAddedAgain()
    {
        Folder("Models/FastFrames/fastframes-l", "dit.safetensors");
        // SwarmUI builds its folder paths with forward slashes and may end one with a slash; the second call sees the first's result.
        string[] scanned = [ModelRoot.Replace('\\', '/') + "/Stable-Diffusion", Family.Replace('\\', '/') + "/"];

        Assert.Empty(FastFramesFolders.FoldersToScan([ModelRoot], scanned, Directory.Exists, ignoreCase: true));
    }

    [Fact]
    public void AFolderInsideAScannedFolderIsNotAddedAgain()
    {
        // A model root scanned as a whole (SDModelFolder set to '.') already lists FastFrames.
        Folder("Models/FastFrames/fastframes-s", "kv_refiner.safetensors");

        Assert.Empty(FastFramesFolders.FoldersToScan([ModelRoot], [ModelRoot], Directory.Exists, ignoreCase: true));
    }

    [Fact]
    public void AFolderAlreadyScannedIsSkippedWithoutHidingItsSibling()
    {
        // Swarm lists the S files without a prefix. L still needs the extra model provider.
        string s = Folder("Models/FastFrames/fastframes-s", "kv_refiner.safetensors");
        Folder("Models/FastFrames/fastframes-l", "dit.safetensors");
        string[] scanned = [Path.Combine(ModelRoot, "Stable-Diffusion"), s.Replace('\\', '/') + "/"];

        Assert.Equal("fastframes-l/dit.safetensors", Assert.Single(FastFramesFolders.Discover([ModelRoot], scanned)).Key);
    }

    [Fact]
    public void ScanningABackupFolderDoesNotHideItsParent()
    {
        Folder("Models/FastFrames/fastframes-s", "framewise-2step.pt");
        string backups = Folder("Models/FastFrames/fastframes-s/backups", "old.pt");

        Assert.Equal("fastframes-s/framewise-2step.pt", Assert.Single(FastFramesFolders.Discover([ModelRoot], [backups])).Key);
    }

    [Fact]
    public void FolderNamesCompareByCaseOnlyWhereTheHostDoes()
    {
        Folder("Models/FastFrames/fastframes-s", "kv_refiner.safetensors");
        string[] scanned = [Family.ToUpperInvariant()];

        Assert.Empty(FastFramesFolders.FoldersToScan([ModelRoot], scanned, _ => true, ignoreCase: true));
        // On a case-sensitive file system an upper-case spelling is another folder.
        Assert.Equal([Family], FastFramesFolders.FoldersToScan([ModelRoot], scanned, _ => true, ignoreCase: false));
    }

    [Fact]
    public void ARootWithoutTheFolderAddsNothing()
    {
        Folder("Models/Stable-Diffusion");

        Assert.Empty(FastFramesFolders.FoldersToScan([ModelRoot, "", null], [Path.Combine(ModelRoot, "Stable-Diffusion")], Directory.Exists, ignoreCase: true));
    }

    [Fact]
    public void EveryRootWithTheFolderIsAddedOnceInRootOrder()
    {
        string first = Path.Combine(root, "A"), second = Path.Combine(root, "B");
        Folder("A/FastFrames/fastframes-s", "kv_refiner.safetensors");
        Folder("B/FastFrames/fastframes-l", "dit.safetensors");

        Assert.Equal([Path.Combine(first, "FastFrames"), Path.Combine(second, "FastFrames")],
            FastFramesFolders.FoldersToScan([first, second, first], [], Directory.Exists, ignoreCase: true));
    }

    [Theory]
    [InlineData("")]
    [InlineData(" ; ")]
    [InlineData(null)]
    public void AnEmptyModelRootSettingIsSwarmUIsModelsFolder(string setting)
    {
        Assert.Equal([Path.GetFullPath(Path.Combine(root, "Models"))], FastFramesFolders.ModelRoots(setting, root));
    }

    [Fact]
    public void ModelRootsAreRelativeToTheCurrentFolderUnlessAbsolute()
    {
        string absolute = Path.Combine(root, "Elsewhere");

        Assert.Equal([Path.GetFullPath(Path.Combine(root, "Models")), absolute], FastFramesFolders.ModelRoots($"Models; {absolute} ;", root));
    }

    [Fact]
    public void CatalogDiscoveryKeepsTheGeneratorOutsideBulkConversionPaths()
    {
        string dir = Folder("Models/FastFrames/fastframes-s", "framewise-2step.pt", "pixel_decoder.safetensors", "notes.txt", ".hidden.pt");
        Folder("Models/FastFrames/fastframes-s/backups", "framewise-2step.pt");
        Folder("Models/FastFrames/other", "unused.safetensors");
        string sd = Path.Combine(ModelRoot, "Stable-Diffusion");
        string[] conversionPaths = [sd];

        Dictionary<string, string> models = FastFramesFolders.Discover([ModelRoot], conversionPaths);

        Assert.Equal([sd], conversionPaths);
        Assert.Equal(2, models.Count);
        Assert.Equal(Path.GetFullPath("framewise-2step.pt", dir), models["fastframes-s/framewise-2step.pt"]);
        Assert.Contains("fastframes-s/pixel_decoder.safetensors", models.Keys);
        Assert.Empty(FastFramesFolders.Discover([ModelRoot], [Family]));
    }

    [Fact]
    public void DiscoveryRespectsRootOrderAndPicksUpChangesOnRefresh()
    {
        string first = Folder("Models/FastFrames/fastframes-l", "dit.safetensors");
        string second = Folder("Other/FastFrames/fastframes-l", "dit.safetensors");
        string[] roots = [ModelRoot, Path.Combine(root, "Other")];

        Assert.Equal(Path.GetFullPath("dit.safetensors", first), Assert.Single(FastFramesFolders.Discover(roots, [])).Value);
        File.Delete(Path.Combine(first, "dit.safetensors"));
        Assert.Equal(Path.GetFullPath("dit.safetensors", second), Assert.Single(FastFramesFolders.Discover(roots, [])).Value);
    }

    private static readonly string[] Listed =
    [
        "(None)",
        "fastframes-s/framewise-2step.pt",
        "fastframes-s/kv_refiner.safetensors",
        "fastframes-s/pixel_decoder.safetensors",
        "fastframes-l/pixel_decoder.safetensors",
        "fastframes-l/kv_refiner.safetensors",
        "fastframes-l/dit.safetensors",
        "Wan/fastframes-s-notes/model.safetensors",
        "one.safetensors",
    ];

    [Theory]
    [InlineData("fastframes-s", "fastframes-s/framewise-2step.pt")]
    [InlineData("FastFrames-L", "fastframes-l/dit.safetensors")]
    public void AShortIdResolvesToTheGeneratorInItsFolder(string name, string model)
    {
        FastFramesFolders.ShortName result = FastFramesFolders.ResolveShortName(name, Listed, ignoreCase: true);

        Assert.Equal(model, result.Model);
        Assert.Null(result.Error);
    }

    [Fact]
    public void WithoutTheGeneratorListedTheFirstFileInOrdinalOrderIsPicked()
    {
        // The answer never depends on the order SwarmUI's set yields names in.
        string[] listed = ["fastframes-s/pixel_decoder.safetensors", "fastframes-s/kv_refiner.safetensors"];

        Assert.Equal("fastframes-s/kv_refiner.safetensors", FastFramesFolders.ResolveShortName("fastframes-s", listed, true).Model);
        Assert.Equal("fastframes-s/kv_refiner.safetensors", FastFramesFolders.ResolveShortName("fastframes-s", listed.Reverse(), true).Model);
    }

    [Theory]
    // Only the two catalog ids resolve; nothing is matched by substring.
    [InlineData("fastframes")]
    [InlineData("one")]
    [InlineData("kv_refiner")]
    [InlineData("fastframes-s/kv")]
    [InlineData("")]
    [InlineData(null)]
    public void AnythingElseIsNotAShortName(string name)
    {
        FastFramesFolders.ShortName result = FastFramesFolders.ResolveShortName(name, Listed, ignoreCase: true);

        Assert.Null(result.Model);
        Assert.Null(result.Error);
    }

    [Fact]
    public void TwoFoldersOfTheSameNameRefuseByName()
    {
        string[] listed = ["fastframes-s/kv_refiner.safetensors", "FastFrames/fastframes-s/kv_refiner.safetensors"];

        FastFramesFolders.ShortName result = FastFramesFolders.ResolveShortName("fastframes-s", listed, ignoreCase: true);

        Assert.Null(result.Model);
        Assert.Contains("'FastFrames/fastframes-s'", result.Error);
        Assert.Contains("'fastframes-s'", result.Error);
    }

    [Fact]
    public void ACopyInsideStableDiffusionResolvesByItsFolder()
    {
        string[] listed = ["FastFrames/fastframes-l/kv_refiner.safetensors", "FastFrames/fastframes-l/dit.safetensors"];

        Assert.Equal("FastFrames/fastframes-l/dit.safetensors", FastFramesFolders.ResolveShortName("fastframes-l", listed, true).Model);
    }

    [Fact]
    public void AnIdWithNoListedFolderSaysWhereToPutIt()
    {
        // Also what a user who may not use the FastFrames models gets: the list is the user's own.
        FastFramesFolders.ShortName result = FastFramesFolders.ResolveShortName("fastframes-l", ["one.safetensors"], ignoreCase: true);

        Assert.Null(result.Model);
        Assert.Contains("FastFrames/fastframes-l", result.Error);
    }
}
