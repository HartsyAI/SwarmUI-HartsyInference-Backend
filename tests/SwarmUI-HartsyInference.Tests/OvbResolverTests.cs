using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using Xunit;

namespace Hartsy.Extensions.HartsyInferenceBackend.Tests;

/// <summary>Every decision the backend makes about Open Vision Banana. The backend's methods (<c>ModelSupport.IsOvb</c>,
/// <c>ApplyOvbSchedule</c>, the Init Image Mode in <c>BuildImageRequest</c>, <c>ValidateOvb</c>) read SwarmUI parameters into these
/// calls and do nothing else, so these tests cover their logic without a SwarmUI host.</summary>
public sealed class OvbResolverTests
{
    private const string Shard4B1 = @"E:\Models\Stable-Diffusion\OpenVisionBanana\OVB-4B-zeroshot\diffusion_pytorch_model-00001-of-00002.safetensors";
    private const string Shard4B2 = @"E:\Models\Stable-Diffusion\OpenVisionBanana\OVB-4B-zeroshot\diffusion_pytorch_model-00002-of-00002.safetensors";
    private const string Shard9B = "models/Stable-Diffusion/OVB-9B-zeroshot/transformer/diffusion_pytorch_model-00003-of-00004.safetensors";

    /// <summary>A filesystem with only <paramref name="files"/> in it, compared with either slash.</summary>
    private static Func<string, bool> Having(params string[] files) =>
        path => files.Any(file => string.Equals(file.Replace('\\', '/'), path.Replace('\\', '/'), StringComparison.OrdinalIgnoreCase));

    [Theory]
    [InlineData(Shard4B1, OvbResolver.Size.B4)]
    [InlineData(Shard4B2, OvbResolver.Size.B4)]
    [InlineData("models/Stable-Diffusion/ovb-4b.safetensors", OvbResolver.Size.B4)]
    [InlineData("models/Stable-Diffusion/OVB_9B.safetensors", OvbResolver.Size.B9)]
    [InlineData("models/Stable-Diffusion/my ovb 9b fp8.safetensors", OvbResolver.Size.B9)]
    public void TheReleaseFolderAndRenamedFilesAreSized(string path, OvbResolver.Size size)
    {
        Assert.Equal(size, OvbResolver.SizeOf(path));
    }

    [Fact]
    public void ADiffusersTransformerFolderIsNamedByItsPipelineFolderOnlyWhenThatHoldsModelIndex()
    {
        // The engine adds the pipeline folder's name only beside model_index.json (CheckpointProbe.AddContainerNames).
        Assert.Equal(OvbResolver.Size.B9, OvbResolver.SizeOf(Shard9B, Having("models/Stable-Diffusion/OVB-9B-zeroshot/model_index.json")));
        Assert.Equal(OvbResolver.Size.None, OvbResolver.SizeOf(Shard9B, Having()));
        Assert.Equal(OvbResolver.Size.None, OvbResolver.SizeOf(Shard9B));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("models/Stable-Diffusion/flux-2-klein-base-4b.safetensors")]
    // The engine's tokens are "ovb" and the size, nothing else: the long spelling is not one of them.
    [InlineData("models/Stable-Diffusion/Open-Vision-Banana-9B.safetensors")]
    // "ovb" has to be a whole token, not part of a word.
    [InlineData("models/Stable-Diffusion/grovb-4b.safetensors")]
    // Both sizes named: ambiguous, so not claimed.
    [InlineData("models/Stable-Diffusion/ovb-4b-vs-9b.safetensors")]
    [InlineData("models/Stable-Diffusion/OVB-4B-zeroshot/diffusion_pytorch_model.safetensors.index.json")]
    [InlineData("models/Stable-Diffusion/OVB-4B-zeroshot/model.gguf")]
    public void OtherFilesAreNotClaimed(string path)
    {
        Assert.Equal(OvbResolver.Size.None, OvbResolver.SizeOf(path));
        Assert.Null(OvbResolver.ClassIdOf(path));
    }

    [Theory]
    // A plain Klein file in a folder named for OVB: the folder of a single file is not one of the engine's names.
    [InlineData("models/Stable-Diffusion/OVB/flux-2-klein-4b.safetensors")]
    [InlineData("models/Stable-Diffusion/OVB-4B/flux-2-klein-4b.safetensors")]
    // A shard set's folder is read, but "ovb" in the folder and "4b" in the file do not add up.
    [InlineData("models/Stable-Diffusion/OVB/klein-4b-00001-of-00002.safetensors")]
    // Only the file's own folder, not an ancestor.
    [InlineData("models/OVB-4B/checkpoints/diffusion_pytorch_model-00001-of-00002.safetensors")]
    // A file named like a shard of one is a single file.
    [InlineData("models/Stable-Diffusion/OVB-4B/model-00001-of-00001.safetensors")]
    public void TheFolderAFileSitsInCountsOnlyForAShardSetAndOnlyAsAWholeName(string path)
    {
        Assert.Equal(OvbResolver.Size.None, OvbResolver.SizeOf(path, Having()));
    }

    // The layouts that exist: the catalog download, the release as published on Hugging Face, and a copy keeping its transformer folder.
    private const string Catalog4B = "Models/Stable-Diffusion/OpenVisionBanana/OVB-4B-zeroshot/diffusion_pytorch_model-00001-of-00002.safetensors";
    private const string Release4B = "Models/Stable-Diffusion/Open-Vision-Banana/final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer/diffusion_pytorch_model-00001-of-00002.safetensors";
    private const string Release9B = "Models/Stable-Diffusion/Open-Vision-Banana/final_models/9B/zeroshot/checkpoint-coco86750-w25/transformer/diffusion_pytorch_model-00001-of-00004.safetensors";
    private const string Copy9B = "Models/Stable-Diffusion/OpenVisionBanana/OVB-9B-zeroshot/transformer/diffusion_pytorch_model-00001-of-00004.safetensors";
    /// <summary>A release-shaped manifest: the format and the shards it lists (both releases' shard names, as tests use either).</summary>
    private const string Manifest = "{\"format\": \"open_visionbanana.diffusers_transformer_merge.v1\", \"method\": \"convex_weighted_average\", "
        + "\"shards\": [{\"name\": \"diffusion_pytorch_model-00001-of-00002.safetensors\"}, {\"name\": \"diffusion_pytorch_model-00002-of-00002.safetensors\"}, "
        + "{\"name\": \"diffusion_pytorch_model-00001-of-00004.safetensors\"}, {\"name\": \"diffusion_pytorch_model-00002-of-00004.safetensors\"}]}";

    /// <summary>A safetensors header holding <c>x_embedder.weight</c> at the given hidden size, as the backend's header reader returns it.</summary>
    private static string Header(long hidden) =>
        "{\"x_embedder.weight\": {\"dtype\": \"BF16\", \"shape\": [" + hidden + ", 128], \"data_offsets\": [0, 2]}}";

    /// <summary>A header reader over <paramref name="files"/> (path, header JSON); null for any other path.</summary>
    private static Func<string, string> Headers(params (string Path, string Header)[] files) => Reading(files);

    /// <summary>The release's transformer config for a hidden size: Klein 4B is 24 heads x 128, Klein 9B 32 x 128.</summary>
    private static string Config(int heads) =>
        "{\"_class_name\": \"Flux2Transformer2DModel\", \"attention_head_dim\": 128, \"num_attention_heads\": " + heads + ", \"num_layers\": 5}";

    /// <summary>A reader over <paramref name="files"/> (path, text), compared with either slash; null for any other path.</summary>
    private static Func<string, string> Reading(params (string Path, string Text)[] files) =>
        path => files.FirstOrDefault(f => string.Equals(f.Path.Replace('\\', '/'), path.Replace('\\', '/'), StringComparison.OrdinalIgnoreCase)).Text;

    private static string Beside(string shard, string file) => Path.Combine(Path.GetDirectoryName(shard), file);

    [Fact]
    public void TheCatalogDownloadFolderIsOvbByItsName()
    {
        Assert.Equal(OvbResolver.Size.B4, OvbResolver.SizeOf(Catalog4B, Having(), Reading((Beside(Catalog4B, "config.json"), Config(24)))));
    }

    [Theory]
    [InlineData(Release4B, 24, OvbResolver.Size.B4)]
    [InlineData(Release9B, 32, OvbResolver.Size.B9)]
    [InlineData(Copy9B, 32, OvbResolver.Size.B9)]
    public void TheReleaseFolderAsPublishedIsOvbByItsManifestAndSizedByItsConfig(string shard, int heads, OvbResolver.Size size)
    {
        Func<string, string> read = Reading((Beside(shard, "merge_manifest.json"), Manifest), (Beside(shard, "config.json"), Config(heads)));
        Assert.Equal(size, OvbResolver.SizeOf(shard, Having(), read));
        Assert.Equal(size, OvbResolver.ModelSize(classId: null, compatId: null, shard, Having(), read));
    }

    [Theory]
    // Without the manifest no name carries "ovb": the shard folder is "transformer" and its parent holds no model_index.json.
    [InlineData(Release4B, null, 24)]
    [InlineData(Copy9B, null, 32)]
    // Another merge script's manifest, or a malformed one, names nothing.
    [InlineData(Release4B, "{\"format\": \"someone_else.merge.v2\"}", 24)]
    // The format is matched exactly, as the engine matches it.
    [InlineData(Release4B, "{\"format\": \"OPEN_VISIONBANANA.DIFFUSERS_TRANSFORMER_MERGE.V1\"}", 24)]
    [InlineData(Release4B, "{\"format\": \"open_visionbanana.diffusers_transformer_merge.v2\"}", 24)]
    [InlineData(Release4B, "[\"open_visionbanana.diffusers_transformer_merge.v1\"]", 24)]
    [InlineData(Release9B, "{ not json", 32)]
    // The release's manifest with a config naming neither Klein size.
    [InlineData(Release4B, "{\"format\": \"open_visionbanana.diffusers_transformer_merge.v1\"}", 48)]
    public void WithoutTheReleaseManifestATransformerFolderIsNotOvb(string shard, string manifest, int heads)
    {
        Func<string, string> read = Reading((Beside(shard, "merge_manifest.json"), manifest), (Beside(shard, "config.json"), Config(heads)));
        Assert.Equal(OvbResolver.Size.None, OvbResolver.SizeOf(shard, Having(), read));
    }

    [Theory]
    // The engine's catalog download once it fetches the manifest: shards, index and manifest, no config.json. The weights size it.
    [InlineData(3072, OvbResolver.Size.B4)]
    // Without a readable header either, the folder's name still says OVB 4B.
    [InlineData(0, OvbResolver.Size.B4)]
    public void TheCatalogFolderWithItsManifestAndNoConfigIsStillOvb(long hidden, OvbResolver.Size size)
    {
        Func<string, string> read = Reading((Beside(Catalog4B, "merge_manifest.json"), Manifest));
        Func<string, string> headers = hidden == 0 ? null : Headers((Catalog4B, Header(hidden)));

        Assert.Equal(size, OvbResolver.SizeOf(Catalog4B, Having(), read, headers));
    }

    [Theory]
    [InlineData(Release4B, 3072, OvbResolver.Size.B4)]
    [InlineData(Release9B, 4096, OvbResolver.Size.B9)]
    [InlineData(Copy9B, 4096, OvbResolver.Size.B9)]
    // The release's manifest beside FLUX.2 dev weights (hidden 6144): OVB is no child of dev.
    [InlineData(Release4B, 6144, OvbResolver.Size.None)]
    public void TheWeightsPickTheBaseAndTheManifestNamesItsOvb(string shard, long hidden, OvbResolver.Size size)
    {
        // No config.json: the header alone sizes it, as the engine's structure rule does.
        Assert.Equal(size, OvbResolver.SizeOf(shard, Having(), Reading((Beside(shard, "merge_manifest.json"), Manifest)), Headers((shard, Header(hidden)))));
    }

    [Fact]
    public void TheHeaderIsFoundThroughTheShardIndex()
    {
        // The hidden-size tensor sits in shard 2; the index (which lists shard 1 too, so it is shard 1's index) says so.
        string shard2 = Beside(Release4B, "diffusion_pytorch_model-00002-of-00002.safetensors");
        Func<string, string> read = Reading((Beside(Release4B, "merge_manifest.json"), Manifest),
            (Beside(Release4B, "diffusion_pytorch_model.safetensors.index.json"),
                "{\"weight_map\": {\"context_embedder.weight\": \"diffusion_pytorch_model-00001-of-00002.safetensors\", "
                + "\"x_embedder.weight\": \"diffusion_pytorch_model-00002-of-00002.safetensors\"}}"));

        Assert.Equal(OvbResolver.Size.B4, OvbResolver.SizeOf(Release4B, Having(), read, Headers((shard2, Header(3072)), (Release4B, "{}"))));
        Assert.Equal(OvbResolver.Size.None, OvbResolver.SizeOf(Release4B, Having(), read, Headers((shard2, Header(6144)), (Release4B, "{}"))));
    }

    [Fact]
    public void AnIndexThatDoesNotListTheFileIsNotItsIndex()
    {
        // A single file named for OVB, copied beside another checkpoint's index: its own header decides, not the index's shard.
        string single = Beside(Release4B, "ovb-4b.safetensors");
        string otherShard = Beside(Release4B, "diffusion_pytorch_model-00002-of-00002.safetensors");
        Func<string, string> read = Reading((Beside(Release4B, "diffusion_pytorch_model.safetensors.index.json"),
            "{\"weight_map\": {\"x_embedder.weight\": \"diffusion_pytorch_model-00002-of-00002.safetensors\"}}"));

        Assert.Equal(OvbResolver.Size.B4, OvbResolver.SizeOf(single, Having(), read, Headers((single, Header(3072)), (otherShard, Header(6144)))));
        Assert.Equal(OvbResolver.Size.None, OvbResolver.SizeOf(single, Having(), read, Headers((single, Header(6144)), (otherShard, Header(3072)))));
    }

    [Theory]
    // A name carrying both sizes names the one the weights are, as the engine tries only the matched base's fine-tunes.
    [InlineData(3072, OvbResolver.Size.B4)]
    [InlineData(4096, OvbResolver.Size.B9)]
    [InlineData(6144, OvbResolver.Size.None)]
    [InlineData(0, OvbResolver.Size.None)]
    public void ANameWithBothSizesKeepsTheOneTheWeightsAre(long hidden, OvbResolver.Size size)
    {
        const string path = "models/ovb-4b-vs-9b.safetensors";

        Assert.Equal(size, OvbResolver.SizeOf(path, Having(), Reading(), hidden == 0 ? null : Headers((path, Header(hidden)))));
    }

    [Fact]
    public void APlainKleinFileBesideAReleaseManifestIsNotOvb()
    {
        string klein = Beside(Release4B, "flux-2-klein-4b.safetensors");

        Assert.Equal(OvbResolver.Size.None,
            OvbResolver.SizeOf(klein, Having(), Reading((Beside(klein, "merge_manifest.json"), Manifest)), Headers((klein, Header(3072)))));
    }

    [Theory]
    // The size in a name must be the weights' size: the engine only looks at the matched base's fine-tunes.
    [InlineData("models/ovb-9b.safetensors", 3072, OvbResolver.Size.None)]
    [InlineData("models/ovb-4b.safetensors", 3072, OvbResolver.Size.B4)]
    [InlineData("models/ovb-4b.safetensors", 6144, OvbResolver.Size.None)]
    public void ANameOnlyNamesTheOvbOfTheBaseTheWeightsAre(string path, long hidden, OvbResolver.Size size)
    {
        Assert.Equal(size, OvbResolver.SizeOf(path, Having(), Reading(), Headers((path, Header(hidden)))));
    }

    [Fact]
    public void AManifestWithAByteOrderMarkIsRead()
    {
        Func<string, string> read = Reading((Beside(Release4B, "merge_manifest.json"), "\uFEFF" + Manifest));

        Assert.Equal(OvbResolver.Size.B4, OvbResolver.SizeOf(Release4B, Having(), read, Headers((Release4B, Header(3072)))));
    }

    [Theory]
    // The right format with no shards listed names no file; an oversized manifest is not read (the engine's 64 KiB limit).
    [InlineData("{\"format\": \"open_visionbanana.diffusers_transformer_merge.v1\"}")]
    [InlineData("{\"format\": \"open_visionbanana.diffusers_transformer_merge.v1\", \"shards\": \"diffusion_pytorch_model-00001-of-00002.safetensors\"}")]
    [InlineData("OVERSIZED")]
    public void AManifestThatDoesNotListTheFileIsNoSignature(string manifest)
    {
        if (manifest == "OVERSIZED")
        {
            manifest = Manifest[..^1] + ", \"pad\": \"" + new string('x', 70 * 1024) + "\"}";
        }

        Assert.Equal(OvbResolver.Size.None,
            OvbResolver.SizeOf(Release4B, Having(), Reading((Beside(Release4B, "merge_manifest.json"), manifest)), Headers((Release4B, Header(3072)))));
    }

    [Fact]
    public void AnotherFamilysModelIsAnsweredWithoutReadingAnyFile()
    {
        bool read = false;
        string Fail(string path)
        {
            read = true;
            return null;
        }

        Assert.Equal(OvbResolver.Size.None, OvbResolver.ModelSize("flux-2-dev", "flux-2-dev", "models/ovb-4b.safetensors", _ => { read = true; return false; }, Fail, Fail));
        Assert.False(read);
    }

    [Fact]
    public void WithNoSignatureNoWeightsAreRead()
    {
        bool headerRead = false;

        Assert.Equal(OvbResolver.Size.None, OvbResolver.SizeOf("models/flux-2-klein-4b.safetensors", Having(), Reading(), _ => { headerRead = true; return Header(3072); }));
        Assert.False(headerRead);
    }

    // ── The backend's glue, as the pure calls the backend makes ──

    [Theory]
    [InlineData(null, false)]
    [InlineData("", false)]
    [InlineData("false", false)]
    [InlineData(" False ", false)]
    [InlineData("true", true)]
    [InlineData("X-Only", true)]
    [InlineData("Y-Only", true)]
    public void SeamlessTileableValuesAreParsed(string value, bool requested)
    {
        Assert.Equal(requested, OvbResolver.SeamlessRequested(value));
    }

    [Theory]
    [InlineData(false, false, null, null, false, new string[0])]
    [InlineData(true, false, null, null, false, new[] { "Remove Background" })]
    // Refiner Upscale is a pass only without a refiner model and away from 1.
    [InlineData(false, false, 2.0, null, false, new[] { "Refiner Upscale" })]
    [InlineData(false, false, 1.0, null, false, new string[0])]
    [InlineData(false, true, 2.0, null, false, new string[0])]
    [InlineData(false, false, null, "seedvr2-3b", false, new[] { "Restore Model" })]
    [InlineData(false, false, null, " ", false, new string[0])]
    [InlineData(false, false, null, null, true, new[] { "SeedVR" })]
    [InlineData(true, false, 1.5, "x", true, new[] { "Remove Background", "Refiner Upscale", "Restore Model", "SeedVR" })]
    public void TheSkippedPassesAreThoseATaskRunWouldNotApply(bool removeBackground, bool refinerModel, double? upscale, string restore, bool seedVr,
        string[] expected)
    {
        Assert.Equal(expected, OvbResolver.SkippedPasses(removeBackground, refinerModel, upscale, restore, seedVr));
    }

    [Fact]
    public void ApplyingTheScheduleWritesTheValuesThatRunAndLogsOnce()
    {
        // The request's own params, as ApplyOvbSchedule reads and writes them.
        double? steps = 20, cfg = 7;
        List<string> notes = [];

        for (int call = 0; call < 2; call++)
        {
            OvbResolver.ApplySchedule(steps, cfg, 20, 7, 28, 3.5, value => steps = value, value => cfg = value, notes.Add);
        }

        Assert.Equal((28.0, 3.5), (steps.Value, cfg.Value));
        Assert.Single(notes);
    }

    [Fact]
    public void ApplyingTheScheduleKeepsAUserValue()
    {
        double? steps = 12, cfg = 5;
        List<string> notes = [];

        OvbResolver.ApplySchedule(steps, cfg, 20, 7, 28, 3.5, value => steps = value, value => cfg = value, notes.Add);

        Assert.Equal((12.0, 5.0), (steps.Value, cfg.Value));
        Assert.Empty(notes);
    }

    [Fact]
    public void TheNamesAreTheFileTheShardFolderAndThePipelineFolder()
    {
        Assert.Equal(["diffusion_pytorch_model-00001-of-00002", "OVB-4B-zeroshot"], OvbResolver.NamesOf(Shard4B1));
        Assert.Equal(["flux-2-klein-4b"], OvbResolver.NamesOf("models/OVB/flux-2-klein-4b.safetensors"));
        Assert.Equal(["diffusion_pytorch_model-00003-of-00004", "transformer", "OVB-9B-zeroshot"],
            OvbResolver.NamesOf(Shard9B, Having("models/Stable-Diffusion/OVB-9B-zeroshot/model_index.json")));
    }

    [Fact]
    public void TheClassIdsAreTheEngineVariantIds()
    {
        // Sent as ModelSpec.Variant, which the engine's variant resolver matches against Flux2Variants.OpenVisionBanana4B/9B.Id.
        Assert.Equal("open-vision-banana-4b", OvbResolver.ClassIdOf(Shard4B1));
        Assert.Equal("open-vision-banana-9b", OvbResolver.ClassIdOf(OvbResolver.Size.B9));
        Assert.Null(OvbResolver.ClassIdOf(OvbResolver.Size.None));
    }

    // ModelSupport.IsOvb is ModelSize(class, compat, file) != None.
    [Theory]
    [InlineData(OvbResolver.Class4B, OvbResolver.Klein4BCompat, Shard4B1, OvbResolver.Size.B4)]
    [InlineData(OvbResolver.Class9B, OvbResolver.Klein9BCompat, "anything.safetensors", OvbResolver.Size.B9)]
    // A single-file conversion core classes as its Klein base is OVB by name.
    [InlineData("flux-2-klein-4b", OvbResolver.Klein4BCompat, "models/ovb-4b.safetensors", OvbResolver.Size.B4)]
    [InlineData("flux-2-klein-9b", OvbResolver.Klein9BCompat, "models/ovb-9b.safetensors", OvbResolver.Size.B9)]
    // An unclassed file is OVB by name.
    [InlineData(null, null, "models/ovb-4b.safetensors", OvbResolver.Size.B4)]
    // The name's size must agree with the Klein class core gave the weights.
    [InlineData("flux-2-klein-4b", OvbResolver.Klein4BCompat, "models/ovb-9b.safetensors", OvbResolver.Size.None)]
    // A plain Klein in an OVB folder stays Klein, so it runs at Klein's settings with its init image as Klein reads it.
    [InlineData("flux-2-klein-4b", OvbResolver.Klein4BCompat, "models/OVB/flux-2-klein-4b.safetensors", OvbResolver.Size.None)]
    // Another family's class is never re-routed by name.
    [InlineData("flux-2-dev", "flux-2-dev", "models/ovb-4b.safetensors", OvbResolver.Size.None)]
    [InlineData("stable-diffusion-xl-v1-base", "stable-diffusion-xl-v1", "models/ovb-4b.safetensors", OvbResolver.Size.None)]
    public void IsOvbFollowsTheClassThenTheEngineNameRule(string classId, string compatId, string path, OvbResolver.Size size)
    {
        Assert.Equal(size, OvbResolver.ModelSize(classId, compatId, path, Having()));
    }

    // The 9B as the SwarmUI test box lists it: four diffusers shards straight in OVB-9B-zeroshot (no transformer folder), beside
    // their index and config, without the release manifest. x_embedder.weight is in shard 1, as in the release's index.
    private const string Box9B1 = "Models/Stable-Diffusion/OpenVisionBanana/OVB-9B-zeroshot/diffusion_pytorch_model-00001-of-00004.safetensors";
    private const string Box9B3 = "Models/Stable-Diffusion/OpenVisionBanana/OVB-9B-zeroshot/diffusion_pytorch_model-00003-of-00004.safetensors";
    private const string Box9BIndex = "{\"weight_map\": {\"x_embedder.weight\": \"diffusion_pytorch_model-00001-of-00004.safetensors\", "
        + "\"single_transformer_blocks.23.attn.to_out.weight\": \"diffusion_pytorch_model-00003-of-00004.safetensors\"}}";

    [Theory]
    [InlineData(Box9B1)]
    [InlineData(Box9B3)]
    public void TheNineBShardsStraightInTheirNamedFolderAreNineB(string shard)
    {
        Func<string, string> read = Reading((Beside(shard, "diffusion_pytorch_model.safetensors.index.json"), Box9BIndex),
            (Beside(shard, "config.json"), Config(32)));
        // The header of shard 1 is the one the index names; shard 3's own header has no hidden-size tensor.
        Func<string, string> headers = Headers((Box9B1, Header(4096)), (Box9B3, "{\"__metadata__\": {\"format\": \"pt\"}}"));

        Assert.Equal(OvbResolver.Size.B9, OvbResolver.SizeOf(shard, Having(), read, headers));
        // Unclassed (SwarmUI kept a null class from an earlier scan), it routes to Klein 9B and runs as the 9B variant.
        OvbResolver.Size size = OvbResolver.UnclassedSize(shard, Having(), read, headers);
        Assert.Equal(OvbResolver.Size.B9, size);
        Assert.Equal(OvbResolver.Klein9BCompat, CompatRouting.CompatIdOf(shard, compatId: null, () => size));
        Assert.Equal(OvbResolver.Class9B, OvbResolver.ClassIdOf(size));
    }

    [Fact]
    public void AnUnclassedOvbFileRoutesToItsKleinCompatClass()
    {
        // ModelSupport.CompatIdOf is this call with the model's file and compat class. Without the null-class branch these are null,
        // and the backend refuses with "Model has no architecture compat class set".
        Func<string, string> read4 = Reading((Beside(Catalog4B, "config.json"), Config(24)));
        Assert.Equal(OvbResolver.Klein4BCompat,
            CompatRouting.CompatIdOf(Catalog4B, compatId: null, () => OvbResolver.UnclassedSize(Catalog4B, Having(), read4, null)));
        Func<string, string> read9 = Reading((Beside(Box9B1, "diffusion_pytorch_model.safetensors.index.json"), Box9BIndex));
        Assert.Equal(OvbResolver.Klein9BCompat,
            CompatRouting.CompatIdOf(Box9B1, compatId: null, () => OvbResolver.UnclassedSize(Box9B1, Having(), read9, Headers((Box9B1, Header(4096))))));
    }

    [Fact]
    public void AClassedModelKeepsItsClassAndIsNotSized()
    {
        // No file is read for a model SwarmUI classed: the size callback must not run.
        Assert.Equal("flux-2-dev", CompatRouting.CompatIdOf(Box9B1, "flux-2-dev", () => throw new InvalidOperationException("read")));
        Assert.Equal(OvbResolver.Klein9BCompat, CompatRouting.CompatIdOf(Box9B1, OvbResolver.Klein9BCompat, () => throw new InvalidOperationException("read")));
    }

    [Fact]
    public void PathRoutedFamiliesStillWinOverAnUnclassedOvbSize()
    {
        Assert.Equal(FastFramesGenerator.CompatClassId,
            CompatRouting.CompatIdOf("Models/FastFrames/fastframes-l/dit.safetensors", "wan-21-14b", () => OvbResolver.Size.B9));
        Assert.Equal(FastFramesGenerator.CompatClassId,
            CompatRouting.CompatIdOf("Models/FastFrames/fastframes-s/framewise-2step.pt", compatId: null, () => OvbResolver.Size.None));
    }

    [Theory]
    // An unclassed Klein file with no OVB signature gets no compat class, so the backend refuses it as before.
    [InlineData("models/Stable-Diffusion/flux-2-klein-base-9b.safetensors", 4096)]
    // A shard set with no OVB signature, whatever its weights.
    [InlineData("models/Stable-Diffusion/klein-9b/diffusion_pytorch_model-00001-of-00004.safetensors", 4096)]
    public void AnUnclassedFileThatIsNotOvbGetsNoCompatClass(string path, long hidden)
    {
        OvbResolver.Size size = OvbResolver.UnclassedSize(path, Having(), Reading(), Headers((path, Header(hidden))));

        Assert.Equal(OvbResolver.Size.None, size);
        Assert.Null(CompatRouting.CompatIdOf(path, compatId: null, () => size));
    }

    [Fact]
    public void AnUnreadableFileNamedOvbIsNotRoutedByItsNameAlone()
    {
        // A truncated ovb-9b.safetensors: no header, no config. The name says OVB 9B, but nothing says the weights are Klein 9B.
        const string path = "models/Stable-Diffusion/ovb-9b.safetensors";
        Assert.Equal(OvbResolver.Size.B9, OvbResolver.SizeOf(path, Having(), Reading(), Headers()));

        Assert.Equal(OvbResolver.Size.None, OvbResolver.UnclassedSize(path, Having(), Reading(), Headers()));
        Assert.Null(CompatRouting.CompatIdOf(path, null, () => OvbResolver.UnclassedSize(path, Having(), Reading(), Headers())));
        // Readable weights of the named base do route it.
        Assert.Equal(OvbResolver.Size.B9, OvbResolver.UnclassedSize(path, Having(), Reading(), Headers((path, Header(4096)))));
        // A config beside it stands in for the header, as for the engine.
        Assert.Equal(OvbResolver.Size.B9, OvbResolver.UnclassedSize(path, Having(), Reading((Beside(path, "config.json"), Config(32))), Headers()));
    }

    [Fact]
    public void TheUnclassedSizeIsCachedUntilTheFileChanges()
    {
        string path = "models/cache-test-" + Guid.NewGuid().ToString("N") + ".safetensors";
        string stamp = "1|1|1";
        int computed = 0;
        OvbResolver.Size Compute()
        {
            computed++;
            return OvbResolver.Size.B9;
        }

        OvbResolver.CachedUnclassedSize(path, _ => stamp, Compute);
        OvbResolver.CachedUnclassedSize(path, _ => stamp, Compute);
        Assert.Equal(1, computed);

        stamp = "2|1|1";
        Assert.Equal(OvbResolver.Size.B9, OvbResolver.CachedUnclassedSize(path, _ => stamp, Compute));
        Assert.Equal(2, computed);

        // A file that is gone is not cached.
        OvbResolver.CachedUnclassedSize(path, _ => null, Compute);
        OvbResolver.CachedUnclassedSize(path, _ => null, Compute);
        Assert.Equal(4, computed);
    }

    [Fact]
    public void OvbSharesItsKleinBaseCompatClassSoKleinLorasMatch()
    {
        // Core's isModelArchCorrect compares compat classes exactly; these are core's FLUX.2 [klein] ids.
        Assert.Equal("flux-2-klein-4b", OvbResolver.Klein4BCompat);
        Assert.Equal("flux-2-klein-9b", OvbResolver.Klein9BCompat);
    }

    [Theory]
    [InlineData(true, "auto", "reference")]
    [InlineData(true, "AUTO", "reference")]
    [InlineData(true, "reference", "reference")]
    // An explicit denoise is kept, so the feature check refuses it with the mode the user picked.
    [InlineData(true, "denoise", "denoise")]
    [InlineData(false, "auto", "auto")]
    [InlineData(false, "denoise", "denoise")]
    public void TheInitImageIsTheReferenceForOvb(bool ovb, string mode, string expected)
    {
        Assert.Equal(expected, OvbResolver.InitImageMode(ovb, mode));
    }

    [Theory]
    [InlineData(null, OvbResolver.TaskKind.Prompt)]
    [InlineData("prompt", OvbResolver.TaskKind.Prompt)]
    [InlineData(" Segment ", OvbResolver.TaskKind.Segment)]
    [InlineData("depth", OvbResolver.TaskKind.Depth)]
    [InlineData("normals", OvbResolver.TaskKind.Normals)]
    [InlineData("normal", OvbResolver.TaskKind.Normals)]
    [InlineData("something", OvbResolver.TaskKind.Prompt)]
    public void TaskValuesParse(string value, OvbResolver.TaskKind task)
    {
        Assert.Equal(task, OvbResolver.TaskOf(value));
    }

    [Fact]
    public void EveryListedTaskValueParsesToADistinctTaskAndPromptIsTheDefault()
    {
        Assert.Equal("prompt", OvbResolver.TaskValues[0]);
        Assert.Equal(Enum.GetValues<OvbResolver.TaskKind>().Length, OvbResolver.TaskValues.Select(OvbResolver.TaskOf).Distinct().Count());
        Assert.All(OvbResolver.TaskValues, value => Assert.Equal(value, OvbResolver.NameOf(OvbResolver.TaskOf(value))));
    }

    [Theory]
    [InlineData("person,car,bus,bicycle,dog", new[] { "person", "car", "bus", "bicycle", "dog" })]
    [InlineData(" person , traffic light,, ", new[] { "person", "traffic light" })]
    [InlineData("", new string[0])]
    [InlineData(null, new string[0])]
    public void SegmentClassesSplitOnCommas(string prompt, string[] classes)
    {
        Assert.Equal(classes, OvbResolver.SegmentClasses(prompt));
    }

    [Fact]
    public void TheOutputsAreNamedInOrder()
    {
        Assert.Equal(["painted segment", "mask: person", "mask: traffic light"],
            OvbResolver.OutputLabels(OvbResolver.TaskKind.Segment, " person , traffic light", classMasks: true));
        Assert.Equal(["painted segment"], OvbResolver.OutputLabels(OvbResolver.TaskKind.Segment, "person", classMasks: false));
        Assert.Equal(["painted depth"], OvbResolver.OutputLabels(OvbResolver.TaskKind.Depth, "ignored", classMasks: true));
    }

    private static OvbResolver.Request Request(OvbResolver.TaskKind task, string prompt = "person,car", string negative = "",
        bool init = true, int promptImages = 0, bool seamless = false, IReadOnlyList<string> skipped = null) =>
        new(task, prompt, negative, init, promptImages, seamless, skipped);

    [Theory]
    [InlineData(OvbResolver.TaskKind.Segment)]
    [InlineData(OvbResolver.TaskKind.Depth)]
    [InlineData(OvbResolver.TaskKind.Normals)]
    [InlineData(OvbResolver.TaskKind.Prompt)]
    public void AWellFormedRequestPasses(OvbResolver.TaskKind task)
    {
        Assert.Empty(OvbResolver.Refusals(Request(task)));
        Assert.Empty(OvbResolver.Refusals(Request(task, skipped: [])));
    }

    [Fact]
    public void DepthAndNormalsIgnoreThePrompt()
    {
        Assert.Empty(OvbResolver.Refusals(Request(OvbResolver.TaskKind.Depth, prompt: "")));
        Assert.Empty(OvbResolver.Refusals(Request(OvbResolver.TaskKind.Normals, prompt: null)));
    }

    [Fact]
    public void ANegativePromptAndSeamlessTilingAreRefusedOnEveryTask()
    {
        foreach (OvbResolver.TaskKind task in Enum.GetValues<OvbResolver.TaskKind>())
        {
            Assert.Contains("Negative Prompt", Assert.Single(OvbResolver.Refusals(Request(task, negative: "blurry"))));
            Assert.Contains("Seamless Tileable", Assert.Single(OvbResolver.Refusals(Request(task, seamless: true))));
        }
    }

    [Theory]
    [InlineData(OvbResolver.TaskKind.Segment)]
    [InlineData(OvbResolver.TaskKind.Depth)]
    [InlineData(OvbResolver.TaskKind.Normals)]
    public void ATaskRefusesTheFinishingPassesItWouldSkip(OvbResolver.TaskKind task)
    {
        string refusal = Assert.Single(OvbResolver.Refusals(Request(task, skipped: ["Remove Background", "Refiner Upscale", "SeedVR"])));
        Assert.Contains($"'{OvbResolver.NameOf(task)}'", refusal);
        Assert.Contains("Remove Background, Refiner Upscale, SeedVR", refusal);
        Assert.Contains("Turn them off", refusal);
        Assert.Contains("Turn it off", Assert.Single(OvbResolver.Refusals(Request(task, skipped: ["Remove Background"]))));
    }

    [Fact]
    public void ThePromptTaskRunsTheFinishingPasses()
    {
        // GenerateImage applies them on the prompt path, so nothing is refused there.
        Assert.Empty(OvbResolver.Refusals(Request(OvbResolver.TaskKind.Prompt, skipped: ["Remove Background"])));
    }

    [Theory]
    [InlineData(OvbResolver.TaskKind.Segment)]
    [InlineData(OvbResolver.TaskKind.Depth)]
    [InlineData(OvbResolver.TaskKind.Normals)]
    public void ATaskWithoutAPhotoIsRefused(OvbResolver.TaskKind task)
    {
        Assert.Contains("Init Image", Assert.Single(OvbResolver.Refusals(Request(task, init: false))));
    }

    [Fact]
    public void ATaskRefusesPromptImages()
    {
        Assert.Contains("prompt images", Assert.Single(OvbResolver.Refusals(Request(OvbResolver.TaskKind.Depth, promptImages: 1))));
    }

    [Theory]
    [InlineData("")]
    [InlineData(" , ")]
    public void SegmentWithoutClassesIsRefused(string prompt)
    {
        Assert.Contains("comma-separated", Assert.Single(OvbResolver.Refusals(Request(OvbResolver.TaskKind.Segment, prompt: prompt))));
    }

    [Fact]
    public void ThePromptTaskNeedsAPromptButNoPhoto()
    {
        Assert.Contains("task prompt", Assert.Single(OvbResolver.Refusals(Request(OvbResolver.TaskKind.Prompt, prompt: " "))));
        Assert.Empty(OvbResolver.Refusals(Request(OvbResolver.TaskKind.Prompt, init: false)));
    }

    // SwarmUI's generic defaults are Steps 20 and CFG 7; the engine descriptor's for OVB are 28 and 3.5.
    private static OvbResolver.Schedule Schedule(double? steps, double? cfg, double? modelSteps = 28, double? modelCfg = 3.5) =>
        OvbResolver.ScheduleFor(steps, cfg, 20, 7, modelSteps, modelCfg);

    [Fact]
    public void SwarmDefaultsGiveWayToTheReleaseSettings()
    {
        OvbResolver.Schedule schedule = Schedule(20, 7);
        Assert.Equal((28, 3.5), (schedule.Steps, schedule.Cfg));
        Assert.Equal("Using model defaults in place of SwarmUI's defaults: Steps 20 -> 28, CFG Scale 7 -> 3.5.",
            schedule.Note);
    }

    [Fact]
    public void DreamLite2UsesTheSelectedRecipeDefaults()
    {
        OvbResolver.Schedule mobile = Schedule(20, 7, 4, 1);
        OvbResolver.Schedule baseModel = Schedule(20, 7, 20, 7.5);
        Assert.Equal((4, 1d), (mobile.Steps, mobile.Cfg));
        Assert.Equal((20, 7.5), (baseModel.Steps, baseModel.Cfg));
        Assert.DoesNotContain("Banana", mobile.Note);
    }

    [Fact]
    public void UnsetValuesTakeTheReleaseSettingsWithoutANote()
    {
        OvbResolver.Schedule schedule = Schedule(null, null);
        Assert.Equal((28, 3.5), (schedule.Steps, schedule.Cfg));
        Assert.Null(schedule.Note);
    }

    [Fact]
    public void AUserValueIsKept()
    {
        OvbResolver.Schedule schedule = Schedule(12, 5);
        Assert.Equal((12, 5.0), (schedule.Steps, schedule.Cfg));
        Assert.Null(schedule.Note);
    }

    [Fact]
    public void ApplyingTheScheduleTwiceLogsOnceAndKeepsTheValues()
    {
        // ApplyOvbSchedule writes the result back to the request's params; the next call reads 28 / 3.5 as the user's.
        OvbResolver.Schedule first = Schedule(20, 7);
        OvbResolver.Schedule second = Schedule(first.Steps, first.Cfg);
        Assert.NotNull(first.Note);
        Assert.Null(second.Note);
        Assert.Equal((first.Steps, first.Cfg), (second.Steps, second.Cfg));
    }

    [Fact]
    public void WithoutTheEnginesDescriptorTheReleaseSettingsStillApply()
    {
        OvbResolver.Schedule schedule = Schedule(20, 7, modelSteps: null, modelCfg: null);
        Assert.Equal((OvbResolver.ReleaseSteps, OvbResolver.ReleaseCfg), (schedule.Steps, schedule.Cfg));
        Assert.Equal((28, 3.5), (OvbResolver.ReleaseSteps, OvbResolver.ReleaseCfg));
    }

    [Theory]
    [InlineData(0L, 0)]
    [InlineData(123L, 123)]
    [InlineData(int.MaxValue, int.MaxValue)]
    [InlineData(int.MaxValue + 5L, 5)]
    [InlineData(-1L, 77)]
    public void SeedsMapToTheEngineRange(long seed, int expected)
    {
        Assert.Equal(expected, OvbResolver.EngineSeed(seed, () => 77));
    }

    [Theory]
    [InlineData(-1L, -1L)]
    [InlineData(42L, 42L)]
    [InlineData(int.MaxValue + 5L, 5L)]
    public void ThePromptPathFoldsSeedsTheSameWay(long seed, long expected)
    {
        Assert.Equal(expected, OvbResolver.FoldSeed(seed));
        if (seed >= 0)
        {
            Assert.Equal(OvbResolver.EngineSeed(seed, () => 0), OvbResolver.FoldSeed(seed));
        }
    }
}
