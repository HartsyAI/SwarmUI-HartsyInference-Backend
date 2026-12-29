using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine;
using HartsyInference.Engine.Catalog;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using System.IO;
using HartsyInference.Engine.Vision.OpenVisionBanana;
using Xunit;

namespace Hartsy.Extensions.HartsyInferenceBackend.Tests;

using ModelSpec = global::HartsyInference.Engine.Dispatch.ModelSpec;

/// <summary>What the published engine does with the spec and requests the extension builds for Open Vision Banana. No weights and
/// no device: the descriptor is read from the recipe catalog, and the task runs against a stand-in image generator.</summary>
public sealed class OvbEngineTests
{
    /// <summary>The spec <c>ModelSupport.BuildSpec</c> builds for an OVB shard: the flux2 family, the class id as the variant hint.</summary>
    private static ModelSpec Spec(string variant) => new()
    {
        Requested = "flux2",
        Modality = Modality.Image,
        LocalPath = "missing/OVB-4B-zeroshot/diffusion_pytorch_model-00001-of-00002.safetensors",
        Variant = variant,
        Catalog = new CatalogEntry { Id = "flux2", Modality = Modality.Image, DisplayName = "ovb", Architecture = "flux2", Status = ModelStatus.Verified },
    };

    [Theory]
    [InlineData(OvbResolver.Class4B)]
    [InlineData(OvbResolver.Class9B)]
    public void TheClassIdSelectsTheOvbVariantWithItsFeaturesAndDefaults(string classId)
    {
        ImageModelDescriptor descriptor = Assert.IsType<ImageModelDescriptor>(new RecipeCatalog().Describe(Spec(classId)));
        Assert.Equal(classId, descriptor.Recipe.VariantId);
        // Narrowed from FLUX.2's img2img, inpaint, regions and the rest to the photo-as-reference edit and LoRAs.
        Assert.Equal(ImageFeatures.RefEdit | ImageFeatures.Lora, descriptor.Features);
        Assert.Equal(28, descriptor.Defaults.Steps);
        Assert.Equal(3.5f, descriptor.Defaults.CfgScale);
    }

    [Fact]
    public void TheBaseKleinClassIsNotOvb()
    {
        ImageModelDescriptor descriptor = Assert.IsType<ImageModelDescriptor>(new RecipeCatalog().Describe(Spec("flux.2-klein-4b")));
        Assert.NotEqual(OvbResolver.Class4B, descriptor.Recipe.VariantId);
        Assert.NotEqual(ImageFeatures.RefEdit | ImageFeatures.Lora, descriptor.Features);
    }

    private static ImageData Photo(int width = 64, int height = 48)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int i = 0; i < rgb.Length; i++)
        {
            rgb[i] = (byte)(i * 7);
        }
        return new ImageData { Rgb = rgb, Width = width, Height = height };
    }

    /// <summary>A stand-in generator: records each request and paints the left half in the colour the prompt's legend gives
    /// <see cref="PaintClass"/> (grey when unset or absent). Reading the colour from the prompt keeps the engine's legend
    /// formula out of these tests.</summary>
    private sealed class Painter
    {
        public List<ImageRequest> Requests { get; } = [];

        public string PaintClass { get; init; }

        public Task<ImageResult> Render(ImageRequest request, CancellationToken cancel)
        {
            Requests.Add(request);
            (byte R, byte G, byte B) Paint = (128, 128, 128);
            Match colour = PaintClass is null ? Match.Empty
                : Regex.Match(request.Prompt, $"\"{Regex.Escape(PaintClass)}\": \\[(\\d+),(\\d+),(\\d+)\\]");
            if (colour.Success)
            {
                Paint = (byte.Parse(colour.Groups[1].Value), byte.Parse(colour.Groups[2].Value), byte.Parse(colour.Groups[3].Value));
            }
            ImageData photo = request.Img2Img.InitImage;
            // The model paints at its own size; the perception code resizes back to the photo's.
            int width = photo.Width / 2, height = photo.Height / 2;
            byte[] rgb = new byte[width * height * 3];
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width / 2; x++)
                {
                    int o = (y * width + x) * 3;
                    (rgb[o], rgb[o + 1], rgb[o + 2]) = Paint;
                }
            }
            return Task.FromResult(new ImageResult { Rgb = rgb, Width = width, Height = height, Seed = request.Seed });
        }
    }

    private static ImageRequest BaseRequest(string prompt) => new()
    {
        Prompt = prompt,
        NegativePrompt = "",
        Steps = 28,
        CfgScale = 3.5f,
        Seed = 999,
        ReferenceImages = [Photo(8, 8)],
    };

    [Fact]
    public async Task SegmentSendsTheReleasePromptForTheClassesAndReturnsThePaintedMapAndOneMaskPerClass()
    {
        string[] classes = ["person", "car", "bus", "bicycle", "dog"];
        Painter painter = new() { PaintClass = "person" };
        ImageData photo = Photo();
        OvbGenerator.Output output = await OvbGenerator.RunAsync(OvbResolver.TaskKind.Segment, BaseRequest("person,car,bus,bicycle,dog"), photo,
            seed: 0, classMasks: true, painter.Render, CancellationToken.None);

        ImageRequest sent = Assert.Single(painter.Requests);
        Assert.Equal(await EnginePrompt(classes, seed: 0), sent.Prompt);
        Assert.Equal(sent.Prompt, output.Prompt);
        Assert.Equal(0, sent.Seed);
        Assert.Equal(Img2ImgMode.Reference, sent.Img2Img.Mode);
        Assert.Same(photo, sent.Img2Img.InitImage);
        // The request's own settings ride along; its negative prompt and prompt images do not.
        Assert.Equal(28, sent.Steps);
        Assert.Equal(3.5f, sent.CfgScale);
        Assert.Null(sent.NegativePrompt);
        Assert.Null(sent.ReferenceImages);

        Assert.Equal(1 + classes.Length, output.Images.Count);
        Assert.All(output.Images, image => Assert.Equal((photo.Width, photo.Height), (image.Width, image.Height)));
        // The left quarter was painted in the person colour: its mask is white there and black elsewhere.
        ImageData person = output.Images[1];
        Assert.Equal(255, person.Rgb[0]);
        Assert.Equal(0, person.Rgb[(photo.Width - 1) * 3]);
        Assert.All(output.Images.Skip(2), mask => Assert.DoesNotContain(mask.Rgb, b => b != 0));
    }

    [Fact]
    public async Task SegmentWithoutMasksReturnsThePaintedMapAlone()
    {
        Painter painter = new();
        OvbGenerator.Output output = await OvbGenerator.RunAsync(OvbResolver.TaskKind.Segment, BaseRequest("person,dog"), Photo(), seed: 3,
            classMasks: false, painter.Render, CancellationToken.None);
        Assert.Single(output.Images);
        Assert.Equal(await EnginePrompt(["person", "dog"], seed: 3), Assert.Single(painter.Requests).Prompt);
    }

    /// <summary>The prompt the engine's own perception code (what <c>hartsy vision --mode segment</c> runs) sends for these classes
    /// at this seed, read from a recording generator rather than rebuilt from the legend's private formula.</summary>
    private static async Task<string> EnginePrompt(IReadOnlyList<string> classes, int seed)
    {
        Painter recorder = new();
        await OvbPerception.SegmentAsync(recorder.Render, Photo(), classes, legends: 1, seed, OvbSemsegStyle.Quickstart, CancellationToken.None);
        return recorder.Requests[0].Prompt;
    }

    /// <summary>The OVB layouts, on disk with tiny shards (the tensor the FLUX.2 structure rule reads, at the given hidden size), through
    /// the engine's own probe and resolver with no hint, against <see cref="OvbResolver.SizeOf"/> reading files as the backend does. An
    /// engine without <c>CheckpointProbe.ManifestFormats</c> (before HartsyInference#1512) resolves a folder named by its manifest
    /// alone to the Klein base, which this records; from that version on the two must agree on every layout. These are the rows of
    /// the comparison table in both PRs.</summary>
    [Theory]
    // The engine's catalog download, as published today (shards, index, config) and once #1512 adds the manifest (no config).
    [InlineData("Stable-Diffusion/OpenVisionBanana/OVB-4B-zeroshot", 3072, 2, false, true, false, "B4")]
    [InlineData("Stable-Diffusion/OpenVisionBanana/OVB-4B-zeroshot", 3072, 2, true, false, false, "B4")]
    // The release as published, and a copy keeping its transformer folder.
    [InlineData("Stable-Diffusion/Open-Vision-Banana/final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer", 3072, 2, true, true, false, "B4")]
    [InlineData("Stable-Diffusion/Open-Vision-Banana/final_models/9B/zeroshot/checkpoint-coco86750-w25/transformer", 4096, 4, true, true, false, "B9")]
    [InlineData("Stable-Diffusion/OpenVisionBanana/OVB-9B-zeroshot/transformer", 4096, 4, true, true, false, "B9")]
    // A plain Klein file beside a release manifest, which does not list it.
    [InlineData("Stable-Diffusion/Open-Vision-Banana/final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer", 3072, 2, true, true, true, "None")]
    // A plain Klein transformer folder, and the release's manifest beside FLUX.2 dev weights.
    [InlineData("Stable-Diffusion/Klein/merged/transformer", 3072, 2, false, true, false, "None")]
    [InlineData("Stable-Diffusion/Open-Vision-Banana/final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer", 6144, 2, true, true, false, "None")]
    public void TheExtensionAndTheEngineAgreeOnTheRealLayouts(string folder, int hidden, int shards, bool manifest, bool config, bool plainKlein,
        string expected)
    {
        string root = Path.Combine(Path.GetTempPath(), $"ovb-ext-layouts-{Guid.NewGuid():N}");
        try
        {
            string shard = WriteLayout(Path.Combine(root, folder.Replace('/', Path.DirectorySeparatorChar)), hidden, shards, manifest, config);
            if (plainKlein)
            {
                shard = Path.Combine(Path.GetDirectoryName(shard), "flux-2-klein-4b.safetensors");
                WriteSafetensors(shard, "x_embedder.weight", [hidden, 128]);
            }
            ResolvedModelVariant engine = ModelVariantResolver.Classify(Flux2Variants.Catalog, CheckpointProbe.Read(shard), []);
            OvbResolver.Size ours = OvbResolver.SizeOf(shard, File.Exists, p => File.Exists(p) ? File.ReadAllText(p) : null, ReadHeader);
            string engineSays = engine.Id switch
            {
                OvbResolver.Class4B => "B4",
                OvbResolver.Class9B => "B9",
                _ => "None",
            };
            Assert.Equal(expected, ours.ToString());
            bool engineReadsManifests = typeof(CheckpointProbe).GetProperty("ManifestFormats") is not null;
            bool nameSaysOvb = folder.Contains("OVB-4B", StringComparison.Ordinal) && !plainKlein;
            if (manifest && !engineReadsManifests && !nameSaysOvb && expected != "None")
            {
                Assert.Equal(hidden == 3072 ? "klein-4b" : "klein-9b", engine.Id);
            }
            else
            {
                Assert.Equal(engineSays, ours.ToString());
            }
            // What a SwarmUI request carries: the class id the extension gave the model, as ModelSpec.Variant. On any engine, the
            // published one included, that hint selects the OVB child of the Klein base the weights match, so the extension's
            // answer is the one that runs; a model the extension does not class as OVB sends no OVB hint.
            if (OvbResolver.ClassIdOf(ours) is string classId)
            {
                ResolvedModelVariant hinted = ModelVariantResolver.Classify(Flux2Variants.Catalog, CheckpointProbe.Read(shard), [classId]);
                Assert.Equal(classId, hinted.Id);
                Assert.Equal(ModelVariantSource.CallerHint, hinted.Source);
            }
        }
        finally
        {
            if (Directory.Exists(root))
            {
                Directory.Delete(root, recursive: true);
            }
        }
    }

    /// <summary>A safetensors file's JSON header, read the way the backend's <c>ModelClassRegistrations.ReadSafetensorsHeader</c> does.</summary>
    private static string ReadHeader(string path)
    {
        if (!File.Exists(path))
        {
            return null;
        }
        using FileStream stream = File.OpenRead(path);
        byte[] length = new byte[8];
        stream.ReadExactly(length);
        byte[] header = new byte[BitConverter.ToInt64(length)];
        stream.ReadExactly(header);
        return System.Text.Encoding.UTF8.GetString(header);
    }

    /// <summary>A one-tensor BF16 safetensors file of zeros.</summary>
    private static void WriteSafetensors(string path, string tensor, long[] shape)
    {
        long bytes = shape.Aggregate(1L, (a, b) => a * b) * 2;
        string json = System.Text.Json.JsonSerializer.Serialize(new Dictionary<string, object>
        {
            [tensor] = new { dtype = "BF16", shape, data_offsets = new[] { 0L, bytes } },
        });
        byte[] header = System.Text.Encoding.UTF8.GetBytes(json.PadRight((json.Length + 7) / 8 * 8));
        using FileStream stream = File.Create(path);
        stream.Write(BitConverter.GetBytes((long)header.Length));
        stream.Write(header);
        stream.Write(new byte[bytes]);
    }

    /// <summary>A diffusers shard set with its index, a <c>config.json</c> when asked, and a release-shaped manifest listing the shards
    /// when asked; returns shard 1.</summary>
    private static string WriteLayout(string dir, int hidden, int shards, bool manifest, bool config)
    {
        Directory.CreateDirectory(dir);
        Dictionary<string, string> weightMap = new(StringComparer.Ordinal);
        List<string> names = [];
        for (int i = 1; i <= shards; i++)
        {
            string name = $"diffusion_pytorch_model-{i:D5}-of-{shards:D5}.safetensors";
            (string tensor, long[] shape) = i == 1 ? ("x_embedder.weight", new long[] { hidden, 128 }) : ($"single_transformer_blocks.{i}.norm.weight", new long[] { 1 });
            WriteSafetensors(Path.Combine(dir, name), tensor, shape);
            weightMap[tensor] = name;
            names.Add(name);
        }
        File.WriteAllText(Path.Combine(dir, "diffusion_pytorch_model.safetensors.index.json"),
            System.Text.Json.JsonSerializer.Serialize(new { metadata = new { total_size = 0 }, weight_map = weightMap }));
        if (config)
        {
            File.WriteAllText(Path.Combine(dir, "config.json"),
                "{\"_class_name\": \"Flux2Transformer2DModel\", \"attention_head_dim\": 128, \"num_attention_heads\": " + hidden / 128 + "}");
        }
        if (manifest)
        {
            File.WriteAllText(Path.Combine(dir, OvbResolver.ManifestFileName), System.Text.Json.JsonSerializer.Serialize(new
            {
                format = OvbResolver.ManifestFormat,
                method = "convex_weighted_average",
                shards = names.Select(name => new { name, size_bytes = 1 }),
            }));
        }
        return Path.Combine(dir, $"diffusion_pytorch_model-00001-of-{shards:D5}.safetensors");
    }

    [Theory]
    [InlineData("OVB-4B-zeroshot")]
    [InlineData("ovb_9b")]
    [InlineData("my ovb 4b fp8")]
    [InlineData("Open-Vision-Banana-4B")]
    [InlineData("OVB")]
    [InlineData("grovb-4b")]
    [InlineData("flux-2-klein-4b")]
    [InlineData("ovb-4b-vs-9b")]
    public void ANameIsOvbExactlyWhenTheEnginesResolverSaysSo(string name)
    {
        // The engine's own answer for a file of this name with Klein 4B and with Klein 9B weights, against the extension's.
        foreach (long hidden in new long[] { 3072, 4096 })
        {
            Dictionary<string, TensorShape> shapes = new(StringComparer.Ordinal) { ["x_embedder.weight"] = new TensorShape(hidden, 128) };
            CheckpointProbe probe = new(new HashSet<string>(shapes.Keys, StringComparer.Ordinal), shapes, new Dictionary<string, string>(), [name]);
            string expected = ModelVariantResolver.Classify(Flux2Variants.Catalog, probe, []).Id switch
            {
                OvbResolver.Class4B => "B4",
                OvbResolver.Class9B => "B9",
                _ => "None",
            };
            string path = $"models/Stable-Diffusion/{name}.safetensors";
            string header = "{\"x_embedder.weight\": {\"dtype\": \"BF16\", \"shape\": [" + hidden + ", 128], \"data_offsets\": [0, 2]}}";
            Assert.Equal(expected, OvbResolver.SizeOf(path, _ => false, _ => null, p => p == path ? header : null).ToString());
        }
        Assert.Equal(OvbResolver.Class4B, Flux2Variants.OpenVisionBanana4B.Id);
        Assert.Equal(OvbResolver.Class9B, Flux2Variants.OpenVisionBanana9B.Id);
    }

    [Theory]
    [InlineData(OvbResolver.TaskKind.Depth, OvbPrompts.Depth)]
    [InlineData(OvbResolver.TaskKind.Normals, OvbPrompts.Normals)]
    public async Task DepthAndNormalsSendTheReleasePromptWhateverWasTyped(OvbResolver.TaskKind task, string prompt)
    {
        Painter painter = new();
        ImageData photo = Photo();
        OvbGenerator.Output output = await OvbGenerator.RunAsync(task, BaseRequest("anything typed"), photo, seed: 0, classMasks: true,
            painter.Render, CancellationToken.None);
        Assert.Equal(prompt, Assert.Single(painter.Requests).Prompt);
        ImageData painted = Assert.Single(output.Images);
        Assert.Equal((photo.Width, photo.Height), (painted.Width, painted.Height));
    }

    [Theory]
    [InlineData("person,car", null)]
    [InlineData("", null)]
    [InlineData("a \"quoted\" class", "can't use these classes")]
    [InlineData("road,{sky}", "can't use these classes")]
    public void SegmentClassProblemsComeFromTheEnginePromptBuilder(string prompt, string problem)
    {
        string found = OvbGenerator.SegmentPromptProblem(prompt);
        if (problem is null)
        {
            Assert.Null(found);
        }
        else
        {
            Assert.Contains(problem, found);
        }
    }

    [Fact]
    public void MoreClassesThanOneLegendHoldsIsRefused()
    {
        string tooMany = string.Join(",", Enumerable.Range(0, 260).Select(i => $"class{i}"));
        Assert.Contains("can't use these classes", OvbGenerator.SegmentPromptProblem(tooMany));
    }
}
