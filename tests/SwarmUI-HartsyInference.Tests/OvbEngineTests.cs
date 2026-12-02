using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine;
using HartsyInference.Engine.Catalog;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using HartsyInference.Engine.Vision.OpenVisionBanana;
using Xunit;

namespace Hartsy.Extensions.HartsyInferenceBackend.Tests;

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

    [Theory]
    [InlineData("OVB-4B-zeroshot")]
    [InlineData("ovb_9b")]
    [InlineData("my ovb 4b fp8")]
    [InlineData("Open-Vision-Banana-4B")]
    [InlineData("OVB")]
    [InlineData("grovb-4b")]
    [InlineData("flux-2-klein-4b")]
    [InlineData("ovb-4b-vs-9b")]
    public void ANameIsOvbExactlyWhenTheEnginesTokenSetsSaySo(string name)
    {
        // The engine's rule: one name holds every token of a variant's FilenameTokenSets, split by ModelVariantResolver.Tokenize.
        bool Engine(ModelVariant variant)
        {
            HashSet<string> tokens = new(ModelVariantResolver.Tokenize(name), StringComparer.OrdinalIgnoreCase);
            return variant.FilenameTokenSets.Any(set => set.All(tokens.Contains));
        }
        bool b4 = Engine(Flux2Variants.OpenVisionBanana4B), b9 = Engine(Flux2Variants.OpenVisionBanana9B);
        OvbResolver.Size expected = b4 == b9 ? OvbResolver.Size.None : b4 ? OvbResolver.Size.B4 : OvbResolver.Size.B9;
        Assert.Equal(expected, OvbResolver.SizeOf($"models/Stable-Diffusion/{name}.safetensors"));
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
