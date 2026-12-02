using System;
using System.Collections.Generic;
using System.Linq;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using Xunit;

namespace Hartsy.Extensions.HartsyInferenceBackend.Tests;

public sealed class OvbResolverTests
{
    private const string Shard4B1 = @"E:\Models\Stable-Diffusion\OpenVisionBanana\OVB-4B-zeroshot\diffusion_pytorch_model-00001-of-00002.safetensors";
    private const string Shard4B2 = @"E:\Models\Stable-Diffusion\OpenVisionBanana\OVB-4B-zeroshot\diffusion_pytorch_model-00002-of-00002.safetensors";
    private const string Shard9B = "models/Stable-Diffusion/OpenVisionBanana/OVB-9B-zeroshot/transformer/diffusion_pytorch_model-00003-of-00004.safetensors";

    [Theory]
    [InlineData(Shard4B1, OvbResolver.Size.B4)]
    [InlineData(Shard4B2, OvbResolver.Size.B4)]
    // The release's 9B layout: the shards sit in a diffusers transformer folder, named by the folder above it.
    [InlineData(Shard9B, OvbResolver.Size.B9)]
    [InlineData("models/Stable-Diffusion/ovb-4b.safetensors", OvbResolver.Size.B4)]
    [InlineData("models/Stable-Diffusion/Open-Vision-Banana-9B.safetensors", OvbResolver.Size.B9)]
    [InlineData("models/Stable-Diffusion/open_vision_banana/9b/model.safetensors", OvbResolver.Size.None)]
    [InlineData("models/Stable-Diffusion/OVB_9B/model.safetensors", OvbResolver.Size.B9)]
    public void TheReleaseLayoutsAndRenamedFilesAreSized(string path, OvbResolver.Size size)
    {
        Assert.Equal(size, OvbResolver.SizeOf(path));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("models/Stable-Diffusion/flux-2-klein-base-4b.safetensors")]
    [InlineData("models/Stable-Diffusion/Klein/transformer/diffusion_pytorch_model.safetensors")]
    // "ovb" has to be a whole token, not part of a word.
    [InlineData("models/Stable-Diffusion/grovb-4b.safetensors")]
    // Both sizes named: ambiguous, so not claimed.
    [InlineData("models/Stable-Diffusion/ovb-4b-vs-9b.safetensors")]
    [InlineData("models/Stable-Diffusion/OVB-4B-zeroshot/diffusion_pytorch_model.safetensors.index.json")]
    [InlineData("models/Stable-Diffusion/OVB-4B-zeroshot/model.gguf")]
    // Only the file's own folder (and the one above a transformer folder) is read, not every ancestor.
    [InlineData("models/OVB-4B/checkpoints/flux2-klein-4b.safetensors")]
    public void OtherFilesAreNotClaimed(string path)
    {
        Assert.Equal(OvbResolver.Size.None, OvbResolver.SizeOf(path));
        Assert.False(OvbResolver.IsOvbFile(path));
        Assert.Null(OvbResolver.ClassIdOf(path));
    }

    [Theory]
    [InlineData(5, OvbResolver.Size.B4)]
    [InlineData(8, OvbResolver.Size.B9)]
    [InlineData(48, OvbResolver.Size.None)]
    public void AnUnsizedOvbFolderIsSizedFromItsConfig(int layers, OvbResolver.Size size)
    {
        string config = "{\n  \"_class_name\": \"Flux2Transformer2DModel\",\n  \"num_layers\": " + layers + ",\n  \"num_single_layers\": 20\n}";
        List<string> asked = [];
        string Read(string path)
        {
            asked.Add(path.Replace('\\', '/'));
            return config;
        }
        Assert.Equal(size, OvbResolver.SizeOf("models/OVB-zeroshot/diffusion_pytorch_model-00001-of-00002.safetensors", Read));
        Assert.Equal(["models/OVB-zeroshot/config.json"], asked);
    }

    [Fact]
    public void AConfigOfAnotherModelOrNoConfigLeavesAnUnsizedFolderUnclaimed()
    {
        const string path = "models/OVB-zeroshot/diffusion_pytorch_model-00001-of-00002.safetensors";
        Assert.Equal(OvbResolver.Size.None, OvbResolver.SizeOf(path));
        Assert.Equal(OvbResolver.Size.None, OvbResolver.SizeOf(path, _ => null));
        Assert.Equal(OvbResolver.Size.None, OvbResolver.SizeOf(path, _ => "{\"_class_name\": \"UNet2DConditionModel\", \"num_layers\": 5}"));
    }

    [Fact]
    public void TheClassIdsAreTheEngineVariantIds()
    {
        // Sent as ModelSpec.Variant, which the engine's variant resolver matches against Flux2Variants.OpenVisionBanana4B/9B.Id.
        Assert.Equal("open-vision-banana-4b", OvbResolver.ClassIdOf(Shard4B1));
        Assert.Equal("open-vision-banana-9b", OvbResolver.ClassIdOf(Shard9B));
        Assert.True(OvbResolver.IsCompat("Open-Vision-Banana"));
        Assert.False(OvbResolver.IsCompat("flux-2-klein-4b"));
    }

    [Theory]
    [InlineData(null, OvbResolver.Task.Prompt)]
    [InlineData("prompt", OvbResolver.Task.Prompt)]
    [InlineData(" Segment ", OvbResolver.Task.Segment)]
    [InlineData("depth", OvbResolver.Task.Depth)]
    [InlineData("normals", OvbResolver.Task.Normals)]
    [InlineData("normal", OvbResolver.Task.Normals)]
    [InlineData("something", OvbResolver.Task.Prompt)]
    public void TaskValuesParse(string value, OvbResolver.Task task)
    {
        Assert.Equal(task, OvbResolver.TaskOf(value));
    }

    [Fact]
    public void EveryListedTaskValueParsesToADistinctTaskAndPromptIsTheDefault()
    {
        Assert.Equal("prompt", OvbResolver.TaskValues[0]);
        Assert.Equal(Enum.GetValues<OvbResolver.Task>().Length, OvbResolver.TaskValues.Select(OvbResolver.TaskOf).Distinct().Count());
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

    private static OvbResolver.Request Request(OvbResolver.Task task, string prompt = "person,car", string negative = "", bool init = true,
        int promptImages = 0) => new(task, prompt, negative, init, promptImages);

    [Theory]
    [InlineData(OvbResolver.Task.Segment)]
    [InlineData(OvbResolver.Task.Depth)]
    [InlineData(OvbResolver.Task.Normals)]
    [InlineData(OvbResolver.Task.Prompt)]
    public void AWellFormedRequestPasses(OvbResolver.Task task)
    {
        Assert.Empty(OvbResolver.Refusals(Request(task)));
    }

    [Fact]
    public void DepthAndNormalsIgnoreThePrompt()
    {
        Assert.Empty(OvbResolver.Refusals(Request(OvbResolver.Task.Depth, prompt: "")));
        Assert.Empty(OvbResolver.Refusals(Request(OvbResolver.Task.Normals, prompt: null)));
    }

    [Fact]
    public void ANegativePromptIsRefusedOnEveryTask()
    {
        foreach (OvbResolver.Task task in Enum.GetValues<OvbResolver.Task>())
        {
            Assert.Contains("Negative Prompt", Assert.Single(OvbResolver.Refusals(Request(task, negative: "blurry"))));
        }
    }

    [Theory]
    [InlineData(OvbResolver.Task.Segment)]
    [InlineData(OvbResolver.Task.Depth)]
    [InlineData(OvbResolver.Task.Normals)]
    public void ATaskWithoutAPhotoIsRefused(OvbResolver.Task task)
    {
        Assert.Contains("Init Image", Assert.Single(OvbResolver.Refusals(Request(task, init: false))));
    }

    [Fact]
    public void ATaskRefusesPromptImages()
    {
        Assert.Contains("prompt images", Assert.Single(OvbResolver.Refusals(Request(OvbResolver.Task.Depth, promptImages: 1))));
    }

    [Theory]
    [InlineData("")]
    [InlineData(" , ")]
    public void SegmentWithoutClassesIsRefused(string prompt)
    {
        Assert.Contains("comma-separated", Assert.Single(OvbResolver.Refusals(Request(OvbResolver.Task.Segment, prompt: prompt))));
    }

    [Fact]
    public void ThePromptTaskNeedsAPromptButNoPhoto()
    {
        Assert.Contains("task prompt", Assert.Single(OvbResolver.Refusals(Request(OvbResolver.Task.Prompt, prompt: " "))));
        Assert.Empty(OvbResolver.Refusals(Request(OvbResolver.Task.Prompt, init: false)));
    }

    // SwarmUI's generic defaults are Steps 20 and CFG 7; the engine descriptor's for OVB are 28 and 3.5.
    private static OvbResolver.Setting Steps(double? requested) => new("Steps", requested, 20, 28);
    private static OvbResolver.Setting Cfg(double? requested) => new("CFG Scale", requested, 7, 3.5);

    [Fact]
    public void SwarmDefaultsGiveWayToTheReleaseSettings()
    {
        Assert.Equal(28, OvbResolver.Effective(Steps(20)));
        Assert.Equal(3.5, OvbResolver.Effective(Cfg(7)));
        Assert.Equal(28, OvbResolver.Effective(Steps(null)));
        Assert.Equal("Open Vision Banana runs at its release settings, replacing SwarmUI's defaults: Steps 20 -> 28, CFG Scale 7 -> 3.5. Set another value to override.",
            OvbResolver.ReplacedDefaultsNote([Steps(20), Cfg(7)]));
    }

    [Fact]
    public void AUserValueIsKept()
    {
        Assert.Equal(12, OvbResolver.Effective(Steps(12)));
        Assert.Equal(5, OvbResolver.Effective(Cfg(5)));
        Assert.Null(OvbResolver.ReplacedDefaultsNote([Steps(12), Cfg(3.5), Steps(null)]));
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
}
