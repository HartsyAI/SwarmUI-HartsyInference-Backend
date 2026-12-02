using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Vision.OpenVisionBanana;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>Runs an Open Vision Banana task (segment, depth, normals) through the engine's own perception code
/// (<see cref="OvbPerception"/>), so the prompt, legend, resize and decoding are the ones <c>hartsy vision</c> uses. Each
/// generation goes through the caller's image request, which carries the user's steps, CFG, LoRAs and memory settings; only
/// the prompt, seed and photo are the task's.</summary>
public static class OvbGenerator
{
    /// <summary>What a task run returns: the painted answer at the photo's size first, then any decoded masks, and the exact
    /// prompt the model read.</summary>
    public sealed record Output(IReadOnlyList<ImageData> Images, string Prompt);

    /// <summary>Why the classes in <paramref name="prompt"/> cannot be carried by the segmentation prompt (too many for one legend,
    /// or a name with a character the prompt format cannot hold), or null when they can. Asks the engine's own legend and prompt
    /// builders, so what they would refuse mid-generation is refused at validation.</summary>
    public static string SegmentPromptProblem(string prompt)
    {
        IReadOnlyList<string> classes = OvbResolver.SegmentClasses(prompt);
        if (classes.Count == 0)
        {
            return null;
        }
        try
        {
            OvbPrompts.SemanticSegmentation(OvbLegend.Build(classes, OvbResolver.ReleaseSeed));
            return null;
        }
        catch (ArgumentException ex)
        {
            return $"The OVB 'segment' task can't use these classes: {ex.Message}";
        }
    }

    /// <summary>Runs <paramref name="task"/> on <paramref name="photo"/>. <paramref name="generate"/> renders one image request; it
    /// receives <paramref name="baseRequest"/> with the task's prompt, seed and photo in place.</summary>
    public static async Task<Output> RunAsync(OvbResolver.TaskKind task, ImageRequest baseRequest, ImageData photo, int seed, bool classMasks,
        Func<ImageRequest, CancellationToken, Task<ImageResult>> generate, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(baseRequest);
        ArgumentNullException.ThrowIfNull(photo);
        ArgumentNullException.ThrowIfNull(generate);
        string sentPrompt = null;
        Task<ImageResult> Render(ImageRequest taskRequest, CancellationToken token)
        {
            sentPrompt = taskRequest.Prompt;
            return generate(baseRequest with
            {
                Prompt = taskRequest.Prompt,
                NegativePrompt = null,
                Seed = taskRequest.Seed,
                Img2Img = taskRequest.Img2Img,
                ReferenceImages = null,
            }, token);
        }
        switch (task)
        {
            case OvbResolver.TaskKind.Segment:
            {
                IReadOnlyList<string> classes = OvbResolver.SegmentClasses(baseRequest.Prompt);
                OvbSegmentation segmentation = await OvbPerception.SegmentAsync(Render, photo, classes, legends: 1, seed,
                    OvbSemsegStyle.Quickstart, cancel).ConfigureAwait(false);
                List<ImageData> images = [segmentation.Painted];
                if (classMasks)
                {
                    images.AddRange(OvbPerception.ToVisionResult(segmentation).Masks);
                }
                return new Output(images, sentPrompt);
            }
            case OvbResolver.TaskKind.Depth:
            {
                OvbDepth depth = await OvbPerception.DepthAsync(Render, photo, seed, cancel).ConfigureAwait(false);
                return new Output([depth.Painted], sentPrompt);
            }
            case OvbResolver.TaskKind.Normals:
            {
                OvbNormals normals = await OvbPerception.NormalsAsync(Render, photo, seed, cancel).ConfigureAwait(false);
                return new Output([normals.Painted], sentPrompt);
            }
            default:
                throw new ArgumentOutOfRangeException(nameof(task), task, "The 'prompt' task runs as an ordinary image generation.");
        }
    }
}
