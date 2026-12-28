using System;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Variants;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>Match the engine's plain Wan request geometry. The recipe owns patch alignment and aspect fitting.</summary>
internal static class WanFitGeometry
{
    internal static MemoryEstimateRequest Apply(MemoryEstimateRequest request, RecipeIdentity recipe,
        VideoEffectiveSettings settings, Func<VideoInputGeometry> readInput)
    {
        if (VideoRecipeRegistry.Resolve(recipe.FamilyId) is not WanVideoRecipe)
        {
            return request;
        }
        // Animate, S2V and VACE can share the same family id. Reuse the planner's variant without re-reading the file.
        if (recipe.VariantId is string id)
        {
            ModelVariant variant = WanVideoVariants.Catalog.Find(id);
            if (variant is null || !WanVideoRecipe.IsPlainBackbone(new ResolvedModelVariant(
                recipe.FamilyId, variant, recipe.VariantSource ?? ModelVariantSource.Default, "video plan")))
            {
                return request;
            }
        }
        return request with
        {
            Width = settings.Width,
            Height = settings.Height,
            Frames = settings.Frames,
            VideoInput = readInput(),
        };
    }

    // Workload orders failures by requested pixels times frames. The image can completely override those pixels,
    // so only compare frame counts for an identical model grid, source and resolution policy.
    internal static string FailureKey(MemoryEstimateRequest request) => request.VideoInput is { } image
        ? $"|wan={request.Width}x{request.Height}/{image.Width}x{image.Height}/{image.Resolution?.ToUpperInvariant()}"
        : "";
}
