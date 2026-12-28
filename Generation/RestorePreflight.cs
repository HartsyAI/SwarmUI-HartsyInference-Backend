using System;
using HartsyInference.Engine;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>Check the actual SeedVR2 passes before generating the base image or video.
/// The engine can validate placement and budgets without any pixels, weights or downloads.</summary>
internal static class RestorePreflight
{
    /// <summary>Only a backend that can perform every requested pass should participate in fit routing.
    /// Recheck at dispatch, including when the base model has no usable forecast.</summary>
    internal static string Refusal(InferenceEngine engine, RestoreRequest corePass, string restoreModel,
        bool upscaleWithSeedVr, Func<RestoreRequest> restoreKnobs)
    {
        try
        {
            Validate(engine, corePass, restoreModel, upscaleWithSeedVr, restoreKnobs);
            return null;
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException)
        {
            return $"HartsyInference: SeedVR2 restore: {ex.Message}";
        }
    }

    internal static void Validate(InferenceEngine engine, RestoreRequest corePass, string restoreModel,
        bool upscaleWithSeedVr, Func<RestoreRequest> restoreKnobs)
    {
        // Core SeedVR replaces the standalone restore. A refiner's separate pixel upscale
        // still runs, with the standalone GPU picker but dimensions derived from the output.
        bool standalone = corePass is null && !string.IsNullOrWhiteSpace(restoreModel);
        if (!standalone && !upscaleWithSeedVr && corePass is null) return;
        RestoreService service = (RestoreService)engine.Restore;
        if (standalone || upscaleWithSeedVr)
        {
            RestoreRequest knobs = restoreKnobs();
            service.ValidateMemory(standalone ? knobs : knobs with { TargetWidth = null, TargetHeight = null });
        }
        if (corePass is not null) service.ValidateMemory(corePass);
    }
}
