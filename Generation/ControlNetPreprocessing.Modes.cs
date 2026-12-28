using System;
using System.IO;
using HartsyInference.Diffusion.Adapters;
using HartsyInference.Engine.Planning.Memory;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

public static partial class ControlNetPreprocessing
{
    /// <summary>Infers the control type from the checkpoint file name. Mirrors the engine's private <c>ControlNetLoader.DetectMode</c>; keep the two in sync.</summary>
    public static ControlNetMode DetectMode(string filePath)
    {
        return ModeFromWords(Path.GetFileNameWithoutExtension(filePath ?? "")) ?? ControlNetMode.Depth;
    }

    /// <summary>The control type a name implies (a checkpoint file name, a SwarmUI preprocessor name or a union type), or null when it names none.</summary>
    public static ControlNetMode? ModeFromWords(string text)
    {
        string lowered = (text ?? "").ToLowerInvariant();
        if (lowered.Contains("canny") || lowered.Contains("mlsd")) return ControlNetMode.Canny;
        if (lowered.Contains("depth") || lowered.Contains("zoedepth") || lowered.Contains("midas") || lowered.Contains("leres")) return ControlNetMode.Depth;
        if (lowered.Contains("openpose") || lowered.Contains("pose")) return ControlNetMode.OpenPose;
        if (lowered.Contains("scribble")) return ControlNetMode.Scribble;
        if (lowered.Contains("tile")) return ControlNetMode.Tile;
        if (lowered.Contains("normal")) return ControlNetMode.Normal;
        if (lowered.Contains("seg")) return ControlNetMode.Segmentation;
        if (lowered.Contains("inpaint") || lowered.Contains("repaint")) return ControlNetMode.Inpaint;
        if (lowered.Contains("lineart") || lowered.Contains("line_art")) return ControlNetMode.LineArt;
        if (lowered.Contains("softedge") || lowered.Contains("hed") || lowered.Contains("pidi") || lowered.Contains("ted")) return ControlNetMode.SoftEdge;
        return null;
    }

    // Unlike execution, eligibility must not infer a learned model from the default for unknown names.
    internal static (ControlNetMode? Mode, bool RawMap) Resolve(string unionType, string preprocessor, string filePath)
    {
        bool rawMap = string.Equals(preprocessor, "none", StringComparison.OrdinalIgnoreCase);
        ControlNetMode? mode = ModeFromWords(unionType);
        if (!rawMap) mode ??= ModeFromWords(preprocessor);
        return (mode ?? ModeFromWords(Path.GetFileNameWithoutExtension(filePath ?? "")), rawMap);
    }

    internal static ControlNetMode? FluxToolsMode(string modelName) =>
        modelName.Contains("canny", StringComparison.OrdinalIgnoreCase) ? ControlNetMode.Canny
        : modelName.Contains("depth", StringComparison.OrdinalIgnoreCase) ? ControlNetMode.Depth : null;

    internal static bool UsesBackend(ControlNetMode? mode, bool rawMap) => !rawMap && mode is
        ControlNetMode.Depth or ControlNetMode.OpenPose or ControlNetMode.SoftEdge or ControlNetMode.Scribble
        or ControlNetMode.LineArt or ControlNetMode.Normal or ControlNetMode.Segmentation;

    internal static string MemoryRefusal(MemoryPolicy memory, string selector) =>
        BackendMemory.DirectModelRestriction(memory, selector) is string restriction
            ? $"The learned ControlNet preprocessor cannot enforce this backend's {restriction}. "
                + "Choose a compatible backend or supply a prepared control map with Preprocessor set to None."
            : null;
}
