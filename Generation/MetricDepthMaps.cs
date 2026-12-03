using System;
using System.Collections.Generic;
using System.Linq;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>What the HartsyInferenceMetricDepth route needs from a Depth Pro 2 result: which models it accepts, the depth picture, and the numbers that
/// go with it. No SwarmUI types here, so the test project compiles this file alone. Metric depth in metres is the engine's output; the picture is the
/// same near-is-white map a depth ControlNet takes, so it can be used as a control image with the Preprocessor set to None.</summary>
public static class MetricDepthMaps
{
    /// <summary>The catalog id prefix of the Depth Pro 2 rows (<c>depthpro2-s</c>, <c>-b</c>, <c>-l</c>, <c>-h</c>).</summary>
    public const string ModelPrefix = "depthpro2-";

    /// <summary>The Depth Pro 2 model ids the engine catalog lists, smallest first.</summary>
    public static IReadOnlyList<string> ModelIds() =>
    [
        .. ModelCatalog.All.Where(entry => entry.Id.StartsWith(ModelPrefix, StringComparison.Ordinal)).Select(entry => entry.Id).OrderBy(id => id, StringComparer.Ordinal),
    ];

    /// <summary>The catalog id for a picked model: blank is <c>depthpro2-s</c>; otherwise it must be one of <see cref="ModelIds"/>.</summary>
    /// <exception cref="ArgumentException">The value is not a Depth Pro 2 model (the message lists them).</exception>
    public static string IdFor(string picked)
    {
        string id = string.IsNullOrWhiteSpace(picked) ? "depthpro2-s" : picked.Trim().ToLowerInvariant();
        IReadOnlyList<string> ids = ModelIds();
        if (!ids.Contains(id))
        {
            throw new ArgumentException($"'{picked}' is not a Depth Pro 2 model. Choose one of: {string.Join(", ", ids)}.");
        }
        return id;
    }

    /// <summary>The error for a Depth Pro 2 size whose files are not on disk: the weights are research-only, so Swarm names the command that fetches them instead of fetching.</summary>
    public static string MissingWeightsMessage(string modelId, int missingFiles) =>
        $"HartsyInference: '{modelId}' is not downloaded ({missingFiles} file(s) missing). Its weights are research-only (Apple Machine Learning Research Model License), "
        + $"so Swarm does not fetch them: run `hartsy pull {modelId}` yourself first.";

    /// <summary>The depth statistics a response carries, in metres over the valid pixels.</summary>
    public sealed record Summary(int Width, int Height, double FocalPx, double ValidFraction, double MinMetres, double MedianMetres, double MaxMetres);

    /// <summary>Near-is-white depth picture, as HWC RGB bytes: valid pixels get their inverse depth stretched between the nearest and farthest valid pixel
    /// (the min-max stretch SD depth ControlNets expect); invalid pixels (sky, infinite depth) are black.</summary>
    /// <exception cref="ArgumentException">The map is not metric depth.</exception>
    public static byte[] DisparityRgb(VisionDepthMap map)
    {
        RequireMetric(map);
        float[] depth = map.Values.Data;
        float[] valid = map.ValidMask?.Data;
        double lo = double.PositiveInfinity;
        double hi = double.NegativeInfinity;
        for (int i = 0; i < depth.Length; i++)
        {
            if (!IsValid(depth, valid, i))
            {
                continue;
            }
            double inverse = 1.0 / depth[i];
            lo = Math.Min(lo, inverse);
            hi = Math.Max(hi, inverse);
        }
        double range = hi - lo;
        byte[] rgb = new byte[depth.Length * 3];
        for (int i = 0; i < depth.Length; i++)
        {
            if (!IsValid(depth, valid, i))
            {
                continue;
            }
            double unit = range > 0 ? (1.0 / depth[i] - lo) / range : 1.0;
            byte value = (byte)Math.Round(Math.Clamp(unit, 0.0, 1.0) * 255.0);
            rgb[i * 3] = value;
            rgb[i * 3 + 1] = value;
            rgb[i * 3 + 2] = value;
        }
        return rgb;
    }

    /// <summary>The statistics of a metric depth map and the focal length (pixels) it was computed with.</summary>
    /// <exception cref="ArgumentException">The map is not metric depth.</exception>
    public static Summary Summarize(VisionDepthMap map, double focalPx)
    {
        RequireMetric(map);
        float[] depth = map.Values.Data;
        float[] valid = map.ValidMask?.Data;
        List<float> metres = new(depth.Length);
        for (int i = 0; i < depth.Length; i++)
        {
            if (IsValid(depth, valid, i))
            {
                metres.Add(depth[i]);
            }
        }
        metres.Sort();
        return new Summary(
            map.Values.Width, map.Values.Height, focalPx, depth.Length == 0 ? 0 : (double)metres.Count / depth.Length,
            metres.Count == 0 ? double.NaN : metres[0],
            metres.Count == 0 ? double.NaN : metres[metres.Count / 2],
            metres.Count == 0 ? double.NaN : metres[^1]);
    }

    /// <summary>A pixel counts when its depth is finite and positive and the mask (when there is one) is not 0.</summary>
    private static bool IsValid(float[] depth, float[] valid, int index) =>
        float.IsFinite(depth[index]) && depth[index] > 0f && (valid is null || valid[index] != 0f);

    private static void RequireMetric(VisionDepthMap map)
    {
        ArgumentNullException.ThrowIfNull(map);
        if (map.Kind != VisionDepthKind.MetricMeters)
        {
            throw new ArgumentException($"Expected metric depth in metres, got {map.Kind}.", nameof(map));
        }
    }
}
