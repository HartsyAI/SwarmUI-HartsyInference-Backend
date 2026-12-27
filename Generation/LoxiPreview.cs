using System;
using System.Globalization;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>Bound the editor preview independently of normal text-to-video parameters.</summary>
internal static class LoxiPreview
{
    internal const int MaxImageBytes = 8 * 1024 * 1024;
    internal const int MaxVideoBytes = 32 * 1024 * 1024;

    internal static (int Width, int Height) Grid(int frames, string size)
    {
        if (frames < 5 || frames > 45 || (frames - 1) % 4 != 0)
        {
            throw new ArgumentException("Choose 5 through 45 frames in groups of four after the first frame.");
        }
        return size switch
        {
            "small" => (144, 256),
            "portrait" => (256, 448),
            "landscape" => (448, 256),
            _ => throw new ArgumentException("Choose a Loxi preview size."),
        };
    }

    internal static byte[] Decode(string data, bool video)
    {
        string[] types = video ? ["video/mp4", "video/webm"] : ["image/jpeg", "image/png"];
        int limit = video ? MaxVideoBytes : MaxImageBytes;
        foreach (string type in types)
        {
            string prefix = $"data:{type};base64,";
            if (data is null || !data.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }
            int length = data.Length - prefix.Length;
            if (length > 0 && length <= (limit + 2) / 3 * 4)
            {
                byte[] bytes = Convert.FromBase64String(data[prefix.Length..]);
                if (bytes.Length > 0 && bytes.Length <= limit)
                {
                    return bytes;
                }
            }
            break;
        }
        throw new ArgumentException(video ? "Choose an MP4 or WebM up to 32 MiB." : "Choose a PNG or JPEG up to 8 MiB.");
    }

    internal static string Rate(double fps)
    {
        if (!double.IsFinite(fps) || fps <= 0 || fps > 240)
        {
            throw new ArgumentOutOfRangeException(nameof(fps), "The source must have a frame rate of up to 240 fps.");
        }
        return fps.ToString("R", CultureInfo.InvariantCulture);
    }
}
