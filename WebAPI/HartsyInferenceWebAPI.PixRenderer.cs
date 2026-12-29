using System.Diagnostics;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine.Requests;
using ImageMagick;
using Newtonsoft.Json.Linq;
using SwarmUI.Accounts;
using SwarmUI.Backends;
using SwarmUI.Core;
using SwarmUI.Media;
using SwarmUI.Utils;
using SwarmUI.WebAPI;
using SiBackend = Hartsy.Extensions.HartsyInferenceBackend.Backends.HartsyInferenceBackend;
using Image = SwarmUI.Utils.Image;

namespace Hartsy.Extensions.HartsyInferenceBackend.WebAPI;

public static partial class HartsyInferenceWebAPI
{
    [API.APIDescription("Renders a PixRenderer video from a structure clip, prompt and optional reference. Requires image generation permission and a configured CUDA backend.", PreviewOutput)]
    public static async Task<JObject> HartsyInferencePixRenderer(Session session,
        [API.APIParameter("Describe the result in 1 to 2,048 characters.")] string prompt,
        [API.APIParameter(PreviewClipInput)] string video,
        [API.APIParameter("Optional 1280×704 PNG or JPEG reference as a base64 data URL, up to 8 MiB decoded.")] string image = "",
        [API.APIParameter("Use appearance to guide the look or first to set the first frame.")] string mode = "appearance",
        [API.APIParameter("Render the first 2 to 161 frames. The clip must contain the requested count.")] int frames = 121,
        [API.APIParameter("Nonnegative generation seed.")] int seed = 42,
        [API.APIParameter("Structure strength from 0.25 to 1.")] double strength = 1,
        [API.APIParameter("Enable PixRenderer fast mode.")] bool fast = false)
    {
        static JObject Error(string text) => new() { ["success"] = false, ["error"] = text };
        if (!session.User.HasPermission(Permissions.BasicImageGeneration))
        {
            return Error("Image generation permission is required.");
        }
        SiBackend[] backends = EnumerateBackends().Select(b => b.backend)
            .Where(b => b.Status == BackendStatus.RUNNING && b.HasPixRenderer).ToArray();
        if (backends.Length == 0)
        {
            return Error("No running CUDA backend has PixRenderer configured.");
        }
        backends = BackendMemory.CompatiblePreviews(backends, b => b.DirectPreviewRestriction, out string restriction);
        if (restriction is not null)
        {
            return Error(BackendMemory.PreviewRefusal("PixRenderer", restriction));
        }
        using Session.GenClaim claim = session.Claim(liveGens: 1);
        using CancellationTokenSource stop = CancellationTokenSource.CreateLinkedTokenSource(
            claim.InterruptToken, claim.LocalClaimInterrupt.Token, Program.GlobalProgramCancel);
        byte[] clip, rgb = null;
        try
        {
            PixRendererPreview.Validate(prompt, frames, seed, strength, mode);
            clip = LoxiPreview.Decode(video, video: true);
            if (!string.IsNullOrEmpty(image))
            {
                MagickImageInfo info = new(LoxiPreview.Decode(image, video: false));
                if (info.Format is not (MagickFormat.Png or MagickFormat.Jpeg)
                    || info.Width != PixRendererPreview.Width || info.Height != PixRendererPreview.Height)
                {
                    return Error("Choose a 1280 × 704 PNG or JPEG reference.");
                }
                (rgb, _, _) = RgbToImage.ToHwcRgb(ImageFile.FromDataString(image) as Image);
            }
        }
        catch (ArgumentException ex)
        {
            return Error(ex.Message);
        }
        catch (Exception ex) when (ex is FormatException or MagickException or InvalidOperationException)
        {
            return Error("The reference or structure clip could not be read.");
        }
        PixRendererRequest request = new()
        {
            Prompt = prompt, Structure = [], Seed = seed, Fast = fast, Strength = (float)strength,
            FirstFrame = mode == "first" ? rgb : null, Appearance = mode == "appearance" ? rgb : null,
        };
        Stopwatch clock = Stopwatch.StartNew();
        try
        {
            foreach (SiBackend backend in backends)
            {
                if (await backend.TryRunPixRendererAsync(clip, frames, request, stop.Token) is { } result)
                {
                    return new JObject
                    {
                        ["success"] = true, ["video"] = result.Video.AsDataString(), ["frames"] = frames,
                        ["fps"] = result.Fps, ["seed"] = seed, ["elapsed_seconds"] = Math.Round(clock.Elapsed.TotalSeconds, 2),
                    };
                }
            }
            return Error("All configured PixRenderer backends are busy.");
        }
        catch (OperationCanceledException)
        {
            return Error("PixRenderer cancelled.");
        }
        catch (SwarmReadableErrorException ex)
        {
            return Error(ex.Message);
        }
        catch (Exception ex)
        {
            Logs.Error($"[HartsyInference] PixRenderer failed: {ex}");
            return Error("PixRenderer failed. Check the clip format, streaming snapshot, umT5 and FFmpeg in the server log.");
        }
    }
}
