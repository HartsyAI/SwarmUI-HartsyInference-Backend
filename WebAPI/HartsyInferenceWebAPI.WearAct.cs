using System.Diagnostics;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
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
    /// <summary>Edit a short driving clip with the server's configured WearAct checkpoint.</summary>
    [API.APIDescription("Edits a driving clip using garment images and a prompt. Requires image generation permission and a configured WearAct CUDA backend.", PreviewOutput)]
    public static async Task<JObject> HartsyInferenceWearAct(Session session,
        [API.APIParameter("Swarm supplies the request body here. Send garments at the top level as 1 to 8 PNG or JPEG base64 data URLs, up to 8 MiB decoded each and 16 megapixels total.")] JObject raw,
        [API.APIParameter(PreviewClipInput)] string video,
        [API.APIParameter("Describe the garment edit in 1 to 2,048 characters.")] string prompt,
        [API.APIParameter("Preview size in pixels. Choose long (192×352), portrait (256×448) or landscape (448×256).")] string size = "portrait",
        [API.APIParameter("Number of frames to generate, at least 2.")] int frames = 13,
        [API.APIParameter("Nonnegative generation seed.")] int seed = 43)
    {
        static JObject Error(string text) => new() { ["success"] = false, ["error"] = text };
        if (!session.User.HasPermission(Permissions.BasicImageGeneration))
            return Error("Image generation permission is required.");

        SiBackend[] backends = EnumerateBackends().Select(item => item.backend)
            .Where(backend => backend.Status == BackendStatus.RUNNING && backend.HasWearAct).ToArray();
        if (backends.Length == 0) return Error("No running Hartsy CUDA backend has WearAct configured.");
        backends = BackendMemory.CompatiblePreviews(backends, backend => backend.DirectPreviewRestriction,
            out string restriction);
        if (restriction is not null) return Error(BackendMemory.PreviewRefusal("WearAct", restriction));

        using Session.GenClaim claim = session.Claim(liveGens: 1);
        using CancellationTokenSource stop = CancellationTokenSource.CreateLinkedTokenSource(
            claim.InterruptToken, claim.LocalClaimInterrupt.Token, Program.GlobalProgramCancel);
        try
        {
            if (string.IsNullOrWhiteSpace(prompt) || prompt.Length > 2048)
                return Error("Describe the garment edit in up to 2,048 characters.");
            if (frames < 2 || seed < 0)
                return Error("Choose at least two frames and a nonnegative seed.");
            if (raw["garments"] is not JArray { Count: >= 1 and <= 8 } garments ||
                garments.Any(image => image.Type != JTokenType.String))
                return Error("Choose one to eight garment images.");
            (int width, int height) = size switch
            {
                "long" => (192, 352), "portrait" => (256, 448), "landscape" => (448, 256),
                _ => throw new ArgumentException("Choose a WearAct preview size."),
            };
            List<ImageData> references = new(garments.Count);
            const ulong MaxGarmentPixels = 16 * 1024 * 1024;
            ulong garmentPixels = 0;
            foreach (JToken garment in garments)
            {
                stop.Token.ThrowIfCancellationRequested();
                string data = garment.Value<string>();
                byte[] bytes = LoxiPreview.Decode(data, video: false);
                MagickImageInfo info = new(bytes);
                ulong pixels = (ulong)info.Width * info.Height;
                if (info.Format is not (MagickFormat.Png or MagickFormat.Jpeg) ||
                    pixels == 0 || pixels > MaxGarmentPixels - garmentPixels)
                    return Error("Choose PNG or JPEG garments totaling up to 16 megapixels.");
                garmentPixels += pixels;
                (byte[] rgb, int w, int h) = RgbToImage.ToHwcRgb(ImageFile.FromDataString(data) as Image);
                references.Add(new ImageData { Rgb = rgb, Width = w, Height = h });
            }
            VideoRequest request = new()
            {
                Prompt = prompt, Width = width, Height = height, Frames = frames, Seed = seed,
                ReferenceImages = references, DrivingVideo = new VideoClip { Data = LoxiPreview.Decode(video, video: true) },
            };
            Stopwatch clock = Stopwatch.StartNew();
            foreach (SiBackend backend in backends)
            {
                if (await backend.TryRunWearActAsync(request, stop.Token) is not { } completed) continue;
                (Image output, WearActResult result) = completed;
                return new JObject
                {
                    ["success"] = true, ["video"] = output.AsDataString(), ["frames"] = result.Frames,
                    ["fps"] = result.Fps, ["seed"] = result.Seed, ["elapsed_seconds"] = Math.Round(clock.Elapsed.TotalSeconds, 2),
                };
            }
            return Error("All configured WearAct backends are busy. Wait for a generation to finish.");
        }
        catch (OperationCanceledException)
        {
            return Error("WearAct edit cancelled.");
        }
        catch (ArgumentException ex)
        {
            return Error(ex.Message);
        }
        catch (SwarmReadableErrorException ex)
        {
            return Error(ex.Message);
        }
        catch (Exception ex)
        {
            Logs.Error($"[HartsyInference] WearAct preview failed: {ex}");
            return Error("WearAct failed. Check the driving clip, model files and FFmpeg in the server log.");
        }
    }
}
