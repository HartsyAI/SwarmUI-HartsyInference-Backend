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
using SiBackend = Hartsy.Extensions.HartsyInferenceBackend.Backends.HartsyInferenceBackend;
using Image = SwarmUI.Utils.Image;

namespace Hartsy.Extensions.HartsyInferenceBackend.WebAPI;

public static partial class HartsyInferenceWebAPI
{
    /// <summary>Generate a short offline preview using the server's configured snapshot. No caller-supplied paths.</summary>
    public static async Task<JObject> HartsyInferenceLoxiEdit(Session session, string image, string video,
        string size = "portrait", int frames = 9, int seed = 43)
    {
        static JObject Error(string text) => new() { ["success"] = false, ["error"] = text };
        if (!session.User.HasPermission(Permissions.BasicImageGeneration))
        {
            return Error("Image generation permission is required.");
        }
        SiBackend[] backends = EnumerateBackends().Select(b => b.backend)
            .Where(b => b.Status == BackendStatus.RUNNING && b.HasLoxi).ToArray();
        if (backends.Length == 0)
        {
            return Error("No running Hartsy backend has Loxi configured.");
        }
        backends = BackendMemory.CompatiblePreviews(backends, b => b.DirectPreviewRestriction, out string restriction);
        if (restriction is not null)
        {
            return Error(BackendMemory.PreviewRefusal("Loxi", restriction));
        }
        using Session.GenClaim claim = session.Claim(liveGens: 1);
        using CancellationTokenSource stop = CancellationTokenSource.CreateLinkedTokenSource(
            claim.InterruptToken, claim.LocalClaimInterrupt.Token, Program.GlobalProgramCancel);
        VideoRequest request;
        try
        {
            (int width, int height) = LoxiPreview.Grid(frames, size);
            byte[] reference = LoxiPreview.Decode(image, video: false);
            byte[] source = LoxiPreview.Decode(video, video: true);
            MagickImageInfo info = new(reference);
            if (info.Format is not (MagickFormat.Png or MagickFormat.Jpeg) || (long)info.Width * info.Height > 4096 * 4096)
            {
                return Error("Choose a PNG or JPEG up to 16 megapixels.");
            }
            (byte[] rgb, int w, int h) = RgbToImage.ToHwcRgb(ImageFile.FromDataString(image) as Image);
            request = new VideoRequest
            {
                Prompt = "", Width = width, Height = height, Frames = frames, Seed = seed,
                ReferenceImages = [new ImageData { Rgb = rgb, Width = w, Height = h }],
                DrivingVideo = new VideoClip { Data = source },
            };
        }
        catch (ArgumentException ex)
        {
            return Error(ex.Message);
        }
        catch (Exception ex) when (ex is FormatException or MagickException or InvalidOperationException)
        {
            return Error("The portrait or driving clip could not be read.");
        }
        Stopwatch clock = Stopwatch.StartNew();
        try
        {
            foreach (SiBackend backend in backends)
            {
                // Only a failed reservation may fall through. Never replay work after generation starts.
                if (await backend.TryRunLoxiAsync(request, stop.Token) is not { } completed)
                {
                    continue;
                }
                (Image output, LoxiEditResult result) = completed;
                return new JObject
                {
                    ["success"] = true, ["video"] = output.AsDataString(), ["frames"] = result.Frames,
                    ["fps"] = result.Fps, ["seed"] = result.Seed, ["elapsed_seconds"] = Math.Round(clock.Elapsed.TotalSeconds, 2),
                };
            }
            return Error("All configured Loxi backends are busy. Wait for a generation to finish.");
        }
        catch (OperationCanceledException)
        {
            return Error("Loxi edit cancelled.");
        }
        catch (SwarmReadableErrorException ex)
        {
            return Error(ex.Message);
        }
        catch (Exception ex)
        {
            Logs.Error($"[HartsyInference] Loxi preview failed: {ex}");
            return Error("Loxi failed. Check the clip length and format, the four model files, FFmpeg and ffprobe in the server log.");
        }
    }
}
