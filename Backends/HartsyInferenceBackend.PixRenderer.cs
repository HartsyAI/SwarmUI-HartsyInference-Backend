using System.IO;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Video.Encoding;
using SwarmUI.Utils;

namespace Hartsy.Extensions.HartsyInferenceBackend.Backends;

public partial class HartsyInferenceBackend
{
    internal bool HasPixRenderer => !string.IsNullOrWhiteSpace(Settings?.PixRendererDirectory)
        && !string.IsNullOrWhiteSpace(Settings?.PixRendererTextEncoder) && _engine?.ComputeBackend.LaunchLimits is not null;

    internal async Task<(Image Video, double Fps)?> TryRunPixRendererAsync(byte[] clip, int frames,
        PixRendererRequest request, CancellationToken cancel)
    {
        if (!await _genLock.WaitAsync(0, cancel))
        {
            return null;
        }
        try
        {
            using var claim = ClaimDirectGeneration();
            if (!HasPixRenderer)
            {
                return null;
            }
            if (DirectPreviewRestriction is string restriction)
            {
                throw new SwarmReadableErrorException(BackendMemory.PreviewRefusal("PixRenderer", restriction));
            }
            FfmpegRuntime.Tools tools = await VideoOutputEncoder.ResolveToolsAsync(
                FfmpegRuntime.Operation.Decode, "libx264", cancel);
            const int width = PixRendererPreview.Width, height = PixRendererPreview.Height;
            FfmpegProcessDecoder decoder = tools.CreateDecoder();
            FfmpegProcessDecoder.Result input;
            string path = Path.Combine(Path.GetTempPath(), $"pix-{Guid.NewGuid():N}.video");
            try
            {
                await File.WriteAllBytesAsync(path, clip, cancel);
                // Validate a self-contained container and source size before decoding the requested prefix.
                await decoder.ProbeEditSourceAsync(path, cancel);
                input = await decoder.DecodeFileAsync(path, frames, width, height, cancel, letterbox: true);
            }
            finally
            {
                File.Delete(path);
            }
            if (input.Frames.Count != frames)
            {
                throw new SwarmReadableErrorException($"The clip only provided {input.Frames.Count} frames. Choose a shorter render.");
            }
            string rate = LoxiPreview.Rate(input.Fps);
            PixRendererService service = new(_engine.ComputeBackend, Settings.PixRendererDirectory, Settings.PixRendererTextEncoder);
            List<byte[]> output = new(frames);
            service.Render(request with { Structure = input.Frames }, frame => output.Add(frame.Rgb), cancel);
            cancel.ThrowIfCancellationRequested();
            return (VideoOutputEncoder.EncodeAtRate([.. output], width, height, rate, "h264-mp4", cancel, binary: tools.Ffmpeg.Path), input.Fps);
        }
        finally
        {
            _genLock.Release();
        }
    }
}
