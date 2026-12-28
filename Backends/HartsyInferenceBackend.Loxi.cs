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
    internal bool HasLoxi => !string.IsNullOrWhiteSpace(Settings?.LoxiEditDirectory);

    internal async Task<(Image Video, LoxiEditResult Result)?> TryRunLoxiAsync(VideoRequest request, CancellationToken cancel)
    {
        if (!await _genLock.WaitAsync(0, cancel))
        {
            return null;
        }
        try
        {
            using var claim = ClaimDirectGeneration();
            if (_engine is null || !HasLoxi)
            {
                return null;
            }
            string restriction = DirectPreviewRestriction
                ?? BackendMemory.DirectModelRestriction(request.Memory?.Snapshot(), _engine.BackendSelector);
            if (restriction is not null || request.Vram is { IsEmpty: false })
            {
                throw new SwarmReadableErrorException(BackendMemory.PreviewRefusal("Loxi", restriction ?? "VRAM overrides"));
            }
            FfmpegRuntime.Tools tools = await VideoOutputEncoder.ResolveToolsAsync(
                FfmpegRuntime.Operation.Decode, "libx264", cancel);
            string directory = Path.GetFullPath(Settings.LoxiEditDirectory);
            string scratch = Path.Combine(Path.GetTempPath(), "hartsy-loxi");
            FfmpegProcessDecoder decoder = tools.CreateDecoder();
            LoxiEditService service = new(_engine.ComputeBackend, directory, scratch, decoder);
            List<byte[]> frames = [];
            LoxiEditResult result = await service.EditAsync(request, frame => frames.Add(frame.Rgb), cancel);
            cancel.ThrowIfCancellationRequested();
            Image video = VideoOutputEncoder.EncodeAtRate([.. frames], result.Width, result.Height,
                LoxiPreview.Rate(result.Fps), "h264-mp4", cancel, binary: tools.Ffmpeg.Path);
            return (video, result);
        }
        finally
        {
            _genLock.Release();
        }
    }
}
