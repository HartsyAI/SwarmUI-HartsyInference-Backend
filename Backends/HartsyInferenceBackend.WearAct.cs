using System.IO;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using SwarmUI.Utils;

namespace Hartsy.Extensions.HartsyInferenceBackend.Backends;

public partial class HartsyInferenceBackend
{
    internal bool HasWearAct => _engine?.ComputeBackend.LaunchLimits is not null
        && IsWearActPath(Settings?.WearActCheckpoint)
        && IsWearActPath(Settings.WearActVae)
        && IsWearActPath(Settings.WearActTextEncoder)
        && IsWearActPath(Settings.WearActScratchDirectory);

    internal async Task<(Image Video, WearActResult Result)?> TryRunWearActAsync(VideoRequest request,
        CancellationToken cancel)
    {
        if (!await _genLock.WaitAsync(0, cancel)) return null;
        try
        {
            using var claim = ClaimDirectGeneration();
            if (!HasWearAct) return null;
            if (DirectPreviewRestriction is string restriction)
                throw new SwarmReadableErrorException(BackendMemory.PreviewRefusal("WearAct", restriction));

            FfmpegRuntime.Tools tools = await VideoOutputEncoder.ResolveToolsAsync(
                FfmpegRuntime.Operation.Decode, "libx264", cancel);
            WearActService service = new(_engine.ComputeBackend, Settings.WearActCheckpoint, Settings.WearActVae,
                Settings.WearActTextEncoder, Settings.WearActScratchDirectory, tools.CreateDecoder());
            List<byte[]> frames = [];
            WearActResult result = await service.EditAsync(request, frame => frames.Add(frame.Rgb), cancel);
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

    private static bool IsWearActPath(string path) =>
        !string.IsNullOrWhiteSpace(path) && Path.IsPathFullyQualified(path);
}
