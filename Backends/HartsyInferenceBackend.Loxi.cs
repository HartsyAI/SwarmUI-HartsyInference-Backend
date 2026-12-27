using System.IO;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Video.Encoding;
using SwarmUI.Utils;

namespace Hartsy.Extensions.HartsyInferenceBackend.Backends;

public partial class HartsyInferenceBackend
{
    internal bool HasLoxi => !string.IsNullOrWhiteSpace(Settings?.LoxiEditDirectory);

    internal async Task<(Image Video, LoxiEditResult Result)> RunLoxi(VideoRequest request, CancellationToken cancel)
    {
        if (!await _genLock.WaitAsync(0, cancel))
        {
            throw new SwarmReadableErrorException("This Hartsy backend is busy. Wait for the current generation to finish.");
        }
        try
        {
            if (_engine is null || !HasLoxi)
            {
                throw new SwarmReadableErrorException("The Loxi backend is no longer available.");
            }
            string ffmpeg = Utilities.FfmegLocation.Value;
            if (string.IsNullOrWhiteSpace(ffmpeg))
            {
                throw new SwarmReadableErrorException("Loxi requires FFmpeg and ffprobe.");
            }
            string directory = Path.GetFullPath(Settings.LoxiEditDirectory);
            string scratch = Path.Combine(Path.GetTempPath(), "hartsy-loxi");
            FfmpegProcessDecoder decoder = new(ffmpeg);
            LoxiEditService service = new(_engine.ComputeBackend, directory, scratch, decoder);
            List<byte[]> frames = [];
            LoxiEditResult result = await service.EditAsync(request, frame => frames.Add(frame.Rgb), cancel);
            cancel.ThrowIfCancellationRequested();
            Image video = VideoOutputEncoder.EncodeAtRate([.. frames], result.Width, result.Height,
                LoxiPreview.Rate(result.Fps), "h264-mp4", cancel);
            return (video, result);
        }
        finally
        {
            _genLock.Release();
        }
    }
}
