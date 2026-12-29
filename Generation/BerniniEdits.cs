using System;
using System.Threading;
using System.Threading.Tasks;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

using ModelSpec = global::HartsyInference.Engine.Dispatch.ModelSpec;

/// <summary>Bind the optional range editor once, so hosts on older engine packages keep ordinary video generation.</summary>
internal static class BerniniEdits
{
    internal delegate Task<VideoClip> Edit(IVideoService service, ModelSpec spec, VideoRequest request,
        double startSeconds, double endSeconds, bool preserveAudio, IProgress<StepPreview> progress, CancellationToken cancel);

    internal static readonly Edit Run = typeof(IVideoService).GetMethod("EditAsync",
        [typeof(ModelSpec), typeof(VideoRequest), typeof(double), typeof(double), typeof(bool),
         typeof(IProgress<StepPreview>), typeof(CancellationToken)])?.CreateDelegate<Edit>();
}
