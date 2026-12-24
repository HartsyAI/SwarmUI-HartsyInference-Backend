using System;
using System.Threading.Tasks;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace Hartsy.Extensions.HartsyInferenceBackend.Tests;

public class BerniniEditTests
{
    [Fact]
    public async Task EditorIsAvailableOnlyWhenTheEngineProvidesIt()
    {
        if (typeof(IVideoService).GetMethod("EditAsync") is null)
        {
            Assert.Null(BerniniEdits.Run);
            return;
        }
        Assert.NotNull(BerniniEdits.Run);
        using InferenceEngine engine = new("cpu");
        VideoRequest request = new() { Prompt = "Edit" };
        ArgumentException error = await Assert.ThrowsAsync<ArgumentException>(() =>
            BerniniEdits.Run(engine.Video, null, request, 1, 0, true, null, default));
        Assert.Contains("start", error.Message);
    }
}
