using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Diffusion.Pipelines.LongCat;
using Xunit;

namespace Hartsy.Extensions.HartsyInferenceBackend.Tests;

public sealed class LongCatAvatarLengthTests
{
    [Theory]
    [InlineData(1, true)]
    [InlineData(5, true)]
    [InlineData(93, true)]
    [InlineData(97, true)]
    [InlineData(241, true)]
    [InlineData(0, false)]
    [InlineData(24, false)]
    [InlineData(94, false)]
    [InlineData(100, false)]
    public void TheGridIsOnePlusAMultipleOfFour(int frames, bool onGrid)
    {
        Assert.Equal(onGrid, LongCatAvatarLength.IsOnGrid(frames));
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(93, 1)]
    [InlineData(94, 2)]
    [InlineData(173, 2)]
    [InlineData(174, 3)]
    [InlineData(241, 3)]
    [InlineData(253, 3)]
    [InlineData(257, 4)]
    public void SegmentsAreTheEnginesOwnCount(int frames, int segments)
    {
        Assert.Equal(segments, LongCatAvatarLength.Segments(frames));
        // The engine's chain plan, for a 93-frame segment (24 latents), agrees for every chain.
        if (frames > LongCatAvatarLength.SegmentFrames)
        {
            Assert.Equal(segments, LongCatAvatarChainPlan.For(LongCatAvatarLength.SegmentLatents, frames).Segments);
        }
    }

    [Fact]
    public void SegmentsMatchTheEnginePlanAcrossTheRange()
    {
        for (int frames = LongCatAvatarLength.SegmentFrames + 1; frames <= 1001; frames++)
        {
            LongCatAvatarChainPlan plan = LongCatAvatarChainPlan.For(LongCatAvatarLength.SegmentLatents, frames);
            Assert.Equal(plan.Segments, LongCatAvatarLength.Segments(frames));
            Assert.True(plan.TotalPixelFrames >= frames);
        }
        Assert.Equal(80, LongCatAvatarLength.NewFramesPerLaterSegment);
        Assert.Equal(LongCatAvatarChainPlan.DefaultContextLatents, LongCatAvatarLength.ContextLatents);
    }

    [Fact]
    public void TheLimitIs241FramesAt832x480AndScalesWithPixels()
    {
        Assert.Equal(241, LongCatAvatarLength.MaxFrames(832, 480));
        // 241 * 832 * 480 / (640 * 368) = 408.6, snapped down to the grid.
        Assert.Equal(405, LongCatAvatarLength.MaxFrames(640, 368));
        // A size too large for any chain still makes one segment.
        Assert.Equal(93, LongCatAvatarLength.MaxFrames(1920, 1088));
    }

    [Fact]
    public void AnOffGridLengthIsRefusedWithTheNearestLengths()
    {
        string why = LongCatAvatarLength.Refusal(100, 832, 480);
        Assert.NotNull(why);
        Assert.Contains("97 frames (3.88 s)", why);
        Assert.Contains("101 frames (4.04 s)", why);
    }

    [Fact]
    public void ALengthOverTheLimitIsRefusedWithTheLimit()
    {
        string why = LongCatAvatarLength.Refusal(245, 832, 480);
        Assert.NotNull(why);
        Assert.Contains("at most 241 frames (9.64 s) at 832x480", why);
        Assert.Null(LongCatAvatarLength.Refusal(241, 832, 480));
        Assert.Null(LongCatAvatarLength.Refusal(405, 640, 368));
    }

    [Theory]
    [InlineData(null)]
    [InlineData(0)]
    [InlineData(-4)]
    public void NoLengthIsNotRefused(int? requested)
    {
        Assert.Null(LongCatAvatarLength.Refusal(requested, 832, 480));
    }

    [Fact]
    public void ALengthUpToOneSegmentIsSentAsFrames()
    {
        LongCatAvatarLength.Plan plan = LongCatAvatarLength.For(49, null, 832, 480);
        Assert.Equal(49, plan.Frames);
        Assert.Null(plan.ChainTotalFrames);
        Assert.Equal(1, plan.Segments);
    }

    [Fact]
    public void ALongerLengthIsSentAsAChain()
    {
        LongCatAvatarLength.Plan plan = LongCatAvatarLength.For(173, 30.0, 832, 480);
        Assert.Null(plan.Frames);
        Assert.Equal(173, plan.ChainTotalFrames);
        Assert.Equal(2, plan.Segments);
        Assert.Null(plan.Note);
    }

    [Fact]
    public void AnAskedLengthWinsOverTheSpeech()
    {
        LongCatAvatarLength.Plan plan = LongCatAvatarLength.For(93, 8.0, 832, 480);
        Assert.Equal(93, plan.Frames);
        Assert.Null(plan.ChainTotalFrames);
    }

    [Fact]
    public void ARefusedLengthThrows()
    {
        Assert.Throws<System.ArgumentException>(() => LongCatAvatarLength.For(100, null, 832, 480));
    }

    [Theory]
    [InlineData(null)]
    [InlineData(1.0)]
    [InlineData(3.72)]
    public void ShortOrUnknownSpeechKeepsTheEnginesOneSegment(double? seconds)
    {
        LongCatAvatarLength.Plan plan = LongCatAvatarLength.For(null, seconds, 832, 480);
        Assert.Null(plan.Frames);
        Assert.Null(plan.ChainTotalFrames);
        Assert.Null(plan.TotalFrames);
        Assert.Equal(1, plan.Segments);
    }

    [Fact]
    public void LongerSpeechRunsAChainThatEndsWithIt()
    {
        // 6 s is 150 frames; the grid's next length is 153.
        LongCatAvatarLength.Plan plan = LongCatAvatarLength.For(null, 6.0, 832, 480);
        Assert.Null(plan.Frames);
        Assert.Equal(153, plan.ChainTotalFrames);
        Assert.Equal(2, plan.Segments);
        Assert.Null(plan.Note);
    }

    [Fact]
    public void SpeechJustOverOneSegmentStartsAChain()
    {
        // 3.76 s is 94 frames, one more than a segment.
        LongCatAvatarLength.Plan plan = LongCatAvatarLength.For(null, 3.76, 832, 480);
        Assert.Equal(97, plan.ChainTotalFrames);
        Assert.Equal(2, plan.Segments);
    }

    [Fact]
    public void SpeechOverTheLimitIsCutToItWithANote()
    {
        LongCatAvatarLength.Plan plan = LongCatAvatarLength.For(null, 20.0, 832, 480);
        Assert.Equal(241, plan.ChainTotalFrames);
        Assert.Equal(3, plan.Segments);
        Assert.NotNull(plan.Note);
        Assert.Contains("20.00 s", plan.Note);
        Assert.Contains("9.64 s", plan.Note);
    }

    [Fact]
    public void SpeechAtALargeSizeIsCutToOneSegment()
    {
        LongCatAvatarLength.Plan plan = LongCatAvatarLength.For(null, 10.0, 1920, 1088);
        Assert.Equal(93, plan.Frames);
        Assert.Null(plan.ChainTotalFrames);
        Assert.NotNull(plan.Note);
    }

    [Theory]
    [InlineData(0.04, 1)]
    [InlineData(1.0, 25)]
    [InlineData(3.72, 93)]
    [InlineData(6.0, 153)]
    public void SecondsBecomeFramesOnTheGrid(double seconds, int frames)
    {
        Assert.Equal(frames, LongCatAvatarLength.FramesForSeconds(seconds));
    }
}
