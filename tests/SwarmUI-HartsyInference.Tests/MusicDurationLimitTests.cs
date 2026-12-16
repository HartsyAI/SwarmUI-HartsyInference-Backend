using System.Collections.Generic;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine.Recipes;
using Xunit;

namespace Hartsy.Extensions.HartsyInferenceBackend.Tests;

/// <summary>A music length past the model's limit is shortened with a note, so a slider value never reaches the engine's refusal.
/// The limits come from the engine's own recipes; no test copies a family's number.</summary>
public sealed class MusicDurationLimitTests
{
    private static double LimitOf(string family) => MusicRecipeRegistry.Resolve(family).Constraints.MaxDurationSeconds.Value;

    [Theory]
    [InlineData("acestep")]
    [InlineData("yue2")]
    [InlineData("minimaxmusic3")]
    public void OverTheLimit_IsCappedAndTheNoteNamesTheLimitAndTheRequest(string family)
    {
        double limit = LimitOf(family);
        double asked = limit + 100;

        MusicDurationLimit.Result result = MusicDurationLimit.Apply(family, "My Model", asked);

        Assert.Equal(limit, result.Seconds);
        Assert.Equal($"My Model renders at most {limit:0.##} s; {asked:0.##} s was requested, so this take is {limit:0.##} s.", result.Note);
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(-1.0)]
    [InlineData(-100.0)]
    public void AtTheLimitAndUnder_IsUnchangedWithNoNote(double belowLimit)
    {
        double asked = LimitOf("yue2") + belowLimit;

        MusicDurationLimit.Result result = MusicDurationLimit.Apply("yue2", "YuE2", asked);

        Assert.Equal(asked, result.Seconds);
        Assert.Equal("", result.Note);
    }

    [Fact]
    public void JustOverTheLimit_IsSentAsTheLimitWithNoNote()
    {
        double limit = LimitOf("yue2");

        MusicDurationLimit.Result result = MusicDurationLimit.Apply("yue2", "YuE2", limit + 0.0005);

        // The engine refuses anything over the limit, however little.
        Assert.Equal(limit, result.Seconds);
        Assert.Equal("", result.Note);
    }

    [Fact]
    public void TheWarningIsStoredInANewListAndOnlyOnce()
    {
        List<string> shared = ["earlier"];
        Dictionary<string, object> first = new() { ["parser_warnings"] = shared };
        Dictionary<string, object> second = new() { ["parser_warnings"] = shared };

        MusicDurationLimit.AddWarning(first, "capped");
        MusicDurationLimit.AddWarning(second, "capped");
        MusicDurationLimit.AddWarning(second, "capped");

        Assert.Equal(["earlier"], shared);
        Assert.Equal(["earlier", "capped"], (List<string>)first["parser_warnings"]);
        Assert.Equal(["earlier", "capped"], (List<string>)second["parser_warnings"]);
        Dictionary<string, object> empty = [];
        MusicDurationLimit.AddWarning(empty, "");
        Assert.Empty(empty);
    }

    [Fact]
    public void NothingSent_StaysNullSoTheRecipeDefaultApplies()
    {
        MusicDurationLimit.Result result = MusicDurationLimit.Apply("yue2", "YuE2", null);

        Assert.Null(result.Seconds);
        Assert.Equal("", result.Note);
    }

    [Fact]
    public void AFamilyWithNoLimit_IsUnchanged()
    {
        Assert.Null(MusicRecipeRegistry.Resolve("controlfoley").Constraints.MaxDurationSeconds);

        MusicDurationLimit.Result result = MusicDurationLimit.Apply("controlfoley", "ControlFoley", 5000);

        Assert.Equal(5000, result.Seconds);
        Assert.Equal("", result.Note);
    }

    [Theory]
    [InlineData("no-such-family")]
    [InlineData("")]
    [InlineData(null)]
    public void AnUnknownFamily_IsUnchangedAndDoesNotThrow(string family)
    {
        MusicDurationLimit.Result result = MusicDurationLimit.Apply(family, "Mystery", 5000);

        Assert.Equal(5000, result.Seconds);
        Assert.Equal("", result.Note);
    }

    [Fact]
    public void AceStepV1_IsCappedAtTheV1Limit_WhichIsBelowTheRecipesOwn()
    {
        Assert.Equal(240, MusicDurationLimit.AceStepV1MaxSeconds);
        Assert.True(LimitOf("acestep") > MusicDurationLimit.AceStepV1MaxSeconds);

        MusicDurationLimit.Result capped = MusicDurationLimit.Apply("acestep", "ACE-Step v1", 300, aceStepV1: true);
        MusicDurationLimit.Result atLimit = MusicDurationLimit.Apply("acestep", "ACE-Step v1", 240, aceStepV1: true);
        MusicDurationLimit.Result sameLengthOn15 = MusicDurationLimit.Apply("acestep", "ACE-Step 1.5", 300);

        Assert.Equal(240, capped.Seconds);
        Assert.Equal("ACE-Step v1 renders at most 240 s; 300 s was requested, so this take is 240 s.", capped.Note);
        Assert.Equal(240, atLimit.Seconds);
        Assert.Equal("", atLimit.Note);
        Assert.Equal(300, sameLengthOn15.Seconds);
        Assert.Equal("", sameLengthOn15.Note);
    }

    [Fact]
    public void AVariantAfterAColon_IsCutBackToTheFamily()
    {
        // MiniMax Music 3's spec token carries its language-model precision ("minimaxmusic3:q8"); the registry matches ids exactly.
        Assert.Null(MusicRecipeRegistry.Resolve("minimaxmusic3:q8"));
        double limit = LimitOf("minimaxmusic3");

        MusicDurationLimit.Result result = MusicDurationLimit.Apply("minimaxmusic3:q8", "MiniMax", limit + 60);

        Assert.Equal(limit, result.Seconds);
        Assert.NotEqual("", result.Note);
    }
}
