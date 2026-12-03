using System;
using System.Linq;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using Xunit;

namespace SwarmUI_HartsyInference.Tests;

/// <summary>What the Remove Background Model parameter offers and how it maps to an engine catalog id. Asks the engine catalog, so it pins the contract
/// (a matter is a catalog entry flagged BackgroundRemoval) rather than a list of names.</summary>
public sealed class RemoveBackgroundMattersTests
{
    [Fact]
    public void Choices_LeadWithRmbg14AndOfferBothRmbg3Builds()
    {
        var ids = RemoveBackgroundMatters.Choices().Select(choice => choice.Id).ToList();
        Assert.Equal(RemoveBackgroundMatters.DefaultId, ids[0]);
        Assert.Contains("rmbg3", ids);
        Assert.Contains("rmbg3-int8", ids);
        Assert.All(RemoveBackgroundMatters.Choices(), choice => Assert.False(string.IsNullOrWhiteSpace(choice.Name)));
    }

    [Theory]
    [InlineData(null, "rmbg")]
    [InlineData("", "rmbg")]
    [InlineData("  ", "rmbg")]
    [InlineData("rmbg", "rmbg")]
    [InlineData("RMBG3-INT8", "rmbg3-int8")]
    [InlineData(" rmbg3 ", "rmbg3")]
    public void IdFor_BlankIsTheDefaultAndAnIdIsTheCatalogsOwnSpelling(string picked, string expected) =>
        Assert.Equal(expected, RemoveBackgroundMatters.IdFor(picked));

    [Fact]
    public void IdFor_RefusesAModelThatIsNotAMatter() =>
        Assert.Throws<NotSupportedException>(() => RemoveBackgroundMatters.IdFor("seedvr2-3b"));

    [Theory]
    [InlineData("rmbg", false)]
    [InlineData("rmbg3", true)]
    [InlineData("rmbg3-int8", true)]
    public void ReleasesGeneratorFirst_IsTheCatalogsFlag(string id, bool expected) =>
        Assert.Equal(expected, RemoveBackgroundMatters.ReleasesGeneratorFirst(id));
}
