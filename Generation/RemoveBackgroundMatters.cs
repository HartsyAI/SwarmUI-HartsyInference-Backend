using System;
using System.Collections.Generic;
using System.Linq;
using HartsyInference.Engine;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>The matte models Swarm's Remove Background can run: the engine catalog entries flagged <see cref="CatalogFeatures.BackgroundRemoval"/>
/// (RMBG-1.4, which stays the default, and Bria RMBG 3.0 in two builds). The engine owns what counts as a matter and which ones need the generating
/// pipeline released first; this only asks it. No SwarmUI types here, so the test project compiles this file alone.</summary>
public static class RemoveBackgroundMatters
{
    /// <summary>The matter Remove Background runs when none is picked (RMBG-1.4).</summary>
    public const string DefaultId = BackgroundRemovalStage.DefaultModelId;

    /// <summary>The matters, default first, as (catalog id, display name).</summary>
    public static IReadOnlyList<(string Id, string Name)> Choices() =>
    [
        .. ModelCatalog.All.Where(entry => entry.Features.HasFlag(CatalogFeatures.BackgroundRemoval))
            .OrderBy(entry => entry.Id == DefaultId ? 0 : 1).ThenBy(entry => entry.Id, StringComparer.Ordinal)
            .Select(entry => (entry.Id, entry.DisplayName)),
    ];

    /// <summary>The catalog id for the value picked in the Remove Background Model parameter: the default when it is blank, else the engine's own check
    /// that the id is a matter.</summary>
    /// <exception cref="NotSupportedException">The value is not a matter (the message lists the ones that are).</exception>
    public static string IdFor(string picked) => BackgroundRemovalStage.ModelIdFor(Request(picked))!;

    /// <summary>Whether running <paramref name="id"/> needs the generating pipeline released first (it is too large to sit beside it on a consumer card).</summary>
    public static bool ReleasesGeneratorFirst(string id) => BackgroundRemovalStage.NeedsGeneratorReleased(Request(id));

    private static ImageRequest Request(string id) => new() { Prompt = string.Empty, RemoveBackground = true, RemoveBackgroundModel = string.IsNullOrWhiteSpace(id) ? null : id };
}
