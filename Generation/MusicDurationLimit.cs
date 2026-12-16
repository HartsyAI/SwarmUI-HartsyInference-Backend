using System;
using System.Collections.Generic;
using System.Globalization;
using HartsyInference.Engine.Recipes;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>
/// The length a music request is sent with, capped at what the model can render. The engine refuses a length past the limit,
/// so a slider value above it is shortened here and the user is told, instead of the take failing.
/// </summary>
/// <remarks>
/// The limit is read from the engine's own recipe for the family; only the ACE-Step v1 rule below is a number of this file's own.
/// This file has no SwarmUI types on purpose: <c>tests/SwarmUI-HartsyInference.Tests</c> compiles it alone.
/// </remarks>
public static class MusicDurationLimit
{
    /// <summary>
    /// The longest ACE-Step v1 take the engine renders. The "acestep" recipe's own limit (600 s) is the 1.5 limit, and the published engine
    /// has no per-variant limit to ask yet (the engine is adding <c>IMusicRecipe.ConstraintsFor("v1")</c>), so v1 is this one constant until then.
    /// </summary>
    public const double AceStepV1MaxSeconds = 240;

    /// <summary>Differences below this are too small to be worth a note.</summary>
    private const double Tolerance = 0.001;

    /// <summary>What <see cref="Apply"/> decided: the length to send, and a sentence for the user when it was capped.</summary>
    /// <param name="Seconds">The length for the request; null when none was asked for, so the engine's recipe default applies.</param>
    /// <param name="Note">Empty unless the request was capped.</param>
    public readonly record struct Result(double? Seconds, string Note);

    /// <summary>Caps <paramref name="requested"/> at the family's limit (and the v1 limit for an ACE-Step v1 checkpoint).</summary>
    /// <param name="familyId">The engine family id; a spec token with a variant after a colon is cut back to the family, because the recipe registry matches ids exactly.</param>
    /// <param name="name">What the model is called in the note.</param>
    /// <param name="requested">The Text2Audio Duration value; null when the toggle is off.</param>
    /// <param name="aceStepV1">Whether the checkpoint is ACE-Step v1.</param>
    public static Result Apply(string familyId, string name, double? requested, bool aceStepV1 = false)
    {
        if (requested is not double asked)
        {
            return new Result(null, "");
        }
        double? limit = LimitFor(familyId, aceStepV1);
        if (limit is double max && asked > max)
        {
            // The engine refuses a length over the limit by any amount; only the note ignores a difference too small to show.
            string note = asked > max + Tolerance
                ? $"{name} renders at most {Format(max)} s; {Format(asked)} s was requested, so this take is {Format(max)} s."
                : "";
            return new Result(max, note);
        }
        return new Result(asked, "");
    }

    /// <summary>The metadata key core draws as a red row in the metadata panel.</summary>
    public const string WarningsKey = "parser_warnings";

    /// <summary>Adds <paramref name="note"/> to the warnings in <paramref name="meta"/>, once. The list is replaced, never changed: a cloned input
    /// shares its list objects with the other takes of the batch, which run on several threads.</summary>
    public static void AddWarning(IDictionary<string, object> meta, string note)
    {
        if (string.IsNullOrEmpty(note))
        {
            return;
        }
        List<string> next = meta.TryGetValue(WarningsKey, out object current) && current is List<string> old ? [.. old] : [];
        if (next.Contains(note))
        {
            return;
        }
        next.Add(note);
        meta[WarningsKey] = next;
    }

    /// <summary>The longest take the family renders, or null when it has no limit or no recipe.</summary>
    private static double? LimitFor(string familyId, bool aceStepV1)
    {
        if (string.IsNullOrEmpty(familyId))
        {
            return null;
        }
        int variantAt = familyId.IndexOf(':');
        double? recipeLimit = MusicRecipeRegistry.Resolve(variantAt < 0 ? familyId : familyId[..variantAt])?.Constraints.MaxDurationSeconds;
        if (!aceStepV1)
        {
            return recipeLimit;
        }
        return recipeLimit is double known ? Math.Min(known, AceStepV1MaxSeconds) : AceStepV1MaxSeconds;
    }

    private static string Format(double seconds) => seconds.ToString("0.##", CultureInfo.InvariantCulture);
}
