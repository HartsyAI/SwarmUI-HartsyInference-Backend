using System;
using System.Globalization;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>
/// The clip length of a LongCat-Video-Avatar request: how many frames, and whether they run as one segment or as a chain of segments.
/// One segment is up to 93 frames (3.72 s at the forced 25 fps). A longer clip runs as a chain: the first segment is 93 frames and each
/// later segment adds 80 new frames after a 13-frame context, so 1 to 93 frames is one segment, 94 to 173 two, 174 to 253 three.
/// The engine trims the decoded chain to the requested length.
/// </summary>
/// <remarks>
/// The length comes from, in order: the extension's LongCat Avatar Total Frames, Swarm's own frame count (Text2Video Frames or Video Frames)
/// when an API caller sends one, and otherwise the driving speech's length. A length the user asks for must be 1 + a multiple of 4 (the
/// video VAE packs four frames per latent after the first); the extension refuses any other value rather than silently changing it.
/// The engine keeps every decoded frame of a chain in memory and refuses a chain over 241 frames at 832x480 (the same pixel count at other
/// sizes); <see cref="MaxChainFramesAtReferenceSize"/> mirrors that internal engine constant (<c>LongCatAvatarRecipe.MaxChainFrames</c>).
/// This file has no SwarmUI or engine types on purpose: <c>tests/SwarmUI-HartsyInference.Tests</c> compiles it alone.
/// </remarks>
public static class LongCatAvatarLength
{
    /// <summary>Frames per second; the engine forces 25 for LongCat-Video-Avatar.</summary>
    public const int Fps = LongCatAvatarResolver.OutputFps;

    /// <summary>Frames of one segment, and the most one generation makes.</summary>
    public const int SegmentFrames = LongCatAvatarResolver.SegmentFrames;

    /// <summary>Frames per latent after the first: valid lengths are 1 + a multiple of this.</summary>
    public const int FrameStep = 4;

    /// <summary>Latent frames of context a later segment carries from the one before (the engine's <c>LongCatAvatarChainPlan.DefaultContextLatents</c>).</summary>
    public const int ContextLatents = 4;

    /// <summary>The engine's chain budget: this many frames at <see cref="ReferenceWidth"/> x <see cref="ReferenceHeight"/>, the same pixel count at
    /// other sizes. Mirrors the engine's internal <c>LongCatAvatarRecipe.MaxChainFrames</c>; if the engine changes it, its own refusal still applies.</summary>
    public const int MaxChainFramesAtReferenceSize = 241;

    /// <summary>The width the chain budget is stated at.</summary>
    public const int ReferenceWidth = 832;

    /// <summary>The height the chain budget is stated at.</summary>
    public const int ReferenceHeight = 480;

    /// <summary>Latent frames of one segment (24 for 93 frames).</summary>
    public static int SegmentLatents => (SegmentFrames - 1) / FrameStep + 1;

    /// <summary>New frames each segment after the first adds (80).</summary>
    public static int NewFramesPerLaterSegment => (SegmentLatents - ContextLatents) * FrameStep;

    /// <summary>True when <paramref name="frames"/> is 1 + a multiple of 4.</summary>
    public static bool IsOnGrid(int frames) => frames >= 1 && (frames - 1) % FrameStep == 0;

    /// <summary>The smallest valid length at or above <paramref name="frames"/> (at least 1).</summary>
    public static int SnapUp(int frames) => frames <= 1 ? 1 : 1 + (frames - 1 + FrameStep - 1) / FrameStep * FrameStep;

    /// <summary>The largest valid length at or below <paramref name="frames"/>, or 0 below one frame.</summary>
    public static int SnapDown(int frames) => frames < 1 ? 0 : 1 + (frames - 1) / FrameStep * FrameStep;

    /// <summary>How many segments a clip of <paramref name="totalFrames"/> frames runs as (the engine's <c>LongCatAvatarChainPlan.For</c>).</summary>
    public static int Segments(int totalFrames)
    {
        if (totalFrames <= SegmentFrames)
        {
            return 1;
        }
        int neededLatents = (totalFrames - 1 + FrameStep - 1) / FrameStep + 1;
        int newLatents = SegmentLatents - ContextLatents;
        return 1 + (neededLatents - SegmentLatents + newLatents - 1) / newLatents;
    }

    /// <summary>The longest clip the engine makes at <paramref name="width"/> x <paramref name="height"/>: one segment always, and a chain up to the
    /// budget's pixel count, snapped down onto the grid.</summary>
    public static int MaxFrames(int width, int height)
    {
        if (width <= 0 || height <= 0)
        {
            return SegmentFrames;
        }
        long budget = (long)MaxChainFramesAtReferenceSize * ReferenceWidth * ReferenceHeight;
        long fits = budget / ((long)width * height);
        return Math.Max(SegmentFrames, SnapDown((int)Math.Min(fits, int.MaxValue)));
    }

    /// <summary>The frames that cover <paramref name="seconds"/> of speech at 25 fps, snapped up onto the grid.</summary>
    public static int FramesForSeconds(double seconds)
    {
        if (double.IsNaN(seconds) || seconds <= 0)
        {
            return 1;
        }
        double exact = seconds * Fps;
        int frames = (int)Math.Min(Math.Ceiling(exact - 1e-6), int.MaxValue - FrameStep);
        return SnapUp(frames);
    }

    /// <summary>Seconds of <paramref name="frames"/> frames at 25 fps, for messages.</summary>
    public static string Seconds(int frames) => (frames / (double)Fps).ToString("0.00", CultureInfo.InvariantCulture) + " s";

    /// <summary>What the request is sent as.</summary>
    /// <param name="Frames">The request's frame count: the length for one segment, or null for a chain (the engine's 93-frame segment).</param>
    /// <param name="ChainTotalFrames">The chain's total for a clip longer than one segment, else null.</param>
    /// <param name="TotalFrames">The clip's length in frames, or null when nothing set it and the engine's default (93) applies.</param>
    /// <param name="Segments">Segments the clip runs as.</param>
    /// <param name="Note">A line for the log when the speech was cut to the engine's limit, else null.</param>
    public sealed record Plan(int? Frames, int? ChainTotalFrames, int? TotalFrames, int Segments, string Note);

    /// <summary>Why a requested length cannot run, or null when it can. <paramref name="requested"/> null or 0 or less means none was asked for.</summary>
    public static string Refusal(int? requested, int width, int height)
    {
        if (requested is not int frames || frames <= 0)
        {
            return null;
        }
        if (!IsOnGrid(frames))
        {
            int below = SnapDown(frames), above = SnapUp(frames);
            string nearest = below >= 1
                ? $"{below} frames ({Seconds(below)}) and {above} frames ({Seconds(above)})"
                : $"{above} frames ({Seconds(above)})";
            return $"LongCat-Video-Avatar makes clips of 1 + a multiple of 4 frames at {Fps} fps, and {frames} frames is not one of them. "
                + $"The nearest lengths are {nearest}.";
        }
        int max = MaxFrames(width, height);
        if (frames > max)
        {
            return $"LongCat-Video-Avatar can make at most {max} frames ({Seconds(max)}) at {width}x{height}, and {frames} frames ({Seconds(frames)}) "
                + $"were asked for. The engine keeps every frame of a chain in memory and limits a chain to {MaxChainFramesAtReferenceSize} frames at "
                + $"{ReferenceWidth}x{ReferenceHeight} (the same pixel count at other sizes). Ask for {max} frames or fewer, or a smaller size.";
        }
        return null;
    }

    /// <summary>The plan for a request. A requested length must pass <see cref="Refusal"/>; with none, the clip covers
    /// <paramref name="speechSeconds"/> of driving speech when that is longer than one segment, up to the engine's limit.</summary>
    /// <exception cref="ArgumentException">The requested length is refused (the message is <see cref="Refusal"/>'s).</exception>
    public static Plan For(int? requested, double? speechSeconds, int width, int height)
    {
        if (Refusal(requested, width, height) is string refusal)
        {
            throw new ArgumentException(refusal, nameof(requested));
        }
        if (requested is int asked && asked > 0)
        {
            return asked <= SegmentFrames
                ? new Plan(asked, null, asked, 1, null)
                : new Plan(null, asked, asked, Segments(asked), null);
        }
        // No length asked for: one segment covers speech up to 3.72 s (the engine's default 93 frames, as the reference generates whole
        // segments); longer speech runs as a chain that ends with it.
        if (speechSeconds is not double seconds || FramesForSeconds(seconds) <= SegmentFrames)
        {
            return new Plan(null, null, null, 1, null);
        }
        int wanted = FramesForSeconds(seconds);
        int max = MaxFrames(width, height);
        string note = null;
        if (wanted > max)
        {
            note = $"LongCat-Video-Avatar: the driving audio lasts {seconds.ToString("0.00", CultureInfo.InvariantCulture)} s, longer than the "
                + $"{max} frames ({Seconds(max)}) the engine makes at {width}x{height}, so the clip stops at {Seconds(max)} and the rest of the "
                + "speech is not used. Use a smaller size to make a longer clip, or a shorter speech clip.";
            wanted = max;
        }
        return wanted <= SegmentFrames
            ? new Plan(wanted, null, wanted, 1, note)
            : new Plan(null, wanted, wanted, Segments(wanted), note);
    }
}
