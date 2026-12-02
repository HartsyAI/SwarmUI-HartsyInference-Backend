using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>
/// Open Vision Banana (FunAILab): full fine-tunes of FLUX.2 [klein] Base 4B and 9B that answer a task prompt about a photo with a
/// painted image (segmentation, depth, normals). The engine runs them as the <c>open-vision-banana-4b</c> / <c>-9b</c> variants of
/// its <c>flux2</c> recipe. No tensor tells them from their Klein base, and the release is a diffusers shard folder whose keys core
/// does not classify, so a checkpoint is matched by name: a .safetensors file whose own name, or whose folder's name, carries
/// <c>ovb</c> (or <c>open-vision-banana</c>) and the size. A shard inside a diffusers <c>transformer</c> folder is named by the
/// folder above it, as the release's 9B layout is (<c>OVB-9B-zeroshot/transformer/…</c>).
/// </summary>
/// <remarks>No SwarmUI or engine types: <c>tests/SwarmUI-HartsyInference.Tests</c> compiles this file alone.</remarks>
public static class OvbResolver
{
    /// <summary>The compat class both sizes share.</summary>
    public const string CompatClassId = "open-vision-banana";

    /// <summary>The 4B model class. Equal to the engine's variant id, so the class doubles as the engine's variant hint.</summary>
    public const string Class4B = "open-vision-banana-4b";

    /// <summary>The 9B model class, equal to the engine's variant id.</summary>
    public const string Class9B = "open-vision-banana-9b";

    /// <summary>The flag <c>Assets/hartsy-params.js</c> grants OVB models, which shows the task params.</summary>
    public const string FeatureFlag = "hartsy_ovb";

    /// <summary>The release's sampling seed (README quickstart, the engine's <c>OvbPerception.Seed</c>): the CLI's
    /// <c>hartsy vision</c> runs with it, so a SwarmUI run at this seed paints the same picture.</summary>
    public const int ReleaseSeed = 0;

    private static readonly char[] TokenSeparators = ['-', '_', '.', ' '];

    /// <summary>Which Open Vision Banana build a file is.</summary>
    public enum Size
    {
        /// <summary>Not an Open Vision Banana file.</summary>
        None,
        /// <summary>The FLUX.2 [klein] Base 4B fine-tune.</summary>
        B4,
        /// <summary>The FLUX.2 [klein] Base 9B fine-tune.</summary>
        B9,
    }

    /// <summary>What a request asks the model to do.</summary>
    public enum Task
    {
        /// <summary>The prompt reaches the model verbatim: it must be one of the release's task prompts.</summary>
        Prompt,
        /// <summary>Semantic segmentation: the prompt is the class list, comma-separated.</summary>
        Segment,
        /// <summary>Relative inverse depth.</summary>
        Depth,
        /// <summary>Camera-space surface normals.</summary>
        Normals,
    }

    /// <summary>The task parameter's values, in the order the gen page lists them. The first is the default.</summary>
    public static IReadOnlyList<string> TaskValues { get; } = ["prompt", "segment", "depth", "normals"];

    /// <summary>The task a parameter value names; <see cref="Task.Prompt"/> for an unset or unknown value.</summary>
    public static Task TaskOf(string value) => value?.Trim().ToLowerInvariant() switch
    {
        "segment" => Task.Segment,
        "depth" => Task.Depth,
        "normals" or "normal" => Task.Normals,
        _ => Task.Prompt,
    };

    /// <summary>True when <paramref name="compatClass"/> is the Open Vision Banana compat class.</summary>
    public static bool IsCompat(string compatClass) => string.Equals(compatClass, CompatClassId, StringComparison.OrdinalIgnoreCase);

    /// <summary>True when <paramref name="path"/> is an Open Vision Banana checkpoint file by its name or folder.</summary>
    public static bool IsOvbFile(string path) => SizeOf(path) != Size.None;

    /// <summary>The model class for <paramref name="path"/>, or null when it is not an Open Vision Banana file.</summary>
    public static string ClassIdOf(string path) => SizeOf(path) switch
    {
        Size.B4 => Class4B,
        Size.B9 => Class9B,
        _ => null,
    };

    /// <summary>The build <paramref name="path"/> is, read from the file name and its folder (and the folder above a diffusers
    /// <c>transformer</c> folder). A name that says OVB but not the size is sized from the <c>config.json</c> beside the file,
    /// read through <paramref name="readFile"/> (null reads nothing): 5 double-stream layers are the 4B, 8 the 9B.</summary>
    public static Size SizeOf(string path, Func<string, string> readFile = null)
    {
        if (string.IsNullOrWhiteSpace(path) || !string.Equals(Path.GetExtension(path), ".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            return Size.None;
        }
        // Split on both separators, so a Windows path reads the same on Linux.
        string[] parts = path.Split(['/', '\\'], StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0)
        {
            return Size.None;
        }
        List<string> names = [Path.GetFileNameWithoutExtension(parts[^1])];
        if (parts.Length >= 2)
        {
            names.Add(parts[^2]);
            if (parts.Length >= 3 && string.Equals(parts[^2], "transformer", StringComparison.OrdinalIgnoreCase))
            {
                names.Add(parts[^3]);
            }
        }
        bool ovb = false, b4 = false, b9 = false;
        foreach (string name in names)
        {
            string[] tokens = name.ToLowerInvariant().Split(TokenSeparators, StringSplitOptions.RemoveEmptyEntries);
            ovb |= tokens.Contains("ovb") || tokens.Contains("openvisionbanana") || ContainsRun(tokens, "open", "vision", "banana");
            b4 |= tokens.Contains("4b");
            b9 |= tokens.Contains("9b");
        }
        if (!ovb || (b4 && b9))
        {
            return Size.None;
        }
        if (b4 || b9)
        {
            return b4 ? Size.B4 : Size.B9;
        }
        return SizeFromConfig(path, readFile);
    }

    /// <summary>The size a diffusers <c>config.json</c> beside the file declares, or <see cref="Size.None"/> when it declares neither.</summary>
    private static Size SizeFromConfig(string path, Func<string, string> readFile)
    {
        if (readFile is null)
        {
            return Size.None;
        }
        string folder = Path.GetDirectoryName(path);
        string text = folder is null ? null : readFile(Path.Combine(folder, "config.json"));
        if (string.IsNullOrEmpty(text) || !text.Contains("Flux2Transformer2DModel", StringComparison.Ordinal))
        {
            return Size.None;
        }
        int? layers = IntField(text, "num_layers");
        return layers switch
        {
            5 => Size.B4,
            8 => Size.B9,
            _ => Size.None,
        };
    }

    /// <summary>A whole-number JSON field read without a JSON library (this file has no dependencies), or null.</summary>
    private static int? IntField(string json, string field)
    {
        int at = json.IndexOf($"\"{field}\"", StringComparison.Ordinal);
        if (at < 0)
        {
            return null;
        }
        int colon = json.IndexOf(':', at);
        if (colon < 0)
        {
            return null;
        }
        int start = colon + 1;
        while (start < json.Length && char.IsWhiteSpace(json[start]))
        {
            start++;
        }
        int end = start;
        while (end < json.Length && char.IsDigit(json[end]))
        {
            end++;
        }
        return end > start && int.TryParse(json[start..end], NumberStyles.None, CultureInfo.InvariantCulture, out int value) ? value : null;
    }

    private static bool ContainsRun(string[] tokens, params string[] run)
    {
        for (int i = 0; i + run.Length <= tokens.Length; i++)
        {
            if (run.Select((token, j) => tokens[i + j] == token).All(match => match))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>The classes a segmentation prompt names: comma-separated, trimmed, empty entries dropped. The engine's vision
    /// route splits <c>hartsy vision --mode segment -p</c> the same way.</summary>
    public static IReadOnlyList<string> SegmentClasses(string prompt) =>
        (prompt ?? "").Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);

    /// <summary>What a request carries that decides whether OVB can run it.</summary>
    /// <param name="Task">The task the request asks for.</param>
    /// <param name="Prompt">The prompt as typed.</param>
    /// <param name="NegativePrompt">The negative prompt as typed.</param>
    /// <param name="HasInitImage">Whether an Init Image is set.</param>
    /// <param name="PromptImages">How many prompt images are attached.</param>
    public sealed record Request(Task Task, string Prompt, string NegativePrompt, bool HasInitImage, int PromptImages);

    /// <summary>Why OVB cannot run <paramref name="request"/>, one sentence per problem; empty when it can. Generic refusals
    /// (masks, ControlNet, a denoise Init Image Mode) come from the engine's feature list, and class names or counts the legend
    /// cannot carry from the engine's prompt builder, not from here.</summary>
    public static IReadOnlyList<string> Refusals(Request request)
    {
        ArgumentNullException.ThrowIfNull(request);
        List<string> refusals = [];
        if (!string.IsNullOrWhiteSpace(request.NegativePrompt))
        {
            refusals.Add("Open Vision Banana guides against the empty prompt, as it was trained; it has no negative prompt. Clear the Negative Prompt.");
        }
        if (request.Task == Task.Prompt)
        {
            if (string.IsNullOrWhiteSpace(request.Prompt))
            {
                refusals.Add("Open Vision Banana needs a task prompt. Type one of the release's task prompts, or pick a task in 'OVB Task'.");
            }
            return refusals;
        }
        string task = request.Task.ToString().ToLowerInvariant();
        if (!request.HasInitImage)
        {
            refusals.Add($"The OVB '{task}' task reads a photo: set it as the Init Image.");
        }
        if (request.PromptImages > 0)
        {
            refusals.Add($"The OVB '{task}' task reads only the Init Image. Remove the prompt images.");
        }
        if (request.Task == Task.Segment && SegmentClasses(request.Prompt).Count == 0)
        {
            refusals.Add("The OVB 'segment' task needs the classes to find in the prompt, comma-separated, e.g. 'person,car,bus,bicycle,dog'.");
        }
        return refusals;
    }

    /// <summary>One steps or CFG parameter of a request beside SwarmUI's default for it.</summary>
    /// <param name="Name">The parameter's name on the gen page.</param>
    /// <param name="Requested">The request's value, or null when unset.</param>
    /// <param name="SwarmDefault">SwarmUI's default for the parameter, or null when it declares no number.</param>
    /// <param name="ModelDefault">The engine descriptor's default for this model.</param>
    public sealed record Setting(string Name, double? Requested, double? SwarmDefault, double ModelDefault);

    /// <summary>The value to send for <paramref name="setting"/>: the model's default where the request is unset or still at
    /// SwarmUI's generic default (which says nothing about this model), else the request's own value.</summary>
    public static double Effective(Setting setting)
    {
        ArgumentNullException.ThrowIfNull(setting);
        return setting.Requested is double value && !Same(value, setting.SwarmDefault) ? value : setting.ModelDefault;
    }

    /// <summary>A log line naming each SwarmUI default replaced by the model's, or null when none was.</summary>
    public static string ReplacedDefaultsNote(IEnumerable<Setting> settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        List<string> replaced = [.. settings
            .Where(s => s.Requested is double value && Same(value, s.SwarmDefault) && !Same(value, s.ModelDefault))
            .Select(s => FormattableString.Invariant($"{s.Name} {s.Requested} -> {s.ModelDefault}"))];
        return replaced.Count == 0
            ? null
            : "Open Vision Banana runs at its release settings, replacing SwarmUI's defaults: " + string.Join(", ", replaced)
                + ". Set another value to override.";
    }

    private static bool Same(double value, double? other) => other is double number && Math.Abs(value - number) <= 1e-6;

    /// <summary>The 32-bit seed a task run uses for a SwarmUI seed: the same number within range, folded into range above it,
    /// and <paramref name="random"/>'s for a negative (random) seed.</summary>
    public static int EngineSeed(long seed, Func<int> random)
    {
        ArgumentNullException.ThrowIfNull(random);
        return seed < 0 ? random() : seed <= int.MaxValue ? (int)seed : (int)(seed % int.MaxValue);
    }
}
