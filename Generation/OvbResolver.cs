using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>
/// Open Vision Banana (FunAILab): full fine-tunes of FLUX.2 [klein] Base 4B and 9B that answer a task prompt about a photo with a
/// painted image (segmentation, depth, normals). The engine runs them as the <c>open-vision-banana-4b</c> / <c>-9b</c> variants of
/// its <c>flux2</c> recipe. The weights pick the Klein base (hidden size 3072 is Klein 4B, 4096 Klein 9B, read from the safetensors
/// header as the engine's <c>Flux2Variants</c> structure rule reads it), and a signature names the fine-tune of that base, in the
/// engine's order (<c>ModelVariantResolver</c>, HartsyInference#1512):
/// <list type="number">
/// <item>The release's own <c>merge_manifest.json</c> beside the file, whose <c>format</c> is exactly
/// <c>open_visionbanana.diffusers_transformer_merge.v1</c> and whose <c>shards[].name</c> lists the file. Every release checkpoint
/// folder on Hugging Face, <c>final_models/{4B,9B}/zeroshot/checkpoint-.../transformer/</c>, carries one; a plain Klein file beside
/// it is not listed, so it stays Klein.</item>
/// <item>Its name (<c>Flux2Variants.OpenVisionBanana4B.FilenameTokenSets</c> through <c>CheckpointProbe.FileNames</c>): one name
/// must carry both <c>ovb</c> and the base's size as whole tokens. The names are the file's own, the folder of a shard set, and that
/// folder's parent when the parent is a diffusers pipeline folder (it holds <c>model_index.json</c>).</item>
/// </list>
/// Weights that are not Klein 4B or 9B are never OVB. When the header cannot be read, the <c>config.json</c> beside the file, then
/// the size in the name, stand in for it.
/// </summary>
/// <remarks>No SwarmUI or engine types: <c>tests/SwarmUI-HartsyInference.Tests</c> compiles this file alone, so every decision the
/// backend makes about OVB lives here and the backend only reads its parameters into these calls.</remarks>
public static class OvbResolver
{
    /// <summary>The 4B model class. Equal to the engine's variant id, so the class doubles as the engine's variant hint.</summary>
    public const string Class4B = "open-vision-banana-4b";

    /// <summary>The 9B model class, equal to the engine's variant id.</summary>
    public const string Class9B = "open-vision-banana-9b";

    /// <summary>Core's FLUX.2 [klein] 4B compat class. OVB 4B shares it, so Klein 4B LoRAs list as compatible.</summary>
    public const string Klein4BCompat = "flux-2-klein-4b";

    /// <summary>Core's FLUX.2 [klein] 9B compat class, shared by OVB 9B.</summary>
    public const string Klein9BCompat = "flux-2-klein-9b";

    /// <summary>The flag <c>Assets/hartsy-params.js</c> grants OVB models, which shows the task params.</summary>
    public const string FeatureFlag = "hartsy_ovb";

    /// <summary>The release's sampling seed (README quickstart, the engine's <c>OvbPerception.Seed</c>): the CLI's
    /// <c>hartsy vision</c> runs with it, so a SwarmUI run at this seed paints the same picture.</summary>
    public const int ReleaseSeed = 0;

    /// <summary>The release's step count, used when the engine's descriptor for the model is not available.</summary>
    public const int ReleaseSteps = 28;

    /// <summary>The release's CFG scale, used when the engine's descriptor for the model is not available.</summary>
    public const double ReleaseCfg = 3.5;

    /// <summary>The <c>format</c> of the release's <c>merge_manifest.json</c> (<c>Flux2Variants.OpenVisionBananaManifestFormat</c>).</summary>
    public const string ManifestFormat = "open_visionbanana.diffusers_transformer_merge.v1";

    /// <summary>The manifest's file name (<c>CheckpointProbe.MergeManifestFileName</c>).</summary>
    public const string ManifestFileName = "merge_manifest.json";

    /// <summary>The engine's file-name token separators (<c>ModelVariantResolver.Tokenize</c>).</summary>
    private static readonly char[] TokenSeparators = ['-', '_', '.', ' '];

    /// <summary>A shard's name, <c>stem-00001-of-00004</c>: the engine reads such a file as one of a set.</summary>
    private static readonly Regex ShardName = new(@"-(\d+)-of-(\d+)$", RegexOptions.CultureInvariant);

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
    public enum TaskKind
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

    /// <summary>The task a parameter value names; <see cref="TaskKind.Prompt"/> for an unset or unknown value.</summary>
    public static TaskKind TaskOf(string value) => value?.Trim().ToLowerInvariant() switch
    {
        "segment" => TaskKind.Segment,
        "depth" => TaskKind.Depth,
        "normals" or "normal" => TaskKind.Normals,
        _ => TaskKind.Prompt,
    };

    /// <summary>The task's name as the parameter and the metadata spell it.</summary>
    public static string NameOf(TaskKind task) => task.ToString().ToLowerInvariant();

    /// <summary>The model class for <paramref name="path"/>, or null when it is not an Open Vision Banana file.</summary>
    public static string ClassIdOf(string path, Func<string, bool> fileExists = null, Func<string, string> readFile = null,
        Func<string, string> readHeader = null) => ClassIdOf(SizeOf(path, fileExists, readFile, readHeader));

    /// <summary>The model class for a size, or null for <see cref="Size.None"/>.</summary>
    public static string ClassIdOf(Size size) => size switch
    {
        Size.B4 => Class4B,
        Size.B9 => Class9B,
        _ => null,
    };

    /// <summary>The OVB build of a file SwarmUI left without a compat class, or <see cref="Size.None"/>. Stricter than
    /// <see cref="SizeOf"/>: the weights' Klein base must be known, from a readable safetensors header or the <c>config.json</c>
    /// beside the file, and match. A name alone does not route a file nobody could read (a truncated <c>ovb-9b.safetensors</c>
    /// would otherwise run as Klein 9B and fail inside the engine).</summary>
    public static Size UnclassedSize(string path, Func<string, bool> fileExists, Func<string, string> readFile, Func<string, string> readHeader)
    {
        Size size = SizeOf(path, fileExists, readFile, readHeader);
        if (size == Size.None)
        {
            return Size.None;
        }
        Size? weights = WeightsSize(path, readFile, readHeader) ?? ConfigSize(path, readFile);
        return weights == size ? size : Size.None;
    }

    /// <summary><see cref="UnclassedSize"/> answers by file path and stamp, so the per-request checks (memory routing, every spec
    /// build) do not re-read the manifest, index, config and header each time.</summary>
    private static readonly ConcurrentDictionary<string, (string Stamp, Size Size)> UnclassedSizes = new(StringComparer.Ordinal);

    /// <summary>The cached answer for <paramref name="path"/> while <paramref name="stamp"/> (the file's and its folder's length and
    /// times) is unchanged, else <paramref name="compute"/>'s, which is then cached. A null stamp (the file is gone) is not cached.</summary>
    public static Size CachedUnclassedSize(string path, Func<string, string> stamp, Func<Size> compute)
    {
        ArgumentNullException.ThrowIfNull(stamp);
        ArgumentNullException.ThrowIfNull(compute);
        if (string.IsNullOrEmpty(path))
        {
            return Size.None;
        }
        string now = stamp(path);
        if (now is not null && UnclassedSizes.TryGetValue(path, out (string Stamp, Size Size) cached) && cached.Stamp == now)
        {
            return cached.Size;
        }
        Size size = compute();
        if (now is not null)
        {
            UnclassedSizes[path] = (now, size);
        }
        return size;
    }

    /// <summary>The Klein compat class an OVB build shares, or null for <see cref="Size.None"/>. The backend routes an OVB model
    /// that SwarmUI left without a class (its metadata cache keeps the class from the scan before the OVB classes existed, until
    /// the file changes) through this, so it dispatches as the classed shards do.</summary>
    public static string CompatOf(Size size) => size switch
    {
        Size.B4 => Klein4BCompat,
        Size.B9 => Klein9BCompat,
        _ => null,
    };

    /// <summary>The names the engine reads a checkpoint's build from (<c>CheckpointProbe.FileNames</c>): the file's own name; for a
    /// shard, its folder's; and, when that folder sits in a diffusers pipeline folder, the pipeline folder's.
    /// <paramref name="fileExists"/> answers whether the pipeline folder holds <c>model_index.json</c> (null: it does not).</summary>
    public static IReadOnlyList<string> NamesOf(string path, Func<string, bool> fileExists = null)
    {
        if (string.IsNullOrWhiteSpace(path) || !string.Equals(Path.GetExtension(path), ".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            return [];
        }
        // Split on both separators, so a Windows path reads the same on Linux.
        string[] parts = path.Split(['/', '\\'], StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0)
        {
            return [];
        }
        string stem = Path.GetFileNameWithoutExtension(parts[^1]);
        List<string> names = [stem];
        Match shard = ShardName.Match(stem);
        if (parts.Length >= 2 && shard.Success && int.TryParse(shard.Groups[2].Value, NumberStyles.None, CultureInfo.InvariantCulture, out int total) && total > 1)
        {
            names.Add(parts[^2]);
            string pipeline = Path.GetDirectoryName(Path.GetDirectoryName(path));
            if (parts.Length >= 3 && fileExists is not null && !string.IsNullOrEmpty(pipeline)
                && fileExists(Path.Combine(pipeline, "model_index.json")))
            {
                names.Add(parts[^3]);
            }
        }
        return names;
    }

    /// <summary>The build <paramref name="path"/> is by the engine's rule: the Klein base its weights are, narrowed to that base's
    /// OVB build by the release's manifest listing the file, or by one of <see cref="NamesOf"/> holding <c>ovb</c> and the base's size
    /// as whole tokens. A token in the file name and another in its folder do not add up. With neither signature no weights are read.</summary>
    /// <param name="path">The checkpoint file.</param>
    /// <param name="fileExists">Answers whether a file exists (the pipeline folder's <c>model_index.json</c>); null: none does.</param>
    /// <param name="readFile">A small file's text, or null when it is missing or unreadable (the manifest, the shard index and
    /// <c>config.json</c>); null reads nothing.</param>
    /// <param name="readHeader">A safetensors file's JSON header, or null when it cannot be read; null reads none, and the base is then
    /// taken from <c>config.json</c> or the name.</param>
    public static Size SizeOf(string path, Func<string, bool> fileExists = null, Func<string, string> readFile = null,
        Func<string, string> readHeader = null)
    {
        if (string.IsNullOrWhiteSpace(path) || !string.Equals(Path.GetExtension(path), ".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            return Size.None;
        }
        bool manifest = ManifestNames(path, readFile);
        (bool named4B, bool named9B) = NamedSizes(path, fileExists);
        if (!manifest && !named4B && !named9B)
        {
            return Size.None;
        }
        Size? weights = WeightsSize(path, readFile, readHeader) ?? ConfigSize(path, readFile);
        if (weights is Size basis)
        {
            // The weights decide the base; a signature only names that base's OVB build. A name carrying both sizes names the one
            // the weights are, as the engine tries only the matched base's fine-tunes.
            bool namesBasis = basis == Size.B4 ? named4B : basis == Size.B9 && named9B;
            return basis != Size.None && (manifest || namesBasis) ? basis : Size.None;
        }
        // No base known: only an unambiguous name can say which.
        return named4B == named9B ? Size.None : named4B ? Size.B4 : Size.B9;
    }

    /// <summary>Which sizes the names carry with <c>ovb</c>: each of <see cref="NamesOf"/> that holds <c>ovb</c> and <c>4b</c> (or <c>9b</c>)
    /// as whole tokens.</summary>
    private static (bool B4, bool B9) NamedSizes(string path, Func<string, bool> fileExists)
    {
        bool b4 = false, b9 = false;
        foreach (string name in NamesOf(path, fileExists))
        {
            HashSet<string> tokens = new(name.Split(TokenSeparators, StringSplitOptions.RemoveEmptyEntries), StringComparer.OrdinalIgnoreCase);
            if (tokens.Contains("ovb"))
            {
                b4 |= tokens.Contains("4b");
                b9 |= tokens.Contains("9b");
            }
        }
        return (b4, b9);
    }

    /// <summary>The engine's limit on a manifest (<c>CheckpointProbe</c>): anything bigger is not read.</summary>
    private const int MaxManifestChars = 64 * 1024;

    /// <summary>True when the release's manifest beside <paramref name="path"/> has exactly the OVB format and lists the file in its
    /// <c>shards[].name</c> (compared ignoring case, as file names are on Windows).</summary>
    private static bool ManifestNames(string path, Func<string, string> readFile)
    {
        string folder = Path.GetDirectoryName(path);
        string text = readFile is null || string.IsNullOrEmpty(folder) ? null : readFile(Path.Combine(folder, ManifestFileName));
        if (text is null || text.Length > MaxManifestChars)
        {
            return false;
        }
        using JsonDocument document = Parse(text);
        if (document?.RootElement is not { ValueKind: JsonValueKind.Object } root
            || !root.TryGetProperty("format", out JsonElement format) || format.ValueKind != JsonValueKind.String
            || !string.Equals(format.GetString(), ManifestFormat, StringComparison.Ordinal)
            || !root.TryGetProperty("shards", out JsonElement shards) || shards.ValueKind != JsonValueKind.Array)
        {
            return false;
        }
        string file = Path.GetFileName(path);
        return shards.EnumerateArray().Any(shard => shard.ValueKind == JsonValueKind.Object && shard.TryGetProperty("name", out JsonElement name)
            && name.ValueKind == JsonValueKind.String && string.Equals(name.GetString(), file, StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>The tensors whose first dimension is the FLUX.2 hidden size (<c>Flux2Variants.HiddenSizeTensors</c>).</summary>
    private static readonly string[] HiddenSizeTensors = ["img_in.weight", "x_embedder.weight", "patch_embed.proj.weight"];

    /// <summary>The Klein base the weights are, from the hidden size in the safetensors header of the shard holding a hidden-size
    /// tensor: found through the shard index beside the file when that index lists the file (it is one of the set), else the file
    /// itself. <see cref="Size.B4"/> for 3072, <see cref="Size.B9"/> for 4096, <see cref="Size.None"/> for any other, null when no
    /// header could be read.</summary>
    private static Size? WeightsSize(string path, Func<string, string> readFile, Func<string, string> readHeader)
    {
        if (readHeader is null)
        {
            return null;
        }
        string folder = Path.GetDirectoryName(path) ?? "";
        string shard = path;
        string index = readFile?.Invoke(Path.Combine(folder, "diffusion_pytorch_model.safetensors.index.json"));
        using (JsonDocument document = Parse(index))
        {
            string file = Path.GetFileName(path);
            if (document?.RootElement is { ValueKind: JsonValueKind.Object } root
                && root.TryGetProperty("weight_map", out JsonElement map) && map.ValueKind == JsonValueKind.Object
                && map.EnumerateObject().Any(entry => entry.Value.ValueKind == JsonValueKind.String
                    && string.Equals(entry.Value.GetString(), file, StringComparison.OrdinalIgnoreCase)))
            {
                foreach (JsonProperty entry in map.EnumerateObject())
                {
                    if (HiddenSizeTensors.Any(t => IsTensor(entry.Name, t)) && entry.Value.ValueKind == JsonValueKind.String)
                    {
                        shard = Path.Combine(folder, entry.Value.GetString());
                        break;
                    }
                }
            }
        }
        using JsonDocument header = Parse(readHeader(shard));
        if (header?.RootElement is not { ValueKind: JsonValueKind.Object } tensors)
        {
            return null;
        }
        foreach (JsonProperty tensor in tensors.EnumerateObject())
        {
            if (HiddenSizeTensors.Any(t => IsTensor(tensor.Name, t)) && tensor.Value.ValueKind == JsonValueKind.Object
                && tensor.Value.TryGetProperty("shape", out JsonElement shape) && shape.ValueKind == JsonValueKind.Array
                && shape.GetArrayLength() > 0 && shape[0].TryGetInt64(out long hidden))
            {
                return SizeOfHidden(hidden);
            }
        }
        return Size.None;
    }

    /// <summary>The base the <c>config.json</c> beside the file declares (attention heads x head dim), or null when there is none.</summary>
    private static Size? ConfigSize(string path, Func<string, string> readFile)
    {
        string folder = Path.GetDirectoryName(path);
        string config = readFile is null || string.IsNullOrEmpty(folder) ? null : readFile(Path.Combine(folder, "config.json"));
        long? heads = JsonNumber(config, "num_attention_heads"), headDim = JsonNumber(config, "attention_head_dim");
        return heads * headDim is long hidden ? SizeOfHidden(hidden) : null;
    }

    private static Size SizeOfHidden(long hidden) => hidden switch
    {
        3072 => Size.B4,
        4096 => Size.B9,
        _ => Size.None,
    };

    /// <summary>True when <paramref name="key"/> is <paramref name="tensor"/>, bare or under a prefix (<c>model.diffusion_model.</c>).</summary>
    private static bool IsTensor(string key, string tensor) =>
        string.Equals(key, tensor, StringComparison.Ordinal) || key.EndsWith("." + tensor, StringComparison.Ordinal);

    /// <summary>A top-level string field of a JSON object, or null when the text is missing, malformed or has no such string.</summary>
    private static string JsonString(string json, string field)
    {
        using JsonDocument document = Parse(json);
        return document?.RootElement.ValueKind == JsonValueKind.Object && document.RootElement.TryGetProperty(field, out JsonElement value)
            && value.ValueKind == JsonValueKind.String ? value.GetString() : null;
    }

    /// <summary>A top-level whole-number field of a JSON object, or null.</summary>
    private static long? JsonNumber(string json, string field)
    {
        using JsonDocument document = Parse(json);
        return document?.RootElement.ValueKind == JsonValueKind.Object && document.RootElement.TryGetProperty(field, out JsonElement value)
            && value.ValueKind == JsonValueKind.Number && value.TryGetInt64(out long number) ? number : null;
    }

    private static JsonDocument Parse(string json)
    {
        if (string.IsNullOrWhiteSpace(json))
        {
            return null;
        }
        try
        {
            // File.ReadAllText drops a UTF-8 byte-order mark, but a caller's text may still carry one.
            return JsonDocument.Parse(json.TrimStart('\uFEFF'));
        }
        catch (JsonException)
        {
            return null;
        }
    }

    /// <summary>The OVB build a SwarmUI model is, or <see cref="Size.None"/>: its class when it is an OVB class, else its file
    /// name when core gave it the matching Klein class (a single-file conversion) or no class at all. This is the one rule the
    /// backend, the variant hint and the gen page's task params all follow.</summary>
    /// <param name="classId">The model's class id, or null.</param>
    /// <param name="compatId">The model's compat class id, or null.</param>
    /// <param name="path">The model's file.</param>
    /// <param name="fileExists">Answers whether a file exists, for the pipeline folder's <c>model_index.json</c>.</param>
    /// <param name="readFile">A small file's text, for the release's manifest, the shard index and <c>config.json</c>.</param>
    /// <param name="readHeader">A safetensors file's JSON header, for the weights' hidden size.</param>
    public static Size ModelSize(string classId, string compatId, string path, Func<string, bool> fileExists = null,
        Func<string, string> readFile = null, Func<string, string> readHeader = null)
    {
        if (string.Equals(classId, Class4B, StringComparison.OrdinalIgnoreCase))
        {
            return Size.B4;
        }
        if (string.Equals(classId, Class9B, StringComparison.OrdinalIgnoreCase))
        {
            return Size.B9;
        }
        // Runs on every spec build for every family: no file is read for another family's model.
        if (compatId is not (null or Klein4BCompat or Klein9BCompat))
        {
            return Size.None;
        }
        Size named = SizeOf(path, fileExists, readFile, readHeader);
        return compatId switch
        {
            null => named,
            Klein4BCompat when named == Size.B4 => Size.B4,
            Klein9BCompat when named == Size.B9 => Size.B9,
            _ => Size.None,
        };
    }

    /// <summary>The Init Image Mode an OVB request runs with: <c>auto</c> becomes <c>reference</c>, since the photo is the
    /// model's reference (the engine's edit pipeline reads the init image only in Reference mode). Any other value is kept, so
    /// the feature check refuses an explicit <c>denoise</c> with the mode the user picked.</summary>
    public static string InitImageMode(bool ovb, string mode) =>
        ovb && string.Equals(mode, "auto", StringComparison.OrdinalIgnoreCase) ? "reference" : mode;

    /// <summary>The classes a segmentation prompt names: comma-separated, trimmed, empty entries dropped. The engine's vision
    /// route splits <c>hartsy vision --mode segment -p</c> the same way.</summary>
    public static IReadOnlyList<string> SegmentClasses(string prompt) =>
        (prompt ?? "").Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);

    /// <summary>What each output image of a task is, in order, for the image metadata: the painted map, then (segment with masks on)
    /// one mask per class.</summary>
    public static IReadOnlyList<string> OutputLabels(TaskKind task, string prompt, bool classMasks)
    {
        List<string> labels = [$"painted {NameOf(task)}"];
        if (task == TaskKind.Segment && classMasks)
        {
            labels.AddRange(SegmentClasses(prompt).Select(name => $"mask: {name}"));
        }
        return labels;
    }

    /// <summary>What a request carries that decides whether OVB can run it.</summary>
    /// <param name="Task">The task the request asks for.</param>
    /// <param name="Prompt">The prompt as typed.</param>
    /// <param name="NegativePrompt">The negative prompt as typed.</param>
    /// <param name="HasInitImage">Whether an Init Image is set.</param>
    /// <param name="PromptImages">How many prompt images are attached.</param>
    /// <param name="SeamlessTiling">Whether Seamless Tileable asks for tiling.</param>
    /// <param name="SkippedPasses">The finishing passes the request turns on that a task run does not apply (Remove Background,
    /// a refiner-less Refiner Upscale, the restore model, SeedVR), by their names on the gen page.</param>
    public sealed record Request(TaskKind Task, string Prompt, string NegativePrompt, bool HasInitImage, int PromptImages,
        bool SeamlessTiling = false, IReadOnlyList<string> SkippedPasses = null);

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
        if (request.SeamlessTiling)
        {
            refusals.Add("Open Vision Banana paints an answer registered to the photo; it has no seamless tiling. Turn off Seamless Tileable.");
        }
        if (request.Task == TaskKind.Prompt)
        {
            if (string.IsNullOrWhiteSpace(request.Prompt))
            {
                refusals.Add("Open Vision Banana needs a task prompt. Type one of the release's task prompts, or pick a task in 'OVB Task'.");
            }
            return refusals;
        }
        string task = NameOf(request.Task);
        if (!request.HasInitImage)
        {
            refusals.Add($"The OVB '{task}' task reads a photo: set it as the Init Image.");
        }
        if (request.PromptImages > 0)
        {
            refusals.Add($"The OVB '{task}' task reads only the Init Image. Remove the prompt images.");
        }
        if (request.Task == TaskKind.Segment && SegmentClasses(request.Prompt).Count == 0)
        {
            refusals.Add("The OVB 'segment' task needs the classes to find in the prompt, comma-separated, e.g. 'person,car,bus,bicycle,dog'.");
        }
        if (request.SkippedPasses is { Count: > 0 } skipped)
        {
            refusals.Add($"The OVB '{task}' task returns the painted answer at the photo's size and does not run {string.Join(", ", skipped)}. "
                + (skipped.Count == 1 ? "Turn it off, or use OVB Task 'prompt' to run it." : "Turn them off, or use OVB Task 'prompt' to run them."));
        }
        return refusals;
    }

    /// <summary>Whether a Seamless Tileable value asks for tiling: anything but empty or <c>false</c> (<c>true</c>, <c>X-Only</c>, ...).</summary>
    public static bool SeamlessRequested(string value) =>
        !string.IsNullOrWhiteSpace(value) && !string.Equals(value.Trim(), "false", StringComparison.OrdinalIgnoreCase);

    /// <summary>The gen-page names of the finishing passes a request turns on that a task run does not apply: Remove Background, a
    /// Refiner Upscale other than 1 with no refiner model (a pixel-space enlargement), a restore model, and SeedVR.</summary>
    public static IReadOnlyList<string> SkippedPasses(bool removeBackground, bool hasRefinerModel, double? refinerUpscale, string restoreModel,
        bool seedVr, string removeBackgroundName = "Remove Background", string refinerUpscaleName = "Refiner Upscale",
        string restoreModelName = "Restore Model")
    {
        List<string> passes = [];
        if (removeBackground)
        {
            passes.Add(removeBackgroundName);
        }
        if (!hasRefinerModel && refinerUpscale is double upscale && Math.Abs(upscale - 1.0) > 1e-6)
        {
            passes.Add(refinerUpscaleName);
        }
        if (!string.IsNullOrWhiteSpace(restoreModel))
        {
            passes.Add(restoreModelName);
        }
        if (seedVr)
        {
            passes.Add("SeedVR");
        }
        return passes;
    }

    /// <summary>One steps or CFG parameter of a request beside SwarmUI's default for it.</summary>
    /// <param name="Name">The parameter's name on the gen page.</param>
    /// <param name="Requested">The request's value, or null when unset.</param>
    /// <param name="SwarmDefault">SwarmUI's default for the parameter, or null when it declares no number.</param>
    /// <param name="ModelDefault">The engine descriptor's default for this model.</param>
    public sealed record Setting(string Name, double? Requested, double? SwarmDefault, double ModelDefault);

    /// <summary>The value to send for <paramref name="setting"/>: the model's default where the request is unset or still at
    /// SwarmUI's generic default (which says nothing about this model), else the request's own value. SwarmUI sends its default
    /// whether or not the user typed it, so a deliberate 20 steps or CFG 7 is replaced too.</summary>
    public static double Effective(Setting setting)
    {
        ArgumentNullException.ThrowIfNull(setting);
        return setting.Requested is double value && !Same(value, setting.SwarmDefault) ? value : setting.ModelDefault;
    }

    /// <summary>The steps and CFG an OVB request runs with, and the log note naming the SwarmUI defaults replaced (null when none).</summary>
    public sealed record Schedule(int Steps, double Cfg, string Note);

    /// <summary>The steps and CFG to run: the model's defaults where the request is unset or at SwarmUI's defaults, else the
    /// request's. A null model default (the engine's descriptor is unavailable) falls back to the release's 28 / 3.5.</summary>
    public static Schedule ScheduleFor(double? requestedSteps, double? requestedCfg, double? swarmSteps, double? swarmCfg,
        double? modelSteps, double? modelCfg, string stepsName = "Steps", string cfgName = "CFG Scale")
    {
        Setting steps = new(stepsName, requestedSteps, swarmSteps, modelSteps ?? ReleaseSteps);
        Setting cfg = new(cfgName, requestedCfg, swarmCfg, modelCfg ?? ReleaseCfg);
        return new((int)Math.Round(Effective(steps)), Effective(cfg), ReplacedDefaultsNote([steps, cfg]));
    }

    /// <summary>Applies <see cref="ScheduleFor"/> to a request: logs the note when SwarmUI defaults are replaced, and writes the
    /// steps and CFG that run back through <paramref name="setSteps"/> and <paramref name="setCfg"/>, so the saved metadata shows them
    /// and a second call finds them already set (and logs nothing).</summary>
    public static Schedule ApplySchedule(double? requestedSteps, double? requestedCfg, double? swarmSteps, double? swarmCfg,
        double? modelSteps, double? modelCfg, Action<int> setSteps, Action<double> setCfg, Action<string> log,
        string stepsName = "Steps", string cfgName = "CFG Scale")
    {
        ArgumentNullException.ThrowIfNull(setSteps);
        ArgumentNullException.ThrowIfNull(setCfg);
        ArgumentNullException.ThrowIfNull(log);
        Schedule schedule = ScheduleFor(requestedSteps, requestedCfg, swarmSteps, swarmCfg, modelSteps, modelCfg, stepsName, cfgName);
        if (schedule.Note is not null)
        {
            log(schedule.Note);
        }
        setSteps(schedule.Steps);
        setCfg(schedule.Cfg);
        return schedule;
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

    /// <summary>A non-negative SwarmUI seed in the engine's 32-bit range: the same number within range, folded into range above it.
    /// Both the task path and the prompt path use it, so one seed paints one picture either way.</summary>
    public static long FoldSeed(long seed) => seed <= int.MaxValue ? seed : seed % int.MaxValue;

    /// <summary>The 32-bit seed a task run uses for a SwarmUI seed: <see cref="FoldSeed"/>, and <paramref name="random"/>'s for a
    /// negative (random) seed.</summary>
    public static int EngineSeed(long seed, Func<int> random)
    {
        ArgumentNullException.ThrowIfNull(random);
        return seed < 0 ? random() : (int)FoldSeed(seed);
    }
}
