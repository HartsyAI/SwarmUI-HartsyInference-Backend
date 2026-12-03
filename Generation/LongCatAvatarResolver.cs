using System;
using System.Collections.Generic;
using System.IO;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>
/// LongCat-Video-Avatar 1.5 and 1.6 (speech and image to video). The model is matched and resolved from its path alone: the DiT
/// shards sit in a folder named <c>base_model</c> (BF16) or <c>base_model_int8</c> (INT8), inside a checkpoint folder whose name
/// contains "avatar". Core SwarmUI may class these shards as Wan, and the release is a folder rather than one file, so the match is
/// by folder and the engine is handed the DiT folder.
/// </summary>
/// <remarks>
/// Both releases ship both folders, and their tensors and configs are alike, so the version is read from the LoRA layout beside them:
/// <c>loraA/lora.safetensors</c> and <c>loraB/lora.safetensors</c> are 1.6, <c>lora/dmd_lora.safetensors</c> is 1.5. The folder picks
/// INT8 or BF16. Each pair is one of the engine's four catalog rows (<c>LongCatAvatarVariants.RowIds</c>).
/// This file has no SwarmUI or engine types on purpose: <c>tests/SwarmUI-HartsyInference.Tests</c> compiles it alone, so the
/// resolver is tested without a SwarmUI build. The engine's own rules are in <c>LongCatRecipeSupport</c> and
/// <c>LongCatAvatarRecipe</c>.
/// </remarks>
public static class LongCatAvatarResolver
{
    /// <summary>The compat class core-side registration uses for LongCat avatar DiT shards.</summary>
    public const string CompatClassId = "longcat-avatar-video";

    /// <summary>The engine family id for 1.5 BF16 (base folder and DMD LoRA).</summary>
    public const string Family15 = "longcat-avatar";

    /// <summary>The engine family id for 1.5 INT8 (INT8 folder and DMD LoRA).</summary>
    public const string Family15Int8 = "longcat-avatar-int8";

    /// <summary>The engine family id for 1.6 INT8 (INT8 folder, loraA and loraB mixed per step).</summary>
    public const string Family16 = "longcat-avatar-1.6";

    /// <summary>The engine family id for 1.6 BF16 (base folder, loraA and loraB mixed per step).</summary>
    public const string Family16Bf16 = "longcat-avatar-1.6-bf16";

    /// <summary>The engine's output frame rate (<c>LongCatAvatarRecipe.OutputFps</c>). The request's FPS is overridden to this.</summary>
    public const int OutputFps = 25;

    /// <summary>The engine's segment length (<c>LongCatAvatarRecipe.SegmentFrames</c>); frames are 1 + 4k up to this.</summary>
    public const int SegmentFrames = 93;

    private const string FolderBf16 = "base_model";
    private const string FolderInt8 = "base_model_int8";

    /// <summary>True when <paramref name="path"/> is a LongCat avatar DiT shard: a .safetensors file whose own folder is
    /// <c>base_model</c> or <c>base_model_int8</c>, inside a folder whose name contains "avatar". Only the file's own folder and the
    /// one above it are looked at; a deeper folder named "avatar" does not count.</summary>
    public static bool IsAvatarDitFile(string path)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return false;
        }
        if (!string.Equals(Path.GetExtension(path), ".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }
        string ditFolder = Path.GetDirectoryName(path);
        if (string.IsNullOrEmpty(ditFolder))
        {
            return false;
        }
        string folderName = Path.GetFileName(ditFolder);
        if (!string.Equals(folderName, FolderBf16, StringComparison.OrdinalIgnoreCase)
            && !string.Equals(folderName, FolderInt8, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }
        string checkpointRoot = Path.GetDirectoryName(ditFolder);
        return !string.IsNullOrEmpty(checkpointRoot)
            && Path.GetFileName(checkpointRoot).Contains("avatar", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>What a LongCat avatar model file resolves to.</summary>
    /// <param name="FamilyId">The engine family: <see cref="Family15"/>, <see cref="Family15Int8"/>, <see cref="Family16"/> or
    /// <see cref="Family16Bf16"/>.</param>
    /// <param name="DitFolder">The folder holding the DiT shards. This is the path handed to the engine as the model's local path.</param>
    /// <param name="CheckpointRoot">The folder beside the DiT folder, where the LoRA folders live.</param>
    /// <param name="MissingFiles">Required files that are not there (empty when the checkpoint is complete).</param>
    public sealed record Resolution(string FamilyId, string DitFolder, string CheckpointRoot, IReadOnlyList<string> MissingFiles);

    /// <summary>Resolves a LongCat avatar DiT shard to its family, DiT folder and required files.</summary>
    /// <param name="modelFile">A DiT shard path, as <see cref="IsAvatarDitFile"/> accepts it.</param>
    /// <param name="fileExists">Tests whether a file exists. Injected so the tests need no disk layout.</param>
    /// <exception cref="ArgumentException">The path is not a LongCat avatar DiT shard.</exception>
    /// <exception cref="InvalidOperationException">The checkpoint folder holds both LoRA layouts, so the version cannot be told.</exception>
    /// <remarks>With neither layout present, an INT8 folder is taken as 1.6 and a BF16 folder as 1.5 (the releases' own defaults), and the
    /// missing LoRA files are named.</remarks>
    public static Resolution Resolve(string modelFile, Func<string, bool> fileExists)
    {
        if (!IsAvatarDitFile(modelFile))
        {
            throw new ArgumentException($"Not a LongCat-Video-Avatar DiT shard: '{modelFile}'.", nameof(modelFile));
        }
        ArgumentNullException.ThrowIfNull(fileExists);
        string ditFolder = Path.GetDirectoryName(modelFile);
        string root = Path.GetDirectoryName(ditFolder);
        bool isInt8 = string.Equals(Path.GetFileName(ditFolder), FolderInt8, StringComparison.OrdinalIgnoreCase);
        string loraA = Path.Combine(root, "loraA", "lora.safetensors");
        string loraB = Path.Combine(root, "loraB", "lora.safetensors");
        string dmd = Path.Combine(root, "lora", "dmd_lora.safetensors");
        bool has16Layout = fileExists(loraA) || fileExists(loraB);
        bool has15Layout = fileExists(dmd);

        if (has16Layout && has15Layout)
        {
            throw new InvalidOperationException(
                $"LongCat-Video-Avatar: '{root}' holds both the 1.6 LoRAs (loraA, loraB) and the 1.5 one (lora/dmd_lora.safetensors), so its version cannot be told. Keep one release per folder.");
        }

        bool is16 = has16Layout || (!has15Layout && isInt8);
        List<string> missing = [];
        if (is16)
        {
            if (!fileExists(loraA)) missing.Add(loraA);
            if (!fileExists(loraB)) missing.Add(loraB);
        }
        else if (!has15Layout)
        {
            // The engine runs the base at 8 steps only with the distillation LoRA; without it the request is refused.
            missing.Add(dmd);
        }
        string family = is16 ? (isInt8 ? Family16 : Family16Bf16) : (isInt8 ? Family15Int8 : Family15);
        return new Resolution(family, ditFolder, root, missing);
    }

    /// <summary>True for the two 1.6 families.</summary>
    public static bool IsOnePointSix(string familyId) => familyId == Family16 || familyId == Family16Bf16;

    /// <summary>The refusal to show for an incomplete checkpoint, or null when every required file is there.</summary>
    public static string RefusalFor(Resolution resolution)
    {
        ArgumentNullException.ThrowIfNull(resolution);
        if (resolution.MissingFiles.Count == 0)
        {
            return null;
        }
        string name = IsOnePointSix(resolution.FamilyId) ? "1.6" : "1.5";
        return $"LongCat-Video-Avatar {name} needs these files, which are missing: {string.Join(", ", resolution.MissingFiles)}.";
    }
}
