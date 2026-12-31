using System;
using System.IO;
using System.Linq;
using FreneticUtilities.FreneticExtensions;
using Newtonsoft.Json.Linq;
using SwarmUI.Text2Image;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>SwarmUI <see cref="T2IModelClass"/> and <see cref="T2IModelCompatClass"/> registrations for architectures core does not classify itself, so checkpoints land in the right compat class. The engine has no concept of a Swarm model class, so the registrations live here.
/// <para>Called once from <c>HartsyInference.OnPreInit</c>, before model folders are scanned.</para></summary>
public static class ModelClassRegistrations
{
    /// <summary>ACE-Step v1 model class ID (v1 checkpoints share core's <c>ace-step-1_5</c> compat class).</summary>
    public const string AceStepV1ClassId = "ace-step-v1";

    /// <summary>Lance image compat class ID.</summary>
    public const string LanceCompatClassId = "lance";

    /// <summary>Lance video compat class ID.</summary>
    public const string LanceVideoCompatClassId = "lance-video";

    /// <summary>LongCat-Video-Avatar 1.5 and 1.6 compat class (speech and image to video). Matched by path, see <see cref="LongCatAvatarResolver"/>.</summary>
    public const string LongCatAvatarCompatClassId = LongCatAvatarResolver.CompatClassId;

    /// <summary>Base LongCat-Video (text and image to video) compat class. Matched by path, see <see cref="LongCatVideoResolver"/>.</summary>
    public const string LongCatVideoCompatClassId = LongCatVideoResolver.CompatClassId;
    /// <summary>FastFrames (Apple, frame-wise causal Wan) text-to-video compat class ID.</summary>
    public const string FastFramesVideoCompatClassId = FastFramesGenerator.CompatClassId;

    /// <summary>MovieRoll (distilled text to video) compat and model class ID. Matched by path, see <see cref="MovieRollResolver"/>.</summary>
    public const string MovieRollCompatClassId = MovieRollResolver.CompatClassId;

    /// <summary>Lance text-to-image model class ID.</summary>
    public const string LanceT2IClassId = "lance-t2i";

    /// <summary>Lance text-to-video model class ID.</summary>
    public const string LanceT2VClassId = "lance-t2v";

    /// <summary>F-Lite compat + model class ID.</summary>
    public const string FLiteCompatClassId = "f-lite";

    /// <summary>ByteDance DreamLite2 Base and Mobile.</summary>
    public const string DreamLite2CompatClassId = "dreamlite2";

    /// <summary>Iris-Z compat class ID (Sperid Labs' FLUX.2 fine-tunes that generate images and depth).</summary>
    public const string IrisZCompatClassId = "iris-z";

    /// <summary>Iris-Z-small model class ID (FLUX.2 Klein base 9B fine-tune).</summary>
    public const string IrisZSmallClassId = "iris-z-small";

    /// <summary>Iris-Z-big model class ID (FLUX.2 Dev fine-tune).</summary>
    public const string IrisZBigClassId = "iris-z-big";

    /// <summary>Ming-Image 0.2 model class ID. Core registers it with a detector that never matches, so this extension claims it (see <see cref="RegisterMing02"/>).</summary>
    public const string MingImage02ModelClassId = "ming-image-0.2";

    /// <summary>Core's Ming-Image model class, whose detector matches the tensor keys 0.1 and 0.2 share.</summary>
    private const string CoreMingImageModelClassId = "ming-image";


    /// <summary>Registers every extension-owned model class. Call once, at pre-init, and only for classes core does not define: <c>T2IModelClassSorter.Register</c> and <c>RegisterCompat</c> use <c>Dictionary.Add</c>, so re-registering an ID throws.</summary>
    public static void RegisterAll()
    {
        RegisterAceStepV1();
        RegisterLance();
        RegisterLongCatAvatar();
        RegisterLongCatVideo();
        RegisterFastFrames();
        RegisterMovieRoll();
        // MusicGen and YuE belong to AudioLab, not SwarmUI-native music classes. Core owns ace-step-1_5 and minimax-music-3.
        RegisterFLite();
        RegisterDreamLite2();
        RegisterIrisZ();
        RegisterOpenVisionBanana();
        RegisterMing02();
        // Core registers Qwen-Image 2.1 (compat, model and VAE classes) and Mage-Flow (compat and model classes), so nothing is added here.
    }

    /// <summary>ACE-Step v1: core only registers the v1.5 class, so v1 checkpoints would otherwise be unclassified. Uses core's <c>ace-step-1_5</c> compat class so the Text2Audio params light up.</summary>
    private static void RegisterAceStepV1()
    {
        T2IModelClassSorter.Register(new T2IModelClass
        {
            ID = AceStepV1ClassId,
            CompatClass = T2IModelClassSorter.CompatAceStep15,
            Name = "ACE-Step v1",
            IsThisModelOfClass = (model, header) =>
                header.ContainsKey("lyric_embs.weight") || header.ContainsKey("model.lyric_embs.weight")
                // The artifact that actually ships: Comfy-Org/ACE-Step_ComfyUI_repackaged all_in_one.
                || header.ContainsKey("model.diffusion_model.lyric_embs.weight"),
        });
    }

    /// <summary>Lance (ByteDance 3B) image and video classes. Core has none. The checkpoints are folder models (sharded safetensors + <c>llm_config.json</c>), and the variants share byte-identical configs, so folder name tells them apart.</summary>
    private static void RegisterLance()
    {
        T2IModelCompatClass compatImage = T2IModelClassSorter.RegisterCompat(new() { ID = LanceCompatClassId, ShortCode = "Lance", LorasTargetTextEnc = false });
        T2IModelCompatClass compatVideo = T2IModelClassSorter.RegisterCompat(new() { ID = LanceVideoCompatClassId, ShortCode = "LanceV", LorasTargetTextEnc = false, IsText2Video = true });
        T2IModelClassSorter.Register(new T2IModelClass
        {
            ID = LanceT2IClassId,
            CompatClass = compatImage,
            Name = "Lance 3B (image)",
            StandardWidth = 768,
            StandardHeight = 768,
            IsThisModelOfClass = (model, header) => IsLanceFolder(model, header, video: false),
        });
        T2IModelClassSorter.Register(new T2IModelClass
        {
            ID = LanceT2VClassId,
            CompatClass = compatVideo,
            Name = "Lance 3B (video)",
            StandardWidth = 832,
            StandardHeight = 480,
            IsThisModelOfClass = (model, header) => IsLanceFolder(model, header, video: true),
        });
    }



    /// <summary>FastFrames (Apple, S 1.3B and L 14B): a frame-wise causal Wan DiT with its own KV refiner and pixel decoder. The
    /// generator is a torch pickle for S and a safetensors file for L, so the match is by folder: the model sits in a folder whose
    /// name contains "fastframes" (the layout the Engine's catalog uses, FastFrames/fastframes-s and FastFrames/fastframes-l). Only the
    /// model's own folder is tested, not any ancestor.</summary>
    private static void RegisterFastFrames()
    {
        T2IModelCompatClass compat = T2IModelClassSorter.RegisterCompat(new() { ID = FastFramesVideoCompatClassId, ShortCode = "FFrames", LorasTargetTextEnc = false, IsText2Video = true });
        T2IModelClassSorter.Register(new T2IModelClass
        {
            ID = FastFramesVideoCompatClassId,
            CompatClass = compat,
            Name = "FastFrames (video)",
            StandardWidth = 832,
            StandardHeight = 480,
            IsThisModelOfClass = (model, header) => IsFastFramesFolder(model?.RawFilePath),
        });
    }

    private static bool IsFastFramesFolder(string path)
    {
        // Only the model file's own folder counts, not an ancestor. The predicate is shared with the routing in ModelSupport.CompatIdOf.
        return FastFramesGenerator.IsFastFramesFile(path);
    }

    /// <summary>Base LongCat-Video: a shard in a <c>dit</c> folder inside a "longcat-video" folder (not "avatar"). Core may class it as Wan, so the
    /// match is by folder. Routing is in <see cref="ModelSupport.CompatIdOf"/>.</summary>
    private static void RegisterLongCatVideo()
    {
        T2IModelCompatClass compat = T2IModelClassSorter.RegisterCompat(new() { ID = LongCatVideoCompatClassId, ShortCode = "LCVideo", LorasTargetTextEnc = false, IsText2Video = true });
        T2IModelClassSorter.Register(new T2IModelClass
        {
            ID = LongCatVideoCompatClassId,
            CompatClass = compat,
            Name = "LongCat-Video (text and image to video)",
            StandardWidth = 832,
            StandardHeight = 480,
            IsThisModelOfClass = (model, header) => LongCatVideoResolver.IsDitFile(model?.RawFilePath),
        });
    }

    /// <summary>Ming-Image 0.2. Core's Ming class matches any Ming-Image transformer by tensor keys, and 0.1 and 0.2 have the same keys, so a 0.2 file would
    /// be classed 0.1. The core class is made to step aside for a file the engine identifies as 0.2 (<see cref="MingImageClassification.IsIdentified02File"/>),
    /// and core's own 0.2 class, which never matched, claims exactly those files. An unidentified file keeps core's class, and the engine then refuses it
    /// by name when generated. A file scanned before this ran keeps its cached class until the user presses Reset Model Metadata.</summary>
    private static void RegisterMing02()
    {
        if (!T2IModelClassSorter.ModelClasses.TryGetValue(CoreMingImageModelClassId, out T2IModelClass core))
        {
            return;
        }
        Func<T2IModel, JObject, bool> coreDetector = core.IsThisModelOfClass;
        T2IModelClassSorter.ModelClasses[CoreMingImageModelClassId] = core with
        {
            IsThisModelOfClass = (model, header) => coreDetector(model, header) && !MingImageClassification.IsIdentified02File(model?.RawFilePath),
        };
        if (T2IModelClassSorter.ModelClasses.TryGetValue(MingImage02ModelClassId, out T2IModelClass zeroTwo))
        {
            T2IModelClassSorter.ModelClasses[MingImage02ModelClassId] = zeroTwo with
            {
                IsThisModelOfClass = (model, header) => coreDetector(model, header) && MingImageClassification.IsIdentified02File(model?.RawFilePath),
            };
        }
    }

    /// <summary>The core class whose detector claims the MovieRoll DiT's keys (it is HunyuanVideo-1.5's DiT and core classes it as Hunyuan Image).</summary>
    private const string CoreHunyuanImageClassId = "hunyuan-image-2_1";

    /// <summary>MovieRoll. Core's Hunyuan Image detector claims the DiT's keys and is registered first, and SwarmUI takes the first class that matches, so a scan
    /// would class the file as an image model (the gen page then sends an image resolution and hides the video group) until the user wrote a
    /// <c>modelspec.architecture</c> entry by hand. The detector here is path and key specific, so the core class is made to step aside for a file in a MovieRoll
    /// layout (<see cref="MovieRollResolver.IsMovieRollFile"/>) and this one claims it. A file scanned before this ran keeps its cached class until
    /// the user presses Reset Model Metadata (see <see cref="MovieRollResolver.Refusals"/>). Routing is in <see cref="ModelSupport.CompatIdOf"/>.</summary>
    private static void RegisterMovieRoll()
    {
        T2IModelCompatClass compat = T2IModelClassSorter.RegisterCompat(new() { ID = MovieRollCompatClassId, ShortCode = "MovieR", LorasTargetTextEnc = false, IsText2Video = true });
        T2IModelClassSorter.Register(new T2IModelClass
        {
            ID = MovieRollCompatClassId,
            CompatClass = compat,
            Name = "MovieRoll (text to video)",
            StandardWidth = 864,
            StandardHeight = 480,
            IsThisModelOfClass = (model, header) => header.ContainsKey("byt5_in.fc1.bias") && MovieRollResolver.IsMovieRollFile(model?.RawFilePath),
        });
        // Replacing a value keeps its place in the dictionary, so the class order core registered is unchanged.
        if (T2IModelClassSorter.ModelClasses.TryGetValue(CoreHunyuanImageClassId, out T2IModelClass core))
        {
            Func<T2IModel, JObject, bool> coreDetector = core.IsThisModelOfClass;
            T2IModelClassSorter.ModelClasses[CoreHunyuanImageClassId] = core with
            {
                IsThisModelOfClass = (model, header) => !MovieRollResolver.IsMovieRollFile(model?.RawFilePath) && coreDetector(model, header),
            };
        }
    }

    /// <summary>LongCat-Video-Avatar 1.5 and 1.6. Core may class these DiT shards as Wan, so the match is by folder: a shard in a
    /// <c>base_model</c> or <c>base_model_int8</c> folder inside an "avatar" folder. Routing is in <see cref="ModelSupport.CompatIdOf"/>.</summary>
    private static void RegisterLongCatAvatar()
    {
        T2IModelCompatClass compat = T2IModelClassSorter.RegisterCompat(new() { ID = LongCatAvatarCompatClassId, ShortCode = "LCAvatar", LorasTargetTextEnc = false, IsText2Video = false });
        T2IModelClassSorter.Register(new T2IModelClass
        {
            ID = LongCatAvatarCompatClassId,
            CompatClass = compat,
            Name = "LongCat-Video-Avatar (speech and image to video)",
            StandardWidth = 832,
            StandardHeight = 480,
            IsThisModelOfClass = (model, header) => LongCatAvatarResolver.IsAvatarDitFile(model?.RawFilePath),
        });
    }

    private static void RegisterDreamLite2()
    {
        T2IModelCompatClass compat = T2IModelClassSorter.RegisterCompat(new() { ID = DreamLite2CompatClassId, ShortCode = "DL2", LorasTargetTextEnc = false });
        T2IModelClassSorter.Register(new T2IModelClass
        {
            ID = DreamLite2CompatClassId,
            CompatClass = compat,
            Name = "DreamLite2",
            StandardWidth = 1024,
            StandardHeight = 1024,
            IsThisModelOfClass = (model, header) =>
                header is not null && header.ContainsKey("dl2_patch_embed.weight") && header.ContainsKey("dl2_unpatch.weight"),
        });
    }

    /// <summary>F-Lite (Freepik 10B): detected by its cross-attention context projection.</summary>
    private static void RegisterFLite()
    {
        T2IModelCompatClass compat = T2IModelClassSorter.RegisterCompat(new() { ID = FLiteCompatClassId, ShortCode = "FLite" });
        T2IModelClassSorter.Register(new T2IModelClass
        {
            ID = FLiteCompatClassId,
            CompatClass = compat,
            Name = "F-Lite",
            StandardWidth = 1024,
            StandardHeight = 1024,
            IsThisModelOfClass = (model, header) =>
                header is not null && header.ContainsKey("blocks.0.cross_attn.context_kv.weight"),
        });
    }

    /// <summary>Iris-Z (speridlabs/iris-z, FLUX non-commercial licence): FLUX.2 weights plus a modality embedding. The release is a folder of transformer shards beside a <c>config.json</c>, so a shard is recognized by that file; a single-file merge is recognized by the <c>modality_in.weight</c> tensor. Core's FLUX.2 classes are registered first and win any shard that carries their marker tensor; the Engine still runs those as Iris-Z, because it reads the whole shard set.</summary>
    private static void RegisterIrisZ()
    {
        T2IModelCompatClass compat = T2IModelClassSorter.RegisterCompat(new() { ID = IrisZCompatClassId, ShortCode = "IrisZ", LorasTargetTextEnc = false, VaeFamily = T2IModelClassSorter.VaeFlux2 });
        T2IModelClassSorter.Register(new T2IModelClass
        {
            ID = IrisZSmallClassId,
            CompatClass = compat,
            Name = "Iris-Z-small",
            StandardWidth = 1024,
            StandardHeight = 1024,
            IsThisModelOfClass = (model, header) => IsIrisZ(model, header, "small", 4096),
        });
        T2IModelClassSorter.Register(new T2IModelClass
        {
            ID = IrisZBigClassId,
            CompatClass = compat,
            Name = "Iris-Z-big",
            StandardWidth = 1024,
            StandardHeight = 1024,
            IsThisModelOfClass = (model, header) => IsIrisZ(model, header, "big", 6144),
        });
    }

    /// <summary>Open Vision Banana 4B and 9B (FunAILab/Open-Vision-Banana, FLUX non-commercial licence). The release is a diffusers
    /// shard folder: its keys use diffusers names, which core's FLUX.2 detectors do not read, so core leaves the shards unclassed and
    /// these classes take them by name (<see cref="OvbResolver.SizeOf"/>, the engine's rule). Every shard of the folder is claimed,
    /// since the engine opens the whole set from any one. The class ids are the engine's variant ids, so the class is also the
    /// variant hint. Each shares its Klein base's compat class: OVB is a full fine-tune of it, so Klein LoRAs list as compatible and
    /// the engine's FLUX.2 family serves it. A single-file conversion core classes as FLUX.2 Klein is recognised by name in
    /// <see cref="ModelSupport.IsOvb"/>.</summary>
    private static void RegisterOpenVisionBanana()
    {
        T2IModelClassSorter.Register(new T2IModelClass
        {
            ID = OvbResolver.Class4B,
            CompatClass = T2IModelClassSorter.CompatFlux2Klein4B,
            Name = "Open Vision Banana 4B",
            StandardWidth = 1024,
            StandardHeight = 1024,
            IsThisModelOfClass = (model, header) => OvbResolver.SizeOf(model?.RawFilePath, File.Exists, ReadSmallFile, HeaderReader(model, header)) == OvbResolver.Size.B4,
        });
        T2IModelClassSorter.Register(new T2IModelClass
        {
            ID = OvbResolver.Class9B,
            CompatClass = T2IModelClassSorter.CompatFlux2Klein9B,
            Name = "Open Vision Banana 9B",
            StandardWidth = 1024,
            StandardHeight = 1024,
            IsThisModelOfClass = (model, header) => OvbResolver.SizeOf(model?.RawFilePath, File.Exists, ReadSmallFile, HeaderReader(model, header)) == OvbResolver.Size.B9,
        });
    }

    /// <summary>A small text file's contents, or null when it is missing, unreadable or larger than 1 MiB. Reads Open Vision Banana's
    /// <c>merge_manifest.json</c> (the resolver applies the engine's 64 KiB manifest limit), its shard index and <c>config.json</c>.</summary>
    internal static string ReadSmallFile(string path)
    {
        try
        {
            FileInfo info = new(path);
            return info.Exists && info.Length <= 1024 * 1024 ? File.ReadAllText(path) : null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>A header reader for the class predicates: the header SwarmUI already parsed for <paramref name="model"/>'s own file, and
    /// <see cref="ReadSafetensorsHeader"/> for another shard of its set.</summary>
    private static Func<string, string> HeaderReader(T2IModel model, JObject header) =>
        path => header is not null && string.Equals(path, model?.RawFilePath, StringComparison.OrdinalIgnoreCase)
            ? header.ToString(Newtonsoft.Json.Formatting.None) : ReadSafetensorsHeader(path);

    /// <summary>A safetensors file's JSON header (the 8-byte little-endian length, then that many bytes), or null when it is missing,
    /// unreadable or declares more than 64 MiB (the engine's <c>CheckpointProbe</c> limit). Reads no tensor data.</summary>
    internal static string ReadSafetensorsHeader(string path)
    {
        try
        {
            using FileStream stream = new(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            Span<byte> lengthBytes = stackalloc byte[8];
            if (stream.Read(lengthBytes) != 8)
            {
                return null;
            }
            long length = BitConverter.ToInt64(lengthBytes);
            if (length <= 0 || length > 64L * 1024 * 1024 || length > stream.Length - 8)
            {
                return null;
            }
            byte[] header = new byte[length];
            stream.ReadExactly(header);
            return System.Text.Encoding.UTF8.GetString(header);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or EndOfStreamException)
        {
            return null;
        }
    }

    /// <summary>True for an Iris-Z checkpoint of the given build: its header carries the modality embedding at that hidden size, or the file sits in a release folder whose <c>config.json</c> names the variant.</summary>
    private static bool IsIrisZ(T2IModel model, JObject header, string variant, long hiddenSize)
    {
        if (header is not null && header.TryGetValue("modality_in.weight", out JToken modality))
        {
            return modality["shape"] is JArray { Count: 2 } shape && shape[1].Value<long>() == hiddenSize;
        }
        string rawPath = model?.RawFilePath;
        if (string.IsNullOrWhiteSpace(rawPath) || !rawPath.EndsWith(".safetensors"))
        {
            return false;
        }
        string folder = Path.GetDirectoryName(rawPath);
        string configPath = folder is null ? null : Path.Combine(folder, "config.json");
        if (configPath is null || !File.Exists(configPath) || !File.Exists(Path.Combine(folder, "transformer.safetensors.index.json")))
        {
            return false;
        }
        try
        {
            JObject config = JObject.Parse(File.ReadAllText(configPath));
            return config.Value<int?>("num_modalities") is > 0 && config.Value<string>("depth_encoding") is not null
                && string.Equals(config.Value<string>("variant"), variant, StringComparison.OrdinalIgnoreCase);
        }
        catch (Exception ex) when (ex is IOException or Newtonsoft.Json.JsonException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>A Lance checkpoint is a folder whose <c>llm_config.json</c> declares the Qwen2.5-VL backbone, with <c>language_model.*</c> keys in its first-shard header.</summary>
    private static bool IsLanceFolder(T2IModel model, JObject header, bool video)
    {
        string folder = ResolveLanceFolder(model?.RawFilePath);
        if (folder is null)
        {
            return false;
        }
        string llmConfig = $"{folder}/llm_config.json";
        if (!File.Exists(llmConfig) || !File.ReadAllText(llmConfig).Contains("Qwen2_5_VL"))
        {
            return false;
        }
        if (header is null || !header.Properties().Any(p => p.Name.StartsWith("language_model.")))
        {
            return false;
        }
        bool isVideoVariant = folder.Replace('\\', '/').AfterLast('/').ToLowerInvariant().Contains("video");
        return video == isVideoVariant;
    }

    /// <summary>Maps a model path (the .safetensors file or the checkpoint folder itself) to its Lance checkpoint folder, or null when neither exists.</summary>
    private static string ResolveLanceFolder(string rawPath)
    {
        if (string.IsNullOrWhiteSpace(rawPath))
        {
            return null;
        }
        if (Directory.Exists(rawPath))
        {
            return rawPath;
        }
        if (File.Exists(rawPath))
        {
            return Path.GetDirectoryName(rawPath)?.Replace('\\', '/');
        }
        return null;
    }
}
