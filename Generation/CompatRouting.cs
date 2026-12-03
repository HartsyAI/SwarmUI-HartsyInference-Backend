using System;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>The compat class that routes a model to an engine family, from its file and the class SwarmUI gave it.
/// <para>No SwarmUI types here, so the test project compiles this file alone; <c>ModelSupport.CompatIdOf</c> reads the model into
/// this call and does nothing else.</para></summary>
public static class CompatRouting
{
    /// <summary>The compat class ID that routes a model. A LongCat avatar DiT shard routes to the LongCat avatar family, a base
    /// LongCat-Video DiT shard to LongCat-Video, a file whose own folder is a FastFrames folder to FastFrames, and a file in a MovieRoll
    /// layout to MovieRoll, whatever class SwarmUI assigned: core may class the LongCat shards and the FastFrames L
    /// <c>dit.safetensors</c> as Wan, and classes the MovieRoll DiT as Hunyuan Image.
    /// <para>A model with no compat class (no class at all, or a class without one) that is Open Vision Banana routes to its Klein
    /// base's compat class. SwarmUI caches a model's class with its metadata and keeps a null class, from a scan made before the OVB
    /// classes were registered, until the file changes. Every other model keeps its class.</para></summary>
    /// <param name="path">The model's file, or null.</param>
    /// <param name="compatId">The compat class SwarmUI gave the model, or null.</param>
    /// <param name="unclassedOvbSize">The OVB build of the file; asked only for a model with no compat class, so no file is read
    /// for a classed model. See <see cref="OvbResolver.UnclassedSize"/>.</param>
    public static string CompatIdOf(string path, string compatId, Func<OvbResolver.Size> unclassedOvbSize)
    {
        if (path is not null)
        {
            if (LongCatAvatarResolver.IsAvatarDitFile(path))
            {
                return LongCatAvatarResolver.CompatClassId;
            }
            if (LongCatVideoResolver.IsDitFile(path))
            {
                return LongCatVideoResolver.CompatClassId;
            }
            if (FastFramesGenerator.IsFastFramesFile(path))
            {
                return FastFramesGenerator.CompatClassId;
            }
            if (MovieRollResolver.IsMovieRollFile(path))
            {
                return MovieRollResolver.CompatClassId;
            }
            if (compatId is null && unclassedOvbSize is not null)
            {
                return OvbResolver.CompatOf(unclassedOvbSize());
            }
        }
        return compatId;
    }
}
