using System.Globalization;
using System.IO;
using System.Runtime.CompilerServices;
using HartsyInference.Engine;
using HartsyInference.Video.Encoding;
using Profile = HartsyInference.Video.Encoding.FfmpegProcessEncoder.Profile;
using VideoFrame = HartsyInference.Video.VideoFrame;
using SwarmUI.Media;
using SwarmUI.Utils;
using Image = SwarmUI.Utils.Image;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>Map Swarm media types and frame streams to the shared Hartsy video encoder.</summary>
public static class VideoOutputEncoder
{
    /// <summary>A stereo audio track to mux into the video container, e.g. LTX-2's soundtrack or a Wan S2V speech clip. <see cref="Right"/> may be null for mono (Left is duplicated).</summary>
    public sealed class AudioTrack
    {
        public required float[] Left { get; init; }
        public float[] Right { get; init; }
        public required int SampleRate { get; init; }
        public bool HasSamples => Left is not null && Left.Length > 0 && SampleRate > 0;
    }

    /// <summary>Encodes frames to the requested <c>VideoFormat</c> ("h264-mp4", "h265-mp4", "webm", "prores", "gif", "gif-hd", "webp"). A single frame short-circuits to a plain PNG, matching the Comfy node. Audio is muxed in as a second ffmpeg input when the container can carry it (mp4/mov/webm); other formats ignore it.</summary>
    /// <param name="frames">Interleaved RGB24 bytes, one array per frame, each width*height*3 long.</param>
    public static Image Encode(byte[][] frames, int width, int height, int fps, string format, CancellationToken cancel, AudioTrack audio = null)
        => EncodeAtRate(frames, width, height, fps.ToString(CultureInfo.InvariantCulture), format, cancel, audio);

    internal static Image EncodeAtRate(byte[][] frames, int width, int height, string fps, string format,
        CancellationToken cancel, AudioTrack audio = null, string binary = null)
    {
        if (frames is null || frames.Length == 0)
            throw new InvalidOperationException("Video pipeline produced no frames.");
        if (frames.Length == 1) return RgbToImage.FromHwcRgb(frames[0], width, height);
        return EncodeCoreAsync(Buffered(frames), width, height, fps, format, audio, binary, cancel).GetAwaiter().GetResult();
    }

    /// <summary>Streams RGB frames without buffering the whole video or assuming a frame count.</summary>
    public static Task<Image> EncodeStreamingAsync(IAsyncEnumerable<byte[]> frames, int width, int height, int fps,
        string format, CancellationToken cancel, AudioTrack audio = null) =>
        EncodeCoreAsync(frames, width, height, fps.ToString(CultureInfo.InvariantCulture), format, audio, null, cancel);

    private static async IAsyncEnumerable<byte[]> Buffered(byte[][] frames)
    {
        foreach (byte[] frame in frames) yield return frame;
        await Task.CompletedTask;
    }

    private static async IAsyncEnumerable<VideoFrame> AsFrames(IAsyncEnumerable<byte[]> frames, int width, int height,
        [EnumeratorCancellation] CancellationToken cancel = default)
    {
        int index = 0;
        await foreach (byte[] frame in frames.WithCancellation(cancel).ConfigureAwait(false))
            yield return new VideoFrame(index++, width, height, frame);
    }

    internal static async Task<FfmpegRuntime.Tools> ResolveToolsAsync(FfmpegRuntime.Operation operation, string encoder,
        CancellationToken cancel)
    {
        try
        {
            return await VideoTools.ResolveAsync(Utilities.FfmegLocation, operation, encoder, cancel).ConfigureAwait(false);
        }
        catch (InvalidOperationException error)
        {
            throw new SwarmReadableErrorException(error.Message);
        }
    }

    private static async Task<Image> EncodeCoreAsync(IAsyncEnumerable<byte[]> frames, int width, int height, string fps,
        string format, AudioTrack audio, string binary, CancellationToken cancel)
    {
        (Profile profile, string extension, MediaType type, string encoder) = Format(format);
        binary ??= (await ResolveToolsAsync(FfmpegRuntime.Operation.Encode, encoder, cancel)
            .ConfigureAwait(false)).Ffmpeg.Path;
        string output = Path.Combine(Path.GetTempPath(), $"hartsy-{Guid.NewGuid():N}.{extension}");
        string pcm = null;
        try
        {
            FfmpegProcessEncoder.Soundtrack track = null;
            if (audio?.HasSamples == true && FfmpegProcessEncoder.SupportsAudio(profile))
            {
                pcm = output + ".f32le";
                WriteInterleavedF32(pcm, audio, cancel);
                track = new(pcm, audio.SampleRate);
            }
            await new FfmpegProcessEncoder(binary).EncodeAsync(AsFrames(frames, width, height), output, fps,
                profile, track, cancel).ConfigureAwait(false);
            return new Image(await File.ReadAllBytesAsync(output, cancel).ConfigureAwait(false), type);
        }
        finally
        {
            Cleanup(output);
            if (pcm != null) Cleanup(pcm);
        }
    }

    private static void Cleanup(string path)
    {
        try { File.Delete(path); }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            HartsyLogs.Warning($"Could not remove temporary video data: {error.Message}");
        }
    }

    /// <summary>Whether the selected container can carry the generated audio.</summary>
    public static bool FormatSupportsAudio(string format) => FfmpegProcessEncoder.SupportsAudio(Format(format).Profile);

    private static (Profile Profile, string Extension, MediaType Type, string Encoder) Format(string format) => format switch
    {
        "h265-mp4" => (Profile.H265, "mp4", MediaType.VideoMp4, "libx265"),
        "webm" => (Profile.WebM, "webm", MediaType.VideoWebm, null),
        "prores" => (Profile.ProRes, "mov", MediaType.VideoMov, "prores_ks"),
        "gif" => (Profile.Gif, "gif", MediaType.ImageGif, "gif"),
        "gif-hd" => (Profile.PaletteGif, "gif", MediaType.ImageGif, "gif"),
        "webp" => (Profile.WebP, "webp", MediaType.ImageWebp, "libwebp"),
        _ => (Profile.H264, "mp4", MediaType.VideoMp4, "libx264"),
    };

    /// <summary>Writes a stereo audio track to a temp f32le file (interleaved L/R) for use as a second ffmpeg input. Mono tracks (null Right) duplicate Left into both channels.</summary>
    private static void WriteInterleavedF32(string path, AudioTrack audio, CancellationToken cancel)
    {
        float[] left = audio.Left;
        float[] right = audio.Right;
        int n = right is null ? left.Length : Math.Min(left.Length, right.Length);
        byte[] interleaved = new byte[n * 2 * sizeof(float)];
        for (int i = 0; i < n; i++)
        {
            cancel.ThrowIfCancellationRequested();
            BitConverter.TryWriteBytes(interleaved.AsSpan(i * 8, 4), left[i]);
            BitConverter.TryWriteBytes(interleaved.AsSpan(i * 8 + 4, 4), right is null ? left[i] : right[i]);
        }
        File.WriteAllBytes(path, interleaved);
    }

    /// <summary>Applies the frame-array post-edits the Comfy path supports: <c>TrimVideoStartFrames</c> and <c>TrimVideoEndFrames</c> drop corrupted edge frames, and <c>VideoBoomerang</c> appends the reversed sequence (minus endpoints) for smooth looping.</summary>
    public static byte[][] ApplyFrameEdits(byte[][] frames, int trimStart, int trimEnd, bool boomerang)
    {
        if (trimStart > 0 || trimEnd > 0)
        {
            int keep = frames.Length - Math.Max(0, trimStart) - Math.Max(0, trimEnd);
            if (keep < 1)
            {
                throw new SwarmUserErrorException(
                    $"Trim Video Start/End Frames ({trimStart}/{trimEnd}) would remove all {frames.Length} generated frames.");
            }
            frames = frames[Math.Max(0, trimStart)..(Math.Max(0, trimStart) + keep)];
        }
        if (boomerang && frames.Length > 2)
        {
            byte[][] looped = new byte[frames.Length * 2 - 2][];
            frames.CopyTo(looped, 0);
            for (int i = 1; i < frames.Length - 1; i++)
            {
                looped[frames.Length + i - 1] = frames[frames.Length - 1 - i];
            }
            frames = looped;
        }
        return frames;
    }
}
