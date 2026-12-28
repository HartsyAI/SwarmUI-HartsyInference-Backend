using System;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

internal static class PixRendererPreview
{
    internal const int Width = 1280;
    internal const int Height = 704;

    internal static void Validate(string prompt, int frames, int seed, double strength, string mode)
    {
        if (string.IsNullOrWhiteSpace(prompt) || prompt.Length > 2048)
        {
            throw new ArgumentException("Describe the result in 1 to 2048 characters.");
        }
        if (frames is < 2 or > 161 || seed < 0)
        {
            throw new ArgumentException("Choose 2 to 161 frames and a nonnegative seed.");
        }
        if (!(strength >= 0.25 && strength <= 1))
        {
            throw new ArgumentException("Choose a structure strength from 0.25 to 1.");
        }
        if (mode is not ("appearance" or "first"))
        {
            throw new ArgumentException("Select appearance or first frame for the optional reference.");
        }
    }
}
