using System;
using System.IO;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Engine.Recipes.Image;
using Xunit;

namespace Hartsy.Extensions.HartsyInferenceBackend.Tests;

/// <summary>Ming-Image 0.2 classification. The engine's resolver decides identity; these tests feed it the manifest's own size and SHA-256 facts,
/// so no weights are read. A 0.1 and a 0.2 file share a size, so only the hash tells them apart.</summary>
public sealed class MingImageClassificationTests
{
    private const long Int8ConvRotBytes = 6175239953;
    private const string Int8ConvRot02Sha = "40732a86d99e47df8decc99acdee45ee42fd5d7ea6d3c70d5b6d40ec999a55a1";
    private const string Int8ConvRot01Sha = "0d3f5bcc6d2cb830578ea6d0925b30b9fb66058bcb651cc8633e60760dceb1d0";
    private const string Bf16Bytes02Sha = "a1c168101f77348673a22106e81c5e3247a14035c1ce4f90a166af394fcabb03";

    private static MingImagePackage Decide(string path, MingImageFact transformer) =>
        MingImagePackageResolver.Decide(new MingImageEvidence(path, false, null, transformer, null, null, null));

    [Fact]
    public void ManifestInt8ConvRot02Design_IsIdentified02()
    {
        string path = Path.Combine("models", "diffusion_models", "any_name.safetensors");
        MingImagePackage package = Decide(path, new MingImageFact(path, Int8ConvRotBytes, Int8ConvRot02Sha));

        Assert.True(package.Transformer.Identified);
        Assert.Equal(MingImageRelease.V0_2, package.Release);
        Assert.True(MingImageClassification.IsIdentified02(package));
    }

    [Fact]
    public void SameSizeManifest01Design_IsNotIdentified02()
    {
        // 0.1 and 0.2 int8 ConvRot files have the same byte count; the hash is the only difference.
        string path = Path.Combine("models", "diffusion_models", "ming_image_0.2_design_int8_convrot.safetensors");
        MingImagePackage package = Decide(path, new MingImageFact(path, Int8ConvRotBytes, Int8ConvRot01Sha));

        Assert.Equal(MingImageRelease.V0_1, package.Release);
        Assert.False(MingImageClassification.IsIdentified02(package));
    }

    [Fact]
    public void Bf16Manifest02Design_IsIdentified02()
    {
        string path = Path.Combine("models", "diffusion_models", "ming.safetensors");
        MingImagePackage package = Decide(path, new MingImageFact(path, 12309858664, Bf16Bytes02Sha));

        Assert.True(MingImageClassification.IsIdentified02(package));
    }

    [Fact]
    public void Layer02Transformer_IsIdentified02ButKeepsItsCapability()
    {
        // The DesignLayer capability needs both pad tokens. The class is 0.2 either way; the engine refuses the layer pass by name when generated.
        string path = Path.Combine("models", "diffusion_models", "ming_layer.safetensors");
        MingImagePackage package = Decide(path, new MingImageFact(path, 6175255481, "b5fab38660e0350634a199a04f39b019ec5fe0d134b60934a3541bf28dd5b86f", CapPad: true, XPad: true));

        Assert.Equal(MingImageCapability.DesignLayer, package.Capability);
        Assert.True(MingImageClassification.IsIdentified02(package));
    }

    [Fact]
    public void FilenameAlone_IsNotIdentified()
    {
        // A name that says 0.2 never decides it: with no hash the engine refuses the file unless a caller variant names it.
        string path = Path.Combine("models", "diffusion_models", "ming_image_0.2_design_int8_convrot.safetensors");

        Assert.Throws<MingImagePackageException>(() => Decide(path, new MingImageFact(path, Int8ConvRotBytes)));
    }

    [Fact]
    public void RightHashWrongSize_IsNotIdentified()
    {
        // The manifest hash is checked only with its size, so a file of another size is never identified by it.
        string path = Path.Combine("models", "diffusion_models", "ming.safetensors");

        Assert.Throws<MingImagePackageException>(() => Decide(path, new MingImageFact(path, Int8ConvRotBytes + 1, Int8ConvRot02Sha)));
    }

    [Fact]
    public void MissingPath_IsNotIdentified()
    {
        Assert.False(MingImageClassification.IsIdentified02File(Path.Combine("models", "no", "such.safetensors")));
        Assert.False(MingImageClassification.IsIdentified02File(null));
    }
}
