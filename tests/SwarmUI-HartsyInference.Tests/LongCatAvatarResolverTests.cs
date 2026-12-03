using System;
using System.Collections.Generic;
using System.IO;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using Xunit;

namespace Hartsy.Extensions.HartsyInferenceBackend.Tests;

public sealed class LongCatAvatarResolverTests
{
    private static string Root(string checkpointFolder) => Path.Combine("models", "LongCat", checkpointFolder);

    private static Func<string, bool> Files(params string[] present)
    {
        HashSet<string> set = new(present, StringComparer.OrdinalIgnoreCase);
        return path => set.Contains(path);
    }

    [Fact]
    public void A15ShardInItsBaseFolderIsAnAvatarDitFile()
    {
        string shard = Path.Combine(Root("avatar-1.5"), "base_model", "diffusion_pytorch_model-00001-of-00006.safetensors");
        Assert.True(LongCatAvatarResolver.IsAvatarDitFile(shard));
    }

    [Fact]
    public void A16ShardInItsInt8FolderIsAnAvatarDitFile()
    {
        string shard = Path.Combine(Root("avatar-1.6"), "base_model_int8", "quantized_model-00001-of-00004.safetensors");
        Assert.True(LongCatAvatarResolver.IsAvatarDitFile(shard));
    }

    [Fact]
    public void AWanOrFastFramesFileOutsideAnAvatarFolderIsNot()
    {
        // Core may class these as Wan; they are not LongCat, so the route must not claim them.
        Assert.False(LongCatAvatarResolver.IsAvatarDitFile(Path.Combine("models", "Wan", "wan21-14b", "base_model", "x.safetensors")));
        Assert.False(LongCatAvatarResolver.IsAvatarDitFile(Path.Combine("models", "FastFrames", "fastframes-l", "dit.safetensors")));
        Assert.False(LongCatAvatarResolver.IsAvatarDitFile(Path.Combine("models", "LongCat", "video", "base_model", "x.safetensors")));
    }

    [Fact]
    public void AnAvatarAncestorDoesNotCountForAFileInASubfolder()
    {
        string nested = Path.Combine(Root("avatar-1.5"), "extra", "base_model", "x.safetensors");
        Assert.False(LongCatAvatarResolver.IsAvatarDitFile(nested));
    }

    [Fact]
    public void NonShardFilesAreNotAvatarDitFiles()
    {
        Assert.False(LongCatAvatarResolver.IsAvatarDitFile(Path.Combine(Root("avatar-1.5"), "base_model", "config.json")));
        Assert.False(LongCatAvatarResolver.IsAvatarDitFile(Path.Combine(Root("avatar-1.5"), "base_model", "diffusion_pytorch_model.safetensors.index.json")));
        Assert.False(LongCatAvatarResolver.IsAvatarDitFile(""));
        Assert.False(LongCatAvatarResolver.IsAvatarDitFile(null));
    }

    [Fact]
    public void A15WithItsDistillationLoraResolvesCompletely()
    {
        string shard = Path.Combine(Root("avatar-1.5"), "base_model", "diffusion_pytorch_model-00001-of-00006.safetensors");
        string dmd = Path.Combine(Root("avatar-1.5"), "lora", "dmd_lora.safetensors");
        LongCatAvatarResolver.Resolution r = LongCatAvatarResolver.Resolve(shard, Files(dmd));
        Assert.Equal(LongCatAvatarResolver.Family15, r.FamilyId);
        Assert.Equal(Path.Combine(Root("avatar-1.5"), "base_model"), r.DitFolder);
        Assert.Equal(Root("avatar-1.5"), r.CheckpointRoot);
        Assert.Empty(r.MissingFiles);
        Assert.Null(LongCatAvatarResolver.RefusalFor(r));
    }

    [Fact]
    public void A15WithoutItsDmdLoraIsRefusedByName()
    {
        string shard = Path.Combine(Root("avatar-1.5"), "base_model", "diffusion_pytorch_model-00001-of-00006.safetensors");
        LongCatAvatarResolver.Resolution r = LongCatAvatarResolver.Resolve(shard, Files());
        string dmd = Path.Combine(Root("avatar-1.5"), "lora", "dmd_lora.safetensors");
        Assert.Equal(new[] { dmd }, r.MissingFiles);
        Assert.Contains("dmd_lora.safetensors", LongCatAvatarResolver.RefusalFor(r));
    }

    [Fact]
    public void A16WithBothLorasResolvesToTheInt8FolderAndTheSixteenFamily()
    {
        string shard = Path.Combine(Root("avatar-1.6"), "base_model_int8", "quantized_model-00001-of-00004.safetensors");
        string a = Path.Combine(Root("avatar-1.6"), "loraA", "lora.safetensors");
        string b = Path.Combine(Root("avatar-1.6"), "loraB", "lora.safetensors");
        LongCatAvatarResolver.Resolution r = LongCatAvatarResolver.Resolve(shard, Files(a, b));
        Assert.Equal(LongCatAvatarResolver.Family16, r.FamilyId);
        Assert.Equal(Path.Combine(Root("avatar-1.6"), "base_model_int8"), r.DitFolder);
        Assert.Empty(r.MissingFiles);
    }

    [Fact]
    public void A16MissingLoraBIsRefusedByName()
    {
        string shard = Path.Combine(Root("avatar-1.6"), "base_model_int8", "quantized_model-00001-of-00004.safetensors");
        string a = Path.Combine(Root("avatar-1.6"), "loraA", "lora.safetensors");
        LongCatAvatarResolver.Resolution r = LongCatAvatarResolver.Resolve(shard, Files(a));
        Assert.Single(r.MissingFiles);
        Assert.Contains("loraB", r.MissingFiles[0]);
        Assert.Contains("1.6", LongCatAvatarResolver.RefusalFor(r));
    }

    [Fact]
    public void A16BaseFolderResolvesToTheSixteenBf16Row()
    {
        // The 1.6 release ships base_model beside base_model_int8; with loraA/loraB beside it, it is the engine's 1.6 BF16 row, not 1.5.
        string shard = Path.Combine(Root("avatar-1.6"), "base_model", "diffusion_pytorch_model-00001-of-00006.safetensors");
        string a = Path.Combine(Root("avatar-1.6"), "loraA", "lora.safetensors");
        string b = Path.Combine(Root("avatar-1.6"), "loraB", "lora.safetensors");
        LongCatAvatarResolver.Resolution r = LongCatAvatarResolver.Resolve(shard, Files(a, b));
        Assert.Equal(LongCatAvatarResolver.Family16Bf16, r.FamilyId);
        Assert.Equal(Path.Combine(Root("avatar-1.6"), "base_model"), r.DitFolder);
        Assert.Empty(r.MissingFiles);
    }

    [Fact]
    public void A16BaseFolderWithOnlyLoraAIsRefusedAsA16ByName()
    {
        string shard = Path.Combine(Root("avatar-1.6"), "base_model", "diffusion_pytorch_model-00001-of-00006.safetensors");
        string a = Path.Combine(Root("avatar-1.6"), "loraA", "lora.safetensors");
        LongCatAvatarResolver.Resolution r = LongCatAvatarResolver.Resolve(shard, Files(a));
        Assert.Equal(LongCatAvatarResolver.Family16Bf16, r.FamilyId);
        Assert.Single(r.MissingFiles);
        Assert.Contains("loraB", r.MissingFiles[0]);
        Assert.Contains("1.6", LongCatAvatarResolver.RefusalFor(r));
    }

    [Fact]
    public void A15Int8FolderWithItsDmdLoraResolvesToTheFifteenInt8Row()
    {
        // The 1.5 release ships base_model_int8 too; with lora/dmd_lora beside it, it is 1.5 INT8, not 1.6.
        string shard = Path.Combine(Root("avatar-1.5"), "base_model_int8", "quantized_model-00001-of-00004.safetensors");
        string dmd = Path.Combine(Root("avatar-1.5"), "lora", "dmd_lora.safetensors");
        LongCatAvatarResolver.Resolution r = LongCatAvatarResolver.Resolve(shard, Files(dmd));
        Assert.Equal(LongCatAvatarResolver.Family15Int8, r.FamilyId);
        Assert.Equal(Path.Combine(Root("avatar-1.5"), "base_model_int8"), r.DitFolder);
        Assert.Empty(r.MissingFiles);
        Assert.Null(LongCatAvatarResolver.RefusalFor(r));
    }

    [Fact]
    public void AnInt8FolderWithNoLorasIsTakenAsA16AndNamesBothLoras()
    {
        string shard = Path.Combine(Root("avatar"), "base_model_int8", "quantized_model-00001-of-00004.safetensors");
        LongCatAvatarResolver.Resolution r = LongCatAvatarResolver.Resolve(shard, Files());
        Assert.Equal(LongCatAvatarResolver.Family16, r.FamilyId);
        Assert.Equal(2, r.MissingFiles.Count);
        Assert.Contains("1.6", LongCatAvatarResolver.RefusalFor(r));
    }

    [Fact]
    public void AFolderWithBothLoraLayoutsIsRefused()
    {
        string shard = Path.Combine(Root("avatar"), "base_model_int8", "quantized_model-00001-of-00004.safetensors");
        string a = Path.Combine(Root("avatar"), "loraA", "lora.safetensors");
        string dmd = Path.Combine(Root("avatar"), "lora", "dmd_lora.safetensors");
        InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => LongCatAvatarResolver.Resolve(shard, Files(a, dmd)));
        Assert.Contains("dmd_lora", ex.Message);
    }

    [Theory]
    [InlineData(LongCatAvatarResolver.Family15, false)]
    [InlineData(LongCatAvatarResolver.Family15Int8, false)]
    [InlineData(LongCatAvatarResolver.Family16, true)]
    [InlineData(LongCatAvatarResolver.Family16Bf16, true)]
    public void TheFourFamiliesAreTheEngineRows(string family, bool is16)
    {
        // LongCatAvatarVariants.RowIds: longcat-avatar, longcat-avatar-int8, longcat-avatar-1.6, longcat-avatar-1.6-bf16.
        Assert.StartsWith("longcat-avatar", family);
        Assert.Equal(is16, LongCatAvatarResolver.IsOnePointSix(family));
    }

    [Fact]
    public void ResolvingANonAvatarFileIsAnArgumentError()
    {
        Assert.Throws<ArgumentException>(() => LongCatAvatarResolver.Resolve(Path.Combine("models", "Wan", "x.safetensors"), Files()));
    }

    [Fact]
    public void TheFixedOutputRateAndSegmentMatchTheEngine()
    {
        Assert.Equal(25, LongCatAvatarResolver.OutputFps);
        Assert.Equal(93, LongCatAvatarResolver.SegmentFrames);
    }
}
