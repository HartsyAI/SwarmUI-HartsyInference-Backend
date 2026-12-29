namespace Hartsy.Extensions.HartsyInferenceBackend;

/// <summary>MingImageClassification is linked into the tests without SwarmUI's logging assembly.</summary>
internal static class HartsyLogs
{
    internal static void WarnOnce(string key, string message) => System.Diagnostics.Trace.WriteLine(message, key);
}
