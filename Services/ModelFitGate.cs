using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Runtime.CompilerServices;
using Hartsy.Extensions.HartsyInferenceBackend.Generation;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using SwarmUI.Backends;
using SwarmUI.Core;
using SwarmUI.Text2Image;
using SwarmUI.Utils;
// The class name collides with the trailing namespace segment, so alias it explicitly.
using SiBackend = Hartsy.Extensions.HartsyInferenceBackend.Backends.HartsyInferenceBackend;

namespace Hartsy.Extensions.HartsyInferenceBackend.Services;

using ModelSpec = global::HartsyInference.Engine.Dispatch.ModelSpec;

/// <summary>Routes each generation to a GPU its model fits on. SwarmUI's scheduler picks backends by load and loaded
/// model only; this gives it the missing memory dimension through the one hook it offers, the backend filter.</summary>
/// <remarks><para><b>Two halves.</b> <see cref="Prepare"/> runs once per generation on the request's own task and freezes
/// the routing answer. <see cref="Allows"/> runs on SwarmUI's scheduler thread for every pending request, so it only reads that answer.</para>
/// <para><b>Works with the VRAM tiers, never over them.</b> The engine judges under the effective tier (backend setting plus the
/// request's VRAM Mode). Performance is never filtered. Auto and Balanced prefer a card that holds the model resident, then the largest
/// that can stream it. Aggressive and Maximum accept any card that can stream it.</para>
/// <para><b>Estimates route; only evidence refuses.</b> If no card fits by estimate, the largest is still allowed and the engine's
/// pre-flight gives the precise refusal. A preference never strands a request. A card is excluded only after it actually ran out of
/// memory for this model and request shape (<see cref="RecordFailure"/>). Those records expire, and each redirect excludes at least
/// one more profile, so redirects terminate.</para></remarks>
public static class ModelFitGate
{
    /// <summary>Capacities within this fraction of the largest count as the largest: two "24 GB" cards rarely report
    /// identical totals, and a few hundred MB must not split them into a preferred and a skipped card.</summary>
    private const double LargestCapacityTolerance = 0.95;

    /// <summary>The backend type id this gate routes for; a request pinned to another type is none of its business.</summary>
    private const string BackendTypeId = "hartsyinference";

    /// <summary>How long an out-of-memory record excludes a card. Long enough to stop a queue of identical requests
    /// hammering a card that cannot take them; short enough that a transient cause (another process, a co-resident
    /// backend's cache) does not bench the card for the rest of the session.</summary>
    private static readonly TimeSpan RecordLifetime = TimeSpan.FromMinutes(30);

    /// <summary>The routing answer for each in-flight request, collected with the request itself.</summary>
    /// <remarks>Keyed by instance: SwarmUI hands the same <see cref="T2IParamInput"/> to <c>PreGenerateEvent</c> and to
    /// the backend filter of one <c>CreateImageTask</c> (it clones per image before both). <see cref="Allows"/> logs if
    /// that ever stops being true, since a miss otherwise looks exactly like no routing at all.</remarks>
    private static readonly ConditionalWeakTable<T2IParamInput, RequestFit> Fits = new();

    /// <summary>One-time announcements already made this process, so a condition that holds for every request is said
    /// once rather than per request.</summary>
    private static readonly ConcurrentDictionary<string, byte> Announced = new();

    /// <summary>Smallest workload that has run out of memory per (checkpoint, request shape, fit profile, effective
    /// tier). Bounded by the models, shapes and profiles in use, not by request volume, and pruned as records expire.</summary>
    private static readonly ConcurrentDictionary<LedgerKey, OutOfMemoryRecord> FailedWorkloads = new();

    /// <summary>Assesses <paramref name="args"/>' request against every dispatchable fit profile and freezes the routing
    /// answer. Subscribed to <see cref="T2IEngine.PreGenerateEvent"/>; never throws: any failure leaves the request
    /// unfiltered.</summary>
    public static void Prepare(T2IEngine.PreGenerationEventParams args)
    {
        T2IParamInput input = args?.UserInput;
        if (input is null)
        {
            return;
        }
        Fits.Remove(input);
        try
        {
            Fits.AddOrUpdate(input, Assess(input));
        }
        catch (Exception ex)
        {
            Fits.AddOrUpdate(input, RequestFit.NoOpinion("assessment failed"));
            HartsyLogs.Warning($"VRAM fit check skipped for this generation: {ex.Message}");
        }
    }

    /// <summary>Whether <paramref name="backend"/> should take <paramref name="input"/>; adds the reason to
    /// <see cref="T2IParamInput.RefusalReasons"/> when not. Called from the backend's own validator.</summary>
    public static bool Allows(T2IParamInput input, SiBackend backend)
    {
        if (input is null || backend?.FitProfileKey is null)
        {
            return true;
        }
        if (!Fits.TryGetValue(input, out RequestFit fit))
        {
            // Prepare runs for every generation and always leaves an answer, so a miss means SwarmUI filtered a different
            // T2IParamInput than PreGenerateEvent received, turning routing off for this request. Warn the first time in this
            // process, Verbose after; remembered per request so repeated scheduler passes say nothing more.
            string miss = "VRAM fit routing has no answer for this generation request: SwarmUI "
                + "filtered a request object that PreGenerateEvent never prepared, so it is routed without memory checks.";
            if (FirstTime("unprepared-request"))
            {
                HartsyLogs.Warning(miss + " This means a SwarmUI change broke memory-aware routing; further misses log at Verbose.");
            }
            else
            {
                HartsyLogs.Verbose(miss);
            }
            Fits.AddOrUpdate(input, RequestFit.NoOpinion("not prepared"));
            return true;
        }
        if (!fit.Profiles.TryGetValue(backend.FitProfileKey, out ProfileFit profile) || profile.Allowed)
        {
            return true;
        }
        // A preference is only worth waiting for while a preferred card can still take the work. The answer was
        // frozen when the request was prepared; a preferred backend disabled or reloaded since must not leave the
        // request waiting on nothing.
        if (!profile.OutOfMemory && !AnyPreferredDispatchable(fit))
        {
            return true;
        }
        input.RefusalReasons.Add(profile.Refusal);
        return false;
    }

    /// <summary>Records that <paramref name="input"/> ran out of memory on <paramref name="backend"/>, so requests of this
    /// shape at least this large skip that card, and equally configured cards no larger, until the record expires.</summary>
    /// <returns>True when another fit profile can still take the request and it was not pinned to this backend: the
    /// caller should redirect rather than fail.</returns>
    public static bool RecordFailure(T2IParamInput input, SiBackend backend)
    {
        if (input is null || backend?.FitProfileKey is null || !Fits.TryGetValue(input, out RequestFit fit)
            || !fit.Profiles.TryGetValue(backend.FitProfileKey, out ProfileFit failed)
            || failed.Fit.EffectiveTier == VramTier.Performance)
        {
            return false;
        }
        OutOfMemoryRecord record = new(failed.Fit.CapacityBytes, fit.Workload, failed.FitSettings, DateTime.UtcNow);
        FailedWorkloads.AddOrUpdate(new LedgerKey(fit.Checkpoint, fit.Shape, backend.FitProfileKey, failed.Fit.EffectiveTier),
            record, (_, known) => record with { Workload = Math.Min(known.Workload, fit.Workload) });
        // Exclude the failed card from this request's own frozen answer too, rather than relying on SwarmUI re-firing
        // PreGenerateEvent for the redirected attempt: that is what makes each redirect exclude one more card.
        Fits.AddOrUpdate(input, fit with
        {
            Profiles = fit.Profiles.SetItem(backend.FitProfileKey, failed with
            {
                OutOfMemory = true,
                Allowed = false,
                Refusal = $"HartsyInference: '{fit.ModelName}' just ran out of VRAM on {failed.Device} for this request. "
                    + "Lower the resolution or frame count, or use a GPU with more memory.",
            }),
        });
        HartsyLogs.Warning($"'{fit.ModelName}' ran out of VRAM on {failed.Device} at workload {fit.Workload}. "
            + $"For {RecordLifetime.TotalMinutes:0} minutes, requests like it at least this large skip this card and equally "
            + "configured cards no larger. Lower the resolution or frame count, or use a GPU with more memory.");
        return !fit.Pinned && fit.Profiles.Any(other => other.Key != backend.FitProfileKey
            && !PresumedOutOfMemory(fit.Checkpoint, fit.Shape, other.Key, other.Value.FitSettings, other.Value.Fit,
                fit.Workload));
    }

    /// <summary>Forgets recorded failures for <paramref name="fitProfileKey"/>: its backend was reconfigured away from
    /// it, so what ran out of memory under those settings is no evidence about the new ones.</summary>
    public static void ForgetProfile(string fitProfileKey)
    {
        foreach (LedgerKey key in FailedWorkloads.Keys)
        {
            if (key.Profile == fitProfileKey)
            {
                FailedWorkloads.TryRemove(key, out _);
            }
        }
    }

    /// <summary>The routing answer for one request: a verdict per fit profile, or a no-opinion marker naming why the
    /// gate stays out of it. The quiet reasons (another backend's request, a model or modality this gate does not
    /// route) stay quiet; the ones that mean routing is off where it should be on are said once per process.</summary>
    private static RequestFit Assess(T2IParamInput input)
    {
        if (input.TryGet(T2IParamTypes.BackendType, out string backendType)
            && !string.Equals(backendType, "any", StringComparison.OrdinalIgnoreCase)
            && !string.Equals(backendType, BackendTypeId, StringComparison.OrdinalIgnoreCase))
        {
            return RequestFit.NoOpinion("pinned to another backend type");
        }
        T2IModel model = input.Get(T2IParamTypes.Model);
        string compat = ModelSupport.CompatIdOf(model);
        if (model is null || !ModelSupport.IsArchitectureSupported(compat))
        {
            return RequestFit.NoOpinion("not a HartsyInference model");
        }
        ModelSupport.Family family = ModelSupport.Resolve(compat);
        if (family.Kind is not (ModelSupport.Kind.Image or ModelSupport.Kind.Video))
        {
            return RequestFit.NoOpinion("modality not routed");
        }
        List<BackendDeviceEntry> entries = [];
        bool registered = false;
        foreach ((AbstractT2IBackend backend, BackendDeviceEntry entry) in BackendDeviceRegistry.Entries)
        {
            if (!BackendDeviceRegistry.IsDispatchable(backend)) continue;
            registered = true;
            // A forbidden card must not win the fit preference and leave a usable card waiting for it.
            if (backend is not SiBackend hartsy || hartsy.MemoryRefusal(input, family) is null)
            {
                entries.Add(entry);
            }
        }
        if (!registered)
        {
            // Our own backends running with nothing in the registry is a registration fault, not a shrug.
            if (Program.Backends.RunningBackendsOfType<SiBackend>().Any(BackendDeviceRegistry.IsDispatchable)
                && FirstTime("empty-registry"))
            {
                HartsyLogs.Warning("VRAM fit routing is off: HartsyInference backends are running but none "
                    + "registered its device, so generations are routed without memory checks.");
            }
            return RequestFit.NoOpinion("no registered devices");
        }
        if (entries.Count == 0)
        {
            return RequestFit.NoOpinion("no backend supports the requested memory settings and finishing passes");
        }
        ModelSpec spec = ModelSupport.BuildSpec(model, family, input, stageBundles: false);
        if (string.IsNullOrEmpty(spec.LocalPath))
        {
            if (FirstTime($"no-path:{model.Name}"))
            {
                HartsyLogs.Warning($"VRAM fit routing is off for '{model.Name}': its checkpoint has no single "
                    + "local path to size (a split LTX-2.5 install without a bundle folder), so it is routed without "
                    + "memory checks. Put all four LTX-2.5 files in one subfolder to enable memory-aware routing for it.");
            }
            return RequestFit.NoOpinion("no local checkpoint path");
        }
        // A video size the user left unset is estimated at the one the engine's planner resolves for the family, so the estimate matches the recipe's output.
        VideoPlan videoPlan = null;
        if (family.Kind == ModelSupport.Kind.Video)
        {
            try
            {
                videoPlan = entries[0].Engine.VideoPlanning.PlanAsync(spec, SiBackend.VideoFitRequest(input)).GetAwaiter().GetResult();
            }
            catch (Exception ex)
            {
                HartsyLogs.Debug($"Fit '{model.Name}' not assessed: the engine could not plan its size: {ex.Message}");
                return RequestFit.NoOpinion("no video plan");
            }
        }
        MemoryEstimateRequest request = SiBackend.MapMemoryEstimateRequest(input, family, videoPlan?.EffectiveSettings);
        if (videoPlan is not null)
        {
            request = WanFitGeometry.Apply(request, videoPlan.Recipe, videoPlan.EffectiveSettings, () => SiBackend.VideoFitInput(input));
        }
        string shape = RequestShape(input, request);

        Dictionary<string, (BackendDeviceEntry Entry, MemoryFit Fit, bool OutOfMemory)> assessed = [];
        foreach (BackendDeviceEntry entry in entries)
        {
            if (assessed.ContainsKey(entry.FitProfileKey))
            {
                continue;
            }
            MemoryFit fit;
            try
            {
                // The event is synchronous, so the wait is unavoidable. Checkpoint headers are cached process-wide,
                // across every engine, so after a model's first request each profile is answered by arithmetic.
                fit = entry.Engine.MemoryEstimation.AssessAsync(spec, request).GetAwaiter().GetResult();
            }
            catch (Exception ex)
            {
                // One profile's engine failing (disposed mid-shutdown, unreadable side file) costs that profile its
                // say, not the whole request its routing.
                HartsyLogs.Debug($"Fit '{model.Name}' on {entry.FitProfileKey} not assessed: {ex.Message}");
                continue;
            }
            bool outOfMemory = fit.EffectiveTier != VramTier.Performance
                && PresumedOutOfMemory(spec.LocalPath, shape, entry.FitProfileKey, entry.FitSettings, fit, request.Workload);
            assessed[entry.FitProfileKey] = (entry, fit, outOfMemory);
            HartsyLogs.Debug($"Fit '{model.Name}' on {entry.DeviceName ?? entry.DeviceKey} "
                + $"[{entry.FitProfileKey}]: {fit.Verdict}{(outOfMemory ? " (ran out of VRAM before)" : "")}; {fit.Reason}");
        }
        if (assessed.Count == 0)
        {
            return RequestFit.NoOpinion("no profile assessed");
        }

        bool pinned = input.TryGet(T2IParamTypes.ExactBackendID, out string _);
        return new RequestFit(model.Name, spec.LocalPath, shape, request.Workload, pinned,
            Route(model.Name, assessed, pinned).ToImmutableDictionary());
    }

    /// <summary>Everything besides the base geometry that moves a request's memory, so out-of-memory evidence only
    /// transfers between requests that stress a card the same way: whether the frame count was left to the family
    /// (its default length is not in the workload), the refiner's upscale, the LoRA and ControlNet counts, and the
    /// per-request VRAM levers.</summary>
    private static string RequestShape(T2IParamInput input, MemoryEstimateRequest request)
    {
        double refinerUpscale = input.TryGet(T2IParamTypes.RefinerMethod, out string _)
            && input.TryGet(T2IParamTypes.RefinerUpscale, out double upscale) ? upscale : 1;
        int loras = input.TryGet(T2IParamTypes.Loras, out List<string> loraList) ? loraList.Count : 0;
        int controlNets = T2IParamTypes.Controlnets.Count(holder => holder?.Model is not null
            && input.TryGet(holder.Model, out T2IModel controlNet) && controlNet is not null);
        return $"frames={(request.Frames is null ? "default" : "set")}|refiner={refinerUpscale:0.##}|loras={loras}"
            + $"|controlnets={controlNets}|vram={request.Vram}"
            + BackendMemory.ComponentFailureKey(request.Components)
            + WanFitGeometry.FailureKey(request)
            + (string.IsNullOrWhiteSpace(request.VideoSwapModel) ? "" : $"|swap={request.VideoSwapModel}");
    }

    /// <summary>Whether a profile should be treated as out of memory for this request: it failed on a request of the
    /// same shape at this size or smaller itself, or an equally configured card at least as large did, within the
    /// record lifetime. Only a card that reports its size can be judged by another card's failure.</summary>
    private static bool PresumedOutOfMemory(string checkpoint, string shape, string profile, string fitSettings,
        MemoryFit fit, long workload)
    {
        DateTime now = DateTime.UtcNow;
        foreach ((LedgerKey key, OutOfMemoryRecord record) in FailedWorkloads)
        {
            if (now - record.RecordedUtc > RecordLifetime)
            {
                FailedWorkloads.TryRemove(new KeyValuePair<LedgerKey, OutOfMemoryRecord>(key, record));
                continue;
            }
            if (key.Checkpoint != checkpoint || key.Shape != shape || key.Tier != fit.EffectiveTier
                || record.Workload > workload)
            {
                continue;
            }
            if (key.Profile == profile
                || (fit.CapacityBytes > 0 && record.FitSettings == fitSettings && record.CapacityBytes >= fit.CapacityBytes))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>Applies the per-tier preference to every profile's verdict.</summary>
    private static Dictionary<string, ProfileFit> Route(string modelName,
        Dictionary<string, (BackendDeviceEntry Entry, MemoryFit Fit, bool OutOfMemory)> assessed, bool pinned)
    {
        List<(BackendDeviceEntry Entry, MemoryFit Fit, bool OutOfMemory)> judged =
            [.. assessed.Values.Where(a => !a.OutOfMemory && a.Fit.Verdict != MemoryFitVerdict.Unknown)];
        bool anyResident = judged.Any(a => a.Fit.Verdict == MemoryFitVerdict.Resident);
        long largestStreamed = judged.Where(a => a.Fit.Verdict == MemoryFitVerdict.Streamed)
            .Select(a => a.Fit.CapacityBytes).DefaultIfEmpty(0).Max();
        long largest = judged.Select(a => a.Fit.CapacityBytes).DefaultIfEmpty(0).Max();

        Dictionary<string, ProfileFit> routed = [];
        foreach ((string key, (BackendDeviceEntry entry, MemoryFit fit, bool outOfMemory)) in assessed)
        {
            string device = entry.DeviceName ?? entry.DeviceKey;
            bool allowed;
            string refusal = null;
            if (BackendMemory.BypassFitRouting(pinned, fit.EffectiveTier, fit.Verdict, outOfMemory))
            {
                allowed = true;
            }
            else if (outOfMemory)
            {
                allowed = false;
                refusal = $"HartsyInference: '{modelName}' recently ran out of VRAM on {device} for a request like this "
                    + "one at this size or smaller. Lower the resolution or frame count, or use a GPU with more memory.";
            }
            else
            {
                bool streamingChosen = fit.EffectiveTier is VramTier.Aggressive or VramTier.Maximum;
                allowed = fit.Verdict switch
                {
                    MemoryFitVerdict.Resident => true,
                    MemoryFitVerdict.Streamed => streamingChosen
                        || (!anyResident && fit.CapacityBytes >= largestStreamed * LargestCapacityTolerance),
                    _ => !anyResident && largestStreamed == 0 && fit.CapacityBytes >= largest * LargestCapacityTolerance,
                };
                if (!allowed)
                {
                    refusal = $"HartsyInference: skipped {device} for '{modelName}' ({fit.Reason}) — waiting for a GPU "
                        + "with more memory for this model.";
                }
            }
            routed[key] = new ProfileFit(fit, entry.FitSettings, device, outOfMemory, allowed, refusal);
        }
        // Every card refused (all recently ran out of memory at this size) would leave the request to SwarmUI's generic
        // "no backend" error. Let the largest card through instead, so the engine's own pre-flight names the geometry
        // and the fix; the attempt was doomed either way, and the explanation is what the user retries on.
        if (routed.Count > 0 && !routed.Values.Any(profile => profile.Allowed))
        {
            string largestKey = routed.MaxBy(pair => pair.Value.Fit.CapacityBytes).Key;
            routed[largestKey] = routed[largestKey] with { Allowed = true, Refusal = null };
        }
        return routed;
    }

    /// <summary>Whether any profile this request prefers still has a backend SwarmUI can hand work to.</summary>
    private static bool AnyPreferredDispatchable(RequestFit fit)
    {
        foreach ((AbstractT2IBackend backend, BackendDeviceEntry entry) in BackendDeviceRegistry.Entries)
        {
            if (fit.Profiles.TryGetValue(entry.FitProfileKey, out ProfileFit profile) && profile.Allowed
                && BackendDeviceRegistry.IsDispatchable(backend))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>True the first time <paramref name="key"/> is asked about in this process.</summary>
    private static bool FirstTime(string key) => Announced.TryAdd(key, 0);

    /// <summary>What one out-of-memory record is filed under.</summary>
    private readonly record struct LedgerKey(string Checkpoint, string Shape, string Profile, VramTier Tier);

    /// <summary>A card's size and settings, the smallest workload that ran out of memory on it, and when.</summary>
    private sealed record OutOfMemoryRecord(long CapacityBytes, long Workload, string FitSettings, DateTime RecordedUtc);

    /// <summary>The frozen routing answer for one request.</summary>
    /// <param name="SkipReason">Why the gate has no opinion; null when <paramref name="Profiles"/> carries one.</param>
    private sealed record RequestFit(string ModelName, string Checkpoint, string Shape, long Workload, bool Pinned,
        ImmutableDictionary<string, ProfileFit> Profiles, string SkipReason = null)
    {
        /// <summary>An answer that filters nothing, recording why the gate stayed out of this request.</summary>
        public static RequestFit NoOpinion(string reason) => new(ModelName: null, Checkpoint: null, Shape: null,
            Workload: 0, Pinned: false, Profiles: ImmutableDictionary<string, ProfileFit>.Empty, SkipReason: reason);
    }

    /// <summary>One fit profile's verdict for one request, and whether routing lets it take the request.</summary>
    /// <param name="Device">The card's human name, for messages a user reads; a device key can be a Vulkan UUID.</param>
    private sealed record ProfileFit(MemoryFit Fit, string FitSettings, string Device, bool OutOfMemory, bool Allowed,
        string Refusal);
}
