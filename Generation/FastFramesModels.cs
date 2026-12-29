using System.IO;
using Newtonsoft.Json.Linq;
using SwarmUI.Core;
using SwarmUI.Text2Image;
using SwarmUI.WebAPI;

namespace Hartsy.Extensions.HartsyInferenceBackend.Generation;

/// <summary>Expose FastFrames through SwarmUI's model provider registry. Adding the catalog to the
/// Stable-Diffusion scan paths would also send the S generator to the bulk pickle converter.</summary>
internal static class FastFramesModels
{
    private const string ProviderId = "hartsy_inference_fastframes";
    private static readonly object RefreshLock = new();
    private static volatile Dictionary<string, T2IModel> models = [];

    public static void Register()
    {
        ModelsAPI.ExtraModelProviders[ProviderId] = ListModels;
        Program.ModelRefreshEvent += Refresh;
        Program.ModelPathsChangedEvent += Refresh;
        Refresh();
    }

    public static void Unregister()
    {
        Program.ModelRefreshEvent -= Refresh;
        Program.ModelPathsChangedEvent -= Refresh;
        ModelsAPI.ExtraModelProviders.TryRemove(ProviderId, out _);
        models = [];
    }

    private static void Refresh()
    {
        lock (RefreshLock)
        {
            Dictionary<string, T2IModel> next = [];
            try
            {
                T2IModelHandler handler = Program.T2IModelSets["Stable-Diffusion"];
                IReadOnlyList<string> roots = FastFramesFolders.ModelRoots(Program.ServerSettings.Paths.ModelRoot, Environment.CurrentDirectory);
                T2IModelClass modelClass = T2IModelClassSorter.ModelClasses[FastFramesGenerator.CompatClassId];
                foreach ((string name, string path) in FastFramesFolders.Discover(roots, handler.FolderPaths,
                    (directory, error) => HartsyLogs.Warning($"Could not list FastFrames folder '{directory}': {error.Message}")))
                {
                    next[name] = new T2IModel(handler, Path.GetDirectoryName(Path.GetDirectoryName(path)), path, name)
                    {
                        ModelClass = modelClass,
                        StandardWidth = modelClass.StandardWidth,
                        StandardHeight = modelClass.StandardHeight,
                        PreviewImage = "imgs/model_placeholder.jpg",
                    };
                }
            }
            catch (Exception ex)
            {
                HartsyLogs.Warning($"Could not list FastFrames downloads: {ex.Message}");
            }
            models = next;
        }
    }

    private static Dictionary<string, JObject> ListModels(string subtype)
    {
        Dictionary<string, JObject> result = [];
        if (subtype == "Stable-Diffusion")
        {
            foreach ((string name, T2IModel model) in models)
            {
                if (!Program.MainSDModels.Models.ContainsKey(name))
                {
                    JObject data = model.ToNetObject();
                    data["title"] = name;
                    data["local"] = false;
                    result[name] = data;
                }
            }
        }
        return result;
    }

    /// <summary>Swarm's provider format omits local paths. Only restore a file indexed by this provider.</summary>
    public static T2IModel Resolve(T2IModel model)
    {
        if (model?.RawFilePath is null && model?.ModelClass?.ID == FastFramesGenerator.CompatClassId
            && models.TryGetValue(model.Name, out T2IModel local))
        {
            return local;
        }
        return model;
    }
}
