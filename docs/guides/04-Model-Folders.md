# Model Folders

HartsyInference uses SwarmUI's normal model folders. SwarmUI's model list shows every checkpoint in those folders, but this backend only runs the model families listed in the [README](../../README.md#supported-models). A checkpoint from another family still appears in the list, and this backend refuses to load it.

## Where the model root is

Open **Server** > **Server Configuration** > **Paths**, then find **ModelRoot**. Everything below sits inside that folder. You can list several roots separated by semicolons.

## The folders

These are the folder names from SwarmUI's default path settings.

![The Paths section of Server Configuration, listing the model folder names](../../Assets/guides/model-folders.png)

| Setting | Default folder | Put here |
| --- | --- | --- |
| `SDModelFolder` | `Stable-Diffusion` | Image checkpoints. |
| `SDLoraFolder` | `Lora` | LoRA files. |
| `SDVAEFolder` | `VAE` | VAE files. |
| `SDEmbeddingFolder` | `Embeddings` | Textual inversion embeddings. |
| `SDControlNetsFolder` | `controlnet;model_patches` | ControlNet and model patch files. |
| `SDClipFolder` | `text_encoders;clip` | Text encoders such as CLIP and T5. |
| `SDClipVisionFolder` | `clip_vision` | Vision encoders for IP-Adapter and similar controls. |

A setting with a semicolon searches each listed folder.

Video models do not share one folder. Each family has its own location. For example, LTX-Video and LTX-2.3 go in `Stable-Diffusion`, while LTX-2.5 and HunyuanVideo go in `diffusion_models`. Check your family's section in SwarmUI's [video model guide](https://github.com/mcmonkeyprojects/SwarmUI/blob/master/docs/Video%20Model%20Support.md) before you copy a video file.

## Add a checkpoint

1. Copy the checkpoint into the folder that matches its type. Image checkpoints go in `Stable-Diffusion`.
2. Refresh the model list in SwarmUI.
3. Select the file. Choose the main checkpoint, not a VAE or text encoder.

## Some models ship as a folder

Some families, such as Lance 3B, are distributed as a folder of sharded files with an `llm_config.json`. Copy the whole folder into the model folder and refresh the list. Do not copy only one of its files.

Open Vision Banana ships as a diffusers folder of shards (`diffusion_pytorch_model-0000N-of-0000M.safetensors` beside their index, `config.json` and `merge_manifest.json`). Its weights have FLUX.2 Klein's shape, so the backend recognises it the way the engine does. The weights decide whether it is the 4B or the 9B, and a signature beside them says it is OVB rather than plain Klein. Any of these works:

- **The release folder as downloaded.** Copy the checkpoint's `transformer` folder with everything in it, for example `Stable-Diffusion/Open-Vision-Banana/final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer/` (or the 9B's `checkpoint-coco86750-w25/transformer/`). Its `merge_manifest.json` (format `open_visionbanana.diffusers_transformer_merge.v1`) lists the shards and marks them as OVB. Keep it beside them. The parent folders can have any names.
- **The engine's own download** (`OpenVisionBanana/OVB-4B-zeroshot/`) works as it is: newer engines fetch the manifest with the shards, and the folder's name says OVB in either case.
- **A folder named for it.** Shards copied without their manifest must sit in a folder whose name carries `ovb` and the size as whole words, split on `-`, `_`, `.` or spaces: `OVB-4B-zeroshot`, `ovb_9b`.
- **A single file** must carry them in its own name: `ovb-4b.safetensors`.

If SwarmUI listed the OVB shards before this extension knew OVB, it keeps them with no architecture: SwarmUI caches a model's class until the file changes. The backend still runs them as OVB when their weights can be read (a safetensors header or `config.json` showing the Klein base the name or manifest says; a name alone is not enough), but the gen page shows the right parameters only after **Utilities** > **Reset Model Metadata** (or after the files change) and a model refresh.

The manifest marks only the files it lists, so a plain Klein file copied beside it stays Klein. `ovb` in a folder and `4b` in a file name do not add up. A file's folder counts only for a set of shards, and a folder above the shard folder counts only when it holds `model_index.json`. The size in a name must match the weights: `ovb-9b` on Klein 4B weights is not OVB. Each shard is listed as Open Vision Banana 4B or 9B; pick any one, and the whole set loads. No conversion is needed. OVB shares its Klein base's compat class, so Klein LoRAs list as compatible.

FastFrames (Apple, text-to-video) is a folder of three files: the generator (`framewise-2step.pt` for S, `dit.safetensors` for L), `kv_refiner.safetensors` and `pixel_decoder.safetensors`. The engine downloads it to `FastFrames/fastframes-s/` and `FastFrames/fastframes-l/` in the model root, beside `Stable-Diffusion`. The backend adds that `FastFrames` folder to the model list, so it is listed as `fastframes-s/...` and `fastframes-l/...` with no copying. A FastFrames folder copied into `Stable-Diffusion` works too. Pick any file of the folder; the backend runs the generator beside it. In a generation request, `"model": "fastframes-s"` (or `fastframes-l`) is enough: SwarmUI itself picks the shortest listed name that contains the text, so use the full id, since `fastframes` alone matches L's `dit` first. The backend's own routes (probe, defaults, features) accept only the exact ids `fastframes-s` and `fastframes-l` besides full names, and refuse an id that two listed folders share. The folder is added again after a **Paths** change in Server Configuration, with no manual refresh.

Details of the added folder:

- It is added only when it exists, once per model root (an empty ModelRoot setting is SwarmUI's `Models`). It is not added when a scanned folder already holds it (a FastFrames folder copied into `Stable-Diffusion`), or when a scanned folder lies inside it (an SDModelFolder entry pointing into `FastFrames/fastframes-s`, which would otherwise list each file twice). Folder names compare ignoring case on Windows and macOS only.
- Like every scanned folder, SwarmUI recreates it (empty) on each refresh if it is deleted while listed, and with `Metadata > ModelMetadataPerFolder` on it writes its `model_metadata.ldb` cache files into `FastFrames/fastframes-s/` and `FastFrames/fastframes-l/`.
- **Utilities > Pickle To Safetensors** skips it: that tool converts every `.pt` it finds and moves the original into `backups/`, which would leave an empty `framewise-2step.safetensors` and move the S generator away. The backend replaces SwarmUI's route with one that leaves the FastFrames folders out. A FastFrames folder you copied into `Stable-Diffusion` is not protected: do not run that tool on Stable-Diffusion models then.

With its default settings SwarmUI hashes the selected `.safetensors` file on first use and writes the hash into its header (`Metadata > ImageMetadataIncludeModelHash`). That reads and rewrites `kv_refiner.safetensors`, or the whole 28.6 GB `dit.safetensors` for L, and changes its sha256 from the catalog's; the weights still load. To keep the files as downloaded, turn on `Metadata > EditMetadataWriteJSON` before the first run (SwarmUI then writes the metadata to a `.swarm.json` beside the file), or turn off `ImageMetadataIncludeModelHash`. Do not make the files read-only instead: SwarmUI does not catch the failed write, so the generation fails.

## Ming-Image 0.2 Design

Ming-Image 0.2 Design (text to image, RGBA output) is a diffusion model plus a Ling text encoder and a VAE.

- **The transformer** goes in `Stable-Diffusion` (or `diffusion_models`, which SwarmUI also scans). Use the Comfy-Org int8 ConvRot file, `ming_image_0.2_design_int8_convrot.safetensors`, or the bf16 file of the same release. The backend classes a file as Ming-Image 0.2 only when the engine recognises its SHA-256. A file name such as `ming_image_0.2_...` does not count. A file the engine does not recognise is listed as Ming-Image 0.1, and generating it is refused by name.
- **The Ling text encoder** goes in `text_encoders`. Pick it in the Generate tab under **Ling Model**. If you leave it empty, the engine uses its own copy, `text_encoders/Ming-Image/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors`, and downloads it on the first generation if it is missing (about 19.5 GB).
- **The VAE** goes in `VAE`. The engine uses its own VAE, `VAE/ming_image_vae_bf16.safetensors`, and downloads it if it is missing. Choosing a VAE in SwarmUI is refused: the package's own VAE is used.

Ming-Image 0.2 Design generates text to image only. LoRAs, ControlNet, Init Image, inpainting, a refiner, the restore, SeedVR, upscale and Remove Background passes, a negative prompt and a VAE override are refused by name.

## Companion files

Some models need a text encoder or VAE in addition to the checkpoint. Check the model's page for the files it needs. Place each file in its matching folder above, then choose it in the Generate tab when SwarmUI asks for it.

## Next step

Continue to [05: Multi-GPU](05-Multi-GPU.md) if you have a second card, or to [06: Troubleshooting](06-Troubleshooting.md) if a model is still missing.
