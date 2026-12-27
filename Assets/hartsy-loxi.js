// Local Loxi previews run independently of the selected prompt model. Keep the source attachments intact.
const HartsyLoxiEditor = {
    panel: null,
    refresh() {
        const enabled = currentBackendFeatureSet.includes('hartsy_loxi');
        if (!this.panel && enabled && typeof registerNewTool === 'function') {
            this.panel = registerNewTool('hartsy_loxi', 'Loxi-Edit');
            this.build(this.panel);
        }
        if (!this.panel) {
            return;
        }
        const option = toolSelector.querySelector('option[value="hartsy_loxi"]');
        option.hidden = !enabled;
        option.disabled = !enabled;
        if (!enabled && toolSelector.value === 'hartsy_loxi') {
            disableSelectedTool();
        }
    },
    build(panel) {
        panel.innerHTML = `<section class="hartsy-loxi">
            <h4>Loxi-Edit</h4>
            <p>Replace the person in a short clip. Choose a portrait and a constant-rate video. The preview is silent.</p>
            <div class="hartsy-loxi-pair">
                <label>Reference · PNG or JPEG<input type="file" accept="image/png,image/jpeg"><img alt="Reference portrait" hidden></label>
                <label>Motion · MP4 or WebM<input type="file" accept="video/mp4,video/webm"><video muted controls playsinline hidden></video></label>
                <div class="hartsy-loxi-result" hidden>
                    <a download="loxi-preview.mp4">Download MP4</a>
                    <video controls playsinline loop></video>
                </div>
            </div>
            <div class="hartsy-loxi-controls">
                <label>Size<select name="size">
                    <option value="portrait">Portrait · 256 × 448</option>
                    <option value="landscape">Landscape · 448 × 256</option>
                    <option value="small">Draft · 144 × 256</option>
                </select></label>
                <label>Frames<select name="frames"></select></label>
                <label>Seed<input type="number" value="43" min="0" max="2147483647" step="1"></label>
            </div>
            <button type="button" class="basic-button">Render preview</button>
            <output aria-live="polite"></output>
        </section>`;
        const root = panel.querySelector('section');
        const files = [...root.querySelectorAll('input[type=file]')];
        const size = root.querySelector('[name=size]');
        const frames = root.querySelector('[name=frames]');
        const seed = root.querySelector('input[type=number]');
        const run = root.querySelector('button');
        const message = root.querySelector('output');
        const preview = root.querySelector('.hartsy-loxi-result');
        const output = preview.querySelector('video');
        const link = root.querySelector('a');
        for (let n = 5; n <= 45; n += 4) {
            frames.add(new Option(String(n), String(n), false, n === 9));
        }
        const clear = () => {
            output.pause();
            output.removeAttribute('src');
            output.load();
            link.removeAttribute('href');
            preview.hidden = true;
            message.textContent = '';
        };
        const controls = [...files, size, frames, seed, run];
        const busy = value => controls.forEach(field => field.disabled = value);
        for (const field of [size, frames, seed]) {
            field.onchange = clear;
        }
        files.forEach((input, i) => {
            const media = input.nextElementSibling;
            input.onchange = () => {
                clear();
                if (media.src) {
                    URL.revokeObjectURL(media.src);
                    media.removeAttribute('src');
                }
                const file = input.files[0];
                media.hidden = true;
                if (!file) {
                    return;
                }
                const limit = i ? 32 : 8;
                if (!input.accept.split(',').includes(file.type) || !file.size || file.size > limit * 1048576) {
                    message.textContent = `Choose a supported file up to ${limit} MiB.`;
                    input.value = '';
                    return;
                }
                media.src = URL.createObjectURL(file);
                media.hidden = false;
            };
        });
        const dataUrl = file => new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.onerror = reader.onabort = () => reject(new Error('Could not read that file.'));
            reader.readAsDataURL(file);
        });
        run.onclick = async () => {
            if (run.disabled) {
                return;
            }
            if (!files.every(input => input.files.length) || !seed.value || !seed.checkValidity()) {
                message.textContent = 'Choose both files and a whole-number seed from 0 to 2147483647.';
                return;
            }
            clear();
            busy(true);
            message.textContent = 'Rendering locally. Use Swarm Interrupt to cancel.';
            try {
                const [image, video] = await Promise.all(files.map(input => dataUrl(input.files[0])));
                const args = { image, video, size: size.value, frames: Number(frames.value), seed: Number(seed.value) };
                const result = await new Promise((resolve, reject) => genericRequest('HartsyInferenceLoxiEdit', args, resolve, 0, reject));
                if (!result?.success || !result.video?.startsWith('data:video/mp4;base64,')) {
                    throw new Error(result?.error || 'No MP4 preview was returned.');
                }
                link.href = result.video;
                output.src = result.video;
                preview.hidden = false;
                message.textContent = `${result.frames} frames at ${Number(result.fps).toFixed(2)} fps · ${result.elapsed_seconds} s · seed ${result.seed}`;
            }
            catch (error) {
                message.textContent = error?.message || String(error);
            }
            finally {
                busy(false);
            }
        };
    },
};
featureSetChangers.push(() => {
    HartsyLoxiEditor.refresh();
    return [[], []];
});
