// Local clip tools run independently of the selected prompt model.
function hartsyClipEditor(id, title, route) {
    const pix = id === 'hartsy_pixrenderer';
    return {
        panel: null,
        refresh() {
            const enabled = currentBackendFeatureSet.includes(id);
            if (!this.panel && enabled && typeof registerNewTool === 'function') {
                this.panel = registerNewTool(id, title);
                this.build(this.panel);
            }
            if (!this.panel) {
                return;
            }
            const option = toolSelector.querySelector(`option[value="${id}"]`);
            option.hidden = !enabled;
            option.disabled = !enabled;
            if (!enabled && toolSelector.value === id) {
                disableSelectedTool();
            }
        },
        build(panel) {
            panel.innerHTML = `<section class="hartsy-loxi">
                <h4>${title}</h4>
                <p>${pix ? 'Describe the result and supply a motion guide such as a depth or edge video. Use a constant frame rate. The silent output is 1280 × 704.'
                    : 'Replace the person in a short clip. Choose a portrait and a constant-rate video. The preview is silent.'}</p>
                ${pix ? '<label>Prompt<textarea name="prompt" rows="3" maxlength="2048" required></textarea></label>' : ''}
                <div class="hartsy-loxi-pair">
                    <label>${pix ? 'Optional reference · 1280 × 704' : 'Reference · PNG or JPEG'}<input type="file" accept="image/png,image/jpeg"><img alt="Reference" hidden></label>
                    <label>Motion · MP4 or WebM<input type="file" accept="video/mp4,video/webm"><video muted controls playsinline hidden></video></label>
                    <div class="hartsy-loxi-result" hidden>
                        <a download="${pix ? 'pixrenderer' : 'loxi-preview'}.mp4">Download MP4</a>
                        <video controls playsinline loop></video>
                    </div>
                </div>
                <div class="hartsy-loxi-controls">
                    ${pix ? `<label>Reference role<select name="mode">
                        <option value="appearance">Appearance</option>
                        <option value="first">First frame</option>
                    </select></label>
                    <label>Structure strength<input type="number" name="strength" min="0.25" max="1" step="0.01" value="1" required></label>
                    <label>Schedule<select name="schedule"><option value="standard">Standard</option><option value="fast">Fast</option></select></label>`
                    : `<label>Size<select name="size">
                        <option value="portrait">Portrait · 256 × 448</option>
                        <option value="landscape">Landscape · 448 × 256</option>
                        <option value="small">Draft · 144 × 256</option>
                    </select></label>`}
                    <label>Frames${pix ? '<input name="frames" type="number" min="2" max="161" value="121" required>' : '<select name="frames"></select>'}</label>
                    <label>Seed<input name="seed" type="number" value="${pix ? 42 : 43}" min="0" max="2147483647" step="1" required></label>
                </div>
                <button type="button" class="basic-button">Render preview</button>
                <output aria-live="polite"></output>
            </section>`;
            const root = panel.querySelector('section');
            const files = [...root.querySelectorAll('input[type=file]')];
            const size = root.querySelector('[name=size]');
            const frames = root.querySelector('[name=frames]');
            const seed = root.querySelector('[name=seed]');
            const prompt = root.querySelector('textarea');
            const fields = [...root.querySelectorAll('[name]')];
            const run = root.querySelector('button');
            const message = root.querySelector('output');
            const preview = root.querySelector('.hartsy-loxi-result');
            const output = preview.querySelector('video');
            const link = root.querySelector('a');
            for (let n = 5; !pix && n <= 45; n += 4) {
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
            const controls = [...files, ...fields, run];
            const busy = value => controls.forEach(field => field.disabled = value);
            for (const field of fields) {
                field.oninput = clear;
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
                if (!files[1].files.length || (pix ? !prompt.value.trim() : !files[0].files.length) || !fields.every(field => field.reportValidity())) {
                    message.textContent = pix ? 'Choose a motion guide, enter a prompt and check the settings.'
                        : 'Choose both files and a whole-number seed from 0 to 2147483647.';
                    return;
                }
                clear();
                busy(true);
                message.textContent = 'Rendering locally. Use Swarm Interrupt to cancel.';
                try {
                    const [image, video] = await Promise.all(files.map(input => input.files.length ? dataUrl(input.files[0]) : ''));
                    const settings = pix ? {
                        prompt: prompt.value, mode: root.querySelector('[name=mode]').value,
                        strength: Number(root.querySelector('[name=strength]').value),
                        fast: root.querySelector('[name=schedule]').value === 'fast',
                    } : { size: size.value };
                    const args = { image, video, ...settings, frames: Number(frames.value), seed: Number(seed.value) };
                    const result = await new Promise((resolve, reject) => genericRequest(route, args, resolve, 0, reject));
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
}
const HartsyLoxiEditor = hartsyClipEditor('hartsy_loxi', 'Loxi-Edit', 'HartsyInferenceLoxiEdit');
const HartsyPixRenderer = hartsyClipEditor('hartsy_pixrenderer', 'PixRenderer', 'HartsyInferencePixRenderer');
featureSetChangers.push(() => {
    HartsyLoxiEditor.refresh();
    HartsyPixRenderer.refresh();
    return [[], []];
});
