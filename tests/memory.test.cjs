// node --test tests/memory.test.cjs with playwright-core and Chromium installed.
const assert = require('node:assert/strict');
const { test } = require('node:test');
const { join } = require('node:path');
const { chromium } = require('playwright-core');

async function card(t, settings) {
    const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH });
    t.after(() => browser.close());
    const page = await browser.newPage();
    page.setDefaultTimeout(4000);
    await page.setContent(`
        <div id="backends_list"><div id="backend-card-1"><div class="card-body"></div></div></div>
        <script>
            let sessionReadyCallbacks = [], backendsRevisedCallbacks = [];
            let backends_loaded = {1: {id: 1, type: 'hartsyinference'}};
            let backend_types = {hartsyinference: {settings: [{name: 'TextEncoderGpuId', values: ['', '0', '1']}]}};
            function translate(text) { return text; }
            function createDiv(id, className) { return Object.assign(document.createElement('div'), {className}); }
            let gpuRequests = [];
            function genericRequest(route, args, done) {
                if (route !== 'HartsyInferenceListGpus') throw new Error(route);
                gpuRequests.push(args.compute_backend);
                done({kind: 'cuda', values: ['0', '1'], names: ['First', 'Second']});
            }
        </script>`);
    await page.evaluate(saved => {
        backends_loaded[1].settings = saved;
        for (const [name, value] of Object.entries(saved)) {
            const row = document.querySelector('.card-body').appendChild(createDiv(null, 'auto-input'));
            const options = name === 'ComputeBackend' ? ['cuda', 'auto', 'vulkan', 'cpu'] : name === 'GPU_ID' ? ['0', '1']
                : name.endsWith('GpuId') ? ['', '0', '1'] : null;
            const field = row.appendChild(document.createElement(options ? 'select' : 'input'));
            field.id = 'setting-' + name;
            field.dataset.name = name;
            if (options) {
                for (const key of options) field.add(new Option(key || 'None', key));
                if (options.includes(value)) field.value = value;
            }
            else if (typeof value === 'boolean') {
                field.type = 'checkbox';
                field.checked = value;
            }
            else field.value = value;
        }
    }, {ComputeBackend: 'cuda', GPU_ID: '0', TextEncoderGpuId: '', VaeGpuId: '', DitShardGpuId: '', CfgParallelGpuId: '', ...settings});
    await page.addScriptTag({ path: join(__dirname, '../Assets/hartsy-backend-card.js') });
    await page.evaluate(() => sessionReadyCallbacks[0]());
    return page;
}

test('Memory fields keep their saved names, ids and values when a backend card is organized', async t => {
    const saved = {
        AllowedDevices: 'cuda:0,cuda:1', AllowMultiGpu: false, AllowCpuOffload: false, AllowStorageOffload: true,
        VramLimit: '10GiB', VramReserve: '512MiB', RamLimit: '20000000000', RamReserve: '2GiB', PinnedRamLimit: '0'
    };
    const page = await card(t, saved);
    const section = page.locator('.hartsy-card-section-memory');
    assert.equal(await section.locator('.hartsy-card-section-body').isVisible(), true);
    assert.match(await section.locator('a').getAttribute('href'), /03-Backend-Settings\.md#memory-limits$/);
    const fields = section.locator('[data-name]');
    assert.deepEqual(await fields.evaluateAll(items => items.map(item => item.id)), Object.keys(saved).map(name => 'setting-' + name));
    assert.deepEqual(await fields.evaluateAll(items => Object.fromEntries(items.map(item =>
        [item.dataset.name, item.type === 'checkbox' ? item.checked : item.value]))), saved);
    assert.equal(await page.locator('.hartsy-card-section-multigpu .hartsy-card-section-notice').isVisible(), false);
});

test('Disabling multiple GPUs warns about manual secondary placements without changing them', async t => {
    const page = await card(t, {AllowMultiGpu: false, VaeGpuId: '3'});
    const allow = page.locator('#setting-AllowMultiGpu');
    const notice = page.locator('.hartsy-card-section-multigpu .hartsy-card-section-notice');
    const vae = page.locator('#setting-VaeGpuId');
    assert.equal(await notice.isVisible(), true);
    assert.match(await notice.innerText(), /Allow multiple GPUs is off/);
    assert.equal(await vae.inputValue(), '3');
    assert.equal(await vae.locator('option:checked').isDisabled(), false);
    await allow.check();
    assert.equal(await notice.isVisible(), false);
    assert.equal(await vae.inputValue(), '3');
    await allow.uncheck();
    assert.equal(await notice.isVisible(), true);
    assert.equal(await vae.inputValue(), '3');
    await vae.selectOption('');
    assert.equal(await notice.isVisible(), false);
    for (const name of ['TextEncoderGpuId', 'VaeGpuId', 'DitShardGpuId', 'CfgParallelGpuId']) {
        const field = page.locator('#setting-' + name);
        await field.selectOption('1');
        assert.match(await notice.innerText(), /Allow multiple GPUs is off/);
        assert.equal(await field.inputValue(), '1');
        await field.selectOption('');
        assert.equal(await notice.isVisible(), false);
    }
});

test('A saved main GPU in a secondary field keeps the existing main GPU notice only', async t => {
    const page = await card(t, {AllowMultiGpu: false, VaeGpuId: '0'});
    const notice = page.locator('.hartsy-card-section-multigpu .hartsy-card-section-notice');
    assert.match(await notice.innerText(), /names the main GPU/);
    assert.doesNotMatch(await notice.innerText(), /Allow multiple GPUs is off/);
});

test('Auto with an allowed list leaves GPU zero available for secondary use and warns about ambiguous placements', async t => {
    const page = await card(t, {ComputeBackend: 'auto', AllowedDevices: 'cuda:1,cuda:0', AllowMultiGpu: false, VaeGpuId: '0'});
    const gpu = page.locator('#setting-GPU_ID');
    const vae = page.locator('#setting-VaeGpuId');
    const notice = page.locator('.hartsy-card-section-multigpu .hartsy-card-section-notice');
    assert.equal(await gpu.inputValue(), '0');
    assert.match(await gpu.locator('option:checked').textContent(), /Auto.*allowed GPU/);
    assert.match(await notice.innerText(), /Allow multiple GPUs is off.*Auto selects/);
    assert.doesNotMatch(await notice.innerText(), /names the main GPU/);
    await gpu.selectOption('1');
    assert.match(await vae.locator('option[value="1"]').textContent(), /main GPU/);
    await gpu.selectOption('0');
    assert.equal(await vae.inputValue(), '0');
    await vae.selectOption('');
    assert.equal(await notice.isVisible(), false);
    for (const key of ['0', '1']) {
        const option = vae.locator(`option[value="${key}"]`);
        assert.equal(await option.isDisabled(), false);
        assert.doesNotMatch(await option.textContent(), /main GPU/);
        await vae.selectOption(key);
        assert.match(await notice.innerText(), /Auto selects/);
    }
    await page.locator('#setting-AllowMultiGpu').check();
    assert.equal(await notice.isVisible(), false);
    assert.equal(await vae.inputValue(), '1');
});

test('A Vulkan or ambiguous primary does not silently clear a matching CUDA ordinal', async t => {
    const page = await card(t, {ComputeBackend: 'auto', AllowedDevices: 'vulkan:0,vulkan:1', VaeGpuId: '1'});
    const vae = page.locator('#setting-VaeGpuId');
    const gpu = page.locator('#setting-GPU_ID');
    const allowed = page.locator('#setting-AllowedDevices');
    const notice = page.locator('.hartsy-card-section-multigpu .hartsy-card-section-notice');
    await gpu.selectOption('1');
    assert.equal(await vae.inputValue(), '1');
    assert.match(await notice.innerText(), /need the CUDA compute backend/);
    assert.doesNotMatch(await vae.locator('option:checked').textContent(), /main GPU/);
    await allowed.fill('vulkan:1,cuda:1');
    await allowed.blur();
    await gpu.selectOption('0');
    await gpu.selectOption('1');
    assert.equal(await vae.inputValue(), '1');
    assert.match(await notice.innerText(), /Auto may select Vulkan/);
    await vae.selectOption('');
    assert.equal(await notice.isVisible(), false);
});

test('Editing the allowed list updates Auto without relabeling a pinned CUDA zero', async t => {
    const page = await card(t, {ComputeBackend: 'auto', AllowedDevices: '', AllowMultiGpu: false, TextEncoderGpuId: '0'});
    const allowed = page.locator('#setting-AllowedDevices');
    const primary = page.locator('#setting-GPU_ID option:checked');
    const notice = page.locator('.hartsy-card-section-multigpu .hartsy-card-section-notice');
    for (const value of ['cuda:1,cuda:0', ' Auto ', 'cuda:1,cuda:0', '', 'cuda:1,cuda:0']) {
        await allowed.fill(value);
        await allowed.blur();
        if (value.startsWith('cuda')) {
            assert.match(await primary.textContent(), /Auto/);
            assert.match(await notice.innerText(), /Auto selects/);
        }
        else {
            assert.equal(await primary.textContent(), 'First');
            assert.match(await notice.innerText(), /names the main GPU/);
        }
    }
    await page.locator('#setting-ComputeBackend').selectOption('cuda');
    assert.equal(await primary.textContent(), 'cuda:0');
    assert.match(await notice.innerText(), /names the main GPU/);
    assert.equal(await page.locator('#setting-TextEncoderGpuId').inputValue(), '0');
});

test('Restricted Auto names each permitted API and exposes ordinals absent from the global CUDA list', async t => {
    const page = await card(t, {ComputeBackend: 'auto', AllowedDevices: 'Vulkan:2, vulkan:1, cuda:1', GPU_ID: '2'});
    const gpu = page.locator('#setting-GPU_ID');
    assert.deepEqual(await gpu.locator('option').allTextContents(),
        ['Auto (first usable allowed GPU)', 'vulkan:2', 'vulkan:1 or cuda:1']);
    assert.equal(await gpu.inputValue(), '2');
    await gpu.selectOption('1');
    assert.equal(await gpu.locator('option:checked').textContent(), 'vulkan:1 or cuda:1');
    assert.deepEqual(await page.evaluate(() => gpuRequests), []);
});

test('Vulkan zero names the first permitted device and changing the list keeps conflicting pins visible', async t => {
    const page = await card(t, {ComputeBackend: 'vulkan', AllowedDevices: 'cuda:1, vulkan:02, vulkan:0'});
    const gpu = page.locator('#setting-GPU_ID');
    const notice = page.locator('.hartsy-card-section-basics .hartsy-card-section-notice');
    assert.deepEqual(await gpu.locator('option').allTextContents(), ['Auto (vulkan:2)', 'vulkan:2']);
    await page.locator('#setting-ComputeBackend').selectOption('cuda');
    assert.equal(await gpu.inputValue(), '0');
    assert.match(await notice.innerText(), /outside Allowed GPUs/);
    await gpu.selectOption('1');
    assert.equal(await notice.isVisible(), false);
    assert.deepEqual(await gpu.locator('option').allTextContents(), ['cuda:1']);
    const allowed = page.locator('#setting-AllowedDevices');
    for (const [list, warning] of [['vulkan:1', /no cuda device/], ['cuda:0,cuda:00', /distinct/], ['cuda:1,', /distinct/]]) {
        await allowed.fill(list);
        await allowed.blur();
        assert.match(await notice.innerText(), warning);
        assert.equal(await gpu.inputValue(), '1');
    }
    assert.deepEqual(await page.evaluate(() => gpuRequests), []);
});
