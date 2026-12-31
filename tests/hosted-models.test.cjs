// node --test tests/hosted-models.test.cjs with playwright-core and Chromium installed.
const assert = require('node:assert/strict');
const { test } = require('node:test');
const { join } = require('node:path');
const { chromium } = require('playwright-core');

test('Hosted and AudioLab selections skip local recipe requests and release local controls', async t => {
    const browser = await chromium.launch();
    t.after(() => browser.close());
    const page = await browser.newPage();
    await page.setContent(`
        <input id="input_videoframes">
        <script>
          let featureSetChangers = [], backendsRevisedCallbacks = [], requests = [];
          let currentBackendFeatureSet = ['hartsyinference', 'fal_api'];
          let currentModelHelper = {}, gen_param_types = [{id: 'loras', feature_flag: 'original'}];
          function reviseBackendFeatureSet() {}
          function genericRequest(route, args, done) {
              requests.push([route, args.model_name]);
              done({success: true, features: [], descriptor: {$type: 'video', defaults: {frames: 81}}});
          }
        </script>`);
    await page.addScriptTag({ path: join(__dirname, '../Assets/hartsy-params.js') });
    function select(model, arch) {
        return page.evaluate(([name, id]) => {
            currentModelHelper = {curModel: name, curArch: id, curCompatClass: id};
            const [flags] = featureSetChangers[0]();
            return {
                requests: requests.splice(0),
                placeholder: document.getElementById('input_videoframes').placeholder,
                gate: gen_param_types[0].feature_flag,
                flags
            };
        }, [model, arch]);
    }

    const hosted = {requests: [], placeholder: '', gate: 'original', flags: []};
    assert.deepEqual(await select('API Models/Fal/ByteDance/seedance-2.5-t2v', 'fal_api'), hosted);
    const local = 'local/wan.safetensors';
    assert.deepEqual((await select(local, 'wan')).requests, [
        ['HartsyInferenceGetModelFeatures', local],
        ['HartsyInferenceGetModelDefaults', local]
    ]);
    const resolved = await select(local, 'wan');
    assert.equal(resolved.placeholder, '81');
    assert.equal(resolved.gate, '__hartsy_unsupported__');
    assert.deepEqual(await select('API Models/Fal/Kling/kling-4.5-preview-t2v', 'fal_api'), hosted);
    assert.deepEqual(await select('API Models/Other/iris-z', 'stable-diffusion'), hosted);
    assert.deepEqual(await select('Audio Models/GroovaMusic/groovamusic', 'groovamusic_music'), hosted);
    assert.deepEqual(await select(local, 'wan'), resolved);
});
