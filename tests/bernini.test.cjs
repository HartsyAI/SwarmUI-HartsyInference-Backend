// node --test tests/bernini.test.cjs with playwright-core and Chromium installed.
const assert = require('node:assert/strict');
const { test } = require('node:test');
const { join } = require('node:path');
const { chromium } = require('playwright-core');

test('Only a resolved Bernini model can scrub the first prompt video', async t => {
    const browser = await chromium.launch();
    t.after(() => browser.close());
    const page = await browser.newPage();
    page.setDefaultTimeout(3000);
    await page.setContent(`
        <div id="alt_prompt_image_area"><img class="alt-prompt-image">
          <video class="alt-prompt-image" src="data:video/mp4;base64,AAAA"></video>
          <video class="alt-prompt-image" src="data:video/mp4;base64,AQAA"></video>
        </div>
        <div class="auto-input"><input id="input_editstartseconds"></div>
        <div class="auto-input"><input id="input_editendseconds"></div>
        <script>
          let featureSetChangers = [], backendsRevisedCallbacks = [], updates = [];
          function translate(s) { return s; }
          function triggerChangeFor(field) { updates.push(field.id); }
          function reviseBackendFeatureSet() {}
          function genericRequest(route, args, cb) { cb({success: true, features: ['referenceimages','referencevideos'], bernini: true}); }
        </script>`);
    await page.addScriptTag({ path: join(__dirname, '../Assets/hartsy-params.js') });
    const flags = await page.evaluate(() => {
        HartsyModelFeatures.request('custom', 'wan');
        const info = HartsyModelFeatures.info('custom', 'wan');
        const edit = HartsyParamConfig.activeFlags('wan-21-1_3b', 'custom', ['referencevideos'], info);
        const animate = HartsyParamConfig.activeFlags('wan-21-14b', 'animate', ['drivingvideo'], { bernini: false });
        HartsyEditPreview.refresh(edit.includes('hartsy_bernini'));
        HartsyEditPreview.refresh(true);
        return { edit, animate };
    });
    assert.ok(flags.edit.includes('hartsy_bernini'));
    assert.ok(!flags.edit.includes('hartsy_wan_animate'));
    assert.ok(!flags.animate.includes('hartsy_bernini'));
    assert.ok(flags.animate.includes('hartsy_wan_animate'));
    const preview = page.locator('.hartsy-edit-preview video');
    assert.equal(await preview.count(), 1);
    assert.match(await preview.getAttribute('src'), /AAAA$/);
    await preview.evaluate(v => v.currentTime = 0.25);
    await page.getByText('Set start').click();
    await preview.evaluate(v => v.currentTime = 0.75);
    await page.getByText('Set end').click();
    assert.equal(await page.locator('#input_editstartseconds').inputValue(), '0.250');
    assert.equal(await page.locator('#input_editendseconds').inputValue(), '0.750');
    await page.evaluate(() => document.querySelector('video.alt-prompt-image').remove());
    assert.match(await preview.getAttribute('src'), /AQAA$/);
    await page.evaluate(() => HartsyEditPreview.refresh(false));
    assert.equal(await preview.count(), 0);
});
