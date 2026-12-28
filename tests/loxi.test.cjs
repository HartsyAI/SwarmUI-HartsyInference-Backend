// node --test tests/loxi.test.cjs with playwright-core and Chromium.
const assert = require('node:assert/strict');
const { test } = require('node:test');
const { join } = require('node:path');
const { chromium } = require('playwright-core');

test('Clip tools follow capabilities, upload each file once and clear stale previews', async t => {
    const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH });
    t.after(() => browser.close());
    const page = await browser.newPage({ viewport: { width: 390, height: 840 } });
    page.setDefaultTimeout(4000);
    await page.setContent(`
        <select id="tools"><option value="">None</option></select>
        <script>
        let toolSelector = document.querySelector('select');
        let featureSetChangers = [], currentBackendFeatureSet = [];
        let calls = [], done;
        function genericRequest(route, args, cb) { calls.push({route,args}); done = cb; }
        function disableSelectedTool() { toolSelector.value = ''; }
        function registerNewTool(id, name) {
            toolSelector.add(new Option(name, id));
            return document.body.appendChild(document.createElement('div'));
        }
        </script>`);
    await page.addStyleTag({ path: join(__dirname, '../Assets/hartsy-loxi.css') });
    await page.addScriptTag({ path: join(__dirname, '../Assets/hartsy-loxi.js') });
    assert.deepEqual(await page.evaluate(() => featureSetChangers[0]()), [[], []]);
    assert.equal(await page.locator('section').count(), 0);
    await page.evaluate(() => {
        currentBackendFeatureSet.push('hartsy_loxi');
        featureSetChangers[0]();
        featureSetChangers[0]();
        toolSelector.value = 'hartsy_loxi';
    });
    const button = page.locator('button');
    assert.equal(await button.count(), 1);
    const fields = page.locator('input[type=file]');
    await fields.nth(0).setInputFiles({ name:'ref.png', mimeType:'image/png', buffer:Buffer.from([1,2]) });
    await fields.nth(1).setInputFiles({ name:'drive.mp4', mimeType:'video/mp4', buffer:Buffer.from([3,4]) });
    await button.click();
    await page.waitForFunction(() => calls.length === 1);
    assert.equal(await button.isDisabled(), true);
    assert.deepEqual(await page.evaluate(() => calls[0]), {
        route: 'HartsyInferenceLoxiEdit',
        args: { image:'data:image/png;base64,AQI=', video:'data:video/mp4;base64,AwQ=', size:'portrait', frames:9, seed:43 },
    });
    await page.evaluate(() => done({ success:false, error:'Interrupted' }));
    await page.waitForFunction(() => document.querySelector('output').textContent === 'Interrupted');
    assert.equal(await button.isEnabled(), true);
    await button.click();
    await page.waitForFunction(() => calls.length === 2);
    await page.evaluate(() => done({ success:true, video:'data:video/mp4;base64,AwQ=', elapsed_seconds:4, frames:9, fps:25, seed:43 }));
    await page.locator('a').waitFor({ state:'visible' });
    assert.match(await page.locator('output').innerText(), /9 frames at 25.00 fps/);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.locator('[name=frames]').selectOption('5');
    assert.equal(await page.locator('a').getAttribute('href'), null);
    await page.evaluate(() => { currentBackendFeatureSet = []; featureSetChangers[0](); });
    assert.equal(await page.locator('#tools').inputValue(), '');
    assert.equal(await page.locator('#tools option').last().isDisabled(), true);

    await page.evaluate(() => {
        currentBackendFeatureSet.push('hartsy_pixrenderer');
        featureSetChangers[0]();
        featureSetChangers[0]();
    });
    const pix = page.locator('section').filter({ hasText: 'PixRenderer' });
    assert.equal(await pix.count(), 1);
    await pix.locator('textarea').fill('A moving orange ball');
    await pix.locator('input[type=file]').last().setInputFiles({ name:'guide.mp4', mimeType:'video/mp4', buffer:Buffer.from([3,4]) });
    await pix.locator('[name=schedule]').selectOption('fast');
    await pix.locator('button').click();
    await page.waitForFunction(() => calls.length === 3);
    assert.deepEqual(await page.evaluate(() => calls[2]), {
        route: 'HartsyInferencePixRenderer',
        args: { prompt:'A moving orange ball', image:'', mode:'appearance', video:'data:video/mp4;base64,AwQ=',
            strength:1, fast:true, frames:121, seed:42 },
    });
    const refusal = "PixRenderer cannot run with this backend's memory settings (disabled CPU offload). Choose a compatible backend.";
    await page.evaluate(error => done({ success:false, error }), refusal);
    await pix.getByText(refusal, { exact: true }).waitFor({ state:'visible' });
    assert.equal(await pix.locator('button').isEnabled(), true);
    assert.equal(await page.evaluate(() => calls.length), 3);
    await pix.locator('button').click();
    await page.waitForFunction(() => calls.length === 4);
    await page.evaluate(() => done({ success:true, video:'data:video/mp4;base64,AwQ=', elapsed_seconds:45, frames:121, fps:24, seed:42 }));
    await pix.locator('a').waitFor({ state:'visible' });
    await pix.locator('textarea').fill('A new prompt');
    assert.equal(await pix.locator('a').getAttribute('href'), null);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);

    await page.evaluate(() => {
        currentBackendFeatureSet.push('hartsy_wearact');
        featureSetChangers[0]();
    });
    const wear = page.locator('section').filter({ hasText: 'WearAct' });
    assert.equal(await wear.count(), 1);
    const wearFrames = wear.locator('[name=frames]');
    await wearFrames.fill('1');
    assert.equal(await wearFrames.evaluate(input => input.validity.rangeUnderflow), true);
    await wear.locator('textarea').fill('Apply the blue jacket');
    await wear.locator('input[type=file]').first().setInputFiles([
        { name: 'front.png', mimeType: 'image/png', buffer: Buffer.from([1, 2]) },
        { name: 'back.jpg', mimeType: 'image/jpeg', buffer: Buffer.from([5, 6]) },
    ]);
    await wear.locator('input[type=file]').last().setInputFiles({
        name: 'driver.mp4', mimeType: 'video/mp4', buffer: Buffer.from([3, 4]),
    });
    await wear.locator('[name=size]').selectOption('long');
    await wearFrames.fill('10');
    await wear.locator('button').click();
    await page.waitForFunction(() => calls.length === 5);
    assert.deepEqual(await page.evaluate(() => calls[4]), {
        route: 'HartsyInferenceWearAct',
        args: { garments: ['data:image/png;base64,AQI=', 'data:image/jpeg;base64,BQY='],
            video: 'data:video/mp4;base64,AwQ=', prompt: 'Apply the blue jacket', size: 'long', frames: 10, seed: 43 },
    });
    await page.evaluate(() => done({ success: true, video: 'data:video/mp4;base64,AwQ=', elapsed_seconds: 12,
        frames: 10, fps: 23.976, seed: 43 }));
    await wear.locator('a').waitFor({ state: 'visible' });
    assert.match(await wear.locator('output').innerText(), /10 frames at 23.98 fps/);
    assert.equal(await wear.locator('a').getAttribute('download'), 'wearact.mp4');
    await wear.locator('textarea').fill('Apply the red jacket');
    assert.equal(await wear.locator('a').getAttribute('href'), null);
});
