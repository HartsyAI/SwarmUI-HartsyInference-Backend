// node --test tests/loxi.test.cjs with playwright-core and Chromium.
const assert = require('node:assert/strict');
const { test } = require('node:test');
const { join } = require('node:path');
const { chromium } = require('playwright-core');

test('Loxi tool follows capabilities, uploads the selected files once and clears stale previews', async t => {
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
});
