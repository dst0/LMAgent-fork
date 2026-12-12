'use strict';
const test   = require('node:test');
const assert = require('node:assert/strict');
const { spawnSync } = require('node:child_process');
const path   = require('node:path');
const { htmlToMarkdown, extractMeta, stripTags, decodeHtmlEntities } = require('../exampleservers/web_fetch.js');

test('script/style/comments are removed, including malformed closers and nested tricks', () => {
    const cases = [
        '<p>ok</p><script>alert(1)</script >',
        '<p>ok</p><SCRIPT type="x">alert(1)</SCRIPT\n>',
        '<p>ok</p><style>body{}</style  >',
        '<p>ok</p><!-- <script>alert(1)</script> -->',
        '<p>ok</p><script>alert(1)',                 // unterminated
        '<p>ok</p><!-- never closed <script>alert(1)',
    ];
    for (const html of cases) {
        const out = htmlToMarkdown(html);
        assert.ok(!/alert\(1\)/.test(out), `leaked script body for ${JSON.stringify(html)} -> ${JSON.stringify(out)}`);
        assert.ok(out.startsWith('ok'), out);
    }
});

test('split-tag trick yields inert plain text, never an element', () => {
    // "<scr<script>" is one (unknown) element in HTML parsing, so its content is just text in markdown output.
    const out = htmlToMarkdown('<p>ok</p><scr<script>ipt>alert(1)</scr</script>ipt>');
    assert.ok(!/<\/?script/i.test(out), out);
});

test('no tag-looking markup survives as active content', () => {
    const out = htmlToMarkdown('<div><scr<b>ipt>x</scr</b>ipt><img src=x onerror=alert(1)><a href="javascript:alert(1)">click</a></div>');
    assert.ok(!/<script|onerror|javascript:/i.test(out), out);
    assert.ok(out.includes('click'));
});

test('entities are decoded exactly once (no double unescaping)', () => {
    assert.equal(decodeHtmlEntities('&amp;lt;script&amp;gt;'), '&lt;script&gt;');
    assert.equal(decodeHtmlEntities('&lt;b&gt; &amp; &quot;q&quot; &#39;s&#39; &#x41;&#66;'), '<b> & "q" \'s\' AB');
    assert.equal(decodeHtmlEntities('&#0; &#1114112; &#xD800;'), '     ');
    assert.equal(stripTags('<p>&amp;lt;b&amp;gt;</p>'), '&lt;b&gt;');
});

test('markdown conversion keeps structure', () => {
    const md = htmlToMarkdown('<body><h1>Title <i>x</i></h1><p>Para with <strong>bold</strong> and <a href="https://e.com/a?b=1&amp;c=2">link</a></p><ul><li>one</li><li>two</li></ul><pre>a\nb</pre><img alt="pic" src="x"><br>end</body>');
    assert.match(md, /^# Title x/);
    assert.ok(md.includes('**bold**'));
    assert.ok(md.includes('[link](https://e.com/a?b=1&c=2)'));
    assert.ok(md.includes('- one\n- two'));
    assert.ok(md.includes('```\na\nb\n```'));
    assert.ok(md.includes('[Image: pic]'));
});

test('non-content regions are dropped and main content is preferred', () => {
    const filler = 'word '.repeat(80);
    const md = htmlToMarkdown(`<html><head><title>T</title></head><body><nav>NAVTEXT</nav><header>HEAD</header><article><p>${filler}</p></article><footer>FOOT</footer></body></html>`);
    assert.ok(md.includes('word word'));
    for (const t of ['NAVTEXT', 'HEAD', 'FOOT']) assert.ok(!md.includes(t), t);
});

test('extractMeta prefers og tags and decodes entities', () => {
    const m = extractMeta('<title>Plain &amp; T</title><meta content="OG D" property="og:description"><meta name="description" content="d"><meta property="og:title" content="OG T">');
    assert.deepEqual(m, { title: 'OG T', description: 'OG D' });
    assert.deepEqual(extractMeta('<title>Only &amp; title</title>'), { title: 'Only & title', description: '' });
});

test('adversarial inputs finish quickly (linear time)', () => {
    const script = `
        const { htmlToMarkdown } = require(${JSON.stringify(path.join(__dirname, '..', 'exampleservers', 'web_fetch.js'))});
        const inputs = [
            '<'.repeat(200000), '<a '.repeat(50000), '<script>'.repeat(30000), '<!--'.repeat(50000),
            '&amp;'.repeat(100000), '<div>'.repeat(50000) + 'x', '<p class="content">'.repeat(20000),
            '<scr<script>'.repeat(20000), ' \\t'.repeat(200000),
        ];
        const t = Date.now();
        for (const i of inputs) htmlToMarkdown(i);
        process.stdout.write(String(Date.now() - t));
    `;
    const r = spawnSync(process.execPath, ['-e', script], { timeout: 30000, encoding: 'utf8' });
    assert.equal(r.error, undefined, String(r.error));
    assert.equal(r.status, 0, r.stderr);
    assert.ok(Number(r.stdout) < 10000, `took ${r.stdout}ms`);
});

test('module can be required without starting the stdio server', () => {
    const r = spawnSync(process.execPath, ['-e', "require('./exampleservers/web_fetch.js'); console.log('loaded')"], { cwd: path.join(__dirname, '..'), encoding: 'utf8', timeout: 10000 });
    assert.equal(r.stdout.trim(), 'loaded');
});
