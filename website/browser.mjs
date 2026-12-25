import { chromium } from 'playwright';
import { strict as assert } from 'node:assert';
import { preview } from './preview.mjs';
import { base, pages } from './course.mjs';

const server = process.env.SITE_URL ? null : await preview();
const url = process.env.SITE_URL || `http://127.0.0.1:${server.address().port}${base}`;
const browser = await chromium.launch();
const issues = [];
async function tab(width, mobile = false) {
  const p = await browser.newPage({viewport:{width,height:840},locale:'zh-CN',isMobile:mobile,hasTouch:mobile});
  p.setDefaultTimeout(server ? 5500 : 20000);
  p.on('pageerror',e=>issues.push(e.message));
  p.on('response',r=>{if(r.status()>=400) issues.push(r.url()+' '+r.status());});
  return p;
}
const visit = async (p,route)=>{
  const response = await p.goto(url+route,{waitUntil:'load'});
  assert.equal(response.status(),200,route);
};
async function checkPage(p,route) {
  const problems=await p.evaluate(async()=>{
    await document.fonts.ready;
    const problems=[];
    if(document.documentElement.scrollWidth>innerWidth+1) problems.push('页面横向溢出');
    for(const el of document.querySelectorAll('.prose img,.hero img')) {
      el.loading='eager';
      try {await el.decode();} catch {problems.push(el.src);}
    }
    for(const el of document.querySelectorAll('.equation,.scroll-table,.program pre')){
      if(el.clientWidth===0 && !el.closest('details:not([open])')) problems.push('不可见内容');
    }
    if(document.querySelector('.katex-error')) problems.push('公式失败');
    if (document.querySelector('.katex') && !document.fonts.check('18px KaTeX_Main')) problems.push('数学字体缺失');
    return problems;
  });
  if(problems.length) issues.push([p.viewportSize().width,route,problems]);
}
async function lookup(p,term,target) {
  await p.click('.find');
  await p.fill('#query',term);
  const link=p.locator(`.results a[href*="${target}"]`).first();
  await link.waitFor();
  const dest=await link.getAttribute('href');
  await link.click();
  await p.waitForURL(new URL(dest,url).href);
  await p.waitForSelector('article');
}
try {
  const desktop=await tab(1440);
  await visit(desktop,'');
  await desktop.click('[data-toggle]');
  assert.equal(await desktop.locator('.volume[open]').count(),0);
  await desktop.click('[data-toggle]');
  assert.equal(await desktop.locator('.unit:visible').count(),27);
  await desktop.click('[data-start]');
  await desktop.waitForURL(url+'lesson/01/');
  await desktop.click('.pager a:last-child');
  await desktop.waitForURL(url+'lesson/02/');
  await desktop.click('.toc .outline a:nth-child(2)');
  assert.ok(desktop.url().endsWith('#s-2'));
  await desktop.context().grantPermissions(['clipboard-read','clipboard-write']);
  await desktop.locator('[data-wrap]').first().click();
  assert.equal(await desktop.locator('.program.wrap-code').count(),1);
  await desktop.locator('[data-copy]').first().click();
  const code=await desktop.locator('.program pre code').first().textContent();
  assert.equal((await desktop.evaluate(()=>navigator.clipboard.readText())).replaceAll('\r\n','\n'),code);
  await desktop.click('[data-share]');
  assert.equal(await desktop.evaluate(()=>navigator.clipboard.readText()),desktop.url());
  await lookup(desktop,'sliding_window_view','lesson/26/');
  await lookup(desktop,'40,500','practice/#q01');
  await desktop.locator('.answer[open]').first().waitFor();
  await desktop.keyboard.press('/');
  await desktop.fill('#query','完全不存在的测试内容');
  await desktop.getByText('没有匹配的内容',{exact:false}).waitFor();
  await desktop.fill('#query','LoRA');
  await desktop.locator('.results a').first().waitFor();
  await desktop.press('#query','ArrowDown');
  await desktop.press('#query','Enter');
  await desktop.waitForURL(/lesson\/12\//);
  await desktop.click('[data-theme]');
  await desktop.reload();
  assert.equal(await desktop.locator('html').getAttribute('data-mode'),'dark');
  await visit(desktop,'labs/02/#search');
  assert.ok(await desktop.locator('.prose #search').count());
  await lookup(desktop,'反向传播','lesson/06/');
  console.log('桌面目录、章节、复制、分享、搜索、答案、快捷键和主题通过');

  const phone=await tab(390,true);
  await visit(phone,'');
  await phone.tap('.menu-button');
  await phone.tap('#menu .tree details:nth-of-type(3) summary');
  await phone.tap('#menu .tree [href$="lesson/08/"]');
  await phone.waitForURL(url+'lesson/08/');
  await phone.tap('.mobile-read [data-open="sections"]');
  await phone.tap('#sections .outline a:first-child');
  assert.ok(phone.url().endsWith('#s-1'));
  await phone.tap('.related [href$="#figure"]');
  await phone.locator('.figure').first().tap();
  await phone.tap('#viewer [data-more]');
  assert(await phone.locator('.zoom-area').evaluate(el=>el.scrollWidth>el.clientWidth*2));
  await phone.tap('#viewer [data-close]');
  await phone.tap('.mobile-read a:last-child');
  await phone.waitForURL(url+'lesson/09/');
  await visit(phone,'');
  assert.ok((await phone.locator('[data-start]').textContent()).includes('09'));
  await lookup(phone,'光伏','lesson/27/');
  await visit(phone,'labs/');
  const [file]=await Promise.all([phone.waitForEvent('download'),phone.locator('.lab-actions [download]').first().tap()]);
  assert.equal(file.suggestedFilename(),'exercises.ipynb');
  await file.delete();
  console.log('手机目录、锚点、图解缩放、翻章、续读、查询与 Notebook 下载通过');

  const routes=['','labs/',...Array.from(pages.values(),p=>p.route)];
  if(server) {
    for(const w of [320,360,390,430,580,768,820,1001,1024,1280,1440]){
      await desktop.setViewportSize({width:w,height:820});
      await visit(desktop,'');
      await checkPage(desktop,'');
      assert(await desktop.evaluate(()=>{
        const fig=document.querySelector('.hero img').getBoundingClientRect();
        const text=document.querySelector('.hero p').getBoundingClientRect();
        return fig.bottom<=text.top+8 || fig.left+fig.width*.20>=text.right;
      }),'封面文字被遮挡 '+w);
    }
    for(const width of [320,390,1024,1440]){
      await desktop.setViewportSize({width,height:845});
      for(const route of routes){
        await visit(desktop,route);
        await checkPage(desktop,route);
      }
      console.log(width, routes.length,'页布局与图像检查完毕');
    }
  } else {
    for(const route of ['','start/','path/','labs/','lesson/13/','lesson/25/','lesson/27/','data/06/']){
      await visit(phone,route);
      await checkPage(phone,route);
    }
  }
  assert.deepEqual(issues,[]);
  console.log('浏览器复核通过',url);
}finally{
  await browser.close();
  server?.close();
}
