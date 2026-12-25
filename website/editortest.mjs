import {exerciseOptions,exerciseReview} from './quiztest.mjs';
import {chromium} from 'playwright';
import assert from 'node:assert/strict';
import {preview} from './preview.mjs';
import {base} from './course.mjs';
import {jobs} from './labs.mjs';
const server=process.env.SITE_URL?null:await preview();
const url=process.env.SITE_URL||'http://127.0.0.1:'+server.address().port+base;
const browser=await chromium.launch();
const errors=[];
async function tab(width,phone=false){
  const context=await browser.newContext({viewport:{width,height:820},isMobile:phone,hasTouch:phone,locale:'zh-CN'});
  const p=await context.newPage();
  p.setDefaultTimeout(25000);
  p.on('pageerror',e=>errors.push(e.message));
  p.on('response',r=>{if(r.status()>=400) errors.push(r.status()+' '+r.url());});
  p.on('request',r=>{
    if(!r.url().startsWith(url)&&!r.url().startsWith('data:')&&!r.url().startsWith('blob:')) errors.push(r.url());
  });
  return p;
}
async function ready(p){
  await p.waitForSelector('#run:enabled');
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'页面溢出 '+p.url());
}
async function complete(p,expected='运行完成'){
  await p.waitForFunction(()=>['运行完成','运行失败','已停止'].includes(document.getElementById('status').textContent),null,{timeout:190000});
  const actual=await p.textContent('#status');
  assert.equal(actual,expected,actual+' '+(await p.textContent('#output')).slice(-400));
}
async function change(p,code){
  await p.click('.cm-content');
  await p.keyboard.press('Control+a');
  await p.keyboard.insertText(code);
}
try{
  await exerciseReview(tab,url);
  const p=await tab(1340);
  await p.goto(url+'labs/01/#lab01');
  await p.locator('.run-link').first().click();
  await ready(p);
  assert(p.url().endsWith('/run/01/01/'));
  await p.focus('#tab-steps');
  await p.keyboard.press('ArrowRight');
  assert(await p.isVisible('#panel-walk'));
  await p.click('#panel-walk .show-line');
  await p.waitForFunction(()=>document.getSelection().toString()==='drop_duplicates');
  await p.click('#tab-think');
  await p.click('.hint summary');
  assert(await p.isVisible('.hint p'));
  await p.click('#run');
  await complete(p);
  assert.match(await p.textContent('#output'),/6 4 57\.5/);
  assert(await p.evaluate(()=>JSON.parse(localStorage.getItem('ai-exercise-v1-01/01')).ran>0));
  await p.click('#match-guide');
  assert(await p.isVisible('#panel-expect'));
  await p.click('#tab-steps');
  await change(p,'print(pd.read_csv(DATA/"iris.csv").shape, 17*19)');
  await p.click('#panel-steps .show-line');
  assert.match(await p.textContent('#line-notice'),/无法唯一定位/);
  await p.click('.cm-content');
  await p.keyboard.press('Control+Enter');
  await complete(p);
  assert.match(await p.textContent('#output'),/150, \d+\) 323/);
  await p.reload();
  await ready(p);
  assert.match(await p.textContent('.cm-content'),/17\*19/);
  await p.evaluate(()=>localStorage.removeItem('ai-exercise-v1-01/01'));
  await change(p,'print("测试")\n1/0');
  await p.click('#run');
  await complete(p,'运行失败');
  assert.equal(await p.evaluate(()=>localStorage.getItem('ai-exercise-v1-01/01')),null);
  assert.match(await p.textContent('#output'),/ZeroDivisionError/);
  await change(p,'print("已恢复")');
  await p.click('#run');
  await complete(p);
  assert.match(await p.textContent('#output'),/已恢复/);
  await change(p,'while True:\n    pass');
  await p.click('#run');
  await p.waitForSelector('#status:text("正在执行代码")');
  await p.click('#stop');
  await complete(p,'已停止');
  p.once('dialog',d=>d.accept());
  await p.click('#reset');
  assert.match(await p.textContent('.cm-content'),/parse_score/);
  await p.click('#clear');
  assert.equal(await p.textContent('#output'),'');
  await p.click('[data-theme]');
  await p.click('[data-open="site-search"]');
  await p.fill('#query','LoRA');
  await p.waitForSelector('#site-search .results a');
  await p.keyboard.press('Escape');
  await p.close();
  console.log('讲义跳转、编辑、数据、快捷键、保存、异常恢复、停止、重置和搜索通过');
  const phone=await tab(390,true);
  await phone.goto(url+'labs/');
  await phone.locator('.job-list a').nth(4).tap();
  await ready(phone);
  await phone.tap('#run');
  await complete(phone);
  await phone.waitForSelector('#output img');
  await phone.tap('#output .figure');
  await phone.waitForSelector('#viewer[open]');
  await phone.tap('#viewer [data-close]');
  await phone.tap('.lab-bottom summary:first-of-type >> nth=0');
  await phone.waitForSelector('.file-links a[download]');
  for(const width of [320,768,1024]){
    await phone.setViewportSize({width,height:800});
    for(const id of ['01/04','03/03','07/12','08/04']){
      await phone.goto(url+'run/'+id+'/');
      await ready(phone);
    }
  }
  await phone.click('#tab-compare');
  await phone.locator('.source-cell summary').first().tap();
  assert(await phone.locator('.source-cell pre').first().isVisible());
  await phone.close();
  if(!process.env.SITE_URL){
    const narrow=await tab(320,true);
    for(const j of jobs){
      await narrow.goto(url+'run/'+j.id+'/');
      await ready(narrow);
      // Walk the guide at the narrowest width and verify the selected statement.
      const problems=await narrow.evaluate(async()=>{
        const guide=document.querySelector('.lab-guide');
        const issues=[];
        const jump=guide.querySelector('.show-line');
        if(!jump.textContent.includes('第')) issues.push('定位不可用');
        jump.click();
        await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
        if(!document.querySelector('.cm-content').textContent.includes(guide.dataset.focus)) issues.push('目标代码未显示');
        for(const tab of guide.querySelectorAll('[role=tab]')){
          tab.click();
          const panel=document.getElementById(tab.getAttribute('aria-controls'));
          if(panel.hidden || !panel.innerText.trim()) issues.push(tab.id);
          for(const details of panel.querySelectorAll('details')) details.open=true;
          if(document.documentElement.scrollWidth>innerWidth+1) issues.push('横向溢出 '+tab.id);
        }
        if(document.querySelector('#output img')) issues.push('意外执行');
        return issues;
      });
      assert.deepEqual(problems,[],j.id+' '+problems.join(','));
      await exerciseOptions(narrow,j.id);
    }
    await narrow.goto(url+'progress/#fixed');
    assert.equal(await narrow.textContent('#passed'),'132');
    assert.equal(await narrow.textContent('#percentage'),'100%');
    assert.equal(await narrow.locator('.topic-row:visible').count(),132);
    assert(await narrow.isHidden('#next'));
    console.log('132 题全部 396 个选项判题、解析与订正后进度通过');
    await narrow.close();
  }
  assert.deepEqual(errors,[]);
  console.log('实验目录、触屏、运行图表、放大、配套文件和窄屏布局通过');
}finally{
  await browser.close();
  server?.close();
}
