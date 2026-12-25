import assert from 'node:assert/strict';
import {questions} from './questions.mjs';

export async function exerciseOptions(page,id){
  const {answer,options,explanation}=questions.get(id);
  const issues=await page.evaluate(({answer,options,explanation})=>{
    const $=s=>document.querySelector(s);
    const issues=[];
    $('#tab-think').click();
    if(!$('#grade').disabled || !$('#feedback').hidden) issues.push('提前显示答案或允许空答');
    for(const [k,i] of [(answer+1)%3,(answer+2)%3,answer].entries()){
      if(k) $('#retry').click();
      const input=$(`#quiz input[value="${i}"]`);
      if(input.checked || $('#quiz input:checked') || !$('#feedback').hidden || $('.choice em:not(:empty)')) issues.push('重练泄题');
      input.click();
      $('#grade').click();
      $('#quiz').requestSubmit(); // Should not double count a locked submission.
      if(!$('#grade').hidden || $('#feedback').hidden || !input.disabled ||
         $('#feedback p').textContent!==explanation || $('.choice.ok span')?.textContent!==options[answer] ||
         !$('#quiz-count').textContent.includes('已答 '+(k+1)+' 次')) issues.push('解析、答案位置或提交次数');
      if(i===answer){
        if($('.choice.bad')||!$('#quiz-count').textContent.includes('已订正')) issues.push('未订正');
      }else{
        if($('.choice.bad span')?.textContent!==options[i] ||
           !$('#judgement').textContent.includes('正确答案是 '+$('.choice.ok b').textContent) ||
           getComputedStyle($('.choice.bad')).backgroundColor===getComputedStyle($('.choice.ok')).backgroundColor) issues.push('错选反馈');
      }
      if(document.documentElement.scrollWidth>innerWidth+1) issues.push('解析超宽');
    }
    return issues;
  },{answer,options,explanation});
  assert.deepEqual(issues,[],id+' '+issues.join(','));
}

export async function exerciseReview(tab,url){
  const p=await tab(1280);
  const progress=url+'progress/';
  await p.goto(progress+'#mistakes');
  assert(await p.isVisible('#no-matches'));
  assert(await p.isHidden('#start-review'));
  await p.click('#filter-new');
  assert.equal(await p.locator('.topic-row:visible').count(),132);
  await p.click('#next');
  await p.waitForSelector('#quiz:visible');
  assert.equal(await p.textContent('#quiz legend'),questions.get('01/01').question);
  await p.evaluate(()=>document.querySelector('#quiz').requestSubmit());
  assert(await p.isHidden('#feedback'));
  const pick=(id,correct)=>'#quiz input[value="'+(questions.get(id).answer+(correct?0:1))%3+'"]';
  await p.focus(pick('01/01',false));
  await p.keyboard.press('Space');
  await p.focus('#grade');
  await p.keyboard.press('Enter');
  assert.match(await p.textContent('#judgement'),/加入错题本/);
  await p.reload();
  await p.waitForSelector('#feedback:visible');
  assert.match(await p.textContent('#quiz-count'),/待复习.*1 次/);
  await p.click('#read-code');
  assert(await p.isVisible('#panel-walk'));
  await p.click('#tab-think');
  await p.click('#feedback a:first-child');
  await p.waitForURL(url+'lesson/01/');
  await p.click('.tabs [href$="/progress/"]');
  await p.waitForSelector('#recent-lesson:visible');
  assert.equal(await p.textContent('#visited'),'1');
  assert.equal(await p.textContent('#executed'),'0');
  assert.equal(await p.textContent('#answered'),'1');
  assert.equal(await p.textContent('#passed'),'0');
  assert.match(await p.getAttribute('#resume','href'),/01\/01\/$/);
  const other=await p.context().newPage();
  for(const id of ['01/02','08/17']){
    await other.goto(url+'run/'+id+'/#quiz');
    await other.click(pick(id,false));
    await other.click('#grade');
  }
  await p.waitForFunction(()=>document.querySelector('#answered').textContent==='3');
  await other.close();
  await p.click('[data-wrong]');
  await p.waitForSelector('#start-review:visible');
  assert.equal(await p.locator('.topic-row:visible').count(),3);
  await p.selectOption('#volume-filter','01');
  assert.equal(await p.locator('.topic-row:visible').count(),2);
  await p.click('#start-review');
  await p.waitForSelector('#quiz:visible');
  assert(await p.isHidden('#feedback'));
  await p.click(pick('01/01',true));
  await p.click('#grade');
  assert.match(await p.textContent('#judgement'),/已订正/);
  await p.click('#follow');
  await p.waitForURL(url+'run/01/02/?review=01#quiz');
  assert(await p.isHidden('#feedback'));
  await p.click(pick('01/02',true));
  await p.click('#grade');
  assert.match(await p.getAttribute('#follow','href'),/progress\/#mistakes$/);
  await p.click('#follow');
  await p.waitForSelector('#start-review:visible');
  assert.equal(await p.locator('.topic-row:visible').count(),1);
  assert.equal(await p.textContent('#passed'),'2');
  await p.click('#filter-fixed');
  assert.equal(await p.locator('.topic-row:visible').count(),2);
  await p.click('#filter-pass');
  assert.equal(await p.locator('.topic-row:visible').count(),2);
  await p.click('[data-theme]');
  await p.click('#filter-all');
  await p.click('#expand');
  assert.equal(await p.locator('.topic-row:visible').count(),132);
  for(const width of [320,375,768,801,900,1001,1024,1360]){
    await p.setViewportSize({width,height:800});
    assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'进度布局 '+width);
  }
  await p.goto(url+'labs/');
  assert.equal(await p.textContent('[data-topic-id="01/01"]'),'已订正');
  await p.goto(url+'run/01/01/#quiz');
  await p.click('#retry');
  await p.click(pick('01/01',false));
  await p.click('#grade');
  assert.match(await p.textContent('#quiz-count'),/待复习.*3 次.*2 次/);
  await p.evaluate(()=>{
    const key='ai-exercise-v1-01/01';
    localStorage.setItem(key,JSON.stringify({...JSON.parse(localStorage.getItem(key)),rev:'old'}));
    localStorage.setItem('ai-exercise-v1-01/02','{');
  });
  await p.goto(progress);
  assert.equal(await p.textContent('#answered'),'1');
  assert.equal(await p.textContent('#visited'),'2');
  await p.close();
  const mobile=await tab(375,true);
  await mobile.emulateMedia({reducedMotion:'reduce',colorScheme:'dark'});
  await mobile.goto(url);
  await mobile.tap('[data-theme]');
  assert.equal(await mobile.locator('.unit-pair .chapter-practice').count(),27);
  await mobile.locator('.chapter-practice').first().tap();
  await mobile.waitForURL(url+'run/01/01/?practice=chapter#quiz');
  await mobile.tap(pick('01/01',false));
  await mobile.tap('#grade');
  assert(await mobile.isVisible('.verdict'));
  await mobile.tap('#quiz [data-total]');
  await mobile.waitForSelector('.atlas');
  assert.equal(await mobile.locator('[data-cell]').count(),132);
  assert.equal(await mobile.getAttribute('[data-cell="01/01"]','data-state'),'mistakes');
  await mobile.tap('[data-volume="01"]');
  assert.equal(await mobile.inputValue('#volume-filter'),'01');
  assert.equal(await mobile.locator('.topic-row:visible').count(),16);
  await mobile.tap('[data-volume="01"]');
  assert.equal(await mobile.inputValue('#volume-filter'),'');
  await mobile.goto(url+'lesson/01/');
  assert.match(await mobile.textContent('.after-study .chapter-practice'),/复习/);
  await mobile.tap('.after-study .chapter-practice');
  await mobile.waitForSelector('#quiz:visible');
  assert(await mobile.isHidden('#feedback'));
  await mobile.tap(pick('01/01',true));
  await mobile.tap('#grade');
  await mobile.tap('#follow');
  await mobile.waitForURL(url+'run/01/02/?practice=chapter#quiz');
  await mobile.goto(progress);
  assert.equal(await mobile.getAttribute('[data-cell="01/01"]','data-state'),'fixed');
  await mobile.selectOption('#volume-filter','08');
  assert.equal(await mobile.getAttribute('[data-volume="08"]','aria-pressed'),'true');
  await mobile.close();
  console.log('手机深色模式、章节练习、答题分布与筛选联动通过');
  const blocked=await tab(320,true);
  await blocked.addInitScript(()=>Object.defineProperty(window,'localStorage',{get(){throw new Error('storage disabled');}}));
  await blocked.goto(url+'run/01/01/#quiz');
  await blocked.tap(pick('01/01',true));
  await blocked.tap('#grade');
  assert.match(await blocked.textContent('#storage-status'),/无法保存/);
  assert.match(await blocked.textContent('#judgement'),/回答正确/);
  await blocked.close();
  console.log('错题跨篇筛选、按篇重练、恢复、订正、再次答错、跨标签页更新、版本失效和存储受限场景通过');
}
