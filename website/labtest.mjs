import fs from 'node:fs';
import {chromium} from 'playwright';
import {preview} from './preview.mjs';
import {base} from './course.mjs';
import {jobs} from './labs.mjs';
const expected=JSON.parse(fs.readFileSync('expected.json','utf8'));
const server=process.env.SITE_URL?null:await preview();
const url=process.env.SITE_URL||'http://127.0.0.1:'+server.address().port+base;
const browser=await chromium.launch();
const issues=[];
let passed=0, plots=0;
try{
  const page=await browser.newPage();
  page.on('pageerror',e=>issues.push(e.message));
  page.on('response',r=>{if(r.status()>=400) issues.push(r.url()+' '+r.status());});
  await page.goto(url);
  const selected=jobs.filter(j=>!process.env.ONLY || new RegExp(process.env.ONLY).test(j.id))
    .sort((a,b)=>a.packages.join().localeCompare(b.packages.join()));
  if(!selected.length) throw Error('没有匹配的实验');
  for(const {id,code} of selected){
    const start=Date.now();
    const result=await page.evaluate(async id=>{
      const job=await (await fetch('jobs/'+id+'.json')).json();
      return new Promise(resolve=>{
        const group=job.packages.join();
        if(group!==window.group){
          window.w?.terminate();
          window.w=new Worker('assets/worker.mjs',{type:'module'});
          window.group=group;
        }
        const result={images:0,stdout:'',stderr:''};
        const finish=error=>{
          clearTimeout(timer);
          if(error) window.group=null;
          resolve({...result,error});
        };
        const timer=setTimeout(()=>finish('超时'),150000);
        w.onerror=e=>finish(e.message||'worker error');
        w.onmessage=({data:{type,text}})=>{
          if(type==='plot'){
            if(!text.startsWith('iVBOR') || text.length<2000) return finish('图表无效');
            result.images++;
          }
          if(type==='stdout'||type==='stderr') result[type]=(result[type]+text+'\n').slice(-1200);
          if(type==='done') finish('');
          if(type==='error') finish(text);
        };
        w.postMessage(job);
      });
    },id);
    if(!result.error && !result.stdout.replace(/\s+/g,' ').includes(expected[id])) {
      result.error='输出缺少预期检查项 '+expected[id]+'，请复核结果和学习指南。';
    }
    if(code.includes('plt.show(')&&!result.images&&!result.error) result.error='图表缺失';
    if(result.error) {
      console.error(id,result.error);
      issues.push(id);
    } else {
      passed++;
      plots+=result.images;
      console.log(id,Date.now()-start,result.images,result.stdout.length,result.stderr.length);
      if(process.env.VERBOSE) console.log(result.stdout,result.stderr);
    }
  }
}finally{
  await browser.close();
  server?.close();
}
console.log('通过',passed,'图表',plots,'问题',issues);
if(issues.length) process.exitCode=1;
