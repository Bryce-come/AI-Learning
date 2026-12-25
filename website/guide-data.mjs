import fs from 'node:fs';
import assert from 'node:assert/strict';
import {parts,pad} from './course.mjs';
import {jobs} from './labs.mjs';

// A guide is bound to one lab, one actual statement and one original notebook cell.
export const guides=new Map();
for(const {i,count,folder} of parts){
  const rows=JSON.parse(fs.readFileSync('guides/'+pad(i)+'.json','utf8'));
  const book=JSON.parse(fs.readFileSync('../'+folder+'/exercises.ipynb','utf8'));
  const cells=book.cells.filter(c=>c.cell_type==='code').map(c=>c.source.join('').trimEnd());
  assert.equal(rows.length,count,folder);
  for(const [index,g] of rows.entries()){
    const id=pad(i)+'/'+pad(index+1);
    const job=jobs.find(j=>j.id===id);
    assert.equal(g.id,id);
    const original=cells[index+1];
    const fields=['goal','focus','task','explain','expect','question','hint'];
    if(job.note) fields.push('compare','observation');
    else assert.equal(job.code,original,id+' 原始代码变更需注明差异');
    for(const key of fields) assert(g[key]?.trim() && g[key]===g[key].trim(),id+' '+key);
    assert.equal(!!g.compare,!!job.note,id);
    assert(g.question.endsWith('？'),id);
    const lines=job.code.split('\n');
    const matches=lines.filter(s=>s.includes(g.focus));
    assert.equal(matches.length,1,id+' 定位须唯一 '+g.focus);
    guides.set(id,{...g,line:lines.indexOf(matches[0])+1,statement:matches[0].trim(),original,prelude:cells[0]});
  }
}
assert.equal(guides.size,132);
assert.equal([...guides.values()].filter(g=>g.compare).length,46);
for(const key of ['goal','task','explain','expect','question','hint']){
  assert.equal(new Set([...guides.values()].map(g=>g[key])).size,guides.size,'重复内容 '+key);
}
