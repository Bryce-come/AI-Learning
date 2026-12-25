import fs from 'node:fs';
import {parts,pad} from './course.mjs';

const read = file=>fs.readFileSync(file,'utf8').replace(/\r\n/g,'\n');
const helper = name=>read('python/'+name+'.py').trim();
const jobs = [];
for(const {i,lab,count,folder,label} of parts){
  const cells=JSON.parse(read('../'+folder+'/exercises.ipynb')).cells.filter(c=>c.cell_type==='code').map(c=>c.source.join('').trimEnd());
  const titles=[...lab.text.matchAll(/<a name="lab(\d\d)"><\/a>\s*\*\*实验 \d\d　(.+?)\*\*/g)];
  if(cells.length!==count+1 || titles.length!==count) throw Error(folder+' '+titles.length+'/'+count);
  const ports = new Map();
  if(fs.existsSync('python/'+pad(i)+'.py')){
    for(const block of helper(pad(i)).split(/^# %% /m).slice(1)){
      const [num,note,...lines]=block.trimEnd().split('\n');
      ports.set(+num,{code:lines.join('\n'),note:note.slice(2)});
    }
  }
  const data = fs.readdirSync('../'+folder+'/data').filter(n=>n!=='README.md');
  for(let j=1;j<=count;j++){
    const id=pad(i)+'/'+pad(j);
    if(+titles[j-1][1]!==j) throw Error(id+' 标题顺序');
    const title=titles[j-1][2].replace(/。$/,'').replace(/\[([^\]]+)\]\([^)]+\)/g,'$1').replaceAll('$','').replaceAll('`','');
    let {code,note}=ports.get(j)??{code:cells[j],note:''};
    let setup=cells[0];
    const helpers=[], extras=[], models=[];
    let model='';
    const service=i===7 && [11,12].includes(j);
    if(i===2){
      setup=setup.replace(/def vectors\([\s\S]*?(?=def tiny_batch)/,'');
      if([7,10,11,12].includes(j)){
        helpers.push('words');
        note ||= '用 NumPy 实现 Skip-gram 和负采样，训练结果与 Gensim 的随机初始化和采样细节有差异。';
        if(j===12) code=code.replace('from gensim.models import Word2Vec\n','').replace(/    return Word2Vec\([\s\S]*?\)\.wv/,'    return train_vectors([docs[i] for i in indices], epochs=50)');
      }
      if(code.includes('jieba')) extras.push('jieba');
      else setup=setup.replace(/^(?:import jieba|jieba\.).*\n/gm,'');
    }
    if(i===6){
      setup=setup.replace('torch.tensor(d[cols].to_numpy(), dtype=torch.float32)','d[cols].to_numpy(dtype="float32")')
                 .replace('F.normalize(x, dim=1)','x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)');
      if(j===9) extras.push('et_xmlfile','openpyxl');
    }
    if(i===7){
      setup=setup.split('def digit_model')[0];
      if(service) setup+=cells[0].slice(cells[0].indexOf('def service'));
      if(j===1){
        note='用 NumPy 数组核算权重和偏置，图中展示原课堂的延迟记录。';
        code=code.replace(/layer = nn.Linear.*\nprint\("漏计偏置".*/, 'w,b = np.zeros((2,3)),np.zeros(2)\nprint("漏计偏置",1-w.size/(w.size+b.size))');
      }
      if(j>=3 && j<=6) helpers.push('digits');
      if([7,8,10].includes(j)){
        model='cnn';
        if(j===7) models.push('ops.json');
        else {models.push('cnn.npz');helpers.push('cnn');}
      }
      if(j===12){
        note='在浏览器内通过异步 ASGI 传输测试同一组服务响应，路由使用异步函数，不启动网络服务。';
        code=code.replace('from fastapi.testclient import TestClient','import httpx\ndef client(app):\n    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test")')
          .replaceAll('with TestClient','async with client').replace('r = c.post','r = await c.post')
          .replace(/(c\.(?:get|post)\(.*?\))\.status_code/g,'(await $1).status_code');
      }
    }
    if(i===8){
      setup=setup.replace(/def risk_runtime[\s\S]*?(?=def direction)/,'');
      if(!code.includes('risk_fit(')) setup=setup.replace(/def risk_fit[\s\S]*?(?=def direction)/,'');
      if(j===4){model='risk';models.push('risk.txt','scale.npz');}
    }
    setup=setup.replace(/^.*torch.*\n/gm,'');
    if(model) helpers.push('ort');
    if(note && (/\b(?:anp|recurrent|cell_params|softmax|logsoft|sigmoid|adam|ce|grad|value_and_grad)\b/.test(code)||helpers.includes('digits'))) helpers.unshift('mathkit');
    if(/\b(?:recurrent|cell_params)\(/.test(code)) helpers.push('gates');
    if(!/\bplt\b|\.plot\b/.test(code)) setup=setup.replace('import matplotlib.pyplot as plt\n','');
    setup=setup.replace(/^from sklearn.* import (.*)\n/gm,(line,names)=>
       names.split(', ').some(n=>(code+setup.slice(setup.indexOf('def '))).includes(n))?line:'');
    setup=[setup.trim(),...helpers.map(helper)].join('\n\n');
    if(/\b(?:gensim|torch)\b/.test(setup+'\n'+code)) throw Error(id+' unsupported import');
    const packages=['numpy','pandas'];
    for(const [name,module] of Object.entries({matplotlib:'matplotlib',sklearn:'scikit-learn',PIL:'pillow',autograd:'autograd',lightgbm:'lightgbm',xgboost:'xgboost',fastapi:'fastapi',httpx:'httpcore',jieba:'setuptools'})){
      if(new RegExp('(?:from|import) '+name+'\\b').test(setup+'\n'+code)) packages.push(module);
    }
    if(service) packages.push('fastapi','httpcore');
    jobs.push({id,title,label,folder,code,setup,note,model,models,extras,data,service,packages:[...new Set(packages)]});
  }
}
if(jobs.length!==132) throw Error('实验总数有变动');
export {jobs};
