// Keep the Python exercises unchanged. Prepare a fresh Colab VM in the first cell.
import fs from 'node:fs';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
import {parts,pad,site} from './course.mjs';
import {jobs} from './labs.mjs';
const installs={
  2:'jieba==0.42.1 gensim==4.4.0',
  6:'openpyxl==3.1.5',
  7:'onnx==1.18.0 onnxruntime==1.22.1 fastapi==0.115.12 httpx==0.28.1',
  8:'onnx==1.18.0 onnxruntime==1.22.1 onnxmltools==1.14.0 skl2onnx==1.19.1 onnxconverter-common==1.15.0 lightgbm==4.6.0 xgboost==3.0.2 fastapi==0.115.12 httpx==0.28.1',
};
const check=process.argv.includes('--check');
if(!check) fs.mkdirSync('colab',{recursive:true});
for(const {i,folder,title} of parts){
  const part=jobs.filter(j=>j.folder===folder);
  const files=part[0].data.map(n=>folder+'/data/'+n);
  if(i===7) files.push(folder+'/service.py');
  const digests={};
  for(const name of files){
    const hash=createHash('sha256');
    const content=fs.readFileSync('../'+name);
    hash.update(/\.(py|csv)$/.test(name)?content.toString('utf8').replaceAll('\r\n','\n'):content);
    digests[name]=hash.digest('hex');
  }
  const setup=`# 先在新的 Colab 运行时执行此单元。文件会写到本次会话的课程目录。
${installs[i]?'%pip -q install '+installs[i]+'\n':''}from pathlib import Path
from urllib.request import urlopen
from hashlib import sha256

for _file, _expected in ${JSON.stringify(digests,null,4)}.items():
    with urlopen("${site}files/"+_file, timeout=60) as _r:
        _body = _r.read()
    _path = Path(_file)
    if _path.suffix in (".py", ".csv"):
        _body = _body.replace(b"\\r\\n", b"\\n")
    if sha256(_body).hexdigest() != _expected:
        raise ValueError("下载内容校验失败，请重新打开最新版课程：" + _file)
    _path.parent.mkdir(exist_ok=True, parents=True)
    if _path.exists() and _path.read_bytes() != _body:
        raise FileExistsError("请先备份同名文件：" + _file)
    _path.write_bytes(_body)
print("本篇数据已就绪")

`;
  const cells=[];
  function add(id,cell_type,text){
    const source=text.match(/[^\n]*\n|[^\n]+$/g);
    const extra=cell_type==='code'?{execution_count:null,outputs:[]}:{};
    cells.push({id,metadata:{id},cell_type,source,...extra});
  }
  add('intro','markdown','# '+title+'\n先运行下方公共准备，再按题号选择实验。代码与课程原版相同，预装库版本可能影响数值。');
  const original=JSON.parse(fs.readFileSync('../'+folder+'/exercises.ipynb','utf8')).cells.filter(c=>c.cell_type==='code');
  add('setup','code',setup+original[0].source.join(''));
  for(const [k,job] of part.entries()){
    const n=pad(k+1);
    add('title'+n,'markdown','## 实验 '+n+'　'+job.title+'\n[阅读讲解]('+site+'labs/'+pad(i)+'/#lab'+n+')');
    add('lab'+n,'code',original[k+1].source.join(''));
  }
  const file='colab/'+folder+'.ipynb';
  const metadata={kernelspec:{display_name:'Python 3',name:'python3'},language_info:{name:'python'}};
  const notebook=JSON.stringify({nbformat:4,nbformat_minor:5,metadata,cells},null,1)+'\n';
  if(check) assert.equal(fs.readFileSync(file,'utf8').replaceAll('\r\n','\n')===notebook,true,file+' 已过期，请运行 node colab.mjs');
  else fs.writeFileSync(file,notebook);
}
console.log('Colab 版',parts.length,'份，原版实验',jobs.length,'个');
