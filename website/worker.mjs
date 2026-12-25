// One worker per open exercise. Stopping a run terminates its interpreter.
import {loadPyodide} from './python/pyodide.mjs';
const root=new URL('../',import.meta.url);
const python=new URL('assets/python/',root).href;
const cache=new Map();
const archives=new Set();
let py, loaded, count, plots;
const send=(type,text)=>postMessage({type,text});
async function bytes(file){
  if(!cache.has(file)){
    const response=await fetch(new URL(file,root));
    if(!response.ok) throw Error('无法加载 '+file+' ('+response.status+')');
    cache.set(file,new Uint8Array(await response.arrayBuffer()));
  }
  return cache.get(file);
}
function line(type,text){
  if(count>=120000) return;
  send(type,text.slice(0,120000-count));
  count+=text.length+1;
  if(count>=120000) send('stderr','输出超过 12 万字符，后续文本已省略。');
}
self.emitPlot=src=>{
  if(++plots<=12) send('plot',src);
  else if(plots===13) line('stderr','仅显示前 12 张图。');
};
async function session(name){
  if(loaded===name) return;
  const ort=await import('./ort/ort.wasm.min.mjs');
  ort.env.wasm.numThreads=1;
  ort.env.wasm.wasmPaths=new URL('assets/ort/',root).href;
  const model=await ort.InferenceSession.create(await bytes('assets/models/'+name+'.onnx'),{executionProviders:['wasm']});
  self.modelInfo=JSON.stringify({inputs:model.inputNames,outputs:model.outputNames,shape:model.inputMetadata[0].shape,type:model.inputMetadata[0].type,provider:'wasm'});
  self.infer=async (values,shape)=>{
    const x=new ort.Tensor('float32',values.toJs(),shape.toJs());
    const result=await model.run({[model.inputNames[0]]:x});
    return result[model.outputNames[0]].data;
  };
  loaded=name;
}
const graphics=`
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def _show(*args,**kwargs):
    import base64,io
    from js import emitPlot
    for n in plt.get_fignums():
        image=io.BytesIO()
        plt.figure(n).savefig(image,format="png",bbox_inches="tight",dpi=125)
        emitPlot(base64.b64encode(image.getvalue()).decode("ascii"))
    plt.close("all")
plt.close("all")
plt.show=_show
`;
async function run(job){
  count=plots=0;
  if(!py){
    send('stage','正在加载 Python');
    py=await loadPyodide({indexURL:python,env:{MPLBACKEND:'Agg',OPENBLAS_NUM_THREADS:'1',OMP_NUM_THREADS:'1'}});
    py.runPython("import sys\nsys.path.insert(0,'/extras')");
  }
  send('stage','正在准备依赖和数据');
  const modules={matplotlib:'matplotlib',scipy:'scipy',sklearn:'scikit-learn',PIL:'pillow',lightgbm:'lightgbm',xgboost:'xgboost',autograd:'autograd',fastapi:'fastapi',httpx:'httpcore'};
  for(const [,name] of job.code.matchAll(/^\s*(?:from|import)\s+(\w+)/gm)){
    if(Object.hasOwn(modules,name)&&!job.packages.includes(modules[name])) job.packages.push(modules[name]);
  }
  const here='/home/pyodide/';
  const path=job.folder+'/data/';
  py.FS.mkdirTree(here+path);
  py.FS.chdir(here);
  await Promise.all([
    ...job.data.map(async n=>py.FS.writeFile(here+path+n,await bytes('files/'+path+n))),
    ...job.models.map(async n=>py.FS.writeFile(here+path+n,await bytes('assets/models/'+n))),
    ...job.extras.map(async n=>{
      if(archives.has(n)) return;
      py.unpackArchive(await bytes('assets/python/'+n+'.zip'),'zip',{extractDir:'/extras'});
      archives.add(n);
    }),
    py.loadPackage(job.packages,{messageCallback:()=>{},errorCallback:msg=>{throw Error(msg);}})
  ]);
  if(job.extras.length) py.runPython('import importlib\nimportlib.invalidate_caches()');
  if(job.service){
    let src=new TextDecoder().decode(await bytes('files/'+job.folder+'/service.py'));
    if(job.id==='07/12') src=src.replace(/    def (ask|ready|health)\(/g,'    async def $1(');
    py.FS.writeFile(here+job.folder+'/service.py',src);
  }
  if(job.model) await session(job.model);
  py.setStdout({batched:text=>line('stdout',text)});
  py.setStderr({batched:text=>line('stderr',text)});
  const globals=py.toPy({__name__:'__main__'});
  const execute=async (code,filename)=>{
    const result=await py.runPythonAsync(code,{globals,filename});
    try{
      if(filename==='实验代码' && result!=null) line('stdout',String(result));
    }finally{result?.destroy?.();}
  };
  const plot=job.packages.includes('matplotlib');
  try{
    if(plot) await execute(graphics,'绘图环境');
    await execute(job.setup,'公共准备');
    send('stage','正在执行代码');
    await execute(job.code,'实验代码');
    if(plot) await execute('_show()','绘图');
  }finally{
    globals.destroy();
    py.runPython('import sys, gc\nsys.stdout.flush()\nsys.stderr.flush()\ngc.collect()\nNone');
  }
}
self.onmessage=async ({data})=>{
  try{
    await run(data);
    send('done','');
  }catch(e){
    send('error',String(e.message??e).trim().slice(-2400));
  }
};
