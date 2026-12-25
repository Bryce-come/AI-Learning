import fs from 'node:fs';
import {jobs} from './labs.mjs';
export function runtime(out,copy,write){
  fs.cpSync('.runtime/python',out+'assets/python',{recursive:true});
  for(const file of ['ort.wasm.min.mjs','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm'])
    copy('node_modules/onnxruntime-web/dist/'+file,'assets/ort/'+file);
  for(const file of ['cnn.npz','cnn.onnx','ops.json','risk.txt','risk.onnx','scale.npz'])
    copy('fixtures/'+file,'assets/models/'+file);
  copy('worker.mjs','assets/worker.mjs');
  copy('../part-07/service.py','files/part-07/service.py');
  for(const job of jobs) write('jobs/'+job.id+'.json',JSON.stringify(job));
  console.log(jobs.length,'个在线实验，其中',jobs.filter(j=>j.note).length,'个含浏览器适配');
}
