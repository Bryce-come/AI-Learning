import http from 'node:http';
import path from 'node:path';
import fs from 'node:fs';
import {pathToFileURL} from 'node:url';

const mime={'.mjs':'text/javascript','.wasm':'application/wasm','.html':'text/html; charset=utf-8','.css':'text/css','.svg':'image/svg+xml','.js':'text/javascript; charset=utf-8','.png':'image/png','.woff2':'font/woff2','.json':'application/json'};
const root=path.resolve('dist');
export function preview(port=0) {
  return new Promise((resolve,reject)=>{
    const server=http.createServer((req,res)=>{
      let file;
      try{
        const pathname=decodeURIComponent(new URL(req.url,'http://localhost').pathname);
        file=path.resolve(root,'.'+pathname+(pathname.endsWith('/')?'index.html':''));
      }catch{}
      if(!file || !file.startsWith(root+path.sep) || !fs.statSync(file,{throwIfNoEntry:false})?.isFile()) {
        res.writeHead(404).end('Not found');return;
      }
      res.setHeader('Content-Type',mime[path.extname(file)]||'application/octet-stream');
      fs.createReadStream(file).pipe(res);
    });
    server.once('error',reject).listen(port,'127.0.0.1',()=>resolve(server));
  });
}
if(import.meta.url===pathToFileURL(process.argv[1]).href) {
  const server=await preview(Number(process.env.PORT)||4173);
  console.log('http://127.0.0.1:'+server.address().port+'/AI-Learning/');
}
