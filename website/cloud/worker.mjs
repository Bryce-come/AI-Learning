import {handle} from './service.mjs';

const publicCourse='https://bryce-come.github.io';
const root='/AI-Learning/';
const headers={'Cache-Control':'no-store','Referrer-Policy':'no-referrer'};
export default {
  async fetch(request,env){
    const url=new URL(request.url);
    const path=url.pathname;
    const id=request.headers.get('oai-authenticated-user-id');
    const label=request.headers.get('oai-authenticated-user-email');
    const visitor=id&&label?{id,label}:null;
    if(path.startsWith('/api/')){
      try{return await handle(request,env.DB,visitor);}
      catch{return Response.json({error:'unavailable'},{status:503,headers});}
    }
    if(!['GET','HEAD'].includes(request.method)) return new Response(null,{status:405});
    if(path==='/offline') return Response.redirect(publicCourse+root,302);
    if(path==='/') return Response.redirect(new URL(root,url),302);
    if(!path.startsWith(root)) return new Response(null,{status:404});
    if(path.endsWith('/')&&!visitor){
      const sign=new URL('/signin-with-chatgpt',url);
      sign.searchParams.set('return_to',path+url.search);
      return new Response(null,{status:302,headers:{...headers,Location:sign.href}});
    }
    // Public assets only. Never forward cookies, identity, arbitrary query strings or headers.
    const upstream=new URL(publicCourse);
    upstream.pathname=path;
    const version=url.searchParams.get('v');
    if(version&&/^[a-f0-9]{6,20}$/.test(version)) upstream.searchParams.set('v',version);
    const response=await fetch(upstream.href,{method:request.method,redirect:'manual'});
    if(!response.ok) return new Response('本次未能加载课程，请稍后刷新。',{status:response.status===404?404:502,headers});
    const h=new Headers({'Content-Type':response.headers.get('content-type')||'application/octet-stream',
      'X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer',
      'Content-Security-Policy':"frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
      'Cache-Control':path.endsWith('/')?'private, no-store':'public,max-age=300'});
    return new Response(response.body,{headers:h});
  }
};
