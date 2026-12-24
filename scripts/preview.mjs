import http from "node:http";
import {readFileSync} from "node:fs";
import path from "node:path";
import {fileURLToPath} from "node:url";
import predict from "../api/predict.mjs";
import probabilities from "../api/probabilities.mjs";
import health from "../api/health.mjs";
const root=fileURLToPath(new URL("../public",import.meta.url));
const routes={"/api/predict":predict,"/api/probabilities":probabilities,"/api/health":health};
const types={".html":"text/html; charset=utf-8",".js":"text/javascript; charset=utf-8",".css":"text/css; charset=utf-8",".png":"image/png",".bin":"application/octet-stream"};
const host="127.0.0.1",port=Number(process.env.PORT||8080);
http.createServer(async(req,res)=>{
 try{
  const u=new URL(req.url,"http://"+(req.headers.host||host+":"+port));
  if(Object.hasOwn(routes,u.pathname)){
   let parts=[],size=0;
   for await(const p of req){size+=p.length;if(size>200000){res.writeHead(413);res.end("请求过大");return;}parts.push(p)}
   const opts={method:req.method,headers:req.headers};
   if(!["HEAD","GET"].includes(req.method))opts.body=Buffer.concat(parts);
   const out=await routes[u.pathname].fetch(new Request(u,opts));res.writeHead(out.status,Object.fromEntries(out.headers));res.end(Buffer.from(await out.arrayBuffer()));return;
  }
  const safe=u.pathname==="/"?"index.html":u.pathname.slice(1);
  if(!/^(?:[a-z0-9-]+\.(?:js|css|html|png)|(?:sample|label|supplement)\/[0-9]{3}\.(?:png|bin))$/.test(safe))throw Error("not found");
  const b=readFileSync(path.join(root,safe));res.writeHead(200,{"Content-Type":types[path.extname(safe)]||"application/octet-stream"});res.end(b)
 }catch{res.writeHead(404);res.end("未找到页面")}
}).listen(port,host,()=>console.log("麦境 Vercel 预览：http://"+host+":"+port));
