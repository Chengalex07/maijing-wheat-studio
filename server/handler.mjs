import {predictRGB,ensureWeights} from "./inference.mjs";
const headers={'X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer','Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"};
const err=(error,status)=>Response.json({error},{status,headers:{...headers,'Cache-Control':'no-store'}});
export function route(path){
 return {async fetch(request){
 const url=new URL(request.url);
 if(request.method==="GET"&&path==="/api/health"){
   try{await ensureWeights();return Response.json({status:"ok",model:"BoundarySupplementedUNet",size:256},{headers:{...headers,"Cache-Control":"no-store"}});}
   catch {return err("模型不可用",503);}
 }
 if((path==='/api/predict'||path==='/api/probabilities')&&request.method==='POST'){
  if(request.headers.get('Content-Type')!=='application/octet-stream')return err('需要 256×256 RGB 像素',415);
  const origin=request.headers.get('Origin');if(origin&&origin!==url.origin)return err('仅允许本网页推理',403);
  const A=65536,size=A*3,cl=request.headers.get('Content-Length');
  if(cl&&Number(cl)!==size||!request.body)return err('输入尺寸不符',400);
  const reader=request.body.getReader(),rgb=new Uint8Array(size);let off=0;
  try{while(true){const {value,done}=await reader.read();if(done)break;if(off+value.length>size){await reader.cancel();return err('输入过大',413)}rgb.set(value,off);off+=value.length}}
  catch{return err('读取输入失败',400)}if(off!==size)return err('输入尺寸不符',400);
  try{
   const p=await predictRGB(rgb);
   if(path==='/api/probabilities'){
    // Unquantized sigmoid output, explicitly serialized in row-major IEEE-754 little-endian form.
    const bytes=new ArrayBuffer(A*4),values=new DataView(bytes);
    for(let i=0;i<A;i++)values.setFloat32(i*4,p[i],true);
    return new Response(bytes,{headers:{...headers,'Content-Type':'application/octet-stream','Cache-Control':'no-store','X-Model':'BoundarySupplementedUNet','X-Output-Format':'float32-le','X-Width':'256','X-Height':'256'}});
   }
   const mask=new Uint8Array(A);for(let i=0;i<A;i++)mask[i]=p[i]>=0.96?1:0;
   return new Response(mask,{headers:{...headers,'Content-Type':'application/octet-stream','Cache-Control':'no-store','X-Model':'BoundarySupplementedUNet'}});
  }catch(e){console.error('model inference failed',e?.message||'unknown');return err('模型运行失败，请重试',500)}
 }
 return err('页面不存在',404)
}};
;}
