import {readFile} from "node:fs/promises";
import {createHash} from "node:crypto";
const WEIGHT_INDEX={"enc.0.block.0.weight":[0,216],"enc.0.block.1.weight":[216,8],"enc.0.block.1.bias":[224,8],"enc.0.block.3.weight":[232,576],"enc.0.block.4.weight":[808,8],"enc.0.block.4.bias":[816,8],"enc.1.block.0.weight":[824,1152],"enc.1.block.1.weight":[1976,16],"enc.1.block.1.bias":[1992,16],"enc.1.block.3.weight":[2008,2304],"enc.1.block.4.weight":[4312,16],"enc.1.block.4.bias":[4328,16],"enc.2.block.0.weight":[4344,4608],"enc.2.block.1.weight":[8952,32],"enc.2.block.1.bias":[8984,32],"enc.2.block.3.weight":[9016,9216],"enc.2.block.4.weight":[18232,32],"enc.2.block.4.bias":[18264,32],"enc.3.block.0.weight":[18296,18432],"enc.3.block.1.weight":[36728,64],"enc.3.block.1.bias":[36792,64],"enc.3.block.3.weight":[36856,36864],"enc.3.block.4.weight":[73720,64],"enc.3.block.4.bias":[73784,64],"enc.4.block.0.weight":[73848,73728],"enc.4.block.1.weight":[147576,128],"enc.4.block.1.bias":[147704,128],"enc.4.block.3.weight":[147832,147456],"enc.4.block.4.weight":[295288,128],"enc.4.block.4.bias":[295416,128],"dec.0.block.0.weight":[295544,110592],"dec.0.block.1.weight":[406136,64],"dec.0.block.1.bias":[406200,64],"dec.0.block.3.weight":[406264,36864],"dec.0.block.4.weight":[443128,64],"dec.0.block.4.bias":[443192,64],"dec.1.block.0.weight":[443256,27648],"dec.1.block.1.weight":[470904,32],"dec.1.block.1.bias":[470936,32],"dec.1.block.3.weight":[470968,9216],"dec.1.block.4.weight":[480184,32],"dec.1.block.4.bias":[480216,32],"dec.2.block.0.weight":[480248,6912],"dec.2.block.1.weight":[487160,16],"dec.2.block.1.bias":[487176,16],"dec.2.block.3.weight":[487192,2304],"dec.2.block.4.weight":[489496,16],"dec.2.block.4.bias":[489512,16],"dec.3.block.0.weight":[489528,1728],"dec.3.block.1.weight":[491256,8],"dec.3.block.1.bias":[491264,8],"dec.3.block.3.weight":[491272,576],"dec.3.block.4.weight":[491848,8],"dec.3.block.4.bias":[491856,8],"head.weight":[491864,8],"head.bias":[491872,1]};
const WEIGHTS_SHA="89fdcea786633885fb3142385c36a1d98635d30cedad0c58f8d40a5fa88893e7";
const WEIGHTS_SIZE=1967492;
const THRESHOLD=0.96;

let weights=null,loading=null;
function makeWeights(buffer){
 if(buffer.byteLength!==WEIGHTS_SIZE)throw Error('模型权重尺寸错误');
 const params=new Float32Array(buffer),w={};
 for(const [key,[offset,len]] of Object.entries(WEIGHT_INDEX)) w[key]=params.subarray(offset,offset+len);
 return w;
}
async function loadWeights(){
 if(weights)return;
 if(!loading) loading=(async()=>{
   const b=await readFile(new URL("./model.bin",import.meta.url));
   if(b.byteLength!==WEIGHTS_SIZE||createHash("sha256").update(b).digest("hex")!==WEIGHTS_SHA) throw Error("模型校验失败");
   weights=makeWeights(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));
 })();
 try{await loading}finally{loading=null}
}
const means=[0.32259508967399597, 0.2820010781288147, 0.19512353837490082], stds=[0.18589523434638977, 0.14564202725887299, 0.13726378977298737];
function conv(x,ci,co,s,w){
 const area=s*s,y=new Float32Array(area*co);
 // Contiguous inner loop; explicit valid image bounds give zero padding.
 for(let o=0;o<co;o++){
   const oby=o*area;
   for(let i=0;i<ci;i++){
     const iby=i*area,wb=(o*ci+i)*9;
     for(let dy=-1;dy<=1;dy++){
       const fromY=Math.max(0,-dy),toY=Math.min(s,s-dy);
       for(let dx=-1;dx<=1;dx++){
         const k=w[wb+(dy+1)*3+dx+1];
         const fromX=Math.max(0,-dx),toX=Math.min(s,s-dx);
         for(let r=fromY;r<toY;r++){
           const src=iby+(r+dy)*s+dx, dst=oby+r*s;
           for(let c=fromX;c<toX;c++) y[dst+c]+=x[src+c]*k;
         }
       }
     }
   }
 }
 return y;
}
function normRelu(x,c,s,w,b){
 const area=s*s,per=c/4*area;
 for(let g=0;g<4;g++){
  let start=g*per,end=start+per,sum=0,sq=0;
  for(let j=start;j<end;j++){const v=x[j];sum+=v;sq+=v*v}
  const mean=sum/per, scale=1/Math.sqrt(Math.max(0,sq/per-mean*mean)+1e-5);
  for(let ch=g*c/4;ch<(g+1)*c/4;ch++){
    const a=scale*w[ch],bb=b[ch]-mean*a,off=ch*area;
    for(let j=0;j<area;j++){const v=x[off+j]*a+bb;x[off+j]=v>0?v:0;}
  }
 }
 return x;
}
function block(x,ci,co,s,name){
 let v=conv(x,ci,co,s,weights[name+'.block.0.weight']);
 normRelu(v,co,s,weights[name+'.block.1.weight'],weights[name+'.block.1.bias']);
 v=conv(v,co,co,s,weights[name+'.block.3.weight']);
 return normRelu(v,co,s,weights[name+'.block.4.weight'],weights[name+'.block.4.bias']);
}
function pool(x,c,s){
 const h=s>>1,y=new Float32Array(c*h*h),a=s*s,b=h*h;
 for(let i=0;i<c;i++)for(let r=0;r<h;r++)for(let j=0;j<h;j++){
  const p=i*a+2*r*s+2*j;y[i*b+r*h+j]=Math.max(x[p],x[p+1],x[p+s],x[p+s+1]);
 }
 return y;
}
function resizeConcat(x,ci,s,skip,cs){
 const S=s*2,a=s*s,b=S*S,y=new Float32Array((ci+cs)*b);
 for(let ch=0;ch<ci;ch++)for(let r=0;r<S;r++){
  const yy=(r+.5)*.5-.5,ry=Math.floor(yy),fy=yy-ry, y0=Math.max(0,ry),y1=Math.min(s-1,ry+1);
  for(let j=0;j<S;j++){
   const xx=(j+.5)*.5-.5,rx=Math.floor(xx),fx=xx-rx,x0=Math.max(0,rx),x1=Math.min(s-1,rx+1);
   const t=x[ch*a+y0*s+x0]*(1-fx)+x[ch*a+y0*s+x1]*fx;
   const u=x[ch*a+y1*s+x0]*(1-fx)+x[ch*a+y1*s+x1]*fx;
   y[ch*b+r*S+j]=t*(1-fy)+u*fy;
  }
 }
 y.set(skip,ci*b);return y;
}
function predict(rgb){
 const size=256,area=size*size;
 let x=new Float32Array(3*area);
 for(let i=0;i<area;i++)for(let c=0;c<3;c++) x[c*area+i]=(rgb[i*3+c]/255-means[c])/stds[c];
 const skips=[];let s=size,c=3;
 for(let i=0;i<5;i++){
  if(i){x=pool(x,c,s);s>>=1;}
  const co=8*(2**i);x=block(x,c,co,s,'enc.'+i);c=co;skips.push(x);
 }
 for(let i=0;i<4;i++){
  const cs=c>>1;x=resizeConcat(x,c,s,skips[3-i],cs);s*=2;
  x=block(x,c+cs,cs,s,'dec.'+i);c=cs;
 }
 const w=weights['head.weight'],b=weights['head.bias'][0],out=new Float32Array(area);
 for(let p=0;p<area;p++){let v=b;for(let k=0;k<c;k++)v+=x[k*area+p]*w[k];out[p]=1/(1+Math.exp(-v));}
 return out;
}

export async function predictRGB(rgb){await loadWeights();return predict(rgb);}
export async function ensureWeights(){await loadWeights();}
