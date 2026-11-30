'use strict';
// All neural inference, pixel conversion and full-size encoding run off the UI thread.
const CDN='https://cdn.jsdelivr.net/npm/';
const post=(message,percent)=>self.postMessage({kind:'progress',message,percent});
function surface(w,h){return new OffscreenCanvas(w,h);}
function draw(c,img){const ctx=c.getContext('2d');ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality='high';ctx.drawImage(img,0,0,c.width,c.height);return ctx;}
async function enhance(job){
  let source,input,output,upscaler,work,neural,final,preview;
  try{
    if(typeof OffscreenCanvas==='undefined')throw Error('OffscreenCanvas is unsupported. Try current Chrome or Edge.');
    post('Preparing image in background…',2);
    source=await createImageBitmap(job.blob);
    const n=job.scale==='2'?2:4;
    const limit=job.quality==='detail'?1024:640;
    const area=job.quality==='detail'?700000:350000;
    const f=Math.min(1,limit/Math.max(source.width,source.height),Math.sqrt(area/(source.width*source.height)));
    const w=Math.max(1,Math.round(source.width*f)),h=Math.max(1,Math.round(source.height*f));
    work=surface(w,h);
    const ctx=work.getContext('2d',{willReadFrequently:true});
    ctx.fillStyle='#fff';ctx.fillRect(0,0,w,h);draw(work,source);
    const rgba=ctx.getImageData(0,0,w,h).data;
    const rgb=new Uint8Array(w*h*3);
    for(let i=0,j=0;i<rgba.length;i+=4){rgb[j++]=rgba[i];rgb[j++]=rgba[i+1];rgb[j++]=rgba[i+2];}
    work.width=work.height=1;
    post('Loading AI engine in background…',4);
    importScripts(CDN+'@tensorflow/tfjs@4.22.0/dist/tf.min.js');
    const tf=self.tf;
    if(!tf)throw Error('TensorFlow failed to initialize.');
    let gpu=false;
    if(job.engine!=='cpu'){
      try{gpu=await tf.setBackend('webgl');await tf.ready();if(gpu){const t=tf.tidy(()=>tf.add(tf.scalar(1),tf.scalar(1)));try{await t.data();}finally{t.dispose();}}}catch(e){gpu=false;}
    }
    if(!gpu){await tf.setBackend('cpu');await tf.ready();}
    const backend=tf.getBackend();
    post('Loading '+n+'× neural model · '+backend.toUpperCase()+'…',6);
    importScripts(CDN+'@upscalerjs/esrgan-slim@latest/dist/umd/'+n+'x.min.js',CDN+'upscaler@1.0.0/dist/browser/umd/upscaler.min.js');
    const model=n===2?self.ESRGANSlim2x:self.ESRGANSlim4x;
    const Upscaler=self.Upscaler?.default||self.Upscaler;
    if(!model||typeof Upscaler!=='function')throw Error('AI model library failed to initialize.');
    upscaler=new Upscaler({model});
    input=tf.tensor3d(rgb,[h,w,3],'int32');
    post('Enhancing '+w+' × '+h+' px · '+backend.toUpperCase()+'…',10);
    output=await upscaler.upscale(input,{patchSize:backend==='cpu'?32:48,padding:8,output:'tensor',progress:p=>post('AI enhancement '+Math.round(p*100)+'% · '+backend.toUpperCase(),10+p*76)});
    input.dispose();input=null;
    const shape=output.shape;
    if(shape.length!==3||shape[2]!==3)throw Error('Unexpected AI output shape: '+shape.join(' × '));
    const [nh,nw]=shape;
    const values=await output.data();output.dispose();output=null;
    neural=surface(nw,nh);
    const nc=neural.getContext('2d'),pixels=nc.createImageData(nw,nh);
    for(let i=0,j=0;i<values.length;i+=3,j+=4){pixels.data[j]=values[i];pixels.data[j+1]=values[i+1];pixels.data[j+2]=values[i+2];pixels.data[j+3]=255;}
    nc.putImageData(pixels,0,0);
    post('Preparing final image and transparency…',90);
    final=surface(job.ow,job.oh);const fc=draw(final,neural);
    fc.globalCompositeOperation='destination-in';draw(final,source);fc.globalCompositeOperation='source-over';
    neural.width=neural.height=1;source.close();source=null;
    const pf=Math.min(1,1200/Math.max(job.ow,job.oh));
    preview=surface(Math.max(1,Math.round(job.ow*pf)),Math.max(1,Math.round(job.oh*pf)));draw(preview,final);
    const previewBlob=await preview.convertToBlob({type:'image/png'});
    post('Encoding full resolution PNG…',96);
    const blob=await final.convertToBlob({type:'image/png'});
    self.postMessage({kind:'done',blob,preview:previewBlob,width:job.ow,height:job.oh,aiWidth:w,aiHeight:h,backend,hybrid:f<1||job.scale==='8k'});
  }finally{
    try{input?.dispose();output?.dispose();source?.close();}catch(e){}
    for(const c of [work,neural,final,preview])if(c){c.width=c.height=1;}
  }
}
async function encode(job){
  let image,c;
  try{
    post('Encoding '+job.type.split('/')[1].toUpperCase()+' in background…',96);
    image=await createImageBitmap(job.blob);c=surface(image.width,image.height);
    if(job.type==='image/jpeg'){const ctx=c.getContext('2d');ctx.fillStyle='#fff';ctx.fillRect(0,0,c.width,c.height);}
    draw(c,image);
    const blob=await c.convertToBlob({type:job.type,quality:.96});
    self.postMessage({kind:'encoded',blob});
  }finally{image?.close();if(c)c.width=c.height=1;}
}
self.onmessage=async({data:job})=>{try{if(job.kind==='enhance')await enhance(job);else if(job.kind==='encode')await encode(job);else throw Error('Unknown task');}catch(e){self.postMessage({kind:'error',message:e.message||String(e)});}};
