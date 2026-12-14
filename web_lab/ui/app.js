'use strict';
const $ = id => document.getElementById(id);
const icons = {
 help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4.5 2.6Q12 12.3 12 14m0 3h.01',
 single:'M5 4h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V6q0-2 2-2M3 16l5-5 5 5 3-3 5 5M16 8h.01',
 grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
 image:'M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2M3 17l6-6 5 5 3-3 4 4M17 8a1 1 0 1 1-2 0 1 1 0 1 1 2 0',
 expand:'M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6',x:'M6 6l12 12M6 18 18 6',
 upload:'M12 16V3M7 8l5-5 5 5M4 14v5q0 2 2 2h12q2 0 2-2v-5',
 arrow:'M9 6l6 6-6 6',chev:'M7 10l5 5 5-5',
 layers:'M12 2 1 8l11 6 11-6zM2 12l10 6 10-6M2 16l10 6 10-6',
 focus:'M3 8V5q0-2 2-2h3m8 0h3q2 0 2 2v3m0 8v3q0 2-2 2h-3M8 21H5q-2 0-2-2v-3M2 12h20',
 chip:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3m-6 14v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
 lock:'M6 10h12q2 0 2 2v7q0 2-2 2H6q-2 0-2-2v-7q0-2 2-2M8 10V7a4 4 0 1 1 8 0v3m-4 5v2',
 clock:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 6v6l4 2'
};
const icon = name => '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+icons[name]+'"/></svg>';
document.querySelectorAll('[data-icon]').forEach(i=>i.innerHTML=icon(i.dataset.icon));
const names = {飞机:'Airplane',汽车:'Car',鸟:'Bird',猫:'Cat',鹿:'Deer',狗:'Dog',青蛙:'Frog',马:'Horse',船:'Ship',卡车:'Truck'};
const samples = ['dog','plane','cat','car','bird','horse'].map((key,i)=>['/ui/photos/'+key+'.jpg',['海边的狗','客机','猫','跑车','鹦鹉','白马'][i]]);
const originals = ['correct_horse','correct_ship','wrong_bird_pred_airplane','wrong_car_pred_ship','horse_grayscale','horse_transparent'].map((key,i)=>['/samples/'+key+'.png',['马','船','鸟（误判样例）','汽车（误判样例）','灰度图','透明图'][i]]);
let current=null, localUrl='', comparing=false, pixelMode=false, pending, revision=0;
const runLabel=$('run').querySelector('span');
function segment(id, second){
  $(id).classList.toggle('second',second);
  [...$(id).children].forEach((b,i)=>b.setAttribute('aria-pressed',String(i===Number(second))));
}
function preview(pixel){
  pixelMode=pixel;
  segment('view',pixel);
  $('pixel').hidden=!pixel;
  $('photo').hidden=pixel||!current;
}
function reset(){
  revision++;
  pending?.abort();
  $('stage').classList.remove('scanning');
  $('notice').textContent='';
  $('run').disabled=!current;
  $('run').setAttribute('aria-busy','false');
  if(current)$('output').innerHTML='<div class="waiting">正在预测…</div>';else $('output').innerHTML='<div class="waiting">'+icon('focus')+'上传图片或选择示例后查看预测</div>';
  runLabel.textContent=comparing?'对比四个模型':'开始预测';
}
let loadId=0;
const motion=()=>!matchMedia('(prefers-reduced-motion:reduce)').matches;
async function setImage(source,title='',sample=false){
  const token=++loadId;
  if(!current&&source)$('output').innerHTML='<div class="waiting">正在加载图片…</div>';
  const next=source instanceof Blob?URL.createObjectURL(source):'';
  if(source){
    const preload=new Image();
    preload.src=next||source;
    try{await preload.decode()}catch{
      if(next) URL.revokeObjectURL(next);
      if(!current&&token===loadId)reset();
      if(token===loadId)$('notice').textContent='无法读取图片，请换一张图片。';
      return;
    }
    if(token!==loadId){if(next) URL.revokeObjectURL(next);return}
  }
  if(current&&motion()){
    const old=$(pixelMode?'pixel':'photo').cloneNode();
    old.removeAttribute('id');old.classList.add('previous');
    old.setAttribute('aria-hidden','true');$('stage').prepend(old);
    old.animate([{opacity:1},{opacity:0}],{duration:380,fill:'forwards'}).onfinish=()=>old.remove();
  }
  if(localUrl) URL.revokeObjectURL(localUrl);
  localUrl=next;
  current=source;
  reset();
  $('output').setAttribute('aria-busy','false');
  document.querySelector('.tools').hidden=!source;
  $('empty').hidden=!!source;
  $('photo').classList.toggle('sample',sample);
  $('photo').alt=title||'待识别图片';
  $('photo').removeAttribute('src');
  $('pixel').removeAttribute('src');
  $('view').lastElementChild.disabled=true;
  preview(false);
  document.querySelectorAll('.thumbs button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.src===source)));
  if(!source){$('upload').focus();return}
  $('photo').src=localUrl||source;
  if(motion())
    $('photo').animate([{opacity:0,transform:'scale(1.035)'},{opacity:1,transform:'scale(1)'}],{duration:340,easing:'ease-out'});
  predict();
}
function fill(id,list){
  for(const [url,title] of list){
    const b=document.createElement('button');
    b.dataset.src=url;
    b.title=title;
    const img=new Image();
    img.src=url;img.alt=title;
    b.append(img);
    b.onclick=()=>{$('library').close();setImage(url,title,id!=='originals')};
    $(id).append(b);
  }
}
fill('rail',samples);fill('gallery',samples);fill('originals',originals);
function pct(n){
  if(n>0&&n<.0001)return '&lt;0.01';
  if(n<1&&n>.9999)return '&gt;99.99';
  return (100*n).toFixed(2);
}
const display=name=>name.replace('静态','Static').replace('动态','Dynamic');
const duration = m=>'<span class="time" title="本次推理耗时">'+icon('clock')+m.ms.toFixed(3)+' ms</span>';
function ranked(m){return Object.entries(m.scores).sort((a,b)=>b[1]-a[1]).slice(0,3)}
function bars(m,large){
  return ranked(m).map(([name,value],i)=>{
    const first=large&&!i;
    return '<div class="'+(first?'winner':'other')+'"><div class="line '+(first?'lead':'')+'"><span>'+
    (first?'<strong>'+name+'</strong>':name)+'<em>'+names[name]+'</em></span><span class="num">'+pct(value)+'<small>%</small></span></div>'+
    '<div class="meter"><div style="width:'+(100*value)+'%;animation-delay:'+i*55+'ms"></div></div></div>';
  }).join('');
}
function render(models){
  const m=models[0];
  if(!comparing){
    $('output').innerHTML='<article><div class="result-title"><h2>预测结果 · 置信度</h2>'+duration(m)+'</div>'+bars(m,true)+'</article>';
  }else{
    const same = models.every(row=>ranked(row)[0][0]===ranked(m)[0][0]);
    $('output').innerHTML='<article class="compare"><div class="result-title"><h2>模型对比</h2><small>'+(same?'四个模型预测一致':'预测存在分歧')+'</small></div>'+
    models.map(row=>{
      const [label,score]=ranked(row)[0];
      return '<details name="result"><summary><span class="line">'+display(row.name)+duration(row)+'</span><span class="line"><span class="num">'+label+'　'+pct(score)+'%</span><small>前三项 '+icon('chev')+'</small></span></summary><div class="detail">'+bars(row,false)+'</div></details>';
    }).join('')+'</article>';
  }
}
async function predict(){
  if(!current)return;
  const id=++revision;
  pending?.abort();
  pending=new AbortController();
  const {signal}=pending;
  const controller=pending;
  const timer=setTimeout(()=>controller.abort(),20000);
  $('notice').textContent='';
  $('run').disabled=true;
  $('run').setAttribute('aria-busy','true');
  $('output').setAttribute('aria-busy','true');
  runLabel.textContent='正在预测…';
  const stage=$('stage');
  stage.classList.remove('scanning');void stage.offsetWidth;stage.classList.add('scanning');
  try{
    const blob=current instanceof Blob?current:await (await fetch(current,{signal})).blob();
    if(id!==revision)return;
    const choice=comparing?'四个模型对比':document.querySelector('input[name=model]:checked').value;
    const response=await fetch('/vision/predict?model='+encodeURIComponent(choice),{method:'POST',body:blob,signal});
    if(!response.ok&&response.status>=500)throw new Error('推理失败，请重试。');
    const data=await response.json();
    if(!response.ok)throw new Error(data.error||'无法识别，请更换图片。');
    if(id!==revision)return;
    $('pixel').src='data:image/png;base64,'+data.pixel;
    $('view').lastElementChild.disabled=false;
    $('health').textContent='本地推理　 /　 CPU 单线程';$('health').classList.add('on');
    render(data.models);
    const number=$('output').querySelector('.winner .num');
    const value=ranked(data.models[0])[0][1];
    if(number&&motion()&&value<.9999){
      const start=performance.now();
      const update=now=>{
        if(!number.isConnected)return;
        const t=Math.min(1,Math.max(0,(now-start)/380));
        number.firstChild.textContent=t===1?(value>0&&value<.0001?'<0.01':pct(value)):(100*value*(1-(1-t)**3)).toFixed(2);
        if(t<1)requestAnimationFrame(update);
      };
      requestAnimationFrame(update);
    }
  }catch(err){
    if(id!==revision)return;
    const offline=err instanceof TypeError||signal.aborted;
    if(offline){$('health').textContent='连接中断';$('health').classList.remove('on')}
    $('output').innerHTML='<div class="waiting">'+icon('image')+'暂无预测结果</div>';
    $('notice').textContent=offline?'请检查本地服务是否开启，然后重试。':err.message;
  }finally{
    clearTimeout(timer);
    if(id===revision){
      $('output').setAttribute('aria-busy','false');
      $('run').disabled=false;
      $('run').setAttribute('aria-busy','false');
      runLabel.textContent=$('notice').textContent?'重试':comparing?'重新对比':'重新预测';
    }
  }
}
$('mode').querySelectorAll('button').forEach((b,i)=>b.onclick=()=>{
  if(Boolean(i)===comparing)return;
  comparing=Boolean(i);segment('mode',comparing);
  $('selector').hidden=comparing;reset();predict();
});
$('selector').onchange=()=>{reset();predict()};
$('view').firstElementChild.onclick=()=>preview(false);
$('view').lastElementChild.onclick=()=>preview(true);
$('run').onclick=predict;
$('clear').onclick=()=>setImage(null);
$('upload').onclick=()=>$('file').click();
function receive(file){
  if(!file)return;
  if(!/^image\/(jpeg|png|webp|bmp|gif)$/.test(file.type)||file.size>12*1024*1024){
    $('notice').textContent='请选择 12 MB 以内的 JPG、PNG、WebP、BMP 或 GIF。';
    return;
  }
  setImage(file);
}
$('file').onchange=e=>{receive(e.target.files[0]);e.target.value=''};
document.addEventListener('paste',e=>{if(!document.querySelector('dialog[open]'))receive(e.clipboardData.files[0])});
document.ondragover=e=>{e.preventDefault();$('stage').classList.add('drag')};
document.ondragleave=e=>{if(!e.relatedTarget)$('stage').classList.remove('drag')};
document.ondrop=e=>{e.preventDefault();$('stage').classList.remove('drag');if(!document.querySelector('dialog[open]'))receive(e.dataTransfer.files[0])};
document.querySelectorAll('[data-dialog]').forEach(b=>b.onclick=()=>$(b.dataset.dialog).showModal());
document.querySelectorAll('dialog').forEach(d=>{
  d.querySelector('.close').onclick=()=>d.close();
  d.onclick=e=>{
    if(e.target===d){const r=d.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)d.close()}};
});
$('expand').onclick=()=>{
  const img=$('zoom').querySelector('img');
  img.src=$(pixelMode?'pixel':'photo').src;
  img.classList.toggle('pixel',pixelMode);$('zoom').showModal();
};
setImage(...samples[0],true);
