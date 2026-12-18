import {Tokenizer} from './tokenizers.mjs';
import {format} from './templates.mjs';

const $=s=>document.querySelector(s);
const input=$('textarea'), send=$('#send'), status=$('#status');
const turns=[];
let active, cached, tokenizer;

function update(){
  send.disabled=!active && !input.value.trim();
  send.textContent=active?'■':'↑';
  send.setAttribute('aria-label',active?'Stop':'Send');
  $('#reset').disabled=Boolean(active);
}
input.oninput=update;
input.onkeydown=e=>{
  if(e.key==='Enter' && !e.shiftKey && !e.isComposing){
    e.preventDefault();
    if(!active) $('form').requestSubmit();
  }
};
$('#reset').onclick=()=>{
  turns.length=0;
  cached=null;
  $('#log').replaceChildren();
  $('#welcome').hidden=false;
  status.textContent=input.value='';
  update(); input.focus();
};
for(const b of document.querySelectorAll('#ideas button')) b.onclick=()=>{
  input.value=b.textContent; update(); $('form').requestSubmit();
};

const inputLimit=448;
function promptIds(t,message){
  let context=format.turn(message);
  // Preserve the actual generated IDs: decoding and re-encoding may change BPE boundaries.
  if(cached){
    const suffix=t.encode('<|im_end|>\n'+context,{add_special_tokens:false}).ids;
    if(cached.ids.length+suffix.length<=inputLimit){
      return {ids:[...cached.ids,...suffix],pos:cached.pos,session:cached.session};
    }
  }
  const encode=body=>t.encode(format.prefix+body,{add_special_tokens:false}).ids;
  let ids=encode(context);
  if(ids.length>inputLimit) throw Error('Message too long. Please shorten it and resend.');
  for(let i=turns.length-1;i>=0 && i>=turns.length-10;i--){
    const [user,reply]=turns[i];
    context=format.history(user,reply)+context;
    const next=encode(context);
    if(next.length>inputLimit) break;
    ids=next;
  }
  return {ids,pos:0,session:crypto.randomUUID()};
}

function add(parent,tag,text){
  const el=document.createElement(tag);
  el.textContent=text;
  parent.append(el);
  return el;
}
function scroll(){ $('main').scrollTop=$('main').scrollHeight; }

$('form').onsubmit=async e=>{
  e.preventDefault();
  if(active){active.abort();return;}
  const message=input.value.trim();
  if(!message) return;
  active=new AbortController();
  const {signal}=active;
  input.value=''; update();
  status.textContent='Preparing model…';
  async function json(path){
    const res=await fetch(path,{signal});
    if(!res.ok) throw Error('Tokenizer unavailable. Reload the page.');
    return res.json();
  }
  let output,meta;
  try {
    const t=tokenizer??=new Tokenizer(...await Promise.all(format.files.map(json)));
    const {ids,pos,session}=promptIds(t,message);
    const step=(ids,pos)=>fetch('/api/qwen',{method:'POST',signal,headers:{'content-type':'application/json'},body:JSON.stringify({ids,pos,session})});
    cached=null; // An interrupted request may have advanced only some stages.
    $('#welcome').hidden=true;
    add($('#log'),'article',message).className='user';
    const reply=add($('#log'),'article','');
    add(reply,'strong','Qwen2.5 · 0.5B');
    output=add(reply,'span','');
    meta=add(reply,'small','Waiting for the first token…');
    status.textContent=''; scroll();
    const start=performance.now(), generated=[];
    let first, rebuilds=0, processed=0, reused=pos;
    for(let i=0;i<64;i++){
      let res=i?await step([generated.at(-1)],ids.length+i-1):await step(ids.slice(pos),pos);
      if((i || pos) && res.status===409){
        if(!i) reused=0;
        meta.textContent='Rebuilding context…'; rebuilds++;
        res=await step([...ids,...generated],0);
      }
      if(res.redirected || res.status===403) throw Error('Reload the page to sign in again.');
      if(!res.ok) throw Error(`Inference failed (${res.status}). Please retry.`);
      const id=await res.json();
      // The returned token is a prediction; it isn't cached until the next step.
      processed=ids.length+generated.length;
      first??=performance.now();
      if(format.stop(id)) break;
      generated.push(id);
      output.textContent=t.decode(generated).replace(/\uFFFD$/,'');
      meta.textContent=`${generated.length} tokens · generating…`;
      scroll();
    }
    if(!output.textContent.trim()) throw Error('No reply. Try rephrasing your message.');
    turns.push([message,output.textContent]);
    cached={session,ids:[...ids,...generated],pos:processed};
    meta.textContent=`${generated.length} tokens · ${((first-start)/1000).toFixed(1)}s to first token · ${((performance.now()-start)/1000).toFixed(1)}s total · ${reused} reused · ${rebuilds} cache rebuilds`;
  } catch(err){
    const note=signal.aborted?'Stopped':err.message;
    (meta||status).textContent=note;
    if(!input.value) input.value=message;
  } finally {
    active=null; update(); scroll(); input.focus();
  }
};
