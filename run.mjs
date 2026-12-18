import { Miniflare, convertV4MiniflareOptions } from 'miniflare';
import { Tokenizer } from '@huggingface/tokenizers';
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import {qwen as MODEL} from './models.mjs';
import {keysFor} from './sharding.mjs';
import {format} from './web/templates.mjs';

const args = process.argv.slice(2);
const edge = args[0]==='--edge';
if(edge) args.shift();
const test = args[0]==='--test';
if(test) args.shift();
if(test ? args.some(arg=>edge||!['--restore','--reset-cache'].includes(arg)) : !args.length||args[0].startsWith('-')) {
  throw Error('Usage: node run.mjs [--edge] "What is DNS?" or node run.mjs --test [--restore] [--reset-cache]');
}
const prompt = test ? 'What is the capital of France? Answer in one word.' : args.join(' ').trim();
if(!prompt) throw Error('Pass a prompt: npm start -- "What is DNS?"');
const json = path=>JSON.parse(readFileSync(path,'utf8'));
const tokenizer = new Tokenizer(...format.files.map(json));
const chat = format.prefix+format.turn(prompt);
const {ids} = tokenizer.encode(chat,{add_special_tokens:false});
if(ids.length>192) throw Error('Prompt exceeds 192 tokens including template');
const keys = keysFor(MODEL);
const compatibilityDate = '2026-12-01';
let session=crypto.randomUUID();
const INFERENCE_KEY=edge?json('.edge/secret.json').INFERENCE_KEY:crypto.randomUUID();
const proxy=edge?await (await import('wrangler')).getPlatformProxy({configPath:'client.jsonc',remoteBindings:true}):null;
const mf = edge?null:new Miniflare(convertV4MiniflareOptions({host:'127.0.0.1', workers:[{
  name:'coordinator', compatibilityDate, modules:true, scriptPath:'coordinator.mjs', bindings:{MODEL,INFERENCE_KEY},
  durableObjects:Object.fromEntries(keys.map(k=>['S'+k,{className:'Stage',scriptName:'stage-'+k}]))
}, ...keys.map(k=>({
  name:'stage-'+k, compatibilityDate, bindings:{SHARD:k,MODEL}, r2Buckets:{WEIGHTS:'qwen'},
  durableObjects:{SELF:{className:'Stage',useSQLite:true}},
  modules:[{type:'ESModule',path:'stage.mjs'},{type:'CompiledWasm',path:'kernel.wasm'}]
}))]}));

try {
  if(mf){
    const bucket = await mf.getR2Bucket('WEIGHTS','stage-'+keys[0]);
    for(const key of keys) await bucket.put(key,readFileSync('shards/qwen-'+key));
  }
  const generated = [];
  let first, printed='', rebuilds=0;
  const simulateLoss = !edge && test && args.includes('--reset-cache');
  async function step(tokens,pos) {
    const init={method:'POST',headers:{authorization:`Bearer ${INFERENCE_KEY}`},body:JSON.stringify({ids:tokens,pos,session}),redirect:'error'};
    return edge?proxy.env.qwen.fetch('https://gateway/step',init):mf.dispatchFetch('http://localhost/step',init);
  }
  const start = performance.now();
  for(let i=0;i<(test?8:64);i++) {
    if(simulateLoss && i===1) session=crypto.randomUUID();
    let res = i===0 ? await step(ids,0) : await step([generated.at(-1)],ids.length+i-1);
    if(i>0 && res.status===409) {
      await res.text();
      rebuilds++;
      res = await step([...ids,...generated],0);
    }
    if(!res.ok) throw Error(`Step failed: ${res.status} ${(await res.text()).slice(0,240)}`);
    const id = await res.json();
    first ??= performance.now();
    if(format.stop(id)) break;
    generated.push(id);
    const text=tokenizer.decode(generated);
    if(!text.endsWith('\uFFFD')) {
      process.stdout.write(text.slice(printed.length));
      printed=text;
    }
  }
  console.log(`\n${generated.length} tokens, first token ${Math.round(first-start)} ms, total ${Math.round(performance.now()-start)} ms, cache rebuilds ${rebuilds}`);
  if(simulateLoss) assert.equal(rebuilds,1);
  if(test) assert.match(printed,/\bParis\b/i);
  if(!edge && test && args.includes('--restore')){
    const original=session;
    const suffix=tokenizer.encode('<|im_end|>\n'+format.turn('And Italy? One word.'),{add_special_tokens:false}).ids;
    const prefix=[...ids,...generated];
    // A second chat displaces every stage's in-memory cache. The first chat must resume from SQLite.
    session=crypto.randomUUID();
    const replay=await step([...prefix,...suffix],0);
    assert.equal(replay.status,200);
    session=original;
    const restored=await step(suffix,prefix.length);
    assert.equal(restored.status,200);
    const token=await restored.json();
    assert.equal(token,await replay.json());
    console.log('Restored and full replay agree:',tokenizer.decode([token]));
  }
} finally {
  await mf?.dispose();
  await proxy?.dispose();
}
