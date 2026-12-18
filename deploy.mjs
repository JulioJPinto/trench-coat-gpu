import {mkdirSync,writeFileSync,existsSync} from 'node:fs';
import {randomBytes} from 'node:crypto';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {qwen as MODEL} from './models.mjs';
import {keysFor} from './sharding.mjs';

const [mode,...flags]=process.argv.slice(2);
if(!['stages','gateway'].includes(mode)||flags.some(arg=>arg!=='--dry-run')) {
  throw Error('Usage: node deploy.mjs stages|gateway [--dry-run]');
}
const dry=flags.includes('--dry-run');
const withSecret=mode==='gateway'&&!dry;
mkdirSync('.edge',{recursive:true,mode:0o700});
const secret='.edge/secret.json';
if(withSecret&&!existsSync(secret)) writeFileSync(secret,JSON.stringify({INFERENCE_KEY:randomBytes(32).toString('hex')}),{flag:'wx',mode:0o600});
const name='do-llm-qwen', keys=keysFor(MODEL);
const common={compatibility_date:'2026-12-01',workers_dev:false,preview_urls:false,observability:{enabled:true,head_sampling_rate:0.1}};
const stages=keys.map(SHARD=>({...common,name:`${name}-${SHARD}`,main:'../stage.mjs',vars:{SHARD,MODEL,PREFIX:'qwen-'},
  durable_objects:{bindings:[{name:'SELF',class_name:'Stage'}]},migrations:[{tag:'v1',new_sqlite_classes:['Stage']}],
  r2_buckets:[{binding:'WEIGHTS',bucket_name:'do-llm-qwen-weights'}]}));
const gateway={...common,name,main:'../coordinator.mjs',vars:{MODEL},durable_objects:{
  bindings:keys.map(k=>({name:'S'+k,class_name:'Stage',script_name:`${name}-${k}`}))}};
const queue=mode==='stages'?stages:[gateway];
await Promise.all(Array.from({length:4},async()=>{
  while(queue.length){
    const job=queue.shift(), path=`.edge/${job.name}.json`;
    writeFileSync(path,JSON.stringify(job,null,2));
    try {
      await promisify(execFile)('node_modules/.bin/wrangler',['deploy','--config',path,'--no-autoconfig',
        ...(dry?['--dry-run']:[]),...(withSecret?['--secrets-file',secret]:[])],{env:{...process.env,WRANGLER_HIDE_BANNER:'true',CI:'true'}});
      console.log(job.name,dry?'dry run passed':'deployed (private)');
    } catch(e){console.error(job.name,(e.stderr||e.message).slice(-950));process.exitCode=1;return;}
  }
}));
