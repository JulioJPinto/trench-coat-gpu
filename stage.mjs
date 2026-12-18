import { DurableObject } from 'cloudflare:workers';
import kernel from './kernel.wasm';

function norm(x, weight, epsilon) {
  let sum = 0;
  for (const v of x) sum += v*v;
  const inv = 1 / Math.sqrt(sum/x.length + epsilon);
  return x.map((v,i) => v * inv * weight[i]);
}

function rotate(x, pos, theta, dim) {
  const half=dim/2;
  for (let i=0; i<half; i++) {
    const angle = pos / theta**(i/half);
    const c = Math.cos(angle), s = Math.sin(angle);
    for (let j=i; j<x.length; j+=dim) {
      const a=x[j], b=x[j+half];
      x[j]=a*c-b*s;
      x[j+half]=a*s+b*c;
    }
  }
  return x;
}

function attention(q, cache, dim) {
  const out = new Float32Array(q.length);
  const group = q.length/cache[0].k.length;
  const scores = new Float32Array(cache.length);
  for (let h=0; h<q.length/dim; h++) {
    const base = Math.floor(h/group)*dim;
    let max = -Infinity;
    for (let t=0; t<cache.length; t++) {
      const k = cache[t].k;
      let dot = 0;
      for(let j=0; j<dim; j++) dot += q[h*dim+j]*k[base+j];
      scores[t] = dot/Math.sqrt(dim);
      max = Math.max(max,scores[t]);
    }
    let sum = 0;
    for(let t=0; t<scores.length; t++) sum += scores[t] = Math.exp(scores[t]-max);
    for(let t=0; t<scores.length; t++) {
      const v = cache[t].v, p = scores[t]/sum;
      for(let j=0; j<dim; j++) out[h*dim+j] += p*v[base+j];
    }
  }
  return out;
}

async function load(env) {
  const {width,hidden,kv,theta,epsilon,biased,rows,depth} = env.MODEL;
  const obj = await env.WEIGHTS.get((env.PREFIX || '')+env.SHARD);
  if (!obj || obj.size > 50_000_000) throw Error('Invalid shard '+env.SHARD);
  const {memory, project} = new WebAssembly.Instance(kernel).exports;
  const input = 2**21, output = input+hidden*4;
  let offset = output+rows*4;
  const end = offset+obj.size;
  memory.grow(Math.ceil(end/65536)-memory.buffer.byteLength/65536);
  const bytes = new Uint8Array(memory.buffer);
  let cursor = offset;
  for await (const chunk of obj.body) {
    bytes.set(chunk,cursor);
    cursor += chunk.length;
  }
  function vector(size=width) {
    const w = new Float32Array(memory.buffer,offset,size);
    offset += size*4;
    return w;
  }
  function matrix(rows,cols=width,biased=false) {
    const scale = offset, weights = scale+rows*4;
    offset = weights+rows*cols;
    const bias = biased ? vector(rows) : null;
    return x => {
      new Float32Array(memory.buffer,input,cols).set(x);
      project(weights,scale,input,output,rows,cols);
      const y = new Float32Array(memory.buffer,output,rows).slice();
      if(bias) for(let i=0;i<rows;i++) y[i]+=bias[i];
      return y;
    };
  }
  let model;
  if (env.SHARD.startsWith('head')) {
    const final = vector();
    const scales = new Float32Array(memory.buffer,offset,rows);
    const table = new Int8Array(memory.buffer,offset+rows*4,rows*width);
    const logits = matrix(rows);
    model = {
      embed: id => Float32Array.from(table.subarray(id*width,(id+1)*width), v => v*scales[id]),
      next(x) {
        const y = logits(norm(x,final,epsilon));
        let best = 0;
        for(let i=1; i<y.length; i++) if(y[i]>y[best]) best=i;
        if(!Number.isFinite(y[best])) throw Error('Invalid logits');
        return {id:best,score:y[best]};
      }
    };
  } else {
    const {layers}=env.MODEL, dim=64;
    const length=Math.min(depth,layers-Number(env.SHARD)*depth);
    model = Array.from({length}, () => {
      const pre=vector(), q=matrix(width,width,biased), k=matrix(kv,width,biased), v=matrix(kv,width,biased), o=matrix(width);
      const post=vector(), gate=matrix(hidden), up=matrix(hidden), down=matrix(width,hidden);
      return (x,pos,cache) => {
        if(cache.length!==pos) throw Error('Lost KV cache; restart generation');
        const a = norm(x,pre,epsilon);
        cache.push({k:rotate(k(a),pos,theta,dim),v:v(a)});
        const residual = o(attention(rotate(q(a),pos,theta,dim),cache,dim));
        for(let i=0;i<width;i++) x[i]+=residual[i];
        const b=norm(x,post,epsilon), g=gate(b), u=up(b);
        for(let i=0;i<hidden;i++) u[i]*=g[i]/(1+Math.exp(-g[i]));
        const delta=down(u);
        for(let i=0;i<width;i++) x[i]+=delta[i];
      };
    });
  }
  if(cursor!==end || offset!==end) throw Error('Shard length mismatch');
  return model;
}

export class Stage extends DurableObject {
  async #ready() {
    if(this.model) return;
    await this.ctx.blockConcurrencyWhile(async()=>{
      this.model ??= await load(this.env);
      if(Array.isArray(this.model)) this.ctx.storage.sql.exec(`CREATE TABLE IF NOT EXISTS blocks(
        session TEXT, start INTEGER, data BLOB, updated INTEGER, PRIMARY KEY(session,start))`);
    });
  }
  async embed(ids) {
    await this.#ready();
    return ids.map(this.model.embed);
  }
  async next(x) {
    await this.#ready();
    return this.model.next(x);
  }
  #restore(session,pos) {
    const {kv}=this.env.MODEL;
    const layers=Array.from({length:this.model.length},()=>[]);
    if(!pos) return layers;
    const rows=this.ctx.storage.sql.exec('SELECT start,data,updated FROM blocks WHERE session=? ORDER BY start',session);
    let updated=0;
    for(const row of rows){
      if(row.start!==layers[0].length) throw Error('Lost KV cache; restart generation');
      updated=row.updated;
      const values=new Float32Array(row.data);
      for(let i=0;i<values.length;) for(const layer of layers){
        layer.push({k:values.subarray(i,i+kv),v:values.subarray(i+kv,i+2*kv)});
        i+=2*kv;
      }
    }
    if(layers[0].length!==pos || updated+TTL<=Date.now()) throw Error('Lost KV cache; restart generation');
    return layers;
  }
  async forward(batch,pos,session) {
    await this.#ready();
    const {kv}=this.env.MODEL;
    const depth=this.model.length;
    const now=Date.now();
    const hot=this.hot;
    const layers=pos && hot?.session===session && hot.updated+TTL>now && hot.layers[0].length===pos
      ? hot.layers : this.#restore(session,pos);
    this.hot=null;
    this.model.forEach((layer,l)=>batch.forEach((x,i)=>layer(x,pos+i,layers[l])));
    const sql=this.ctx.storage.sql;
    if(!pos) sql.exec('DELETE FROM blocks WHERE session=?',session);
    // Append only new K/V pairs, in token-major order.
    for(let start=pos;start<pos+batch.length;start+=64){
      const end=Math.min(start+64,pos+batch.length);
      const data=new Float32Array((end-start)*depth*2*kv);
      let i=0;
      for(let p=start;p<end;p++) for(const layer of layers){
        data.set(layer[p].k,i); data.set(layer[p].v,i+kv); i+=2*kv;
      }
      sql.exec('INSERT INTO blocks VALUES(?,?,?,?)',session,start,data.buffer,now);
    }
    this.hot={session,layers,updated:now};
    if(!pos && !this.scheduled){
      await this.ctx.storage.setAlarm(now+TTL);
      this.scheduled=true;
    }
    return batch;
  }
  async alarm(){
    const sql=this.ctx.storage.sql;
    const cutoff=Date.now()-TTL;
    sql.exec('DELETE FROM blocks WHERE session IN (SELECT session FROM blocks GROUP BY session HAVING MAX(updated)<=?)',cutoff);
    if(this.hot?.updated<=cutoff) this.hot=null;
    this.scheduled=sql.exec('SELECT 1 FROM blocks LIMIT 1').toArray().length>0;
    if(this.scheduled) await this.ctx.storage.setAlarm(Date.now()+TTL);
  }
}

const TTL=15*60*1000;

export default {fetch(){return new Response(null,{status:404});}};
