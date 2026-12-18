import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import {qwen} from './models.mjs';

if(process.argv.length!==2) throw Error('Usage: node pack.mjs (packs Qwen2.5-0.5B-Instruct)');
const file = readFileSync('qwen.safetensors');
assert.equal(createHash('sha256').update(file).digest('hex'),'fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe');
const start = 8 + Number(file.readBigUInt64LE());
const header = JSON.parse(file.toString('utf8', 8, start));
mkdirSync('shards', {recursive:true});

function tensor(name, kind='weight') {
  const {dtype, shape:[rows, cols], data_offsets:[offset, end]} = header[`model.${name}.${kind}`];
  assert.equal(dtype, 'BF16');
  const data = new Uint16Array(file.buffer, file.byteOffset + start + offset, (end-offset)/2);
  // Avoid materializing a JS array for the 136M-element Qwen embedding table.
  const bits = new Uint32Array(data.length);
  for(let i=0;i<data.length;i++) bits[i]=data[i]<<16;
  const floats = new Float32Array(bits.buffer);
  if (!cols) return Buffer.from(bits.buffer);
  const scales = new Float32Array(rows);
  const quant = new Int8Array(data.length);
  for (let r=0; r<rows; r++) {
    const base = r*cols;
    let max = 0;
    for(let i=base; i<base+cols; i++) max = Math.max(max, Math.abs(floats[i]));
    scales[r] = max/127 || 1;
    for(let i=base; i<base+cols; i++) quant[i] = Math.round(floats[i]/scales[r]);
  }
  return Buffer.concat([Buffer.from(scales.buffer), Buffer.from(quant.buffer)]);
}

const prefix = 'shards/qwen-';
const table = tensor('embed_tokens');
const {rows,width,heads,depth,layers} = qwen;
assert.equal(table.length,rows*heads*(width+4));
for(let h=0;h<heads;h++) {
  const start = rows*heads*4 + h*rows*width;
  writeFileSync(prefix+'head'+h, Buffer.concat([tensor('norm'),
    table.subarray(h*rows*4,(h+1)*rows*4),table.subarray(start,start+rows*width)]));
}
const names = ['input_layernorm','self_attn.q_proj','self_attn.k_proj','self_attn.v_proj',
  'self_attn.o_proj','post_attention_layernorm','mlp.gate_proj','mlp.up_proj','mlp.down_proj'];
for(let s=0; s*depth<layers; s++) {
  const parts = [];
  for(let i=depth*s; i<Math.min(layers,depth*(s+1)); i++) for(const name of names) {
    const path=`layers.${i}.${name}`;
    parts.push(tensor(path));
    if(/self_attn\.[qkv]_proj/.test(name)) parts.push(tensor(path,'bias'));
  }
  writeFileSync(prefix+s, Buffer.concat(parts));
}
