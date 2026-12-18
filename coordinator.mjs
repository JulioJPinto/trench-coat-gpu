export default {
  async fetch(req, env) {
    const encoder = new TextEncoder();
    const auth = encoder.encode(req.headers.get('authorization') || '');
    const expected = encoder.encode(`Bearer ${env.INFERENCE_KEY}`);
    if (!env.INFERENCE_KEY || auth.length!==expected.length || !crypto.subtle.timingSafeEqual(auth,expected)) return new Response(null,{status:401});
    if (req.method!=='POST'||new URL(req.url).pathname!=='/step') return new Response(null,{status:404});
    if (!req.body) return new Response('Missing input',{status:400});
    // Remote service bindings can stream the body without Content-Length.
    const body = new Uint8Array(4096);
    let size = 0;
    for await (const chunk of req.body) {
      if (size + chunk.byteLength > body.length) return new Response('Step exceeds 4096 bytes',{status:413});
      body.set(chunk,size);
      size += chunk.byteLength;
    }
    const {ids,pos,session} = await new Response(body.subarray(0,size)).json().catch(()=>null) ?? {};
    const {rows,heads:count} = env.MODEL;
    if (typeof session!=='string' || !/^[a-f0-9-]{36}$/.test(session) || !Array.isArray(ids) || !ids.length || !Number.isInteger(pos) || pos<0 || pos+ids.length>512 ||
        !ids.every(i=>Number.isInteger(i) && i>=0 && i<rows*count)) return new Response('Invalid input',{status:400});
    const heads = Array.from({length:count},(_,i)=>env['Shead'+(count>1?i:'')].getByName('local'));
    let batch = new Array(ids.length);
    await Promise.all(heads.map(async (head,h)=>{
      const indices = ids.map((_,i)=>i).filter(i=>Math.floor(ids[i]/rows)===h);
      if(!indices.length) return;
      const vectors = await head.embed(indices.map(i=>ids[i]%rows));
      indices.forEach((idx,i)=>batch[idx]=vectors[i]);
    }));
    try {
      const stages=Math.ceil(env.MODEL.layers/env.MODEL.depth);
      for(let s=0;s<stages;s++) batch = await env[`S${s}`].getByName('local').forward(batch,pos,session);
    } catch (error) {
      if (pos>0 && ['Session interrupted; restart generation','Lost KV cache; restart generation'].includes(error.message)) {
        return new Response('Rebuild KV cache',{status:409});
      }
      throw error;
    }
    const candidates = await Promise.all(heads.map(head=>head.next(batch.at(-1))));
    const best = candidates.reduce((b,c,i)=>c.score>candidates[b].score?i:b,0);
    return Response.json(best*rows+candidates[best].id);
  }
};
