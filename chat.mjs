export default {
  async fetch(request,env) {
    const url=new URL(request.url);
    if(url.pathname!=='/api/qwen' || request.method!=='POST') return new Response(null,{status:404});
    // This header only signals authentication when Cloudflare Access protects the entire route.
    if(!request.headers.get('Cf-Access-Jwt-Assertion') || request.headers.get('Origin')!==url.origin || !env.INFERENCE_KEY)
      return new Response(null,{status:403});
    const response=await env.qwen.fetch('https://gateway/step',{
      method:'POST',body:request.body,headers:{authorization:`Bearer ${env.INFERENCE_KEY}`}
    });
    if(!response.ok) return new Response(null,{status:response.status});
    return Response.json(await response.json(),{headers:{'cache-control':'no-store'}});
  }
};
