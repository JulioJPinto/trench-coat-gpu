export function keysFor({heads,layers,depth}) {
  return [...Array.from({length:heads},(_,i)=>heads===1?'head':`head${i}`),
    ...Array.from({length:Math.ceil(layers/depth)},(_,i)=>String(i))];
}
