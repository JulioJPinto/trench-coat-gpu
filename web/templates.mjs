const wrap=(role,text)=>`<|im_start|>${role}\n${text}<|im_end|>\n`;
export const format={
  prefix:wrap('system','You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'),
  turn:message=>wrap('user',message)+'<|im_start|>assistant\n',
  history:(user,reply)=>wrap('user',user)+wrap('assistant',reply),
  files:['tokenizer-qwen.json','tokenizer-qwen-config.json'],
  stop:id=>id===151645||id===151643
};
