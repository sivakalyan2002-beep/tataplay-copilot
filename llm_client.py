"""Offline chat-completion client with bounded retries and usage tracking."""
import mock_llm
class LLMClient:
    def __init__(self):
        mock_llm.reset(); self.requests=0; self.retries=0; self.prompt_tokens=0; self.completion_tokens=0
    def complete(self, messages, max_tokens=300):
        for attempt in range(3):
            self.requests+=1
            response=mock_llm.post(mock_llm.URL,headers={'Authorization':'Bearer offline-demo','Content-Type':'application/json'},json={'model':'offline-mock','messages':messages,'temperature':0.0,'max_tokens':max_tokens},timeout=30)
            if response.status_code==429 and attempt<2:
                self.retries+=1; continue
            if response.status_code!=200: raise RuntimeError(f'HTTP {response.status_code}: {response.text}')
            result=response.json(); usage=result['usage']; self.prompt_tokens+=usage['prompt_tokens']; self.completion_tokens+=usage['completion_tokens']
            choice=result['choices'][0]
            if choice['finish_reason']!='stop': raise ValueError('Truncated completion')
            return choice['message']['content']
        raise RuntimeError('Retry limit exceeded')
    def stats(self): return {k:v for k,v in vars(self).items()}
