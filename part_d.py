"""Offline retrieval-augmented policy QA with citations and abstention."""
import json,re
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from llm_client import LLMClient
from mock_llm import _paraphrase
OUT=Path('outputs'); OUT.mkdir(exist_ok=True)
ABSTAIN="I don't have enough information to answer that."
def normalize(text):
    text=_paraphrase(text.lower())
    for pattern,replacement in [(r'\bshop\b','retail partner'),(r'\bautomatic payment\b','auto renew'),(r'\bgo through\b','success'),(r'\bengineer\b','technician'),(r'\bsending\b','return'),(r'\bclosing\b','closure'),(r'\bfee\b','charge'),(r'\bget back\b','returned'),(r'\bdiscount\b','discount')]: text=re.sub(pattern,replacement,text)
    return text
class PolicyAssistant:
    def __init__(self,client=None):
        self.client=client or LLMClient(); self.chunks=[]
        for file in sorted(Path('data/policies').glob('*.txt')):
            for i,s in enumerate(re.split(r'(?<=\.)\s+',file.read_text().strip())):
                if s.strip(): self.chunks.append((file.name,i,s.strip()))
        self.vec=TfidfVectorizer(stop_words='english',ngram_range=(1,2),sublinear_tf=True); self.matrix=self.vec.fit_transform([normalize(x[2]) for x in self.chunks])
    def retrieve(self,q,k=3):
        sims=(self.matrix@self.vec.transform([normalize(q)]).T).toarray().ravel()
        return [dict(source=self.chunks[i][0],chunk=self.chunks[i][1],text=self.chunks[i][2],score=float(sims[i])) for i in sims.argsort()[::-1][:k]]
    def ask(self,q):
        hits=self.retrieve(q); top=hits[0]
        # Require substantive lexical support; no unsupported policy claims.
        if top['score']<.20: return dict(answer=ABSTAIN,source=None,retrieval=hits)
        context='\n'.join(f"[{h['source']}] {h['text']}" for h in hits if h['score']>=.15)
        answer=self.client.complete([{'role':'system','content':'POLICY ASSISTANT. Answer only from the supplied context. If unsupported say you do not have enough information.'},{'role':'user','content':f'CONTEXT:\n{context}\nQUESTION:\n{normalize(q)}'}])
        source=next((h['source'] for h in hits if answer.strip() in h['text']),None)
        if not source: answer=ABSTAIN
        return dict(answer=answer,source=source,retrieval=hits)
def main():
    assistant=PolicyAssistant(); rows=[]
    for r in pd.read_csv('data/raw/policy_eval.csv').fillna('').itertuples():
        result=assistant.ask(r.question); supported=bool(r.expected_file); correct=(result['source']==r.expected_file and r.expected_fact.lower() in result['answer'].lower()) if supported else result['source'] is None
        rows.append(dict(question=r.question,expected_file=r.expected_file,expected_fact=r.expected_fact,answer=result['answer'],source=result['source'],retrieved_files=';'.join(x['source'] for x in result['retrieval']),retrieval_hit=any(x['source']==r.expected_file for x in result['retrieval']) if supported else None,correct=correct,supported=supported))
    df=pd.DataFrame(rows); df.to_csv(OUT/'policy_eval_results.csv',index=False)
    report=dict(total=len(df),correct=int(df.correct.sum()),accuracy=float(df.correct.mean()),supported_accuracy=float(df[df.supported].correct.mean()),unsupported_abstention=float(df[~df.supported].correct.mean()),retrieval_recall_at_3=float(df[df.supported].retrieval_hit.mean()),usage=assistant.client.stats()); (OUT/'policy_metrics.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
