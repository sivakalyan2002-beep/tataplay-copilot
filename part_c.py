"""Compare zero/few-shot classification and validate structured ticket extraction."""
import json,re
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
from llm_client import LLMClient
LABELS=['billing','signal','plan_change','cancellation']
OUT=Path('outputs'); OUT.mkdir(exist_ok=True)
def classify(client,text,examples=''):
    return client.complete([{'role':'system','content':'TICKET CLASSIFIER. Return only the label: '+', '.join(LABELS)+'\n'+examples},{'role':'user','content':text}]).strip()
def validate(raw):
    d=json.loads(raw)
    if not isinstance(d,dict) or set(d)!={'subscriber_id','category','urgency','wants_refund'}: raise ValueError('Invalid fields')
    if d['subscriber_id'] is not None and (not isinstance(d['subscriber_id'],str) or not re.fullmatch(r'TP\d{5}',d['subscriber_id'])): raise ValueError('Invalid subscriber_id')
    if d['category'] not in LABELS or type(d['urgency']) is not int or not 1<=d['urgency']<=5 or type(d['wants_refund']) is not bool: raise ValueError('Invalid category, urgency or refund flag')
    return d
def extract(client,text):
    messages=[{'role':'system','content':'TICKET EXTRACTOR. Return only JSON with subscriber_id (string or null), category (billing, signal, plan_change, cancellation), urgency (integer 1 to 5), wants_refund (boolean). Never invent missing ID.'},{'role':'user','content':text}]
    for attempt in range(2):
        try: return validate(client.complete(messages)),attempt,None
        except (ValueError,TypeError,RuntimeError) as exc:
            messages.append({'role':'user','content':'VALIDATION ERROR: '+str(exc)+'. Retry using valid JSON and the exact schema.'})
    return None,1,'Invalid after retry; human review required'
def main():
    tickets=pd.read_csv('data/raw/tickets.csv'); examples=pd.read_csv('data/raw/few_shot_examples.csv'); prompt='\n'.join(f'Ticket: {x.text}\nLabel: {x.label}' for x in examples.itertuples()); results=[]; client=LLMClient()
    for row in tickets.itertuples():
        zero=classify(client,row.text); few=classify(client,row.text,prompt); d,retry,error=extract(client,row.text)
        results.append(dict(ticket_id=row.ticket_id,true_category=row.true_category,zero_shot=zero,few_shot=few,extraction_valid=d is not None,retry=retry,error=error,extracted_json=json.dumps(d)))
    df=pd.DataFrame(results); df.to_csv(OUT/'ticket_results.csv',index=False)
    report={}
    for name in ['zero_shot','few_shot']:
        report[name]={'accuracy':accuracy_score(df.true_category,df[name]),'macro_f1':f1_score(df.true_category,df[name],average='macro'),'per_class':classification_report(df.true_category,df[name],output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(df.true_category,df[name],labels=LABELS).tolist(),'label_order':LABELS}
    report.update(extraction_valid_rate=float(df.extraction_valid.mean()),retry_count=int(df.retry.sum()),dead_letter_count=int((~df.extraction_valid).sum()),usage=client.stats())
    df[~df.extraction_valid].to_csv(OUT/'ticket_dead_letters.csv',index=False)
    (OUT/'ticket_metrics.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
