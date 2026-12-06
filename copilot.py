"""Read-only retention copilot. Recommendations are drafts, never approved offers."""
import argparse,json
from pathlib import Path
import pandas as pd
from llm_client import LLMClient
from part_d import PolicyAssistant, main as evaluate_policy
OUT=Path('outputs')

def priority():
    s=pd.read_csv(OUT/'subscriber_scores.csv').merge(pd.read_csv('data/clean/subscribers.csv')[['subscriber_id','monthly_recharge_inr','city','plan_id']],on='subscriber_id',validate='one_to_one').merge(pd.read_csv(OUT/'subscriber_segments.csv'),on='subscriber_id',validate='one_to_one')
    s['estimated_monthly_revenue_at_risk']=s.churn_probability*s.monthly_recharge_inr
    s=s.sort_values(['estimated_monthly_revenue_at_risk','subscriber_id'],ascending=[False,True]); s.to_csv(OUT/'retention_priority.csv',index=False); return s

def brief(row,client):
    context='[retention_offers_policy.txt] '+Path('data/policies/retention_offers_policy.txt').read_text()
    facts='\n'.join(f'{key}: {row[key]}' for key in ['subscriber_id','risk_band','tenure_months','failed_recharges_6m'])
    answer=json.loads(client.complete([{'role':'system','content':'RETENTION BRIEF. Use only provided facts and policy context. Return JSON.'},{'role':'user','content':facts+'\nPOLICY CONTEXT:\n'+context}]))
    if answer.get('subscriber_id')!=row['subscriber_id'] or answer.get('risk_band')!=row['risk_band'] or answer.get('policy_source')!='retention_offers_policy.txt': raise ValueError('Invalid retention brief')
    answer['approval_status']='pending human review'; answer['eligibility_checks']='Check recent offers (180 days), existing offers/coupons, and retention desk approval. Closure history is not used by this model.'
    answer['churn_probability']=float(row['churn_probability']); answer['estimated_monthly_revenue_at_risk']=float(row['estimated_monthly_revenue_at_risk']); return answer

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--subscriber'); parser.add_argument('--question'); args=parser.parse_args()
    if args.question:
        print(json.dumps(PolicyAssistant().ask(args.question),indent=2)); return
    if args.subscriber:
        rows=priority(); row=rows[rows.subscriber_id==args.subscriber]; print(json.dumps(brief(row.iloc[0],LLMClient()),indent=2) if len(row) else {'error':'Unknown subscriber'}); return
    evaluate_policy(); rows=priority(); client=LLMClient(); high=rows[rows.risk_band=='High']; selected=high.head(10)
    with (OUT/'retention_briefs.jsonl').open('w') as f:
        for _,row in selected.iterrows(): f.write(json.dumps(brief(row,client))+'\n')
    print(f'Ranked {len(rows)} subscribers; generated {len(selected)} review-only briefs.')
if __name__=='__main__':main()
