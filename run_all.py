"""Run the pipeline in the current Python environment."""
from pathlib import Path
import subprocess,sys,shutil,json
import pandas as pd
out=Path('outputs'); out.mkdir(exist_ok=True)
for script,log in [('generate_data.py','generate_data_log.txt'),('part_a.py','data_audit.txt'),('run_sql.py','sql_results.txt'),('part_b.py','part_b_results.txt'),('part_c.py','part_c_log.txt'),('copilot.py','copilot_log.txt')]:
    print('Running',script,flush=True)
    with (out/log).open('w') as f: subprocess.run([sys.executable,script],stdout=f,stderr=subprocess.STDOUT,check=True)
for a,b in [('data_audit.txt','part_a_log.txt'),('part_b_results.txt','part_b_log.txt'),('subscriber_segments.csv','segments.csv'),('policy_eval_results.csv','rag_eval.csv')]: shutil.copyfile(out/a,out/b)
d=pd.read_csv(out/'ticket_results.csv'); d[['ticket_id','true_category','zero_shot','few_shot']].to_csv(out/'ticket_classification.csv',index=False)
with (out/'ticket_extractions.jsonl').open('w') as f:
    for r in d.itertuples(): f.write(json.dumps({'ticket_id':r.ticket_id,'extraction':json.loads(r.extracted_json) if isinstance(r.extracted_json,str) else None,'valid':bool(r.extraction_valid),'retry':int(r.retry),'error':None if pd.isna(r.error) else r.error})+'\n')
print('Pipeline finished. Check outputs/ for actual metrics and results.')
