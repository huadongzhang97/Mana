"""Human-readable reports retain failures and distinguish quality from speed."""
import csv
import json
from pathlib import Path


def render_run(folder):
    folder=Path(folder)
    result_path=folder/'result.json'
    result=json.loads(result_path.read_text(encoding='utf-8')) if result_path.exists() else {}
    supervisor=json.loads((folder/'supervisor.json').read_text(encoding='utf-8'))
    lines=['# Mana 实验报告','',f"状态：{supervisor['status']} / {result.get('status','no worker result')}",
           '', '预热不计入正式结果；缓存口径见 resolved.json。概率评测不计为生成速度。',
           '', '| 测试项 | 重复 | 状态 | 输入/输出 | TTFT ms | tok/s | 质量得分 / PPL |',
           '|---|---:|---|---|---:|---:|---:|']
    def fmt(v):return '—' if v is None else f'{v:.3f}'
    flattened=[]
    for row in result.get('rows',[]):
        if row['phase']!='measured':continue
        m=row.get('metrics',{})
        value=row.get('quality',{}).get('score',row.get('likelihood',{}).get('perplexity'))
        lines.append('| '+ ' | '.join([row['case_id'].replace('|','/'),str(row['repeat']),row['status'],
            str(m.get('input_tokens','—'))+'/'+str(m.get('output_tokens','—')),fmt(m.get('ttft_ms')),
            fmt(m.get('decode_tokens_per_second')),fmt(value)])+' |')
        flattened.append(dict(case_id=row['case_id'],category=row['category'],repeat=row['repeat'],status=row['status'],
            input_tokens=m.get('input_tokens'),output_tokens=m.get('output_tokens'),ttft_ms=m.get('ttft_ms'),
            decode_tok_s=m.get('decode_tokens_per_second'),decode_expert_read_bytes=m.get('expert_read_bytes'),
            reused_prompt_tokens=m.get('reused_prompt_tokens'),quality_score=row.get('quality',{}).get('score'),
            perplexity=row.get('likelihood',{}).get('perplexity'),error=row.get('error',row.get('reason'))))
    if flattened:
        with (folder/'measurements.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(flattened[0]));writer.writeheader();writer.writerows(flattened)
    fence=chr(96)*3
    lines+=['','质量汇总：','',fence+'json',json.dumps(result.get('quality',{}),ensure_ascii=False,indent=2),fence,
            '', '内置测试集是回归检查，不代表公开学术基准或完整模型能力评估。',
            '完整输出、思考文本、token IDs、原始指标和失败原因保存在 result.json。']
    (folder/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
