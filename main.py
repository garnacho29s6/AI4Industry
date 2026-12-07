"""One question at a time. stdout contains answers only (or JSON trace when requested)."""
import argparse,json,sys
from pathlib import Path
from contextlib import redirect_stdout
from ai4industry import AI4Industry
from ai4industry.engine import InvalidAnswer

def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--question',type=Path,help='JSON object');g.add_argument('--stdin',action='store_true',help='One JSON object per line, model stays loaded');p.add_argument('--trace',action='store_true');p.add_argument('--models-dir',type=Path);p.add_argument('--indexes-dir',type=Path);p.add_argument('--encoder-device',choices=['cuda','cpu']);a=p.parse_args()
    # Send model loading/progress messages to stderr, not judge output.
    with redirect_stdout(sys.stderr):ai=AI4Industry(models_dir=a.models_dir,indexes_dir=a.indexes_dir,encoder_device=a.encoder_device)
    print(f'Ready in {ai.startup_seconds:.2f}s on {ai.gpu}',file=sys.stderr,flush=True)
    source=[a.question.read_text(encoding='utf8')] if a.question else sys.stdin
    for line in source:
        if not line.strip():continue
        try:
            q=json.loads(line)
            with redirect_stdout(sys.stderr):r=ai.predict_with_trace(q)
            if a.trace:print(json.dumps(r,ensure_ascii=False),flush=True)
            elif r['valid']:print(r['answer'],flush=True)
            else:print(json.dumps({'error':'invalid_output','raw':r['raw']},ensure_ascii=False),file=sys.stderr);return 2
        except Exception as e:
            print(f'Error: {e}',file=sys.stderr);return 1
    return 0
if __name__=='__main__':raise SystemExit(main())
