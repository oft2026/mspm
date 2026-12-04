"""Inspect immutable objects and preview the effect of an EAM replacement."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from mspm.artifacts import ArtifactStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',default='artifacts')
    parser.add_argument('command',choices=['list','inspect','impact','promote','refresh-plan'])
    parser.add_argument('--id')
    parser.add_argument('--kind')
    parser.add_argument('--eam')
    parser.add_argument('--candidate')
    parser.add_argument('--active',action='store_true')
    args = parser.parse_args()
    store = ArtifactStore(args.root)
    if args.command == 'list':
        result = store.list(args.kind,args.active)
    elif args.command == 'inspect':
        if not args.id:
            parser.error('inspect requires --id')
        result = dict(store.get(args.id),stale_reasons=store.stale_reasons(args.id))
    elif args.command == 'promote':
        if not args.id:
            parser.error('promote requires --id')
        store.promote(args.id)
        result = {'promoted':args.id}
    else:
        if not args.eam:
            parser.error('impact/refresh-plan require --eam')
        result = store.impact(args.eam,args.candidate)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
