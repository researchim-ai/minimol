"""Measured multi-assay studio: python -m minimol.hub.panel."""
import argparse
import json
from pathlib import Path

from minimol.hub.core import cache_destination, write_json


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    fetch=sub.add_parser('fetch')
    fetch.add_argument('--out',required=True)
    build=sub.add_parser('build')
    build.add_argument('--archive',required=True)
    build.add_argument('--out',required=True)
    build.add_argument('--seed',type=int,default=11)
    train=sub.add_parser('train')
    train.add_argument('assembly')
    train.add_argument('--out',required=True)
    train.add_argument('--epochs',type=int,default=30)
    train.add_argument('--seconds',type=float,default=120)
    bench=sub.add_parser('benchmark')
    bench.add_argument('assembly')
    bench.add_argument('--predictor',required=True)
    bench.add_argument('--out',required=True)
    bench.add_argument('--budget',type=int,default=12)
    verify=sub.add_parser('verify-replay')
    verify.add_argument('run')
    predict=sub.add_parser('predict')
    predict.add_argument('run')
    predict.add_argument('--input',required=True)
    predict.add_argument('--out',required=True)
    args=p.parse_args(argv)
    try:
        if args.command=='fetch':
            from minimol.hub.panel_data import fetch
            result=fetch(args.out)
        elif args.command=='build':
            from minimol.hub.panel_data import build
            result=build(args.archive,args.out,seed=args.seed)
        elif args.command=='train':
            from minimol.hub.panel_model import train
            result=train(args.assembly,args.out,epochs=args.epochs,seconds=args.seconds)
        elif args.command=='benchmark':
            from minimol.hub.panel_benchmark import benchmark
            result=benchmark(args.assembly,args.predictor,args.out,budget=args.budget)
        elif args.command=='verify-replay':
            from minimol.hub.panel_benchmark import evaluate
            result=evaluate(args.run)
        else:
            from minimol.hub.core import read_json

            schema=read_json(Path(args.run)/'report.json').get('schema')
            if schema=='minimol_panel_calibration_v2':
                from minimol.hub.panel_calibration_v2 import predict
            elif schema=='minimol_panel_raw_ensemble_v1':
                from minimol.hub.panel_raw_ensemble import predict
            elif schema=='minimol_panel_group_calibration_v3':
                from minimol.hub.panel_group_runtime import predict
            elif schema=='minimol_panel_acquisition_v1':
                raise ValueError('panel actor selects measurements: use minimol.hub.panel_acquisition act with a public observation')
            else:
                from minimol.hub.panel_model import predict
            out=cache_destination(args.out,'artifacts')
            records=[json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
            result=predict(args.run,records)
            write_json(out,result)
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,KeyError,OSError) as error:
        p.exit(2,f'panel: {error}\n')


if __name__=='__main__':
    main()
