"""Bounded molecular studio: python -m minimol.hub.studio."""
import argparse
import json
from pathlib import Path

from minimol.hub.core import cache_destination, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    build = sub.add_parser('build')
    build.add_argument('--out',required=True)
    build.add_argument('--sources',nargs='+')
    build.add_argument('--recipe')
    build.add_argument('--seed',type=int,default=11)
    train = sub.add_parser('train')
    train.add_argument('assembly')
    train.add_argument('--out',required=True)
    train.add_argument('--seed',type=int,default=11)
    train.add_argument('--epochs',type=int,default=30)
    train.add_argument('--seconds-per-fit',type=float,default=60)
    policy = sub.add_parser('policy')
    policy.add_argument('assembly')
    policy.add_argument('--predictor',required=True)
    policy.add_argument('--out',required=True)
    policy.add_argument('--source',default='tdc.solubility_aqsoldb')
    policy.add_argument('--seed',type=int,default=11)
    policy.add_argument('--episodes',type=int,default=600)
    policy.add_argument('--seconds',type=float,default=60)
    predict = sub.add_parser('predict')
    predict.add_argument('run')
    predict.add_argument('--input',required=True)
    predict.add_argument('--out',required=True)
    evaluate = sub.add_parser('evaluate-policy')
    evaluate.add_argument('policy')
    evaluate.add_argument('--predictor',required=True)
    evaluate.add_argument('--bundle',required=True)
    evaluate.add_argument('--out',required=True)
    coverage = sub.add_parser('coverage')
    coverage.add_argument('assembly')
    coverage.add_argument('--out',required=True)
    args = parser.parse_args(argv)
    try:
        if args.command=='build':
            if args.recipe:
                if args.sources or args.seed!=11:
                    raise ValueError('recipe pins sources and seed; do not override build flags')
                from minimol.hub.studio_recipe import build_recipe
                result = build_recipe(args.recipe,args.out)
            else:
                from minimol.hub.studio_data import build
                result = build(args.out,source_ids=args.sources,seed=args.seed)
        elif args.command=='train':
            from minimol.hub.multitask import train
            result = train(args.assembly,args.out,seed=args.seed,epochs=args.epochs,seconds_per_fit=args.seconds_per_fit)
        elif args.command=='policy':
            from minimol.hub.acquisition import train
            result = train(args.assembly,args.predictor,args.out,source_id=args.source,seed=args.seed,episodes=args.episodes,seconds=args.seconds)
        elif args.command=='predict':
            from minimol.hub.multitask import predict
            out = cache_destination(args.out,'artifacts')
            records = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
            result = predict(args.run,records)
            write_json(out,result)
        elif args.command=='coverage':
            from minimol.hub.coverage import audit
            result = audit(args.assembly,args.out)
        else:
            from minimol.hub.acquisition import evaluate_bundle
            out = cache_destination(args.out,'artifacts')
            result = evaluate_bundle(args.policy,args.predictor,args.bundle)
            write_json(out,result)
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,KeyError,OSError) as error:
        parser.exit(2,f'studio: {error}\n')


if __name__=='__main__':
    main()
