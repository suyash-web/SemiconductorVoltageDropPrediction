import torch
import argparse
from src.model import SmallUNet

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', default='outputs/model_ts.pt')
    parser.add_argument('--h', type=int, default=256)
    parser.add_argument('--w', type=int, default=256)
    parser.add_argument('--base', type=int, default=32, help='base channel count for SmallUNet to match checkpoint')
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    model = SmallUNet(in_ch=1, out_ch=1, base=args.base)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    example = torch.randn(1,1,args.h,args.w)
    traced = torch.jit.trace(model, example)
    traced.save(args.out)
    print('Saved TorchScript model to', args.out)

if __name__ == '__main__':
    main()
