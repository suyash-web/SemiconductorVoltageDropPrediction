import time
import argparse
import torch

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='outputs/model_ts.pt')
    parser.add_argument('--runs', type=int, default=100)
    parser.add_argument('--h', type=int, default=256)
    parser.add_argument('--w', type=int, default=256)
    args = parser.parse_args()

    m = torch.jit.load(args.model)
    m.eval()
    x = torch.randn(1,1,args.h,args.w)
    # warmup
    for _ in range(10):
        _ = m(x)
    t0 = time.time()
    for _ in range(args.runs):
        _ = m(x)
    t = (time.time() - t0)/args.runs
    print(f'Average latency: {t*1000:.3f} ms over {args.runs} runs')

if __name__ == '__main__':
    main()
