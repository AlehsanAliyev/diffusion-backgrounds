import json
import time
from pathlib import Path
import torch
from classifier import REVISION, encode_labels, load_model


@torch.inference_mode()
def main():
    pipe = load_model("models/sd2-base-" + REVISION)
    _,emb = encode_labels(pipe, ["dog"])
    rows = []
    for n in [1,2,4,8,16,32,64]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            x = torch.zeros(n,4,64,64,device="cuda",dtype=torch.float16)
            t = torch.full((n,),500,device="cuda")
            text = emb.expand(n,-1,-1)
            assert pipe.unet(x,t,text).sample.isfinite().all()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(5):
                pipe.unet(x,t,text)
            torch.cuda.synchronize()
            sec = (time.perf_counter()-start)/5
            rows.append(dict(batch=n,seconds=sec,samples_sec=n/sec,
                             peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        except torch.cuda.OutOfMemoryError:
            print("out of memory",n)
            break
        if rows[-1]["peak_allocated_bytes"] > 10*2**30:
            break
    with Path("results/benchmark.json").open("x",encoding="utf-8") as file:
        file.write(json.dumps({"rows": rows},indent=2))

if __name__ == "__main__":
    main()
