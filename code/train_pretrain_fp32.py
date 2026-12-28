# -*- coding: utf-8 -*-
"""MINIMO 287M 继续预训练：全参数 FP32 主权重 + BF16 autocast + AdamW；从原始预训练基座开始。
数据：corpus_v3/clean/tokens_*.bin (uint16)，按类别配额拼接；每类末尾 3% 作为验证，不用 P2/P5 SFT 权重。
"""
import argparse, json, math, os, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(r"E:\Trinity\modellab_v2"); sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from model_v2 import ModelConfig, TrinityLM, count_parameters
BASE = ROOT/"checkpoints/p4_v1_287m_28m/V1_287M_28M_fp32_resume_step6899.pt"
CATS = ["modern_literature","dialogue","prose","encyclopedia","logic_causal","news"]

def lr_at(i, lr, warmup, total, min_ratio=0.1):
    if i < warmup: return lr*(i+1)/max(1,warmup)
    prog = min(1.0, (i-warmup)/max(1,total-warmup))
    return lr*(min_ratio+(1-min_ratio)*0.5*(1+math.cos(math.pi*prog)))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"data/corpus_v3/clean")
    ap.add_argument("--init-from", default=str(BASE))
    ap.add_argument("--tokens", type=int, default=100_000_000)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-tokens", default="10000000,30000000,100000000")
    ap.add_argument("--out", default="pretrain_v3_100m")
    ap.add_argument("--out-root", default=r"data/runs/corpus_v3")
    ap.add_argument("--project", default="MINIMO 287M 继续预训练 · corpus_v3 · FP32全参")
    ap.add_argument("--val-ratio", type=float, default=0.03)
    ap.add_argument("--resume", default="", help="完整断点 full_resume_latest.pt；恢复模型/优化器/step/RNG")
    ap.add_argument("--save-full-every", type=int, default=200, help="每 N 步保存完整断点 full_resume_latest.pt")
    ap.add_argument("--order-plan", default="", help="可选 JSON：指定某些 bin 的 chunk 在训练顺序中的位置（如龙族开局/中间/结尾）")
    args=ap.parse_args(); dev=torch.device("cuda"); torch.manual_seed(args.seed); np.random.seed(args.seed)
    data_dir=Path(args.data_dir); arrs=[]; vals=[]; meta={}; offsets={}
    for c in CATS:
        p=data_dir/f"tokens_{c}.bin"
        if not p.exists(): continue
        a=np.fromfile(p,dtype=np.uint16); n=len(a); k=max(1,int(n*args.val_ratio))
        offsets[c]=sum(len(x) for x in arrs)
        arrs.append(a[:-k]); vals.append(a[-k:]); meta[c]={"tokens":int(n),"train":int(n-k),"val":int(k)}
    if not arrs:
        for p in sorted(data_dir.glob("tokens*.bin")):
            a=np.fromfile(p,dtype=np.uint16); n=len(a); k=max(1,int(n*args.val_ratio))
            offsets[p.stem]=sum(len(x) for x in arrs)
            arrs.append(a[:-k]); vals.append(a[-k:]); meta[p.stem]={"tokens":int(n),"train":int(n-k),"val":int(k)}
    train=np.concatenate(arrs); val=np.concatenate(vals)
    target=min(args.tokens,len(train)); steps=math.ceil(target/(args.batch*args.accum*args.seq))
    # 确定性数据顺序 + 游标：分层/洗牌后的 chunk 索引序列，完整断点保存 order/cursor/epoch
    chunk_starts=np.arange(0, max(1,len(train)-(args.seq+1)), args.seq, dtype=np.int64)
    _order_plan = None
    if args.order_plan:
        _order_plan = json.loads(Path(args.order_plan).read_text(encoding="utf-8"))
        if isinstance(_order_plan, dict): _order_plan = _order_plan.get("bins", [])
    def _base_order(ep): return np.random.default_rng(args.seed + ep).permutation(len(chunk_starts)).astype(np.int64)
    def _planned_order(ep, base):
        total=len(chunk_starts); final=np.full(total,-1,dtype=np.int64); occ=np.zeros(total,dtype=bool)
        forced_mask=np.zeros(total,dtype=bool); groups=[]
        for gi,item in enumerate(_order_plan):
            stem=item.get("bin",""); key=stem if stem in offsets else None
            if key is None:
                for k in offsets:
                    if k==stem or k.endswith(stem): key=k; break
            if key is None: raise KeyError(f"order-plan bin not found: {stem}; available={list(offsets)}")
            off=offsets[key]; tlen=meta[key]["train"]
            c0=(int(off)+args.seq-1)//args.seq; c1=min(total-1,(int(off)+int(tlen)-1)//args.seq)
            ch=np.arange(c0,c1+1,dtype=np.int64); ch=ch[~forced_mask[ch]]; forced_mask[ch]=True
            r=np.random.default_rng(args.seed+ep+1000+gi); ch=ch[r.permutation(len(ch))]
            groups.append((item.get("at","start"),ch))
        for at,ch in groups:
            if len(ch)==0: continue
            if at=="start": pos=0
            elif at=="end": pos=total-len(ch)
            else: pos=int(round(float(at)*total - len(ch)/2.0))
            pos=max(0,min(total-len(ch),pos))
            while occ[pos:pos+len(ch)].any():
                pos+=max(1,len(ch)//2)
                if pos+len(ch)>total: pos=0
                if occ.all(): raise RuntimeError("order-plan: no space")
            final[pos:pos+len(ch)]=ch; occ[pos:pos+len(ch)]=True
            print(f"ORDER_PLAN place bin={at} n_chunks={len(ch)} at_pos={pos}/{total} ({100*pos/max(1,total):.2f}%)",flush=True)
        other=base[~forced_mask[base]]; it=iter(other)
        for i in range(total):
            if final[i]<0: final[i]=int(next(it))
        return final
    def make_order(ep):
        base=_base_order(ep)
        return _planned_order(ep, base) if _order_plan else base
    print("DATA",json.dumps(meta),"train_tokens",len(train),"val_tokens",len(val),"target_train",target,"steps",steps,flush=True)
    ck=torch.load(args.init_from,map_location="cpu",weights_only=False); cfg=ModelConfig(**ck["cfg"]); cfg.max_seq_len=max(cfg.max_seq_len,args.seq)
    model=TrinityLM(cfg).to(dev,dtype=torch.float32); model.load_state_dict(ck["model_fp32"],strict=True); model.train(); params=count_parameters(model)["total"]
    if hasattr(model,"grad_checkpointing"): model.grad_checkpointing=True
    named=list(model.named_parameters()); decay=[p for nm,p in named if p.ndim>=2 and "embed" not in nm]; nod=[p for nm,p in named if not (p.ndim>=2 and "embed" not in nm)]
    opt=torch.optim.AdamW([{"params":decay,"weight_decay":0.1},{"params":nod,"weight_decay":0.0}],lr=args.lr,betas=(0.9,0.95),eps=1e-8,foreach=False)
    out=Path(args.out_root)/args.out; out.mkdir(parents=True,exist_ok=True); status_path=out/"status.json"; log_path=out/"train.log"
    st={"state":"training","phase":"training","project":args.project,"step":0,"total_steps":steps,"size":"300M","params":params,"tokens_seen":0,"tokens_target":target,"val_tokens":len(val),"loss":None,"val_loss":None,"started_at":time.time(),"updated_at":time.time(),"pid":os.getpid(),"out":args.out,"mode":"full_param_fp32_master_bf16_adamw","data":meta}
    def save_status():
        st["updated_at"]=time.time()
        try:
            st["cuda_alloc_mb"]=round(torch.cuda.memory_allocated()/1024**2,1)
            st["cuda_reserved_mb"]=round(torch.cuda.memory_reserved()/1024**2,1)
            st["cuda_max_alloc_mb"]=round(torch.cuda.max_memory_allocated()/1024**2,1)
        except Exception: pass
        txt=json.dumps(st,ensure_ascii=False); status_path.write_text(txt,encoding="utf-8")
        try: (ROOT/"checkpoints"/"_live_sft").mkdir(parents=True,exist_ok=True); (ROOT/"checkpoints"/"_live_sft"/"status.json").write_text(txt,encoding="utf-8")
        except Exception: pass
    def log(s):
        line=f"[{time.strftime('%H:%M:%S')}] {s}"; print(line,flush=True)
        with log_path.open("a",encoding="utf-8") as f: f.write(line+"\n")
    def save(tag):
        fpf=out/f"{tag}_fp32.pt"; tmp=fpf.with_suffix(".tmp")
        torch.save({"model_fp32":{k:v.detach().float().cpu() for k,v in model.state_dict().items()},"cfg":cfg.to_dict(),"step":st["step"],"tokens_seen":st["tokens_seen"],"val_loss":st.get("val_loss"),"tag":args.out},tmp); os.replace(tmp,fpf)
        bf=out/f"{tag}_bf16.pt"; tmp=bf.with_suffix(".tmp")
        torch.save({"model":{k:v.detach().to(torch.bfloat16).cpu() for k,v in model.state_dict().items()},"cfg":cfg.to_dict(),"step":st["step"],"tokens_seen":st["tokens_seen"],"val_loss":st.get("val_loss"),"tag":args.out},tmp); os.replace(tmp,bf)
    def save_full(tag="latest"):
        ckpt={"model_fp32":{k:v.detach().float().cpu() for k,v in model.state_dict().items()},"optimizer":opt.state_dict(),"cfg":cfg.to_dict(),"step":int(st["step"]),"tokens_seen":st["tokens_seen"],"train_time":train_time,"np_rng":np.random.get_state(),"torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],"tag":args.out,"started_at":st.get("started_at"),"order":order.tolist() if order is not None else None,"cursor":int(cursor),"data_epoch":int(data_epoch),"data_chunks":int(len(chunk_starts)),"data_seed":int(args.seed),"lr":float(opt.param_groups[0]["lr"]),"lr_schedule":{"lr":args.lr,"warmup":args.warmup,"min_lr_ratio":args.min_lr_ratio,"total_steps":steps}}
        latest=out/"full_resume_latest.pt"
        if tag=="last":
            fp=out/"full_resume_last.pt"; tmp=out/"full_resume_last.tmp"; torch.save(ckpt,tmp); os.replace(tmp,fp)
            try:
                ltmp=out/"full_resume_latest.tmp"; shutil.copyfile(fp,ltmp); os.replace(ltmp,latest)
            except Exception as e: log(f"[full_resume] latest copy failed {e}")
            log(f"[full_resume] step={st['step']} tokens_seen={st['tokens_seen']} saved last (kept last + latest copy)")
        else:
            tmp=out/"full_resume_latest.tmp"; torch.save(ckpt,tmp)
            if latest.exists():
                try: os.replace(latest,out/"full_resume_prev.pt")
                except Exception: pass
            os.replace(tmp,latest)
            log(f"[full_resume] step={st['step']} tokens_seen={st['tokens_seen']} saved latest")
    def evaluate(n_batches=8):
        model.eval(); losses=[]; rng=np.random.default_rng(123)
        with torch.no_grad():
            for _ in range(n_batches):
                xs=[]; ys=[]
                for _b in range(args.batch):
                    pos=int(rng.integers(0,len(val)-args.seq-1)); t=val[pos:pos+args.seq+1]; xs.append(t[:-1].astype(np.int64)); ys.append(t[1:].astype(np.int64))
                xt=torch.tensor(np.stack(xs),device=dev); yt=torch.tensor(np.stack(ys),device=dev)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    _,loss=model(xt,targets=yt,loss_only=True,loss_normalizer=float(xt.numel()))
                losses.append(float(loss.item()))
        model.train(); return round(sum(losses)/len(losses),4)
    save_tokens=[int(x) for x in args.save_tokens.split(",") if x.strip()]
    toks_per_step=args.batch*args.accum*args.seq
    start_step=0; train_time=0.0
    data_epoch=0; cursor=0; order=None
    if args.resume:
        rck=torch.load(args.resume,map_location="cpu",weights_only=False)
        model.load_state_dict(rck["model_fp32"],strict=True)
        if rck.get("optimizer"): opt.load_state_dict(rck["optimizer"])
        start_step=int(rck.get("step",0)); train_time=float(rck.get("train_time",0.0))
        st["step"]=start_step; st["tokens_seen"]=int(rck.get("tokens_seen",0))
        # 兼容旧版断点：旧 save_full 把 0-based 循环变量 step 存进 ckpt["step"]（比已完成步数少 1）
        if st["tokens_seen"] > 0 and st["tokens_seen"] == (start_step + 1) * toks_per_step:
            start_step += 1; st["step"] = start_step
            log(f"[resume] legacy off-by-one step fixed -> {start_step}")
        data_epoch=int(rck.get("data_epoch",0)); cursor=int(rck.get("cursor",0))
        if rck.get("order") is not None and int(rck.get("data_chunks",0))==len(chunk_starts):
            order=np.asarray(rck["order"], dtype=np.int64)
        log(f"[resume] data_epoch={data_epoch} cursor={cursor} order_len={0 if order is None else len(order)}")
        if rck.get("started_at"): st["started_at"]=rck["started_at"]
        try:
            if rck.get("np_rng") is not None: np.random.set_state(rck["np_rng"])
            if rck.get("torch_rng") is not None: torch.set_rng_state(rck["torch_rng"])
            if rck.get("cuda_rng") and torch.cuda.is_available(): torch.cuda.set_rng_state_all(rck["cuda_rng"])
        except Exception as e: log(f"[resume] rng restore failed {e}")
        log(f"[resume] step={start_step} tokens_seen={st['tokens_seen']} from {args.resume}")
    save_tokens=[x for x in save_tokens if x>st["tokens_seen"]]
    next_save=save_tokens[0] if save_tokens else 10**30
    toks_per_step=args.batch*args.accum*args.seq
    log("start "+args.project + (f" resume_step={start_step}" if start_step else "")); save_status(); t0=time.time()
    if order is None: order = make_order(data_epoch)
    step = start_step
    for step in range(start_step, steps):
        if (out/"GRACEFUL_STOP.flag").exists():
            st["phase"]="saving"; save_status(); save_full("last")
            st["state"]="stopped"; st["phase"]="stopped"; st["stop_reason"]="graceful_flag"; save_status()
            log("[graceful] stop flag -> saved last & exit"); return
        lr=lr_at(step,args.lr,args.warmup,steps,args.min_lr_ratio)
        for g in opt.param_groups: g["lr"]=lr
        opt.zero_grad(set_to_none=True); torch.cuda.synchronize(); ts=time.perf_counter(); step_loss=0.0
        for _ in range(args.accum):
            xs=[]; ys=[]
            for _b in range(args.batch):
                if cursor >= len(order):
                    data_epoch += 1; order = make_order(data_epoch); cursor = 0
                pos = int(chunk_starts[int(order[cursor])]); cursor += 1
                t=train[pos:pos+args.seq+1]; xs.append(t[:-1].astype(np.int64)); ys.append(t[1:].astype(np.int64))
            xt=torch.tensor(np.stack(xs),device=dev); yt=torch.tensor(np.stack(ys),device=dev)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                _,loss=model(xt,targets=yt,loss_only=True,loss_normalizer=float(xt.numel()))
            (loss/args.accum).backward(); step_loss+=float(loss.item())/args.accum
        if not math.isfinite(step_loss): raise RuntimeError(f"nonfinite loss step {step}")
        gn=torch.nn.utils.clip_grad_norm_([p for _,p in named],1.0)
        if not torch.isfinite(gn): raise RuntimeError(f"nonfinite grad step {step}")
        opt.step(); torch.cuda.synchronize(); train_time+=time.perf_counter()-ts
        st["step"]=step+1; st["tokens_seen"]=(step+1)*toks_per_step; st["loss"]=round(step_loss,4); st["lr"]=lr
        if (step+1)%args.save_full_every==0:
            st["phase"]="saving"; save_full("latest"); st["phase"]="training"
        if (step+1)%args.log_every==0 or step+1==steps:
            save_status(); log(f"step {step+1}/{steps} loss={step_loss:.4f} lr={lr:.2e} tok_s={st['tokens_seen']/max(1e-6,train_time):.0f} t={train_time:.0f}s mem={torch.cuda.memory_allocated()/1024**2:.0f}MB")
        if (step+1)%args.eval_every==0:
            st["phase"]="eval"; save_status(); vl=evaluate(); st["val_loss"]=vl; st["phase"]="training"; save_status(); log(f"[eval] step {step+1} val_loss={vl}")
        if st["tokens_seen"]>=next_save or step+1==steps:
            save(f"step_{st['tokens_seen']}"); log(f"[save] tokens_seen={st['tokens_seen']}")
            save_tokens=[x for x in save_tokens if x>st["tokens_seen"]]
            if save_tokens: next_save=save_tokens[0]
    save("final"); save_full("last")
    st["state"]="done"; st["wall_s"]=round(time.time()-t0,1); save_status(); log("DONE "+json.dumps({k:st[k] for k in ("step","tokens_seen","loss","val_loss","wall_s","params","out")},ensure_ascii=False))
if __name__=="__main__": main()
