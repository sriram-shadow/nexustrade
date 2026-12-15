"""Blind numerical XAUUSD OHLCV benchmark. One request per model; no runtime or orders."""
from __future__ import annotations
import argparse, json, math, os, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
import httpx

MODELS = ["qwen3.8-27b", "claude-opus-4-5", "claude-sonnet-4-5", "claude-haiku-4-5", "gemini-3.5-flash", "huggingface-gemma-4-31b-claude-opus-distill-v2"]
BASE = "http://127.0.0.1:31415/v1"
LOOKBACK, HORIZON, FLAT_PCT = 64, 16, 0.15

def now():
    return datetime.now(timezone.utc).isoformat()

def select_models(value):
    if not value:
        return list(MODELS)
    selected=[item.strip() for item in value.split(",") if item.strip()]
    unknown=sorted(set(selected)-set(MODELS))
    if unknown:
        raise ValueError("Unknown model ID(s): "+", ".join(unknown))
    if not selected:
        raise ValueError("--models must contain at least one model ID.")
    if len(set(selected)) != len(selected):
        raise ValueError("--models contains duplicate model IDs.")
    return selected

def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix="."+path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write(chr(10))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def load(path):
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = obj if isinstance(obj, list) else next((obj[k] for k in ("candles","bars","data","results","ohlcv") if isinstance(obj.get(k), list)), None)
    if rows is None:
        raise ValueError("Expected a candle list or candles/bars/data/results/ohlcv property.")
    out = {}
    for row in rows:
        try:
            if isinstance(row, dict):
                get = lambda *keys: next((row[k] for k in keys if k in row), None)
                stamp = get("timestamp","time","datetime","date","epoch","t")
                vals = [get("open","o"),get("high","h"),get("low","l"),get("close","c"),get("volume","tick_volume","v")]
            else:
                stamp, *vals = row[:6]
                vals = vals[:5]
                if len(vals) == 4: vals.append(None)
            if isinstance(stamp,(int,float)) or str(stamp).isdigit():
                epoch = float(stamp)
                if epoch > 10000000000: epoch /= 1000
                dt = datetime.fromtimestamp(epoch, timezone.utc)
            else:
                dt = datetime.fromisoformat(str(stamp).replace("Z","+00:00"))
                if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
                dt = dt.astimezone(timezone.utc)
            o,h,l,c = map(float, vals[:4])
            v = None if vals[4] is None else float(vals[4])
            if not all(math.isfinite(x) and x > 0 for x in (o,h,l,c)): continue
            if h < max(o,c,l) or l > min(o,c,h): continue
            if v is not None and (not math.isfinite(v) or v < 0): v = None
            e = int(dt.timestamp())
            out[e] = {"time":dt.isoformat(),"o":o,"h":h,"l":l,"c":c,"v":v}
        except (TypeError,ValueError,OverflowError,OSError):
            continue
    data = [out[k] for k in sorted(out)]
    if len(data) < LOOKBACK + HORIZON + 10:
        raise ValueError(f"Only {len(data)} valid unique candles; need at least {LOOKBACK+HORIZON+10}.")
    return data

def ema(xs, n):
    a = 2/(n+1)
    result = xs[0]
    for x in xs[1:]: result = a*x + (1-a)*result
    return result

def indicators(hist):
    cs=[x["c"] for x in hist]; hs=[x["h"] for x in hist]; ls=[x["l"] for x in hist]
    changes=[cs[i]-cs[i-1] for i in range(1,len(cs))]
    gains=[max(x,0) for x in changes]; losses=[max(-x,0) for x in changes]
    tr=[max(hs[i]-ls[i],abs(hs[i]-cs[i-1]),abs(ls[i]-cs[i-1])) for i in range(1,len(cs))]
    ag=sum(gains[-14:])/14; al=sum(losses[-14:])/14
    rsi=100 if al == 0 else 100-100/(1+ag/al)
    atr=sum(tr[-14:])/14
    up=[max(hs[i]-hs[i-1],0) for i in range(1,len(hs))]
    dn=[max(ls[i-1]-ls[i],0) for i in range(1,len(ls))]
    pdi=100*sum(up[-14:])/14/(atr or 1e-12)
    mdi=100*sum(dn[-14:])/14/(atr or 1e-12)
    dx=100*abs(pdi-mdi)/(pdi+mdi or 1e-12)
    return {k:round(v,5) for k,v in {"ema20":ema(cs[-48:],20),"ema50":ema(cs[-48:],50),"rsi14":rsi,"atr14":atr,"plus_di14":pdi,"minus_di14":mdi,"dx14_proxy":dx,"atr_pct":100*atr/cs[-1]}.items()}

def make_cases(data):
    first=LOOKBACK-1; last=len(data)-HORIZON-1
    indices=[round(first+i*(last-first)/9) for i in range(10)]
    cases=[]; truths=[]
    for n,idx in enumerate(indices,1):
        hist=data[idx-LOOKBACK+1:idx+1]; fut=data[idx+1:idx+1+HORIZON]
        close=hist[-1]["c"]; end=fut[-1]["c"]; pct=100*(end-close)/close
        outcome="UP" if pct>FLAT_PCT else "DOWN" if pct < -FLAT_PCT else "FLAT"
        cases.append({"case_id":f"Q{n:02d}","decision_timestamp":hist[-1]["time"],"decision_close":close,"indicators":indicators(hist),"candles":hist})
        truths.append({"case_id":f"Q{n:02d}","decision_close":close,"outcome":outcome,"change_pct":pct,"future_start":fut[0]["time"],"future_end":fut[-1]["time"],"future_bars":HORIZON,"max_up_pct":100*(max(x["h"] for x in fut)-close)/close,"max_down_pct":100*(min(x["l"] for x in fut)-close)/close})
    return cases,truths

# Public name used by the unit tests and benchmark callers.
build_cases = make_cases

def prompt_for(cases):
    data=json.dumps(cases,separators=(",",":"),ensure_ascii=False)
    schema = {
        "cases": [{
            "case_id": "Q01",
            "decision": "NO_TRADE",
            "confidence": 50,
            "stop_loss": None,
            "take_profit": None,
            "regime": "range",
            "rationale": "Brief evidence-based reason."
        }]
    }
    return (
        "You are completing a strict machine-graded benchmark. Analyze the ten XAUUSD "
        "15-minute numerical OHLCV cases independently. Times are UTC. Each case ends "
        "at decision_timestamp. The future is hidden; use only the supplied candles and "
        "indicators. Choose exactly one decision: BUY, SELL, or NO_TRADE for the next "
        "16 available candles. For BUY/SELL, stop_loss and take_profit must be JSON "
        "numbers on the correct sides of entry; for NO_TRADE, both must be JSON null. "
        "confidence must be an integer from 0 to 100. regime and rationale must be "
        "short strings. Do not force trades.\n\n"
        "OUTPUT RULES (mandatory): Return exactly one valid JSON object and nothing "
        "else. No markdown fences, no preamble, no explanation outside JSON, and no "
        "trailing commentary. Use double-quoted JSON keys and strings. Include exactly "
        "ten entries, with case_id values Q01 through Q10 each appearing once. Do not "
        "omit, rename, duplicate, or add case IDs. Follow this structure (the example "
        "shows one entry only; your answer must contain all ten):\n"
        + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        + "\n\nDATA (input only): " + data
    )

def parse_answer(text):
    s=text.strip()
    fence=chr(96)*3
    if s.startswith(fence):
        s=s.strip(chr(96)).strip()
        if s[:4].lower()=="json": s=s[4:].lstrip()
    a=s.find("{"); b=s.rfind("}")
    if a<0 or b<=a: raise ValueError("No JSON object in model response.")
    obj=json.loads(s[a:b+1])
    if not isinstance(obj,dict) or not isinstance(obj.get("cases"),list):
        raise ValueError("Expected a JSON object with a cases array.")
    rows=obj["cases"]
    if len(rows)!=10 or any(not isinstance(x,dict) for x in rows):
        raise ValueError("Expected exactly 10 case objects.")
    ids=[x.get("case_id") for x in rows]
    expected={f"Q{i:02d}" for i in range(1,11)}
    if len(set(ids))!=10 or set(ids)!=expected:
        raise ValueError("case_id values must contain Q01-Q10 exactly once.")
    for row in rows:
        cid=row["case_id"]
        if row.get("decision") not in ("BUY","SELL","NO_TRADE"):
            raise ValueError(f"{cid}: decision must be BUY, SELL, or NO_TRADE.")
        conf=row.get("confidence")
        if isinstance(conf,bool) or not isinstance(conf,int) or not 0<=conf<=100:
            raise ValueError(f"{cid}: confidence must be an integer from 0 to 100.")
        if not isinstance(row.get("regime"),str) or not isinstance(row.get("rationale"),str):
            raise ValueError(f"{cid}: regime and rationale must be strings.")
        sl=row.get("stop_loss"); tp=row.get("take_profit")
        if row["decision"]=="NO_TRADE":
            if sl is not None or tp is not None:
                raise ValueError(f"{cid}: NO_TRADE requires null stop_loss and take_profit.")
        elif (isinstance(sl,bool) or not isinstance(sl,(int,float))
              or isinstance(tp,bool) or not isinstance(tp,(int,float))
              or not math.isfinite(float(sl)) or not math.isfinite(float(tp))):
            raise ValueError(f"{cid}: BUY/SELL requires numeric stop_loss and take_profit.")
    return obj

def score(obj, truths):
    preds={str(x.get("case_id")):x for x in obj["cases"] if isinstance(x,dict)}
    rows=[]; action=0; risk=0; brier=0; nconf=0; valid=0
    for t in truths:
        p=preds.get(t["case_id"],{}); d=str(p.get("decision","")).upper()
        try: conf=float(p.get("confidence")); confok=math.isfinite(conf) and 0<=conf<=100
        except (TypeError,ValueError): conf=0; confok=False
        ok=d in ("BUY","SELL","NO_TRADE")
        if ok and confok: valid+=1
        outcome_to_decision = {"UP": "BUY", "DOWN": "SELL", "FLAT": "NO_TRADE"}
        correct=d == outcome_to_decision.get(t["outcome"]) and ok
        action+=int(correct)
        if ok and confok: brier+=(conf/100-float(correct))**2; nconf+=1
        close=t["decision_close"]; sl=p.get("stop_loss"); tp=p.get("take_profit"); rr=None; rv=False
        try:
            sl=float(sl) if sl is not None else None; tp=float(tp) if tp is not None else None
            if d=="BUY" and sl is not None and tp is not None and 0<sl<close<tp: rv=True; rr=(tp-close)/(close-sl)
            if d=="SELL" and sl is not None and tp is not None and 0<tp<close<sl: rv=True; rr=(close-tp)/(sl-close)
            if d=="NO_TRADE" and sl is None and tp is None: rv=True; risk+=1
            elif rv: risk+=1 if rr>=1.5 else .5
        except (TypeError,ValueError,ZeroDivisionError): pass
        rows.append({"case_id":t["case_id"],"decision":d or "MISSING","known_outcome":t["outcome"],"change_pct":round(t["change_pct"],4),"correct":correct,"confidence":conf if confok else None,"risk_levels_valid":rv,"reward_risk":round(rr,3) if rr is not None else None,"regime":p.get("regime"),"rationale":p.get("rationale")})
    total=len(truths); a=100*action/total; r=100*risk/total; c=100*(1-brier/nconf) if nconf else 0; f=100*valid/total
    return {"score":round(.5*a+.25*r+.15*c+.10*f,2),"components":{"action_accuracy_50pct":round(a,2),"risk_quality_25pct":round(r,2),"confidence_calibration_15pct":round(c,2),"valid_output_10pct":round(f,2)},"correct_actions":action,"cases":total,"details":rows}

def call_model(client, model, prompt, timeout):
    started=time.monotonic()
    rec={"model_id":model,"tested_at":now(),"status":"error","http_status":None,"routed_via":None,"fallback_attempts":None,"response_model":None,"usage":None,"response_text":"","error":None,"latency_seconds":None,"evaluation":None}
    try:
        r=client.post("chat/completions",json={"model":model,"messages":[{"role":"user","content":prompt}],"temperature":0,"max_tokens":6000},timeout=timeout)
        rec.update({"http_status":r.status_code,"routed_via":r.headers.get("X-Routed-Via"),"fallback_attempts":r.headers.get("X-Fallback-Attempts")})
        r.raise_for_status(); body=r.json(); rec["response_model"]=body.get("model"); rec["usage"]=body.get("usage")
        choices=body.get("choices") or []; content=(choices[0].get("message") or {}).get("content","") if choices else ""
        if isinstance(content,list): content=" ".join(str(x.get("text","")) for x in content if isinstance(x,dict))
        rec["response_text"]=str(content).strip(); rec["status"]="responded" if rec["response_text"] else "empty_response"
    except httpx.HTTPStatusError as e:
        rec.update({"http_status":e.response.status_code,"routed_via":e.response.headers.get("X-Routed-Via"),"fallback_attempts":e.response.headers.get("X-Fallback-Attempts"),"error":e.response.text[:2000]})
        rec["status"]="rate_limited" if e.response.status_code==429 else "service_unavailable" if e.response.status_code>=500 else "http_error"
    except (httpx.TimeoutException,httpx.TransportError) as e: rec.update({"status":"connection_error","error":str(e)[:2000]})
    except (ValueError,KeyError,TypeError) as e: rec.update({"status":"invalid_response","error":str(e)[:2000]})
    rec["latency_seconds"]=round(time.monotonic()-started,3)
    return rec

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("candles",type=Path); ap.add_argument("--base-url",default=os.getenv("FREELLMAPI_BASE_URL",BASE))
    ap.add_argument("--output",type=Path,default=Path("ohlcv_model_benchmark/results.json"))
    ap.add_argument("--api-key",default=os.getenv("NEXUS__LLM__FAST__API_KEY") or os.getenv("FREELLMAPI_API_KEY"))
    ap.add_argument("--timeout",type=float,default=120); ap.add_argument("--dry-run",action="store_true")
    ap.add_argument("--models", help="Comma-separated exact model IDs; defaults to all six.")
    ap.add_argument("--rescan",action="store_true",help="Rerun only selected models and preserve other saved results.")
    ap.add_argument("--continue-after-error",action="store_true")
    args=ap.parse_args()
    try:
        selected_models=select_models(args.models)
    except ValueError as exc:
        ap.error(str(exc))
    data=load(args.candles); cases,truths=make_cases(data); prompt=prompt_for(cases)
    print(f"Valid candles: {len(data)} | blind questions: 10 | lookback: {LOOKBACK} | outcome horizon: {HORIZON}")
    print("Future outcomes are evaluator-only. No image data is sent.")
    if args.dry_run:
        print(f"Prompt size: {len(prompt):,} characters. DRY RUN: zero API calls."); return 0
    if not args.api_key: ap.error("Set NEXUS__LLM__FAST__API_KEY in PowerShell; the key is not stored.")
    payload={"schema_version":1,"created_at":now(),"source_file":str(args.candles),"symbol":"XAUUSD","timeframe":"15m","valid_candles":len(data),"method":{"lookback_bars":LOOKBACK,"future_horizon_available_bars":HORIZON,"flat_threshold_pct":FLAT_PCT,"requests_per_model":1,"images_sent":False,"retries":0},"outcomes_private_to_evaluator":truths,"models":[]}
    if args.output.exists():
        previous=json.loads(args.output.read_text(encoding="utf-8"))
        payload["models"]=previous.get("models",[])
    done={x.get("model_id") for x in payload["models"]}
    print("Selected models:", ", ".join(selected_models))
    with httpx.Client(base_url=args.base_url.rstrip("/")+"/",headers={"Authorization":"Bearer "+args.api_key},timeout=httpx.Timeout(args.timeout),limits=httpx.Limits(max_connections=1,max_keepalive_connections=1)) as client:
        for model in selected_models:
            if model in done and not args.rescan: print("[skip]",model); continue
            print("[request]",model,"(one request for all 10 cases)",flush=True)
            rec=call_model(client,model,prompt,args.timeout)
            if rec["status"]=="responded":
                try: rec["evaluation"]=score(parse_answer(rec["response_text"]),truths); rec["status"]="evaluated"
                except (ValueError,TypeError,json.JSONDecodeError) as e: rec["status"]="invalid_model_output"; rec["error"]=str(e)
            payload["models"]=[x for x in payload["models"] if x.get("model_id")!=model]+[rec]
            save(args.output,payload)
            print(" ",rec["status"],"HTTP",rec["http_status"],"route",rec["routed_via"] or "unknown")
            if rec["status"] in ("rate_limited","service_unavailable","connection_error") and not args.continue_after_error:
                print("Stopping after gateway/provider failure to protect quota."); break
    print("Saved:",args.output.resolve()); print("Research only; no agents, broker, orders, or trading loop invoked.")
    for x in payload["models"]: print(x["model_id"],x["status"],(x.get("evaluation") or {}).get("score"),x.get("routed_via"))
    return 0

if __name__=="__main__": raise SystemExit(main())
