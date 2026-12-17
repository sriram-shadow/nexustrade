"""Blind numerical XAUUSD OHLCV benchmark. One compact request per case; no runtime or orders."""
from __future__ import annotations
import argparse, hashlib, json, math, os, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
import httpx

MODELS = ["qwen3.8-27b", "qwen3.6-27b", "qwen3.5-397b", "gemini-3.5-flash", "minimax-m3.1-flash", "mistralaimistral-large-4-1t-a52b", "llama-3.3-70b", "nemotron-3-nano-30b-reasoning"]
BASE = "http://127.0.0.1:31415/v1"
LOOKBACK, HORIZON, FLAT_PCT = 64, 16, 0.15

def now():
    return datetime.now(timezone.utc).isoformat()

def dataset_fingerprint(data):
    """Stable identity for the normalized candle dataset; prevents cross-dataset resume."""
    encoded = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def new_model_record(model, case_count, fingerprint):
    return {
        "schema_version": 3, "model_id": model, "tested_at": now(),
        "status": "partial", "route_status": "route_unknown",
        "case_count": case_count, "dataset_fingerprint": fingerprint,
        "case_results": [], "evaluation": None,
    }


def prepare_resume_record(existing, model, case_count, fingerprint, archived_runs):
    """Resume only an exact dataset/case-count run; archive incompatible results intact."""
    if (existing and existing.get("schema_version") == 3
            and existing.get("case_count") == case_count
            and existing.get("dataset_fingerprint") == fingerprint):
        return existing
    if existing:
        archived = dict(existing)
        archived["archive_reason"] = (
            "legacy_run_missing_fingerprint_or_case_count"
            if not existing.get("dataset_fingerprint") or not existing.get("case_count")
            else "dataset_or_case_count_changed"
        )
        archived["archived_at"] = now()
        archived_runs.append(archived)
    return new_model_record(model, case_count, fingerprint)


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

def make_cases(data, count=10):
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("case count must be a positive integer.")
    first=LOOKBACK-1; last=len(data)-HORIZON-1
    indices=[round(first+i*(last-first)/(count-1)) for i in range(count)] if count > 1 else [round((first+last)/2)]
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

def compact_case_payload(case):
    """Encode the same 64 OHLCV bars as positional rows to avoid repeated JSON keys/timestamps."""
    return {
        "case_id": case["case_id"],
        "as_of_utc": case["decision_timestamp"],
        "entry_close": case["decision_close"],
        "indicators": case["indicators"],
        # Rows are chronological: [open, high, low, close, volume].
        # Preserve source precision and null volume values.
        "ohlcv": [[bar["o"], bar["h"], bar["l"], bar["c"], bar["v"]]
                  for bar in case["candles"]],
    }


def prompt_for(case):
    # One compact case per request; retain all 64 OHLCV rows and the full indicator set.
    if isinstance(case, list):
        if len(case) != 1:
            raise ValueError("prompt_for accepts exactly one case per request.")
        case = case[0]
    data = json.dumps(compact_case_payload(case), separators=(",", ":"), ensure_ascii=False)
    schema = {"case_id": case["case_id"], "decision": "NO_TRADE", "confidence": 50,
              "stop_loss": None, "take_profit": None, "regime": "range",
              "rationale": "Brief evidence-based reason."}
    return (
        "XAUUSD 15m blind task. Predict BUY, SELL, or NO_TRADE for the next 16 "
        "available bars using only this 64-bar history. OHLCV rows are chronological "
        "and each row is [open,high,low,close,volume]; volume may be null or tick "
        "volume. Missing market-closure intervals are omitted. Indicators are "
        "EMA20,EMA50,RSI14,ATR14,+DI14,-DI14,DX14 proxy,ATR%. Entry is entry_close. "
        "For BUY/SELL give numeric stop_loss and take_profit on the correct sides "
        "of entry_close. For NO_TRADE both must be null. confidence: integer 0-100; "
        "regime and rationale: short strings. Do not force a trade.\n"
        "Return only one JSON object matching this schema, with the exact case_id; "
        "no markdown or extra text:\n"
        + json.dumps(schema, separators=(",", ":"))
        + "\nDATA:" + data
    )

def parse_answer(text, expected_case_ids=None):
    s=text.strip()
    fence=chr(96)*3
    if s.startswith(fence):
        s=s.strip(chr(96)).strip()
        if s[:4].lower()=="json": s=s[4:].lstrip()
    a=s.find("{"); b=s.rfind("}")
    if a<0 or b<=a: raise ValueError("No JSON object in model response.")
    obj=json.loads(s[a:b+1])
    if not isinstance(obj,dict):
        raise ValueError("Expected a JSON object.")
    if "cases" in obj:
        if not isinstance(obj["cases"],list):
            raise ValueError("Response cases field must be an array.")
        rows=obj["cases"]
    elif "case_id" in obj:
        rows=[obj]
    else:
        raise ValueError("Response must contain a cases array or one case object.")
    if expected_case_ids is None:
        expected_case_ids=[f"Q{i:02d}" for i in range(1,11)]
    if len(rows)!=len(expected_case_ids) or any(not isinstance(x,dict) for x in rows):
        raise ValueError(f"Expected exactly {len(expected_case_ids)} case object(s).")
    ids=[x.get("case_id") for x in rows]
    if len(set(ids))!=len(expected_case_ids) or set(ids)!=set(expected_case_ids):
        raise ValueError("case_id values must contain Q01-Q10 exactly once (or the requested case exactly once).")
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
    return {"cases": rows}

def score(obj, truths):
    """Report directional skill and participation separately; NO_TRADE is not a directional miss."""
    preds={str(x.get("case_id")):x for x in obj["cases"] if isinstance(x,dict)}
    rows=[]; trades=0; correct_trades=0; no_trade=0; valid=0
    valid_risk=0; rr_values=[]; brier=0.0; confidence_n=0
    for t in truths:
        p=preds.get(t["case_id"],{}); d=str(p.get("decision","")).upper()
        try: conf=float(p.get("confidence")); confok=math.isfinite(conf) and 0<=conf<=100
        except (TypeError,ValueError): conf=0; confok=False
        ok=d in ("BUY","SELL","NO_TRADE")
        if ok and confok: valid+=1
        directional=d in ("BUY","SELL")
        if directional: trades+=1
        if d=="NO_TRADE": no_trade+=1
        correct=(d=="BUY" and t["outcome"]=="UP") or (d=="SELL" and t["outcome"]=="DOWN")
        if directional:
            correct_trades+=int(correct)
            if confok:
                brier+=(conf/100-float(correct))**2; confidence_n+=1
        close=t["decision_close"]; sl=p.get("stop_loss"); tp=p.get("take_profit"); rr=None; rv=False
        try:
            sl=float(sl) if sl is not None else None; tp=float(tp) if tp is not None else None
            if d=="BUY" and sl is not None and tp is not None and 0<sl<close<tp: rv=True; rr=(tp-close)/(close-sl)
            if d=="SELL" and sl is not None and tp is not None and 0<tp<close<sl: rv=True; rr=(close-tp)/(sl-close)
            if rv:
                valid_risk+=1
                if rr is not None: rr_values.append(rr)
        except (TypeError,ValueError,ZeroDivisionError): pass
        rows.append({"case_id":t["case_id"],"decision":d or "MISSING","known_outcome":t["outcome"],"change_pct":round(t["change_pct"],4),"directional_trade":directional,"directional_correct":bool(correct) if directional else None,"confidence":conf if confok else None,"risk_levels_valid":rv,"reward_risk":round(rr,3) if rr is not None else None,"regime":p.get("regime"),"rationale":p.get("rationale")})
    total=len(truths)
    return {"cases":total,"valid_responses":valid,"directional_trade_count":trades,"directional_correct":correct_trades,"directional_wrong":trades-correct_trades,"directional_accuracy_pct":round(100*correct_trades/trades,2) if trades else None,"trade_participation_pct":round(100*trades/total,2) if total else 0.0,"no_trade_count":no_trade,"no_trade_rate_pct":round(100*no_trade/total,2) if total else 0.0,"risk_levels_valid_count":valid_risk,"risk_levels_valid_pct":round(100*valid_risk/trades,2) if trades else None,"average_reward_risk":round(sum(rr_values)/len(rr_values),3) if rr_values else None,"directional_confidence_brier":round(brier/confidence_n,4) if confidence_n else None,"details":rows}


def assess_route(case_results, expected_route=None):
    routes=[str(x.get("routed_via") or "").strip() for x in case_results]
    if not routes or any(not route for route in routes):
        return {"status":"route_unknown","actual_route":None}
    unique=sorted(set(routes))
    if len(unique)>1:
        return {"status":"mixed_route","actual_route":None,"routes_seen":unique}
    actual=unique[0]
    if expected_route:
        if actual != expected_route.strip():
            return {"status":"route_mismatch","actual_route":actual,"expected_route":expected_route.strip()}
        return {"status":"route_verified","actual_route":actual,"expected_route":expected_route.strip()}
    return {"status":"stable_route_unverified","actual_route":actual}

def ranking_eligibility(complete, route_status, case_count):
    """Require a verified route and at least ten blind cases before ranking."""
    return bool(complete and route_status == "route_verified" and case_count >= 10)


def expected_route_for(model, args):
    """Resolve the expected gateway route for each candidate independently."""
    if args.expected_route:
        return args.expected_route.strip()
    route_file = args.expected_routes
    if route_file and route_file.exists():
        routes = json.loads(route_file.read_text(encoding="utf-8"))
        if not isinstance(routes, dict):
            raise ValueError("Expected-routes file must contain a JSON object.")
        value = routes.get(model)
        return str(value).strip() if value else None
    return None


def call_model(client, model, prompt, timeout, max_tokens=256):
    started=time.monotonic()
    rec={"model_id":model,"tested_at":now(),"status":"error","http_status":None,"routed_via":None,"fallback_attempts":None,"response_model":None,"usage":None,"response_text":"","error":None,"latency_seconds":None,"evaluation":None}
    try:
        r=client.post("chat/completions",json={"model":model,"messages":[{"role":"user","content":prompt}],"temperature":0,"max_tokens":max_tokens},timeout=timeout)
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
    ap.add_argument("--timeout",type=float,default=90); ap.add_argument("--dry-run",action="store_true")
    ap.add_argument("--max-tokens",type=int,default=256,help="Maximum output tokens per benchmark response.")
    ap.add_argument("--models", help="Comma-separated exact model IDs; defaults to all eight.")
    ap.add_argument("--rescan",action="store_true",help="Archive and restart selected model runs; prior results remain in archived_runs.")
    ap.add_argument("--continue-after-error",action="store_true")
    ap.add_argument("--case-count",type=int,default=10,help="Number of evenly spaced blind cases. Each dataset/case-count combination has its own resumable run.")
    ap.add_argument("--expected-route",help="One exact X-Routed-Via value to apply to every selected model.")
    ap.add_argument("--expected-routes",type=Path,default=Path("config/freellmapi_candidate_routes.json"),help="JSON map of model ID to expected X-Routed-Via route.")
    ap.add_argument("--delay-seconds",type=float,default=5.0,help="Pause between individual API requests to reduce gateway bursts.")
    ap.add_argument("--model-delay-seconds",type=float,default=10.0,help="Pause between models during a multi-model screen.")
    args=ap.parse_args()
    if args.case_count < 1: ap.error("--case-count must be at least 1.")
    if args.max_tokens < 1: ap.error("--max-tokens must be at least 1.")
    if args.delay_seconds < 0: ap.error("--delay-seconds cannot be negative.")
    if args.model_delay_seconds < 0: ap.error("--model-delay-seconds cannot be negative.")
    try: selected_models=select_models(args.models)
    except ValueError as exc: ap.error(str(exc))
    data=load(args.candles); cases,truths=make_cases(data,args.case_count)
    prompts=[prompt_for(case) for case in cases]
    print(f"Valid candles: {len(data)} | blind questions: {len(cases)} | lookback: {LOOKBACK} | outcome horizon: {HORIZON}")
    print("Future outcomes are evaluator-only. No image data is sent.")
    print(f"Per-case prompt sizes: {min(map(len,prompts)):,}-{max(map(len,prompts)):,} characters; 1 case per request.")
    if args.dry_run:
        print("DRY RUN: zero API calls."); return 0
    if not args.api_key: ap.error("Set NEXUS__LLM__FAST__API_KEY in PowerShell; the key is not stored.")
    fingerprint = dataset_fingerprint(data)
    payload={"schema_version":4,"created_at":now(),"source_file":str(args.candles),"symbol":"XAUUSD","timeframe":"15m",
             "valid_candles":len(data),"dataset_fingerprint":fingerprint,
             "method":{"lookback_bars":LOOKBACK,"future_horizon_available_bars":HORIZON,
             "case_count":len(cases),"max_output_tokens":args.max_tokens,"flat_threshold_pct":FLAT_PCT,"requests_per_model":len(cases),"cases_per_request":1,"images_sent":False,"retries":0,
             "route_policy":"same non-empty X-Routed-Via value required for every case"},
             "outcomes_private_to_evaluator":truths,"legacy_results":[],"archived_runs":[],"models":[]}
    if args.output.exists():
        previous=json.loads(args.output.read_text(encoding="utf-8"))
        payload["legacy_results"]=previous.get("legacy_results",[])
        payload["archived_runs"]=previous.get("archived_runs",[])
        payload["archived_runs"].extend(previous.get("runs",[]))
        payload["legacy_results"].extend(x for x in previous.get("models",[]) if x.get("schema_version")!=3)
        payload["models"]=[x for x in previous.get("models",[]) if x.get("schema_version")==3]
    done={x.get("model_id") for x in payload["models"]}
    print("Selected models:",", ".join(selected_models))
    with httpx.Client(base_url=args.base_url.rstrip("/")+"/",headers={"Authorization":"Bearer "+args.api_key},
                      timeout=httpx.Timeout(args.timeout),limits=httpx.Limits(max_connections=1,max_keepalive_connections=1)) as client:
        for model_index, model in enumerate(selected_models):
            if model_index and args.model_delay_seconds:
                time.sleep(args.model_delay_seconds)
            expected_route = expected_route_for(model, args)
            existing=next((x for x in payload["models"] if x.get("model_id")==model),None)
            if args.rescan:
                if existing:
                    archived=dict(existing)
                    archived["archive_reason"]="explicit_rescan"
                    archived["archived_at"]=now()
                    payload["archived_runs"].append(archived)
                rec=new_model_record(model,len(cases),fingerprint)
            else:
                rec=prepare_resume_record(existing,model,len(cases),fingerprint,payload["archived_runs"])
            payload["models"]=[x for x in payload["models"] if x.get("model_id")!=model]+[rec]
            if rec.get("status")=="evaluated" and rec.get("route_status")=="route_verified" and len(rec.get("case_results",[]))==len(cases):
                print("[skip]",model,"already evaluated on this dataset and case-count run"); continue
            if existing and rec is not existing:
                print("[archive]",model,"previous run preserved; starting a separate run for this dataset/case count")
            completed={x.get("case_id") for x in rec.get("case_results",[]) if x.get("status")=="parsed"}
            route_info=assess_route(rec.get("case_results",[]),expected_route) if rec.get("case_results") else {"status":"route_unknown","actual_route":None}
            rec.update({"route_status":route_info["status"],"actual_route":route_info.get("actual_route"),"routes_seen":route_info.get("routes_seen",[])})
            failed=False
            if route_info["status"] in ("mixed_route","route_unknown","route_mismatch") and rec.get("case_results"):
                print("[stop]",model,"existing results have no single verified route; use --rescan after fixing gateway routing")
                failed=True
            for case,prompt in zip(cases,prompts):
                if failed: break
                cid=case["case_id"]
                if cid in completed: continue
                print(f"[request] {model} {cid} (one case)",flush=True)
                item=call_model(client,model,prompt,args.timeout,args.max_tokens)
                if args.delay_seconds:
                    time.sleep(args.delay_seconds)
                item["case_id"]=cid
                if item["status"]=="responded":
                    try:
                        parsed=parse_answer(item["response_text"],[cid])
                        item["prediction"]=parsed["cases"][0]
                        item["status"]="parsed"
                    except (ValueError,TypeError,json.JSONDecodeError) as exc:
                        item["status"]="invalid_model_output"; item["parse_error"]=str(exc)
                rec["case_results"]=[x for x in rec.get("case_results",[]) if x.get("case_id")!=cid]
                rec["case_results"].append(item)
                payload["models"]=[x for x in payload["models"] if x.get("model_id")!=model]+[rec]
                save(args.output,payload)
                print(" ",cid,item["status"],"HTTP",item.get("http_status"),"route",item.get("routed_via") or "unknown")
                route_info=assess_route(rec.get("case_results",[]),expected_route)
                rec.update({"route_status":route_info["status"],"actual_route":route_info.get("actual_route"),"routes_seen":route_info.get("routes_seen",[])})
                payload["models"]=[x for x in payload["models"] if x.get("model_id")!=model]+[rec]
                save(args.output,payload)
                if route_info["status"] in ("mixed_route","route_mismatch"):
                    failed=True
                    print("[stop] actual provider/model route is mixed or does not match --expected-route; candidate excluded from ranking.")
                    break
                if route_info["status"]=="route_unknown":
                    failed=True
                    print("[stop] X-Routed-Via missing; refusing to continue an unverifiable benchmark.")
                    break
                if item["status"] in ("rate_limited","service_unavailable","connection_error","http_error","invalid_response"):
                    failed=True
                    print("Stopping after gateway/provider failure; completed cases are checkpointed.")
                    break
            predictions=[{"case_id":x["case_id"],**x["prediction"]} for x in rec["case_results"] if x.get("status")=="parsed" and isinstance(x.get("prediction"),dict)]
            rec["evaluation"]=score({"cases":predictions},truths)
            route_info=assess_route(rec.get("case_results",[]),expected_route) if rec.get("case_results") else {"status":"route_unknown","actual_route":None}
            rec.update({"route_status":route_info["status"],"actual_route":route_info.get("actual_route"),"routes_seen":route_info.get("routes_seen",[])})
            complete=(len(rec["case_results"])==len(cases) and all(x.get("status")=="parsed" for x in rec["case_results"]))
            rec["expected_route"]=expected_route
            sample_sufficient = len(cases) >= 10
            rec["ranking_sample_sufficient"] = sample_sufficient
            rec["eligible_for_ranking"] = ranking_eligibility(
                complete, route_info["status"], len(cases)
            )
            rec["status"] = (
                "evaluated" if rec["eligible_for_ranking"]
                else "screened_insufficient_sample" if complete and route_info["status"] == "route_verified"
                else route_info["status"] if route_info["status"] in ("mixed_route", "route_unknown", "route_mismatch")
                else "stable_route_unverified" if complete and route_info["status"] == "stable_route_unverified"
                else "partial"
            )
            payload["models"]=[x for x in payload["models"] if x.get("model_id")!=model]+[rec]
            save(args.output,payload)
            if failed and not args.continue_after_error: break
    print("Saved:",args.output.resolve())
    print("Research only; no agents, broker, orders, or trading loop invoked.")
    for x in payload["models"]:
        ev=x.get("evaluation") or {}
        print(x["model_id"],x["status"],"route=",x.get("actual_route"),"trades=",ev.get("directional_trade_count"),"accuracy=",ev.get("directional_accuracy_pct"),"participation=",ev.get("trade_participation_pct"))
    return 0

if __name__=="__main__": raise SystemExit(main())
